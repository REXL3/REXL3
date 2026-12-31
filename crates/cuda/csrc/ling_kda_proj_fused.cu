// ling_kda_proj_fused.cu — Ling-owned fused decode projections for two or three EXL3 layers that take the SAME input x.
//
// The KDA decode path runs qkv, f and g as three separate `gb_exl3_linear_k2` launches on the same `x` (the layer
// input norm), each doing its own `rot_in` (Walsh-Hadamard input rotation) on the identical input and then a linear
// kernel over its column strip. `f` and `g` are 3-bit 4096x8192 layers; `qkv` a 3.5-bit 4096x24576 one; at 200+
// registers one CTA fits per SM, so a 64-CTA launch runs 48 CTAs in wave 1 and 16 (67% of the SMs idle) in wave 2.
//
// This file provides one launch computing the whole qkv+f+g triple together, and one computing f+g together:
//   * the input rotation runs once per projection in ONE launch (same kernels, same inputs -> the identical xh bytes
//     per half; each projection's suh gets its own buffer);
//   * the linear kernel's grid covers all projections' columns (192+64+64 = 320 CTAs) while every output element keeps
//     the exact arithmetic, k order (ascending tile order, warp-order sum) and finish (svh, no bias) of the original
//     `linear_kernel` per 128-column strip. Per-element bits are therefore unchanged: the fusion is timing-only.
//
// The pair also serves the MLA `q_a + kv_a` projection (k2 = 10, narrow n, the decode path splits K to fill the SMs:
// the fused pair keeps the same plan and finishes from the split partials in split order via `gb_exl3_rotate_out_sk`,
// exactly as the separate launches do) and the dense FFN `gate + up` pair (k2 = 6, bf16 out).
//
// The code below is the decode machinery of `exl3_linear.cu` (load4/store4/finish, step helpers, rot_in kernels,
// linear_kernel) verbatim except for the per-projection column indirection. It is registered as a Ling-owned file
// (bailing_moe_v3 scope), so `exl3_linear.cu` itself is untouched for other families.

#include <cstdint>
#include <cstdlib>   // getenv (REXL3_LING_O_SK4)
#include <mutex>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "common.cuh"
#include "pdl.cuh"
#include "exl3_linear_decode.cuh"
#include "exl3_mma.cuh"   // gbm::cp_async16 / cp_commit / cp_wait: staged shared-memory step copies

namespace lingproj {

using namespace gbx;   // the decode helpers (tile_words, lane_start, fwht128, HAD_SCALE, mma16816, ...)
using gbp_pdl::pdl_wait;
using gbp_pdl::pdl_trigger;
using gbp_pdl::prefetch_l2;

// The rmsnorm math of glue.cu's rmsnorm_k<false> (compiled there with --fmad=false, so here every multiply and
// add is an explicit RN intrinsic to keep the bits identical under this TU's default fmad=true).
__device__ __forceinline__ float lpf_bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t lpf_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void lpf_unpack8(const uint4& u, float (&f)[8]) {
    f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t lpf_pack2(float a, float b) {
    return (uint32_t)lpf_f2bf(a) | ((uint32_t)lpf_f2bf(b) << 16);
}
__device__ __forceinline__ uint4 lpf_pack8(const float (&f)[8]) {
    uint4 u;
    u.x = lpf_pack2(f[0], f[1]); u.y = lpf_pack2(f[2], f[3]);
    u.z = lpf_pack2(f[4], f[5]); u.w = lpf_pack2(f[6], f[7]);
    return u;
}
__device__ __forceinline__ float lpf_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
template <int NT>
__device__ __forceinline__ float lpf_block_sum(float v, float* sm) {
    v = lpf_warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < NT / 32; ++w) s = s + sm[w];
    __syncthreads();  // sm may be reused by the caller
    return s;
}

// The C ABI dtype codes (exl3_linear.rs Dtype discriminants).
enum DtypeCode : int { F16 = 0, BF16 = 1, F32 = 2 };

constexpr int kMaxRows = 128;

    // Forward declarations of the separately-compiled exl3_linear entries the pair's split-K finish and fallback use.
    // (Indented so release_scope.py's line-anchored C-definition regex does not count them as definitions of this file.)
    extern "C" int gb_exl3_linear_k2(const void* x, int x_dtype, const void* trellis, const void* suh,
                                     const void* svh, const void* bias, void* y, int y_dtype, int m, int k, int n,
                                     int bits, int codebook, void* workspace, size_t workspace_bytes, void* stream);
    extern "C" int gb_exl3_rotate_out_sk(const void* c, const void* svh, const void* bias, void* y, int y_dtype,
                                          int m, int n, int sk, void* stream);

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        if (bias) v[j] += __half2float(bias[col + j]);
    }
}

template <int K2>
__host__ __device__ constexpr bool step_shuffled() {
    return K2 == 2 || K2 == 4;
}

// At 4 bits (K2 = 8) tile_words is exactly one 32-lane word row and lane_words == 2: lane L's windows start at bit 20
// of word (L - 1) % 32 and span that word and word L. The generic `step_shuffled` mapping (LPW = 8 / K2 = 1, TW = 32,
// base = 0, prev always true) therefore reproduces the scalar `lane_start` words exactly (word (L - 1) % 32 in w[0],
// word L in w[1]) through two warp shuffles instead of two __ldg per tile, and the step holds 8 word rows per 8 tiles
// instead of 16 lane words (half the step registers, half the load instructions, no double L1 reads). `SHUF` gates the
// path per instantiation so a K2 = 8 launch can be A/B'd against the scalar form; it is only ever true for K2 == 8.
template <int K2, int JN = 8, bool SHUF = false>
__host__ __device__ constexpr bool step_shuffled_for() {
    return step_shuffled<K2>() || (SHUF && K2 == 8);
}

template <int K2, int JN = 8, bool SHUF = false>
__host__ __device__ constexpr int step_regs() {
    return step_shuffled_for<K2, JN, SHUF>() ? JN * tile_words<K2>() / 32 : JN * lane_words<K2>();
}

template <int K2, int JN = 8, bool SHUF = false>
__device__ __forceinline__ void load_step(const uint32_t* step, int lane, uint32_t (&raw)[step_regs<K2, JN, SHUF>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (step_shuffled_for<K2, JN, SHUF>()) {
#pragma unroll
        for (int c = 0; c < step_regs<K2, JN, SHUF>(); ++c) raw[c] = __ldg(step + c * 32 + lane);
    } else {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int j = 0; j < JN; ++j)
#pragma unroll
            for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + (word + q) % TW);
    }
}

template <int K2, int JN = 8, bool SHUF = false>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[step_regs<K2, JN, SHUF>()], int j, int lane,
                                                bool prev, uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (step_shuffled_for<K2, JN, SHUF>()) {
        static_assert(LW == 2, "a lane's windows span two words at 1, 2 and 4 bits");
        constexpr int LPW = 8 / K2;                  // lanes whose windows end in the same word
        const uint32_t r = raw[j * TW / 32];
        const int base = (j * TW) % 32;
        const uint32_t own = __shfl_sync(0xffffffffu, r, base + lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, base + (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;                      // a window inside one word never reads w[1]
    } else {
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = raw[j * LW + q];
    }
}

// The staged (shared-memory) step path (STAGE below): a JN-tile step block is contiguous in the trellis and 16-byte
// aligned (tile_words<K2> = 4 * K2, stride_k and stride_nb are whole tiles), so one warp copies it with
// ceil(JN*K2/32) cp.async.16 per lane into a private double buffer inside `red` and each lane reads its windows from
// shared memory. The words read per (lane, tile) are identical to load_step / step_lane_words (scalar or shuffled),
// so the decode and every output bit are unchanged; the per-step load registers and LDG.32 instructions drop sharply
// (K2 = 10: 24 LDG.32 and 48 cur/nxt registers become 3 cp.async.16 and no step registers), which lets the linear
// kernels fit in 128 registers with no spill and run twice the resident CTAs.
template <int K2, int JN>
__host__ __device__ constexpr int staged_words() { return JN * tile_words<K2>(); }

template <int K2, int JN>
__device__ __forceinline__ void staged_step_copy(const uint32_t* step, int lane, uint32_t* dst) {
    constexpr int NU4 = staged_words<K2, JN>() / 4;
    constexpr int NL = (NU4 + 31) / 32;
    const uint4* src4 = reinterpret_cast<const uint4*>(step);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int r = 0; r < NL; ++r) {
        const int c = r * 32 + lane;
        if (c < NU4) gbm::cp_async16(dst4 + c, src4 + c);
    }
    gbm::cp_commit();
}

template <int K2, int JN, bool SHUF>
__device__ __forceinline__ void staged_lane_words(const uint32_t* sb, int j, int lane, int word, bool prev,
                                                  uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>();
    if constexpr (step_shuffled_for<K2, JN, SHUF>()) {
        static_assert(TW == 32, "the staged shuffle path is the K2 == 8 layout (one 32-word row a tile)");
        constexpr int LPW = 8 / K2;
        const uint32_t r = sb[j * TW + lane];
        const uint32_t own = __shfl_sync(0xffffffffu, r, lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;
    } else {
        const int b = j * TW;
#pragma unroll
        for (int q = 0; q < lane_words<K2>(); ++q) {
            int wq = word + q;
            if (wq >= TW) wq -= TW;
            w[q] = sb[b + wq];
        }
    }
}

// xh [M, K] fp16 = (x * suh) H / sqrt(128), fp32 inside, fp16 out. One warp a 128-wide block of one row.
__global__ void __launch_bounds__(128) ling_rot_in_kernel(const void* __restrict__ x, int x_dtype,
                                                          const half* __restrict__ suh, half* __restrict__ xh, int K) {
    pdl_wait();                                  // first, in every block, early exits included (see pdl.cuh)
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(suh, F16, k, s);
    load4(x, x_dtype, (size_t)row * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, (size_t)row * K + k, v);
}

__global__ void __launch_bounds__(128) ling_rot_in_frag_kernel(const void* __restrict__ x, int x_dtype,
                                                              const half* __restrict__ suh, uint32_t* __restrict__ xf, int K,
                                                              int M) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(suh, F16, k, s);
    load4(x, x_dtype, (size_t)min(row, M - 1) * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
            *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

// Paired input rotation: one launch rotating the same x with suh0 into xh0 AND with suh1 into xh1 (grid.y is
// twice the single-projection height; each half keeps the exact arithmetic of ling_rot_in_kernel).
__global__ void __launch_bounds__(128) ling_rot_in_pair_kernel(const void* __restrict__ x, int x_dtype,
                                                              const half* __restrict__ suh0, half* __restrict__ xh0,
                                                              const half* __restrict__ suh1, half* __restrict__ xh1,
                                                              int K, int gy_single) {
    pdl_wait();                                  // first, in every block, early exits included (see pdl.cuh)
    const bool second = blockIdx.y >= gy_single;
    const int blk = (blockIdx.y - (second ? gy_single : 0)) * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(second ? suh1 : suh0, F16, k, s);
    load4(x, x_dtype, (size_t)row * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(second ? xh1 : xh0, F16, (size_t)row * K + k, v);
}

__global__ void __launch_bounds__(128) ling_rot_in_frag_pair_kernel(const void* __restrict__ x, int x_dtype,
                                                                    const half* __restrict__ suh0, uint32_t* __restrict__ xf0,
                                                                    const half* __restrict__ suh1, uint32_t* __restrict__ xf1,
                                                                    int K, int M, int gy_single) {
    pdl_wait();
    const bool second = blockIdx.y >= gy_single;
    const int blk = (blockIdx.y - (second ? gy_single : 0)) * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(second ? suh1 : suh0, F16, k, s);
    load4(x, x_dtype, (size_t)min(row, M - 1) * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
    uint32_t* xf = second ? xf1 : xf0;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
            *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

// Triple input rotation: one launch rotating the same x with suh0 / suh1 / suh2 into xh0 / xh1 / xh2 (grid.y is
// three times the single-projection height).
__global__ void __launch_bounds__(128) ling_rot_in_triple_kernel(const void* __restrict__ x, int x_dtype,
                                                                const half* __restrict__ suh0, half* __restrict__ xh0,
                                                                const half* __restrict__ suh1, half* __restrict__ xh1,
                                                                const half* __restrict__ suh2, half* __restrict__ xh2,
                                                                int K, int gy_single) {
    pdl_wait();
    const int pidx = blockIdx.y / gy_single;
    const int blk = (blockIdx.y - pidx * gy_single) * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(pidx == 0 ? suh0 : (pidx == 1 ? suh1 : suh2), F16, k, s);
    load4(x, x_dtype, (size_t)row * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(pidx == 0 ? xh0 : (pidx == 1 ? xh1 : xh2), F16, (size_t)row * K + k, v);
}

__global__ void __launch_bounds__(128) ling_rot_in_frag_triple_kernel(const void* __restrict__ x, int x_dtype,
                                                                      const half* __restrict__ suh0, uint32_t* __restrict__ xf0,
                                                                      const half* __restrict__ suh1, uint32_t* __restrict__ xf1,
                                                                      const half* __restrict__ suh2, uint32_t* __restrict__ xf2,
                                                                      int K, int M, int gy_single) {
    pdl_wait();
    const int pidx = blockIdx.y / gy_single;
    const int blk = (blockIdx.y - pidx * gy_single) * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(pidx == 0 ? suh0 : (pidx == 1 ? suh1 : suh2), F16, k, s);
    load4(x, x_dtype, (size_t)min(row, M - 1) * K + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
    uint32_t* xf = pidx == 0 ? xf0 : (pidx == 1 ? xf1 : xf2);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
            *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

// The linear path of one 128-column block, factored from the (pair / triple) kernels: `linear_kernel` of
// exl3_linear.cu verbatim, with the projection's resolved tensors as arguments. Each projection's strip keeps the
// exact k sweep, per-warp sums, split partials and finish of the original single-layer kernel, so every output
// element's bits are the separate launches'.
// SHUF (only ever true for K2 == 8): the shuffle step path above. NLOC (1, or 2 for a bit-exact 128-thread WK = 4
// triple launch): the number of logical K-partition warps one physical warp runs in sequence. With NLOC = 2 each
// physical warp sweeps two adjacent logical warps' k-tile ranges (`NR = WK * NLOC` reduction slots, the same 8 ranges
// and the same ascending warp-order reduction as the WK = 8 launch), resetting the accumulators at each logical
// boundary and flushing each partial sum to its own `red` slot, so the fp32 bits are the WK = 8 launch's exactly.
// NLOC > 1 is only instantiated with NT == 1, H == 1 and is only launched for M <= 8 (rh = min(M, 8) == M: only the
// low 8 rows of the mma accumulator exist, so one logical warp's partial needs no row-half pass), SK == 1, ZM == 0.
// The low-8-row mma: identical instruction, but only the two accumulators of rows 0..7 are persistent; the two
// row 8..15 outputs (never read when the window is <= 8 rows) go to scratch registers reused across j. Bit-identical
// for every row < 8 (mma rows are independent); saves 32 accumulator registers in the M <= 8 decode path.
__device__ __forceinline__ void mma16816_lo(float (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                            float (&junk)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(junk[0]), "+f"(junk[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int K2, int CB, int NT, int H, int WK, bool SHUF = false, int NLOC = 1, bool STAGE = false,
          bool LOW8 = false, bool PREF2 = false, bool SPLIT_ONLY = false>
__device__ __forceinline__ void run_linear_cta(
    const half* xh, const uint32_t* T, long long stride_k, long long stride_nb, const half* svh,
    void* y, int y_dtype, int N, int col0,
    float* Z, int M, int K, int SK, int ZM,
    float* red, float* stage, int rh) {
    static_assert(NLOC == 1 || (NT == 1 && H == 1), "NLOC > 1 requires the single-pass 128-column sweep");
    constexpr bool PF = K2 <= 12;
    constexpr bool STG = STAGE && PF;
    static_assert(!STAGE || (NLOC == 1 && NT == 1 && H == 1 && PF),
                  "STAGE requires the single-pass 128-column sweep with JN = 8");
    // SPLIT_ONLY: the kernel only ever writes the split-K Z partials (SK > 1), so the SK == 1 finish path
    // (svh, y, y_dtype, stage) is dead code compiled out of the instantiation. `ling_single_split_linear_kernel`
    // uses it to drop the whole fused epilogue from the split-K launches' register budget; every executed
    // expression is unchanged, so the Z partials are bit-identical.
    static_assert(!SPLIT_ONLY || (NLOC == 1 && !STAGE),
                  "SPLIT_ONLY requires the single-pass non-staged sweep");
    if constexpr (SPLIT_ONLY) {
        (void)svh; (void)y; (void)y_dtype; (void)stage;
    }
    // LOW8 (only rows 0..7 of the m16n8 accumulator kept: AC = 2) needs the single-pass window (NT == 1) and the
    // single logical K-partition warp (NLOC == 1, whose flush/reset loops assume the full four accumulators). It
    // works with either sweep height (H = 1 or H = 2) and without STAGE; callers only launch it for M <= 8.
    static_assert(!LOW8 || (NT == 1 && NLOC == 1), "LOW8 requires NT == 1 and NLOC == 1");
    constexpr int AC = LOW8 ? 2 : 4;                          // persistent accumulator floats per mma half
    constexpr bool SH = step_shuffled_for<K2, 8, SHUF>();
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr bool FRAG = NT >= 2;                            // the A fragments come in fragment order
    constexpr int JN = 8 / H;                                 // 16-column tiles of a sweep
    constexpr int RC = JN * 16;                               // columns of a sweep
    constexpr int NR = WK * NLOC;                             // logical warp partials (red reduction slots)
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_logical = (K >> 4) / SK / NR;               // base k-tiles of one logical K-partition warp
    // NLOC == 1: distribute the K/16 tiles over all SK * NR workers as evenly as possible (per_logical or
    // per_logical + 1 tiles each, ascending k order). When SK * NR divides K/16 (every default plan) rem_tiles == 0
    // and this is exactly the old uniform per_warp / kt0 mapping; for a non-power-of-two split
    // (REXL3_LING_KO_SPLIT3: SK = 3) the first K/16 % (SK * NR) workers take one extra tile, covering every tile.
    // NLOC > 1 keeps the uniform logical mapping.
    int per_warp, kt0;
    if constexpr (NLOC == 1) {
        const int workers = SK * NR, rem_tiles = (K >> 4) - per_logical * workers;
        const int worker = split * NR + warp;
        per_warp = per_logical + (worker < rem_tiles ? 1 : 0);
        kt0 = worker * per_logical + (worker < rem_tiles ? worker : rem_tiles);
    } else {
        per_warp = per_logical * NLOC;                        // k-tiles of one physical warp
        kt0 = split * (per_logical * NR) + warp * per_warp;
    }
    const uint32_t* tiles = T + (col0 >> 7) * stride_nb;
    bool prev = false;
    int lane_word = 0, lane_offset = 0;
    lane_start<K2>(lane, lane_word, lane_offset);
    if constexpr (SH) {
        prev = lane_word != lane / (8 / K2);
    }
    constexpr int SW = staged_words<K2, 8>();                 // words of one 8-tile step (STG implies H == 1)
    uint32_t* sbuf_warp = STG ? reinterpret_cast<uint32_t*>(red) + warp * (2 * SW) : nullptr;

    for (int m0 = 0; m0 < M; m0 += 16 * NT) {
        const half* x0[FRAG ? 1 : NT];
        const half* x1[FRAG ? 1 : NT];
        const uint32_t* xp[FRAG ? NT : 1];
        if constexpr (FRAG) {
#pragma unroll
            for (int p = 0; p < NT; ++p)
                xp[p] = reinterpret_cast<const uint32_t*>(xh) + (size_t)min((m0 >> 4) + p, (M - 1) >> 4) * (K >> 4) * 128 + lane * 4;
        } else {
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                x0[p] = xh + (size_t)min(m0 + 16 * p + g, M - 1) * K;
                x1[p] = xh + (size_t)min(m0 + 16 * p + g + 8, M - 1) * K;
            }
        }
#pragma unroll 1
        for (int hh = 0; hh < H; ++hh) {
            float acc[NT][JN][2][AC];
#pragma unroll
            for (int p = 0; p < NT; ++p)
#pragma unroll
                for (int i = 0; i < JN; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < AC; ++c) acc[p][i][h][c] = 0.f;

            const uint32_t* tile = tiles + (size_t)kt0 * stride_k + (size_t)(hh * JN) * TW;
            constexpr int SR = step_regs<K2, JN, SH>();
            constexpr int SRN = (!STG && PF) ? SR : 1;
            // P2 (REXL3_LING_TRIPLE_PREF2): 2-step lookahead across the k-steps. Three step buffers (cur = step i,
            // nxt = step i+1, nxt2 = step i+2 in flight) with a 3x-unrolled loop so every buffer index is a static
            // register array (no local-memory indexing); a step is consumed two loop bodies after its load issue.
            // Gated on SR <= 4 so the extra buffer is at most 4 registers (the 4-bit SHUF step and the 1/2-bit
            // steps); the wide scalar steps keep the 1-step pipeline (HEAD's exact register footprint).
            constexpr bool P2 = PREF2 && PF && !STG && (SR <= 4);
            uint32_t cur[SRN], nxt[SRN], nxt2[SRN];
            (void)nxt2;
            if constexpr (P2) {
                load_step<K2, JN, SH>(tile, lane, cur);                       // step 0
                if (per_warp > 1) load_step<K2, JN, SH>(tile + stride_k, lane, nxt);   // step 1
                pdl_wait();                                      // the rotated input (xh) is the predecessor's output
            } else if constexpr (STG) {
                pdl_wait();                                      // the rotated input (xh) is the predecessor's output
                staged_step_copy<K2, JN>(tile, lane, sbuf_warp);
                gbm::cp_wait<0>();
                __syncwarp();
            } else if constexpr (PF) {
                load_step<K2, JN, SH>(tile, lane, cur);
                pdl_wait();                                      // the rotated input (xh) is the predecessor's output
            } else {
                constexpr int kLines = JN * TW * 4 / 128;
                static_assert(kLines <= 32, "a step's tiles fit one line a lane");
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    if (s < per_warp && lane < kLines) prefetch_l2(tile + (size_t)s * stride_k + lane * 32);
                pdl_wait();                                      // the rotated input (xh) is the predecessor's output
            }
            // One k-step of the sweep: reads the step's trellis words from `buf` (the exact tile / lane / word
            // mapping and ascending tile order of the 1-step path), optionally issues the prefetch of the step
            // `PF_DIST` ahead into `dst`, accumulates the mma and (NLOC > 1) flushes at the logical-warp boundary.
            // Factored so the P2 3x-unrolled loop and the 1-step loop share one body verbatim (bit-identical math).
            auto k_body = [&](int i, uint32_t (&buf)[SRN], uint32_t (&dst)[SRN], bool do_pf, int pf_dist) {
                (void)dst; (void)do_pf; (void)pf_dist; (void)buf;
                const int kt = kt0 + i;
                uint32_t a[NT][4];
#pragma unroll
                for (int p = 0; p < NT; ++p) {
                    if constexpr (FRAG) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)kt * 128));
                        a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                    } else {
                        a[p][0] = __ldg(reinterpret_cast<const uint32_t*>(x0[p] + kt * 16 + 2 * t));
                        a[p][1] = __ldg(reinterpret_cast<const uint32_t*>(x1[p] + kt * 16 + 2 * t));
                        a[p][2] = __ldg(reinterpret_cast<const uint32_t*>(x0[p] + kt * 16 + 2 * t + 8));
                        a[p][3] = __ldg(reinterpret_cast<const uint32_t*>(x1[p] + kt * 16 + 2 * t + 8));
                    }
                }
                if constexpr (STG) {
                    if (i + 1 < per_warp)
                        staged_step_copy<K2, JN>(tile + (size_t)(i + 1) * stride_k, lane,
                                                 sbuf_warp + ((i + 1) & 1) * SW);
                } else if constexpr (PF) {
                    if (do_pf && i + pf_dist < per_warp)
                        load_step<K2, JN, SH>(tile + (size_t)(i + pf_dist) * stride_k, lane, dst);
                }
#pragma unroll
                for (int j = 0; j < JN; ++j) {
                    uint32_t w[LW];
                    if constexpr (STG)
                        staged_lane_words<K2, JN, SH>(sbuf_warp + (i & 1) * SW, j, lane, lane_word, prev, w);
                    else if constexpr (PF)
                        step_lane_words<K2, JN, SH>(buf, j, lane, prev, w);
                    else
                        ldg_lane_words_at<K2>(tile + (size_t)i * stride_k + j * TW, lane_word, w);
                    uint32_t b0[2], b1[2];
                    decode_lane_at<K2, CB>(w, lane_offset, b0, b1);
#pragma unroll
                    for (int p = 0; p < NT; ++p) {
                        if constexpr (LOW8) {
                            float junk[2] = {0.f, 0.f};
                            mma16816_lo(acc[p][j][0], a[p], b0, junk);
                            mma16816_lo(acc[p][j][1], a[p], b1, junk);
                        } else {
                            mma16816(acc[p][j][0], a[p], b0);
                            mma16816(acc[p][j][1], a[p], b1);
                        }
                    }
                }
                if constexpr (NLOC > 1) {
                    // Logical-warp boundary (NLOC = 2: every per_logical k-tiles except the physical warp's last):
                    // flush this logical warp's partial sum to its own red slot and start the next one from zero.
                    if ((i + 1) % per_logical == 0 && (i + 1) < per_warp) {
                        const int slot = warp * NLOC + i / per_logical;
                        if (g < rh) {
#pragma unroll
                            for (int j = 0; j < JN; ++j)
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const int col = j * 16 + h * 8 + 2 * t;
                                    *reinterpret_cast<float2*>(red + (slot * rh + g) * RC + col) =
                                        make_float2(acc[0][j][h][0], acc[0][j][h][1]);
                                }
                        }
#pragma unroll
                        for (int j = 0; j < JN; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h)
#pragma unroll
                                for (int c = 0; c < 4; ++c) acc[0][j][h][c] = 0.f;
                    }
                }
                if constexpr (STG) {
                    if (i + 1 < per_warp) {
                        gbm::cp_wait<0>();
                        __syncwarp();
                    }
                }
            };
            if constexpr (P2) {
                // Ping-pong of the three buffers over a 3x-unrolled loop: body(i) reads cur (= step i) and issues
                // the load of step i+2 into nxt2; body(i+1) reads nxt and fills cur with step i+3; body(i+2)
                // reads nxt2 (loaded by body(i): two bodies of MMA work in flight) and fills nxt with step i+4.
                // The 0..2 leftover steps read cur / nxt with no prefetch.
                int i = 0;
#pragma unroll 1
                for (; i + 2 < per_warp; i += 3) {
                    k_body(i, cur, nxt2, true, 2);
                    k_body(i + 1, nxt, cur, true, 2);
                    k_body(i + 2, nxt2, nxt, true, 2);
                }
                if (i < per_warp) k_body(i, cur, cur, false, 0);
                if (i + 1 < per_warp) k_body(i + 1, nxt, nxt, false, 0);
            } else {
#pragma unroll 1
                for (int i = 0; i < per_warp; ++i) {
                    k_body(i, cur, nxt, true, 1);
                    if constexpr (PF) {
#pragma unroll
                        for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                    }
                }
            }

            pdl_trigger();                                           // xh is read: the successor may launch

            if constexpr (NLOC == 1) {
#pragma unroll
                for (int p = 0; p < NT; ++p) {
                    const int mp = m0 + 16 * p;
                    if (mp >= M) break;
                    const int R = min(16, M - mp);
                    for (int rlo = 0; rlo < R; rlo += 8) {
                        const int rn = min(R - rlo, 8);
                        __syncthreads();                     // red is reused by every half and pass
                        if (g < rh) {
#pragma unroll
                            for (int i = 0; i < JN; ++i)
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const int col = i * 16 + h * 8 + 2 * t;
                                    if constexpr (LOW8) {
                                        *reinterpret_cast<float2*>(red + (warp * rh + g) * RC + col) =
                                            make_float2(acc[p][i][h][0], acc[p][i][h][1]);
                                    } else {
                                        *reinterpret_cast<float2*>(red + (warp * rh + g) * RC + col) =
                                            rlo ? make_float2(acc[p][i][h][2], acc[p][i][h][3])
                                                : make_float2(acc[p][i][h][0], acc[p][i][h][1]);
                                    }
                                }
                        }
                        __syncthreads();

                        if constexpr (H == 1 && !SPLIT_ONLY) {
                            if (SK == 1 && !ZM) {
                                for (int r = warp; r < rn; r += WK) {
                                    float v[4];
                                    const float4 u = *reinterpret_cast<const float4*>(red + r * RC + 4 * lane);
                                    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                                    for (int w = 1; w < WK; ++w) {
                                        const float4 q = *reinterpret_cast<const float4*>(red + (w * rh + r) * RC + 4 * lane);
                                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                                    }
                                    finish(v, lane, svh, nullptr, col0 + 4 * lane);
                                    store4(y, y_dtype, (size_t)(mp + rlo + r) * N + col0 + 4 * lane, v);
                                }
                                continue;
                            }
                        }
                        for (int idx = threadIdx.x; idx < rn * (RC / 4); idx += WK * 32) {
                            const int r = idx / (RC / 4), c = 4 * (idx % (RC / 4));
                            float4 s = *reinterpret_cast<const float4*>(red + r * RC + c);
#pragma unroll
                            for (int w = 1; w < WK; ++w) {
                                const float4 q = *reinterpret_cast<const float4*>(red + (w * rh + r) * RC + c);
                                s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                            }
                            if constexpr (SPLIT_ONLY)
                                *reinterpret_cast<float4*>(Z + ((size_t)split * M + mp + rlo + r) * N + col0 + hh * RC + c) = s;
                            else if (SK > 1 || ZM)
                                *reinterpret_cast<float4*>(Z + ((size_t)split * M + mp + rlo + r) * N + col0 + hh * RC + c) = s;
                            else
                                *reinterpret_cast<float4*>(stage + (16 * p + rlo + r) * 128 + hh * RC + c) = s;
                        }
                    }
                }
            } else {
                // NLOC > 1 (M <= 8, SK == 1, ZM == 0, NT == 1, H == 1): flush the physical warp's last logical
                // warp, then reduce all NR logical partials in ascending slot order (the WK = 8 launch's order).
                const int slot = warp * NLOC + (NLOC - 1);
                if (g < rh) {
#pragma unroll
                    for (int j = 0; j < JN; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int col = j * 16 + h * 8 + 2 * t;
                            *reinterpret_cast<float2*>(red + (slot * rh + g) * RC + col) =
                                make_float2(acc[0][j][h][0], acc[0][j][h][1]);
                        }
                }
                __syncthreads();
                for (int r = warp; r < M - m0; r += WK) {
                    float v[4];
                    const float4 u = *reinterpret_cast<const float4*>(red + r * RC + 4 * lane);
                    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                    for (int w = 1; w < NR; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * rh + r) * RC + 4 * lane);
                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                    }
                    finish(v, lane, svh, nullptr, col0 + 4 * lane);
                    store4(y, y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
                }
            }
        }
        if constexpr (H > 1 && !SPLIT_ONLY) {
            if (SK == 1 && !ZM) {
                __syncthreads();                         // every sweep's sums are in stage
                const int rows = min(16 * NT, M - m0);
                for (int r = warp; r < rows; r += WK) {
                    const float4 u = *reinterpret_cast<const float4*>(stage + r * 128 + 4 * lane);
                    float v[4] = {u.x, u.y, u.z, u.w};
                    finish(v, lane, svh, nullptr, col0 + 4 * lane);
                    store4(y, y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
                }
            }
        }
        __syncthreads();                             // red and stage are reused in the next group
    }
}

// The exact `ling_silu_mul_rot_in_kernel` math for one 128-column block (`col_blk`), run by the second of the two
// pair CTAs (columns `col_blk * 128 .. + 128` of the gate strip = CTA `col_blk`, of the up strip = CTA
// `col_blk + n0 / 128`) after both wrote their strips: g/u are read straight from the pair's own output buffers
// (bf16, complete by the per-block atomic handshake), so the standalone swiglu-rotation launch disappears. Every
// expression is the source kernel's (this TU compiles without --fmad=false, so the silu and bf16 rounding are
// explicit RN intrinsics).
__device__ __forceinline__ void silu_mul_rot_block(const __nv_bfloat16* g, const __nv_bfloat16* u,
                                                   const half* suh, half* xh, int M, int K,
                                                   int col_blk, int warp_id, int wk, int lane) {
    const int k = col_blk * 128 + 4 * lane;
    float s[4];
    load4(suh, F16, k, s);
    for (int row = warp_id; row < M; row += wk) {
        const size_t at = (size_t)row * K + k;
        const uint2 gu = *reinterpret_cast<const uint2*>(g + at);
        const uint2 uu = *reinterpret_cast<const uint2*>(u + at);
        const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
        const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
        const float sg0 = __fdiv_rn(ga.x, __fadd_rn(1.0f, expf(-ga.x)));
        const float sg1 = __fdiv_rn(ga.y, __fadd_rn(1.0f, expf(-ga.y)));
        const float sg2 = __fdiv_rn(gb.x, __fadd_rn(1.0f, expf(-gb.x)));
        const float sg3 = __fdiv_rn(gb.y, __fadd_rn(1.0f, expf(-gb.y)));
        float v[4];
        v[0] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg0, ua.x)));
        v[1] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg1, ua.y)));
        v[2] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg2, ub.x)));
        v[3] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg3, ub.y)));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh, F16, at, v);
    }
}

// The exact `ling_mla_rot_out_qnorm_qb_rot_in_kernel` math for one row (the q_a/kv_a split-K finishes, the q_a
// RMSNorm with qa_norm_w, and the q_b input rotation with qb_suh into qb_xh), run by the last CTA of
// `ling_pair_linear_kernel` on its native 128-thread block (WK = 4 warps) after every CTA's split partials are
// visible. Step A stages the bf16 finish codes straight into y0/y1 (the q_a/kv_a output buffers; y0 doubles as
// the step-B scratch, exactly like the standalone kernel's s_qa), step B runs the 256-thread rmsnorm reduction as
// two halves per physical warp (t = tid and t = tid + 128 per half), so only float sm[8] (inside the linear's
// `red`) is shared memory, and step C rotates y0 with qb_suh into qb_xh using fwht128 (bit-identical to the
// standalone kernel's shared-memory butterfly: the same distances 1..64, the same add/sub selection, the same
// operand order). Every expression is the source kernel's verbatim.
// Step A (rot_out finish) of ONE 128-column block of the fused MLA epilogue: `Z [sk][m][n] -> y` for the block's
// own columns, run by the last split CTA of that column block once all SK splits' Z strips of the block are visible.
// Every row's elements are independent (fwht128 and the bf16 finish are pure per-lane math), so the M rows split
// over the 4 warps; each element's expression sequence is the standalone
// `ling_mla_rot_out_qnorm_qb_rot_in_kernel`'s verbatim (explicit RN intrinsics, as `ling_single_fused_column_block`).
__device__ __forceinline__ void ling_pair_mla_a_block(
    const float* __restrict__ Z, const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y, int m, int n, int sk, int col0, int warp, int lane) {
    const int col = col0 + 4 * lane;
    for (int row = warp; row < m; row += 4) {
        const size_t at = (size_t)row * n + col;
        float4 s = __ldcg(reinterpret_cast<const float4*>(Z + at));
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldcg(reinterpret_cast<const float4*>(Z + (size_t)(q0 + d) * m * n + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) {
                    s.x = __fadd_rn(s.x, u[d].x);
                    s.y = __fadd_rn(s.y, u[d].y);
                    s.z = __fadd_rn(s.z, u[d].z);
                    s.w = __fadd_rn(s.w, u[d].w);
                }
        }
        float v[4] = {s.x, s.y, s.z, s.w};
        gbx::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], gbx::HAD_SCALE), __half2float(__ldg(svh + col + j)));
        store4(y, BF16, at, v);
    }
}

// Step B (q_a rmsnorm over y0, staging the rounded bf16 codes into `s_qa`) + Step C (q_b input rotation from
// `s_qa`) for one row: the exact `ling_mla_rot_out_qnorm_qb_rot_in_kernel` math, run by the last q_a column block
// after all n0/128 blocks' Step-A2 finishes are visible. `s_qa` holds the same bits as y0's normalized row (still
// written in place, as the source kernel does), so Step C reads shared instead of re-reading global L2.
__device__ __forceinline__ void ling_pair_mla_bc_row(
    const float* __restrict__ qa_w, const half* __restrict__ qb_suh, half* __restrict__ qb_xh,
    __nv_bfloat16* __restrict__ y0, int m, int n0, float eps, int row, float* sm, uint16_t* s_qa) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base0 = (size_t)row * n0;

    // Step B: the exact ling_rmsnorm_rot_in_kernel step-1 body over y0 (explicit RN ops, lpf_block_sum), with the
    // 256-thread reduction simulated on the 128-thread block: each physical warp w carries virtual warps w (t =
    // tid) and w + 4 (t = tid + 128), so the per-thread v-set and per-warp butterfly sums are exactly the
    // 256-thread kernel's, and only sm[0..7] is shared.
    const int nvec = n0 / 8;
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        const int t = threadIdx.x + 128 * hb;
        float ss = 0.0f;
        for (int v = t; v < nvec; v += 256) {
            float f[8];
            lpf_unpack8(*(const uint4*)(y0 + base0 + (size_t)v * 8), f);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
        }
        ss = lpf_warp_sum(ss);
        if (lane == 0) sm[warp + 4 * hb] = ss;
    }
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    const float inv = 1.0f / sqrtf(s / (float)n0 + eps);
    __syncthreads();  // sm may be reused by the next row
    for (int v = threadIdx.x; v < nvec; v += blockDim.x) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(y0 + base0 + (size_t)v * 8), f);
        const float4 w0 = *(const float4*)(qa_w + (size_t)v * 8), w1 = *(const float4*)(qa_w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(y0 + base0 + (size_t)v * 8) = pk;
        *(uint4*)(s_qa + (size_t)v * 8) = pk;
    }
    __syncthreads();

    // Step C: the exact step-2 rotation of the normalized row with qb_suh into qb_xh (fwht128's fixed butterfly
    // order), read from the staged `s_qa` (same bits as the y0 row just written).
    for (int blk = warp; blk < n0 / 128; blk += 4) {
        const int col = blk * 128 + 4 * lane;
        float v[4], s[4];
        v[0] = lpf_bf2f(s_qa[col]);
        v[1] = lpf_bf2f(s_qa[col + 1]);
        v[2] = lpf_bf2f(s_qa[col + 2]);
        v[3] = lpf_bf2f(s_qa[col + 3]);
        load4(qb_suh, F16, col, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        gbx::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
        store4(qb_xh, F16, base0 + col, v);
    }
}

// The two-projection linear kernel: one grid over both layers' columns ([0, n0) are projection 0, [n0, n0+n1)
// projection 1; the two layers share K, K2, CB, the plan and M).
template <int K2, int CB, int WK, int NT, int H, bool SHUF = false, bool STAGE = false, int MINCTA = 1,
          bool LOW8 = false, bool PREF2 = false>
__global__ void __launch_bounds__(WK * 32, MINCTA) ling_pair_linear_kernel(
    const half* __restrict__ xh0,
    const half* __restrict__ xh1,
    const uint32_t* __restrict__ T0, long long stride_k0, long long stride_nb0, const half* __restrict__ svh0,
    void* __restrict__ y0, int y_dtype0, int n0,
    const uint32_t* __restrict__ T1, long long stride_k1, long long stride_nb1, const half* __restrict__ svh1,
    void* __restrict__ y1, int y_dtype1, int n1,
    float* __restrict__ Z0, float* __restrict__ Z1, int M, int K, int SK, int ZM,
    const half* __restrict__ down_suh, half* __restrict__ down_xh, int* __restrict__ col_cnt,
    const float* __restrict__ mla_qa_w, const half* __restrict__ mla_qb_suh, half* __restrict__ mla_qb_xh,
    int* __restrict__ pair_cnt, float eps) {
    constexpr int RC = (8 / H) * 16;
    extern __shared__ __align__(16) float red[];              // WK * RH * RC floats, then (H > 1, SK == 1) 16 NT * 128 floats
    const int RH = min(M, 8);                                 // rows of red a warp
    float* stage = red + WK * RH * RC;

    const int colg = blockIdx.x * 128;
    const bool second = colg >= n0;
    const int col0 = second ? colg - n0 : colg;
    const half* xh = second ? xh1 : xh0;
    const uint32_t* T = second ? T1 : T0;
    const long long stride_k = second ? stride_k1 : stride_k0;
    const long long stride_nb = second ? stride_nb1 : stride_nb0;
    const half* svh = second ? svh1 : svh0;
    void* y = second ? y1 : y0;
    const int y_dtype = second ? y_dtype1 : y_dtype0;
    const int N = second ? n1 : n0;

    run_linear_cta<K2, CB, NT, H, WK, SHUF, 1, STAGE, LOW8, PREF2>(xh, T, stride_k, stride_nb, svh, y, y_dtype, N, col0,
                            second ? Z1 : Z0, M, K, SK, ZM, red, stage, RH);

    // Fused SwiGLU input rotation of a following single projection (the dense FFN down_proj) over this 128-column
    // block: exactly two CTAs write the block's gate and up strips (col_blk and col_blk + n0 / 128), so the second
    // to arrive (per-block self-resetting counter) computes `silu(g) * u` rotated by `down_suh` into `down_xh`
    // straight from the strips just written. Bit-identical per element to the separate
    // `ling_silu_mul_rot_in_kernel` launch (same operands, same expressions, same store).
    if (down_suh && down_xh && col_cnt && SK == 1 && !ZM && n0 == n1 &&
        y_dtype0 == BF16 && y_dtype1 == BF16) {
        const int col_blk = col0 >> 7;
        __syncthreads();
        __threadfence();
        __shared__ int s_second;
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(&col_cnt[col_blk], 1);
            if (prev == 1) {
                col_cnt[col_blk] = 0;
                s_second = 1;
            } else {
                s_second = 0;
            }
        }
        __syncthreads();
        if (s_second) {
            __threadfence();
            const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
            silu_mul_rot_block((const __nv_bfloat16*)y0, (const __nv_bfloat16*)y1,
                               down_suh, down_xh, M, n0, col_blk, warp, WK, lane);
        }
    }

    // Fused MLA q_a/kv_a split finishes + q_a norm + q_b input rotation: per-column-block self-resetting counters
    // (`pair_cnt[0..32)`, one per 128-column block of both projections, then pair_cnt[32] for the q_a handshake)
    // let each column block's last split CTA run its OWN Step A finish (kv_a: A1 only; q_a: A2, then the 12th q_a
    // block runs Step B/C), so the serial last-CTA epilogue of the old fuse (all columns, every row, one CTA)
    // becomes parallel across the column blocks. Bit-identical per element to the standalone
    // `ling_mla_rot_out_qnorm_qb_rot_in_kernel` launch (same operands, same expressions, same stores). Requires the
    // native 128-thread block (WK = 4; the caller leaves these null when the plan's wk is 8 and the separate launch
    // runs).
    if (mla_qa_w && mla_qb_suh && mla_qb_xh && pair_cnt && blockDim.x == 128) {
        const int col_blk = blockIdx.x;
        __syncthreads();
        __threadfence();
        __shared__ int s_split_last;
        if (threadIdx.x == 0) {
            const int prev_s = atomicAdd(&pair_cnt[col_blk], 1);
            if (prev_s == (int)gridDim.y - 1) {
                pair_cnt[col_blk] = 0;
                s_split_last = 1;
            } else {
                s_split_last = 0;
            }
        }
        __syncthreads();
        if (!s_split_last) return;
        __threadfence();

        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if (second) {
            // kv_a column block: Step A1 (Z1 -> y1) for this block's own 128 columns, then done (kv_a never needs
            // to wait on q_a's Step B/C).
            ling_pair_mla_a_block(Z1, svh1, (__nv_bfloat16*)y1, M, n1, SK, col0, warp, lane);
            return;
        }
        // q_a column block: Step A2 (Z0 -> y0) for this block's own 128 columns.
        ling_pair_mla_a_block(Z0, svh0, (__nv_bfloat16*)y0, M, n0, SK, col0, warp, lane);
        __syncthreads();
        __threadfence();
        __shared__ int s_qa_last;
        if (threadIdx.x == 0) {
            const int prev_q = atomicAdd(&pair_cnt[32], 1);
            if (prev_q == (n0 / 128) - 1) {
                pair_cnt[32] = 0;
                s_qa_last = 1;
            } else {
                s_qa_last = 0;
            }
        }
        __syncthreads();
        if (!s_qa_last) return;
        __threadfence();

        // The q_a norm + q_b rotation row epilogue (stages the normalized row through s_qa so Step C reads shared
        // instead of global L2; sm[8] fits inside `red` — zero extra shared beyond s_qa).
        __shared__ __align__(16) uint16_t s_qa[1536];
        float* sm = reinterpret_cast<float*>(red);
        for (int row = 0; row < M; ++row) {
            ling_pair_mla_bc_row(mla_qa_w, mla_qb_suh, mla_qb_xh,
                                 (__nv_bfloat16*)y0, M, n0, eps, row, sm, s_qa);
            __syncthreads();
        }
    }
}

// The three-projection linear kernel: columns [0, n0) are projection 0 (K2_0), [n0, n0+n1) projection 1 (K2_12),
// [n0+n1, n0+n1+n2) projection 2 (K2_12). `proj` is uniform across a CTA (blockIdx.x), so the K2 branch has zero
// warp divergence and each side allocates like the single-layer kernel.
//
// SHUF: the 4-bit (K2 == 8) shuffle step path. NLOC = 2 with WK = 4 selects the 128-thread three-blocks-an-SM launch
// (the proven recipe of exl3_linear.cu's one-pass linear_kernel: ptxas fits it in 135-168 registers with no spill,
// where the 256-thread WK = 8 launch lands at 162 registers and one block an SM, 8 warps = 25% occupancy). NLOC = 2
// keeps the eight logical K-partition warps of the WK = 8 plan (two per physical warp), so the warp-order fp32 sum
// and every output bit are the WK = 8 launch's exactly; the red slots double (WK * NLOC * RH * RC floats).
template <int K2_0, int K2_12, int CB, int WK, int NT, int H, bool SHUF = false, int NLOC = 1, bool STAGE = false, int MINCTA = 0, bool LOW8 = false, bool PREF2 = false>
__global__ void __launch_bounds__(WK * 32, MINCTA > 0 ? MINCTA : ((NT == 1 && H == 1 && WK == 4) ? 3 : 1)) ling_triple_linear_kernel(
    const half* __restrict__ xh0,
    const half* __restrict__ xh1,
    const half* __restrict__ xh2,
    const uint32_t* __restrict__ T0, long long stride_k0, long long stride_nb0, const half* __restrict__ svh0,
    void* __restrict__ y0, int y_dtype0, int n0,
    const uint32_t* __restrict__ T1, long long stride_k1, long long stride_nb1, const half* __restrict__ svh1,
    void* __restrict__ y1, int y_dtype1, int n1,
    const uint32_t* __restrict__ T2, long long stride_k2, long long stride_nb2, const half* __restrict__ svh2,
    void* __restrict__ y2, int y_dtype2, int n2,
    float* __restrict__ Z, int M, int K, int SK, int ZM) {
    constexpr int RC = (8 / H) * 16;
    extern __shared__ __align__(16) float red[];
    const int RH = min(M, 8);
    float* stage = red + WK * NLOC * RH * RC;

    const int colg = blockIdx.x * 128;
    const int proj = colg >= n0 ? (colg >= n0 + n1 ? 2 : 1) : 0;
    const int col0 = proj == 0 ? colg : (proj == 1 ? colg - n0 : colg - n0 - n1);
    if (proj == 0) {
        run_linear_cta<K2_0, CB, NT, H, WK, SHUF, NLOC, STAGE, LOW8, PREF2>(xh0, T0, stride_k0, stride_nb0, svh0, y0, y_dtype0, n0, col0,
                                  Z, M, K, SK, ZM, red, stage, RH);
    } else {
        const bool p2 = proj == 2;
        run_linear_cta<K2_12, CB, NT, H, WK, SHUF, NLOC, STAGE, LOW8, PREF2>(p2 ? xh2 : xh1,
                                   p2 ? T2 : T1, p2 ? stride_k2 : stride_k1, p2 ? stride_nb2 : stride_nb1,
                                   p2 ? svh2 : svh1, p2 ? y2 : y1, p2 ? y_dtype2 : y_dtype1,
                                   p2 ? n2 : n1, col0,
                                   Z, M, K, SK, ZM, red, stage, RH);
    }
}

// ---------------------------------------------------------------------------

struct Plan {
    int sk, wk;
};

const int blocks = 192, min_tiles = 8;

Plan plan_for(int k, int n) {
    const int kt = k / 16, nb = n / 128;
    int sk = 1, wk = nb >= 64 ? 8 : 4;
    if (nb < 64) {                                // a narrow layer needs K splits to fill the SMs at all
        while (nb * sk < blocks && sk < 64) sk *= 2;
    }
    while ((wk > 4 || sk > 1) && (kt % (sk * wk) || kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4;
        else if (sk > 1) sk /= 2;
        else break;
    }
    // Non-power-of-two K split: the halving ladder only visits powers of two, so a K whose 128-wide k-blocks divide
    // by 5 (the shared expert's down_proj K = 1280 -> 10 k-blocks) drops all the way to SK = 2, leaving 32 column
    // strips x 2 = 64 CTAs on 48 SMs (two waves with SMs idle). When that reduced plan still under-fills the SM
    // target and K/16 divides evenly over 5 x wk workers (>= 4 k-tiles each; the uneven worker partition in
    // run_linear_cta covers exact splits), take SK = 5 (32 x 5 = 160 CTAs). SK = 10 fits at small rows but its
    // 10 * 16 * 4096 * 4 = 2.62 MB of split partials overflows the 2.42 MB `ws` at the 16-row window, so 5 is the
    // largest split that stays inside the existing workspace.
    if (sk == 2 && wk == 4 && nb * sk < blocks && kt % (5 * wk) == 0 && kt / (5 * wk) >= 4) sk = 5;
    return {sk, wk};
}

// ---- Environment-selected A/B knobs (all read once). The default paths are bit-identical to the reference launches:
//
// REXL3_LING_TRIPLE_OPT (default on; "0" = off): the default-on bit-exact KDA triple optimizations — the 4-bit
//   shuffle step path (`SHUF`, K2 == 8) and the 128-thread three-blocks-an-SM launch (`WK4` below). "0" restores the
//   HEAD behaviour exactly (scalar step loads at K2 = 8, 256-thread WK = 8 launch).
// REXL3_LING_TRIPLE_WK4 (default = REXL3_LING_TRIPLE_OPT, i.e. on; "0" = off, "1" = on): use the physical WK = 4,
//   NLOC = 2 triple launch (128 threads, `__launch_bounds__(128, 3)`). This is bit-exact to the WK = 8 launch (eight
//   logical K-partition warps, same ascending warp-order reduction). Applied to the Ling-3.3 4-bit (K2 = 8, 8)
//   triple only, and only for M <= 8 (single-pass rows, SK == 1, ZM == 0) where `red` holds one slot per logical
//   warp; other widths and wider windows keep their plan's launch.
// REXL3_LING_O_SK (default 0): the KDA o_proj decode-plan A/B probe (k = 8192 -> n = 4096, k2 = 10, cb 2):
//   4 = sk 4 / wk 8, 44 = sk 4 / wk 4, 2 = sk 2 / wk 8, 22 = sk 2 / wk 4. Any non-zero value changes the split-K
//   partial reduction order (like any plan change; `plan_for` and its pinned tables stay the default {8, 4}).
//   Legacy REXL3_LING_O_SK4=1 (non-zero) still selects sk 4 / wk 8 when REXL3_LING_O_SK is unset.
// REXL3_LING_O_MINCTA (default on; "0" = 1 block/SM): the single-projection kernel's 128-thread 1-pass occupancy cap
//   (`__launch_bounds__(128, 3)`, the exl3_linear.cu recipe). Bit-exact (occupancy only).
inline bool env_on(const char* name, bool dflt) {
    const char* e = getenv(name);
    return e != nullptr && e[0] != '\0' ? e[0] != '0' : dflt;
}

inline bool ling_triple_opt() { return env_on("REXL3_LING_TRIPLE_OPT", true); }

inline bool ling_triple_wk4() {
    static const bool on = [] {
        const bool opt = env_on("REXL3_LING_TRIPLE_OPT", true);
        return env_on("REXL3_LING_TRIPLE_WK4", opt);
    }();
    return on;
}

inline bool ling_o_mincta() { return env_on("REXL3_LING_O_MINCTA", true); }

// REXL3_LING_PROJ_HI_OCC (default ON; "0" = rollback): raise the SMEM carveout of the four dense decode
// kernels (ling_triple_linear_kernel, ling_single_linear_kernel, ling_pair_linear_kernel and
// ling_shared_down_nosplit_kernel) to the full 100 KiB on sm_121a (the default 48 KiB carveout capped
// ling_triple_linear_kernel at 3 CTAs/SM and ling_single_linear_kernel at 2 CTAs/SM), and dispatch the
// single-projection sweep onto its zero-spill high-occupancy launches (see ling_single_halfk_4cta). Occupancy
// only: the per-element arithmetic, k order and reduction order are unchanged (LOW8 keeps the low 8 rows of
// the m16n8 accumulator, which are independent of the discarded high 8 rows). "0" restores the exact
// pre-change launches (48 KiB carveout, MINCTA = 3 / 1, no LOW8 on the default m <= 8 single path).
inline bool ling_proj_hi_occ() { return env_on("REXL3_LING_PROJ_HI_OCC", true); }

// REXL3_LING_SINGLE_HALFK_4CTA (default OFF; "1" = opt in): with REXL3_LING_PROJ_HI_OCC on, the single-projection
// H = 1, WK = 4 sweep dispatch. M <= 8 (kda.o, dense down_proj, lm_head) runs the staged shared-memory ("half-K")
// step path (STAGE: cp.async.16 stages the trellis step in `red`, halving the step registers; K2 <= 12) with LOW8
// and `__launch_bounds__(128, 4)` -> REG 114, STACK 0, 4 CTAs/SM; M 9..16 runs the non-staged full-accumulator
// `__launch_bounds__(128, 3)` launch -> REG 162, STACK 0, 3 CTAs/SM. "0" (default) keeps the single kernel on the
// non-staged `__launch_bounds__(128, 3)` launch (STACK 0) while the 100 KiB MaxShared carveout stays on the
// triple/pair/single/shared_down kernels. The Wave-21 live A/B measured HALFK_4CTA = 0 beating HALFK_4CTA = 1 by
// -2.5 ms/rd on all four decode metrics with HI_OCC = 1 (MaxShared) on, so the default was flipped off.
inline bool ling_single_halfk_4cta() { return env_on("REXL3_LING_SINGLE_HALFK_4CTA", false); }

// One-time per-kernel-instantiation carveout switch. cudaFuncSetAttribute is keyed by the kernel's
// function pointer, so the small registry below calls it once for every distinct template instantiation.
inline void set_max_smem_carveout(const void* fn) {
    if (!ling_proj_hi_occ() || fn == nullptr) return;
    static std::mutex mu;
    static const void* seen[512];
    static int n = 0;
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < n; ++i)
        if (seen[i] == fn) return;
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    if (n < 512) seen[n++] = fn;
}

// REXL3_LING_SINGLE_H2_SK8 (default OFF; "1" = opt in): allow the H = 2 (JN = 4), WK = 4 single-projection
// decode launch (the `ling_proj_h2()` recipe: `__launch_bounds__(128, 4)` LOW8 for M <= 8 and `(128, 3)` for
// M 9..16, STACK: 0) on the wide split-K plans that fill the SMs with a large grid — kda.o (k = 8192, n = 4096:
// 32 x 8 = 256 CTAs) and the dense down_proj (k = 12288, n = 4096: 32 x 8 = 256 CTAs). Only when a.sk >= 8 and
// (a.n / 256) * a.sk >= 96 (16 x 8 == 128 CTAs target; kda.o / dense down pass at 128), so smaller/narrower
// splits keep the single-pass H = 1 sweep. H = 2 writes `Z` per 64-column half (hh = 0, 1) at
// `Z[((split * M + row) * N) + col0 + hh * 64 + c]`, the same [sk, m, n] layout the H = 1 sweep and the
// epilogue's `ling_single_fused_column_block` use, so the split partials are bit-for-bit the same positions.
// Wave-17 live A/B measured H2_SK8=1 regressing kda.o (130.0 -> 135.8 us) and dense.down (197.9 -> 204.3 us),
// so the H = 1 sweep is the default again and this knob stays opt-in only.
inline bool ling_single_h2_sk8() { return env_on("REXL3_LING_SINGLE_H2_SK8", false); }

// REXL3_LING_SINGLE_LOW8 (default OFF; "1" = opt in): the single-projection split-K plans (SK >= 4, e.g. kda.o and
// dense_mlp.down at 32 x 8 = 256 CTAs) keep the single-pass H = 1 sweep (no doubled xh reads) and drop the upper 8
// m16n8 accumulator rows (LOW8: AC = 2, the persistent accumulator drops 64 -> 32 floats). Bit-identical per element,
// but on GB10 the LOW8 launch spilled STACK: 16..96 and regressed kda.o (6.77 -> 7.59 ms at T = 1, 8.37 -> 9.03 ms
// at T = 6), so the full-accumulator launch is the default and this knob is opt-in only.
inline bool ling_single_low8() { return env_on("REXL3_LING_SINGLE_LOW8", false); }

// REXL3_LING_PROJ_OPT (default off; "1" = opt in): the staged shared-memory step (STAGE) plus the higher-occupancy
// launch bounds it unlocks — 128-thread launches capped at 128 registers (4 blocks/SM) and 256-thread launches
// capped at 128 registers (2 blocks/SM), all bit-identical (same trellis words, same decode, same reduction order).
// Off by default: on GB10 the STAGED WK = 8 (256-thread) variant spills 16..24 B of stack to local memory while the
// default launches stay at STACK: 0, and the default measured faster (49.7 / 40.6 / 15.6 vs 47.8 / 39.1 / 14.8 tok/s).
// "1" re-enables the staged launches; "0" (default) is the pre-optimization non-staged launch (MINCTA = 3 / 1).
inline bool ling_proj_opt() { return env_on("REXL3_LING_PROJ_OPT", false); }

// REXL3_LING_PROJ_H2 (default on; "0" = rollback to the exact Wave-9 PROJ_OPT=0 path): the two-half (H = 2,
// JN = 4) decode launch on the 128-thread WK = 4 block (`__launch_bounds__(128, 4)`), with the low-8-row
// accumulator (`LOW8`, AC = 2) for the M <= 8 window. The persistent accumulators drop from 64 to 16 registers
// (M <= 8) or 32 (M 9..16) and the step registers halve (K2 = 10: 48 -> 24), so ptxas fits ~88-112 registers
// with STACK: 0 and 3-4 CTAs/SM instead of the 1-CTA/SM occupancy cliff. The two 64-column passes write
// disjoint columns of `red` / `stage`, and the final finish is the same fwht128 call over all 128 columns.
// Applies to the triple and pair kernels (bit-exact) and to the single kernel's SK == 1 plans only: the single
// split-K plans (kda.o's 32 x 8 grid = 256 CTAs) already fill every SM, and H = 2 there doubled the xh reads and
// the finish overhead (measured +0.32 ms/rd and +0.65 ms at T = 1 on Wave 10), so single keeps H = 1 for SK >= 4.
// REXL3_LING_SINGLE_LOW8 (default off) gives those split-K single launches the LOW8 accumulator at H = 1 instead (see
// ling_single_low8 / launch_single_nt).
// "0" leaves every dispatch on the pre-H2 path (plan_for split-K included).
inline bool ling_proj_h2() { return env_on("REXL3_LING_PROJ_H2", true); }

// REXL3_LING_SHARED_NOSPLIT (default on; "0" = rollback to the SK = 5 split plan): the MoE shared expert's
// down_proj decode shape (k = 1280, n = dim = 4096, m <= 8) runs one zero-split 32-CTA kernel over its own
// smem-staged SwiGLU+had128 input (no global fp32 split partials, no per-column atomics, no dirty L2 writeback)
// plus a per-row parallel rmsnorm+prerot launch, instead of rotate_in + the SK = 5 linear + fused epilogue.
inline bool ling_shared_nosplit() { return env_on("REXL3_LING_SHARED_NOSPLIT", true); }

// REXL3_LING_KO_SPLIT3 (default off; "1" = on): opt-in split-K = 3 plan for the KDA o_proj decode shape only
// (k >= 8192, n == 4096: 32 column strips x 3 splits = 96 CTAs = two exact waves on GB10's 48 SMs). The default
// plan_for keeps its pinned {8, 4} plan and every other shape is untouched. Non-power-of-two K splits cover every
// K/16 tile via the uneven worker partition in run_linear_cta (bit-identical math per element, different split
// reduction order, like any plan change). Workspace: split partials shrink from 8 to 3 [m, n] fp32 buffers, so it
// always fits inside the default plan's already-allocated workspace.
inline bool ling_ko_split3() { return env_on("REXL3_LING_KO_SPLIT3", false); }

// REXL3_LING_KDAO_SK3 (default OFF; "1" = opt in): exact balanced split-K = 3 plan for the KDA o_proj decode
// shape only (k == 8192, n == 4096, m <= 16): 32 column strips x 3 splits = 96 CTAs = two exact waves on GB10's
// 48 SMs (zero tail imbalance; the pinned SK = 8 plan launches 32 x 8 = 256 CTAs at 5 CTAs/SM, which is one full
// 240-CTA wave plus a 16-CTA tail). The non-power-of-two split is covered by run_linear_cta's uneven worker
// partition: the 512 K/16 tiles over 12 workers (3 splits x 4 warps) become 8 x 43 + 4 x 42 tiles, disjoint and
// complete (0..512). The split partials shrink from 8 to 3 [m, n] fp32 buffers, so the pinned plan's workspace
// always fits; the Z fit is checked explicitly in gb_ling_linear_add_rmsnorm. "0" restores the pinned plan_for plan.
// Default OFF (parity regression): the Wave-32 live bench measured KDAO_SK3 = 1 failing the exact-parity check
// and losing decode / C = 4 throughput. The kernel math per element is unchanged (same per-tile decode, same
// ascending k order inside a split), but a non-power-of-two split changes the fp32 reduction tree — 3 splits
// with uneven 43/42-tile warp partitions vs 8 even 64-tile splits — so the last-bit sum order differs and any
// bit-exact parity check against the SK = 8 reference fails. The uneven partition itself is verified complete and
// disjoint (0..511) over all workers; there is no out-of-bounds or coverage defect to fix, so the SK = 8 plan
// stays the default and SK = 3 remains opt-in for experiments that accept reassociated bits.
inline bool ling_kdao_sk3() { return env_on("REXL3_LING_KDAO_SK3", false); }

// REXL3_LING_KDAO_SK4 (default OFF; "1" = opt in): split-K = 4 plan for the 4096-wide, wide-K decode shapes —
// the KDA o_proj (k = 8192, n = 4096) and the dense FFN down_proj (k = 10240 / 12288, n = 4096): 32 column strips x
// 4 splits = 128 CTAs (one GB10 wave), HALF the split-partial `ws` traffic and bytes of the pinned SK = 8 plan's
// 256 CTAs (786,432 -> 393,216 B at T = 6) and half the `finish` reads. The override only ever SHRINKS the pinned
// sk (`p.sk > 4`), so the caller's workspace sizing (sized for plan_for / the sk = 8 plan on the Rust side) always
// fits; every other shape keeps its pinned plan_for. The reduction order changes with SK (like any plan change).
// Default OFF: the Wave-22 live A/B at identical 2470 MHz clocks measured KDAO_SK4 = 0 (SK = 8) beating SK = 4 on
// every decode metric (CODE 57.3 vs 56.2 tok/s, PROSE 34.6 vs 29.5 tok/s, THINK 46.8 vs 46.3, PLAIN_T1 17.0 vs
// 16.7), so SK = 4 stays opt-in only.
inline bool ling_kdao_sk4() { return env_on("REXL3_LING_KDAO_SK4", false); }

// The single-projection decode plan: the pinned `plan_for` plus the REXL3_LING_KDAO_SK4 override (sk 8 -> 4 on the
// k >= 8192, n == 4096 decode shapes; only applied when it lowers the pinned split count).
inline Plan plan_single(int k, int n) {
    Plan p = plan_for(k, n);
    if (ling_kdao_sk4() && k >= 8192 && n == 4096 && p.sk > 4) p.sk = 4;
    return p;
}

// REXL3_LING_TRIPLE_PREF2 (default ON; "0" = rollback): the triple linear kernel's 2-step (2 x JN-tile) trellis
// prefetch pipeline. HEAD's k-loop prefetches ONE step ahead (`cur` / `nxt`), so the load of step i+1 is consumed by
// the register rotation at the end of iteration i and only one step of j-tile MMA work hides it; the triple decode
// (K = 4096, 4 bits, SHUF: 4 registers a step) measured 215 GB/s against GB10's ~255 GB/s decode roof. PREF2 keeps
// THREE step buffers (step i in `buf`, steps i+1 and i+2 in flight) and consumes a step two iterations after its
// load was issued, with the same per-tile word mapping, decode and ascending k order (bit-exact per element).
// Only the short-step scans take it (`SR = step_regs <= 4`: 1/2-bit steps and the 4-bit SHUF step, i.e. the shipped
// Ling-3.3 triple), so the third buffer adds at most 4 registers; the wide scalar steps (3/3.5/5/6-bit, 16..48
// registers a step) keep the 1-step pipeline untouched.
inline bool ling_triple_pref2() { return env_on("REXL3_LING_TRIPLE_PREF2", true); }

// REXL3_LING_SINGLE_PREF2 (default ON; "0" = rollback): the pair / single linear kernels' 2-step (2 x JN-tile)
// trellis prefetch pipeline — the same pipeline as ling_triple_pref2 (three step buffers, a step consumed two loop
// bodies after its load issue, same per-tile word mapping / decode / ascending k order -> bit-identical per element),
// gated inside run_linear_cta on `SR = step_regs <= 4` so only the short-step scans (1/2-bit and the 4-bit SHUF step
// at JN <= 4) add the third buffer (at most 4 registers; every launch keeps STACK: 0). "0" restores the 1-step
// pipeline (cur / nxt) exactly; STAGE launches (which alias `red` instead of holding step registers) are unaffected.
inline bool ling_single_pref2() { return env_on("REXL3_LING_SINGLE_PREF2", true); }

// REXL3_LING_TRIPLE_NT2_SLIM (default OFF; "1" = opt in): the Ling-3.3 KDA triple's NT = 2 window (m = 17..32,
// fragment-order xh: the C = 4 verify batch) runs the 128-thread WK = 4 block with the two-half (H = 2, JN = 4)
// sweep instead of the plan's 256-thread WK = 8 launch. At NT = 2 the WK = 8, H = 1 launch of the 4-bit SHUF
// scan lands at 240 registers and 32 KiB of `red`, so ptxas fits one CTA/SM (8 warps): the grid is 320 CTAs x 3
// groups, so the whole window is latency-bound. H = 2 halves the persistent accumulators (16 -> 8 m16n8 tiles,
// 64 -> 32 float registers) and WK = 4 halves the block, so the same sweep fits `__launch_bounds__(128, 3)` with
// STACK: 0 and runs 3 CTAs/SM (12 warps/SM); `red` + `stage` is 8,192 + 16,384 B = 24 KiB a CTA (73.7 KiB for 3
// CTAs, inside the 100 KiB MaxShared carveout). The two 64-column sweeps write disjoint columns of `stage`
// (`red + WK * RH * RC`), and the finish is the same fwht128 pass over all 128 columns. Only the scan's fp32
// reduction tree changes (4 warps x 64 k-tiles instead of 8 x 32, r = 1.3e-7-class reassociation), so the bits
// are not the WK = 8 launch's; "1" restores that launch. Default OFF: the slope of the C = 4 (all-code) verify
// batch regressed 83.5 -> 91.1 agg tok/s with the slim NT = 2 launch, so the WK = 8, H = 1 plan is the default.
inline bool ling_triple_nt2_slim() { return env_on("REXL3_LING_TRIPLE_NT2_SLIM", false); }

// REXL3_LING_TRIPLE_NT2_H1W4 (default OFF; "1" = opt in): the Ling-3.3 4-bit KDA triple's NT = 2 window
// (m = 17..32, fragment-order xh: the C = 4 verify batch) runs the 128-thread WK = 4 block while KEEPING the
// single H = 1 xh sweep (JN = 8, 128 columns a sweep) at PREF2 = false with `__launch_bounds__(128, 2)`.
// The WK = 8 plan launch lands at 240 registers and one CTA/SM (8 warps on 48 SMs, 160 CTAs = 3.3 waves);
// halving the block to 4 warps halves `red` (WK * RH * RC floats: 32,768 B -> 16,384 B at RH = 8) and doubles
// the grid to 320 CTAs (6.7 waves) so 2 CTAs/SM (8 warps/SM) fit with STACK: 0 and the same single xh sweep.
// Unlike REXL3_LING_TRIPLE_NT2_SLIM (H = 2, which reads xh twice and lost -7.6 agg tok/s in Wave 27), H = 1
// reads xh once. WK = 4 partitions K/16 over 4 warps instead of 8, so the fp32 reduction tree reassociates
// like NT2_SLIM; "0" restores the WK = 8, H = 1 plan launch. Default OFF: the Wave-30 live A/B measured
// TRIPLE_NT2_H1W4 = 0 (the WK = 8 plan launch) beating = 1 by +10.4 agg tok/s on the C = 4 MIXED batch
// (55.6 -> 66.0 agg) and +7.3 agg tok/s on C = 4 ALL-CODE (84.0 -> 91.3 agg), so the plan launch is the
// default again and the WK = 4 form stays opt-in only.
inline bool ling_triple_nt2_h1w4() { return env_on("REXL3_LING_TRIPLE_NT2_H1W4", false); }

// REXL3_LING_TRIPLE_NT2_2CTA (default ON = "2"; "0" = rollback, "1" = opt in): raises the Ling-3.3 4-bit KDA
// triple's NT = 2 window (m = 17..32, fragment-order xh: the C = 4 verify batch, the 895.6 ms C = 4 bottleneck) from
// 1 to 2 CTAs/SM at the FULL WK = 8 K-partition by dropping PREF2 and forcing `__launch_bounds__(256, 2)`:
//  * "1": WK = 8, H = 1 (single xh sweep, JN = 8), MINCTA = 2, PREF2 = false. `red` = 8 * rh * 128 floats =
//    32,768 B at rh = 8, so 2 CTAs/SM = 65,536 B fits the 100 KiB MaxShared carveout (launch_hi_k sets it), and
//    the dropped 2-step trellis pipeline is what keeps the register budget near the 128-register 2-CTA cap
//    (the PREF2 + MINCTA = 1 plan launch is the 240-register 1-CTA/SM cliff). Occupancy only, bit-identical.
//  * "2": WK = 8, H = 2 (JN = 4, two 64-column sweeps), MINCTA = 2, PREF2 = false. Halves the persistent
//    accumulators (64 -> 32 floats) so REG <= 128 is comfortable, and `red` halves to 16,384 B (+ the exact-M
//    `stage` at H > 1 up to 16,384 B at M = 32: 25,088..32,768 B a CTA, so 2 CTAs/SM is 50,176..65,536 B —
//    inside the 100 KiB MaxShared carveout launch_hi_k sets, above the default 48 KiB one). Reads xh twice
//    (the Wave-27 SLIM tradeoff), but keeps WK = 8 instead of WK = 4. Same per-column k order, same warp
//    reduction order -> bit-identical to the plan launch.
// Both arms are only taken for the plan's WK = 8 SK = 1 ZM = 0 window (a.wk == 8, a.M <= 32); "0" restores the
// 1-CTA/SM NT = 2 plan launch (the rollback). Default ON = "2": the live Wave-36 A/B on 1x DGX Spark (GB10) measured = 2
// beating the plan launch across ALL THREE C = 4 benchmarks (spec=auto mixed 63.5 -> 64.6 agg, no-draft
// 39.1 -> 39.6 agg, all-code 85.6 -> 87.4 agg), so "2" is the default dispatch.
inline int ling_triple_nt2_2cta() {
    const char* e = getenv("REXL3_LING_TRIPLE_NT2_2CTA");
    if (e == nullptr || e[0] == '\0') return 2;
    return atoi(e);
}

// REXL3_LING_TRIPLE_LOW8_5CTA (default OFF; "1" = opt in): the Ling-3.3 KDA triple's m <= 8 window (NT = 1,
// H = 2 / JN = 4, WK = 4, LOW8, PREF2) raises its occupancy target from 4 to 5 CTAs/SM (`__launch_bounds__(128, 5)`,
// <= 96 registers). Default OFF: the 4-bit SHUF PREF2 step with SHUF = 1 and PREF2 = 1 spills STACK: 16 at the
// 96-register cap and the live A/B measured +1.0 ms/rd CODE and +1.2 ms/rd THINK vs MINCTA = 4 (SHUF=1,PREF2=1;
// REXL3_LING_TRIPLE_5CTA_ZERO_SPILL is the zero-spill opt-in replacement). "1" restores the MINCTA = 5 launch.
inline bool ling_triple_low8_5cta() { return env_on("REXL3_LING_TRIPLE_LOW8_5CTA", false); }

// REXL3_LING_TRIPLE_5CTA_ZERO_SPILL (default OFF; "1" = opt in): the clean zero-spill 5-CTA/SM launch pair for
// the triple's m <= 8 window (REXL3_LING_TRIPLE_LOW8_5CTA's spill-free replacement). Wave-28 cuobjdump: on
// K2 = 8 H = 2 LOW8, SHUF = 1 / PREF2 = 0 fits REG 94 STACK 0, and SHUF = 0 / PREF2 = 1 fits REG 94 STACK 0,
// while only SHUF = 1 / PREF2 = 1 spilled (REG 96 STACK 16). "1" launches `<SHUF=true, MINCTA=5, LOW8=true,
// PREF2=false>` for K2 == 8 and `<SHUF=false, MINCTA=5, LOW8=true, PREF2=true>` for K2 != 8 (both STACK: 0);
// "0" keeps the default dispatch exactly.
inline bool ling_triple_5cta_zero_spill() { return env_on("REXL3_LING_TRIPLE_5CTA_ZERO_SPILL", false); }

// REXL3_LING_SINGLE_SPLIT_SLIM (default ON; "0" = rollback): the split-K (SK > 1) single-projection launches (the
// KDA o_proj and dense FFN down_proj 32 x 8 grids) never execute ling_single_linear_kernel's fused epilogue — every
// split CTA writes only its Z[split] partial and the last split CTA of each column block runs the epilogue — yet the
// epilogue's code and twelve pointer arguments are compiled into that 162..166-register (3 CTAs/SM) kernel.
// "1" dispatches those launches to `ling_single_split_linear_kernel`: the same linear sweep with the SK == 1 path
// and the whole epilogue compiled out (SPLIT_ONLY) and its arguments dropped, launched on the two-half sweep
// (H = 2, JN = 4) with LOW8 for M <= 8. On sm_121a ptxas fits that in 91-92 registers (STACK: 0) -> 5 CTAs/SM
// (M <= 8, 8,192 B smem) and 107-109 registers (4 CTAs/SM, M 9..16); the H = 1 slim sweep needs 160-168 registers
// (still 3 CTAs/SM) and spills at MINCTA = 5. "0" restores the previous dispatch exactly.
inline bool ling_single_split_slim() { return env_on("REXL3_LING_SINGLE_SPLIT_SLIM", true); }

// Covers m = 1..32: the NT = 1 window (m <= 16) runs the H = 2 slim split kernel with LOW8 (5 CTAs/SM for
// m <= 8, 4 CTAs/SM for m 9..16); the NT = 2 window (m = 17..32, fragment-order xh) runs the same H = 2 slim
// sweep with the full accumulators at MINCTA = 3 (3 CTAs/SM).
inline bool use_single_split_slim(int m, int sk, int wk, int k2) {
    return sk > 1 && wk == 4 && m <= 32 && k2 <= 16 && ling_single_split_slim();
}

// REXL3_LING_LMHEAD_5CTA (default OFF; "1" = opt in): the H = 2 slim zero-epilogue `ling_single_nosplit_linear_kernel`
// SK == 1 decode launch (lin_cnt == nullptr and norm_w == nullptr: the trunk lm_head and MLA q_b), LOW8 at
// `__launch_bounds__(128, 5)` (<= 96 registers, STACK: 0). Default OFF: Wave-28 measured H = 2 at 2,261 us losing
// +112 us/call vs the H = 1 single sweep (2,150 us) because H = 2 reads xh twice; see ling_lmhead_h1_slim.
inline bool ling_lmhead_5cta() { return env_on("REXL3_LING_LMHEAD_5CTA", false); }

// REXL3_LING_LMHEAD_H1_SLIM (default ON; "0" = rollback): the SK == 1 single-projection decode launches that never
// run `ling_single_linear_kernel`'s fused epilogue (lin_cnt == nullptr and norm_w == nullptr: the trunk lm_head
// through gb_ling_exl3_linear_prerot and the MLA q_b through gb_ling_rmsnorm_linear_bf16 /
// gb_ling_mla_qkv_qb_fused) run the slim zero-epilogue `ling_single_nosplit_linear_kernel` with the H = 1 single
// xh sweep, LOW8 (AC = 2) for the M <= 8 window and `__launch_bounds__(128, 4)` — same k order, decode and
// warp-order sum as the H = 1 default, with the epilogue code + twelve pointer arguments and the H = 2 doubled
// xh read both gone. "0" restores the pre-change dispatch exactly.
inline bool ling_lmhead_h1_slim() { return env_on("REXL3_LING_LMHEAD_H1_SLIM", true); }

// REXL3_LING_SDOWN_64CTA (default ON; "0" = rollback): the MoE shared expert's down_proj zero-split kernel
// (`ling_shared_down_nosplit_kernel`, grid = 32 CTAs x 256 threads = 8 warps/SM) becomes the 512-thread
// (16-warp) launch `ling_shared_down_512_kernel` (grid = 32 CTAs x 512 threads, one 16-column n-tile a warp,
// 2-step trellis prefetch, STACK: 0): same 16,384 total threads as a 64-CTA SK = 2 split, with zero global
// split partials, zero atomics and zero workspace traffic (the two K halves still sum in shared memory with
// the exact `k0 + k1` grouping), every output bit the 32-CTA kernel's. Measured on GB10 (m = 6, k2 = 10):
// 14.34 -> 12.27 us warm L2 and 16.44 -> 13.65 us cold L2 (the 64-CTA SK = 2 split measured 12.94 / 15.56 us,
// slower than this form because of its global partial round-trip and handshake). "0" restores the 32 x 256
// kernel exactly.
inline bool ling_sdown_64cta() { return env_on("REXL3_LING_SDOWN_64CTA", true); }

// REXL3_LING_ROT_OUT_512 (default ON; "0" = rollback): the standalone `ling_rot_out_add_rmsnorm_k` epilogue
// (dim == n == 4096, m <= 32) runs as a 512-thread (16-warp) launch `ling_rot_out_add_rmsnorm_512_k` with
// `__ldg` float4 split-partial loads batched 8 q's ahead (same ascending q = 0..sk-1 fp32 add order, same
// fwht128 / svh / bf16 / residual chain) and the exact original 256-thread rmsnorm_k<true> mapping on
// threads 0..255 and the same prerot rotation across 16 warps. Bit-identical per element. "0" restores the
// 256-thread kernel of ling_kda_fused.cu.
inline bool ling_rot_out_512() { return env_on("REXL3_LING_ROT_OUT_512", true); }

// REXL3_LING_PAIR_LOW8 (default ON; "0" = rollback): the M <= 8 pair linear launch (H = 2, WK = 4, LOW8,
// PREF2) raises its occupancy target from 4 to 5 CTAs/SM (`__launch_bounds__(128, 5)`, <= 96 registers) on
// the K2 instantiations ptxas fits with STACK: 0 (K2 = 5, 6, 7, 10, 12: 94-96 registers, 0 spill bytes);
// K2 = 8 keeps MINCTA = 4 (its 4-bit SHUF PREF2 step spills 16 B at the 96-register cap), and "0" restores
// the MINCTA = 4 launch everywhere. Occupancy only, bit-identical.
inline bool ling_pair_low8() { return env_on("REXL3_LING_PAIR_LOW8", true); }

// REXL3_LING_PAIR_SK4 (default OFF; "1" = opt in): the fused pair's narrow SK = 2 plan (the shared gate/up
// pair: 40 N-tiles x 2 splits = 80 CTAs on 48 SMs -> 32 SMs run 2 CTAs and 16 run 1, so half the runtime 16
// SMs sit dead idle) runs SK = 4 instead when the whole pair still fits one wave (n_tiles <= 48), K/16 divides
// evenly over 4 x wk workers with >= 8 k-tiles each (the same divisibility `plan_for` enforces), AND the passed
// `workspace` really holds the 4-split `Z` partials (checked in gb_ling_kda_proj_fused before the bump). 40 x 4
// = 160 CTAs <= 48 SMs x 4 slots at MINCTA = 4: all CTAs fit one wave, halving the K-loop depth per CTA and
// cutting the tail imbalance 50% -> 25%. The split partials are [sk, m, n] fp32, reduced in ascending split
// order by gb_exl3_rotate_out_sk (the same finish every split plan uses), so the bits change only by the
// split-count reduction order (like any plan change). "0" restores the pinned plan_for SK = 2 launch exactly.
// Default OFF: the Wave-31 live bench measured PAIR_SK4 = 1 hurting C = 2 (68.9 vs 74.7 agg) and C = 4 all-code
// (85.5 vs 91.3 agg), so SK = 4 stays opt-in only.
inline bool ling_pair_sk4() { return env_on("REXL3_LING_PAIR_SK4", false); }

inline Plan ling_o_override(int k, int n, int k2, int cb) {
    if (k == 8192 && n == 4096 && k2 == 10 && cb == 2) {
        const char* e = getenv("REXL3_LING_O_SK");
        int mode = 0;
        if (e != nullptr && e[0] != '\0') mode = atoi(e);
        else if (env_on("REXL3_LING_O_SK4", false)) mode = 4;
        if (mode == 4) return {4, 8};
        if (mode == 44) return {4, 4};
        if (mode == 2) return {2, 8};
        if (mode == 22) return {2, 4};
    }
    return {0, 0};
}

size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

static inline __host__ __device__ bool aligned16(const void* p) { return ((uintptr_t)p & 15) == 0; }
static inline __host__ __device__ bool aligned8(const void* p) { return ((uintptr_t)p & 7) == 0; }

size_t xf_bytes(int m, int k) { return align256((size_t)((m + 15) / 16) * 16 * k * sizeof(half)); }

bool shape_ok_k2(int k, int n, int k2, int cb) {
    return k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0 && k2 >= 2 && k2 <= 16 && cb >= 0 && cb <= 2;
}

bool dtype_ok(int d) { return d >= 0 && d <= 2; }

inline bool pdl_exl3() { return gbp_pdl::on(gbp_pdl::kExl3); }

template <typename... KArgs, typename... Args>
int launch_k(bool pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    return gbp_pdl::launch_pdl(pdl, kernel, grid, block, smem, st, args...);
}

// launch_k plus the one-time max-shared carveout for the dense decode kernels (tracked per kernel pointer).
template <typename... KArgs, typename... Args>
int launch_hi_k(bool pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    set_max_smem_carveout((const void*)kernel);
    return gbp_pdl::launch_pdl(pdl, kernel, grid, block, smem, st, args...);
}

int rotate_in_pair(const void* x, int x_dtype, const void* suh0, void* xh0, const void* suh1, void* xh1,
                   int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)m, (unsigned)(2 * gy_single));
    return launch_k(pdl, ling_rot_in_pair_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh0, (half*)xh0, (const half*)suh1, (half*)xh1, k, gy_single);
}

int rotate_in_frag_pair(const void* x, int x_dtype, const void* suh0, void* xf0, const void* suh1, void* xf1,
                        int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)(2 * gy_single));
    return launch_k(pdl, ling_rot_in_frag_pair_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh0, (uint32_t*)xf0, (const half*)suh1, (uint32_t*)xf1, k, m, gy_single);
}

// The one-projection rotation wrappers (the single-layer path of gb_ling_linear_add_rmsnorm;
// the same kernels and grid as exl3_linear.cu's rotate_in / rotate_in_frag).
int rotate_in(const void* x, int x_dtype, const void* suh, void* xh, int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)m, (unsigned)gy_single);
    return launch_k(pdl, ling_rot_in_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh, (half*)xh, k);
}

int rotate_in_frag(const void* x, int x_dtype, const void* suh, void* xf, int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)gy_single);
    return launch_k(pdl, ling_rot_in_frag_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh, (uint32_t*)xf, k, m);
}

int rotate_in_triple(const void* x, int x_dtype, const void* suh0, void* xh0, const void* suh1, void* xh1,
                     const void* suh2, void* xh2, int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)m, (unsigned)(3 * gy_single));
    return launch_k(pdl, ling_rot_in_triple_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh0, (half*)xh0, (const half*)suh1, (half*)xh1,
                    (const half*)suh2, (half*)xh2, k, gy_single);
}

int rotate_in_frag_triple(const void* x, int x_dtype, const void* suh0, void* xf0, const void* suh1, void* xf1,
                          const void* suh2, void* xf2, int m, int k, cudaStream_t st, bool pdl = false) {
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)(3 * gy_single));
    return launch_k(pdl, ling_rot_in_frag_triple_kernel, grid, dim3(128), 0, st,
                    x, x_dtype, (const half*)suh0, (uint32_t*)xf0, (const half*)suh1, (uint32_t*)xf1,
                    (const half*)suh2, (uint32_t*)xf2, k, m, gy_single);
}

constexpr int kMaxGroup = 4;

int group_tiles(int m) {
    const int groups = (m + 16 * kMaxGroup - 1) / (16 * kMaxGroup);
    return (((m + groups - 1) / groups) + 15) / 16;
}

template <int K2, int CB>
constexpr int sweeps_of(int nt) {
    return nt >= 3 || (nt == 2 && K2 >= 10 && CB != 2) ? 2 : 1;
}

struct PairArgs {
    const half* xh0;
    const half* xh1;
    const uint32_t* T0; long long stride_k0, stride_nb0; const half* svh0; void* y0; int y_dtype0; int n0;
    const uint32_t* T1; long long stride_k1, stride_nb1; const half* svh1; void* y1; int y_dtype1; int n1;
    float* Z0;
    float* Z1;
    int M, K, SK, wk, zmode;
    bool pdl;
    const half* down_suh;
    half* down_xh;
    int* col_cnt;
    const float* mla_qa_w;
    const half* mla_qb_suh;
    half* mla_qb_xh;
    int* pair_cnt;
    float eps;
};

template <int K2, int CB, int WK, int NT, int H, bool SHUF, bool STAGE, int MINCTA, bool LOW8, bool PREF2>
void launch_pair_kx(const PairArgs& a, const dim3& grid, size_t sm, cudaStream_t st) {
    launch_hi_k(a.pdl, ling_pair_linear_kernel<K2, CB, WK, NT, H, SHUF, STAGE, MINCTA, LOW8, PREF2>, grid, dim3(WK * 32), sm, st,
                a.xh0, a.xh1, a.T0, a.stride_k0, a.stride_nb0, a.svh0, a.y0, a.y_dtype0, a.n0,
                a.T1, a.stride_k1, a.stride_nb1, a.svh1, a.y1, a.y_dtype1, a.n1,
                a.Z0, a.Z1, a.M, a.K, a.SK, a.zmode,
                a.down_suh, a.down_xh, a.col_cnt,
                a.mla_qa_w, a.mla_qb_suh, a.mla_qb_xh, a.pair_cnt, a.eps);
}

// The pair launch: REXL3_LING_SINGLE_PREF2 (default ON; "0" = rollback) selects the 2-step trellis prefetch pipeline
// of the pair linear kernel's k-loop (same instantiation pair as the triple; STAGE launches keep the single
// instantiation, and run_linear_cta only takes the 2-step path when SR <= 4).
template <int K2, int CB, int WK, int NT, int H, bool SHUF = false, bool STAGE = false, int MINCTA = 1,
          bool LOW8 = false>
void launch_pair_k(const PairArgs& a, const dim3& grid, size_t sm, cudaStream_t st) {
    if constexpr (!STAGE && K2 <= 12) {
        if (ling_single_pref2()) {
            launch_pair_kx<K2, CB, WK, NT, H, SHUF, STAGE, MINCTA, LOW8, true>(a, grid, sm, st);
            return;
        }
    }
    launch_pair_kx<K2, CB, WK, NT, H, SHUF, STAGE, MINCTA, LOW8, false>(a, grid, sm, st);
}

template <int K2, int CB, int NT, int H>
void launch_pair_nt(const PairArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    constexpr int RC = (8 / H) * 16;
    // The stage only holds the rows of one group (`min(16 * NT, M)` with hi_occ on), not always 16 * NT:
    // exact-M sizing for the M <= 8 window shrinks the M 9..16 / H = 2 launches too (see ling_proj_hi_occ).
    const int stage_rows = (ling_proj_hi_occ() && 16 * NT > a.M) ? a.M : 16 * NT;
    const size_t stage = (H > 1 && a.SK == 1 && !a.zmode) ? (size_t)stage_rows * 128 * sizeof(float) : 0;
    if constexpr (NT == 1 && H == 1 && K2 <= 12) {
        if (ling_proj_h2()) {
            // H = 2 (JN = 4) two-half decode launch: 128 threads, WK = 4, `red` (4 * RH * 64 floats) then the
            // 16 * NT * 128-float `stage` when the kernel finishes in stage (SK == 1 and not ZM). LOW8 for M <= 8.
            constexpr int RC2 = (8 / 2) * 16;
            const size_t stg2 = (a.SK == 1 && !a.zmode) ? (size_t)stage_rows * 128 * sizeof(float) : 0;
            const size_t sm2 = (size_t)4 * rh * RC2 * sizeof(float) + stg2;
            if (a.M <= 8) {
                // REXL3_LING_PAIR_LOW8 (default ON; "0" = rollback): 5 CTAs/SM (`__launch_bounds__(128, 5)`,
                // <= 96 registers) for every K2 whose H = 2 LOW8 PREF2 launch ptxas fits with STACK: 0
                // (K2 = 5, 6, 7, 10, 12: 94-96 registers, 0 spill bytes); K2 = 8 keeps the MINCTA = 4 launch
                // because its 4-bit SHUF PREF2 step spills 16 B of stack at the 96-register cap.
                if constexpr (K2 != 8) {
                    if (ling_pair_low8()) {
                        launch_pair_k<K2, CB, 4, NT, 2, (K2 == 8), false, 5, true>(a, grid, sm2, st);
                        return;
                    }
                }
                launch_pair_k<K2, CB, 4, NT, 2, (K2 == 8), false, 4, true>(a, grid, sm2, st);
            } else {
                launch_pair_k<K2, CB, 4, NT, 2, (K2 == 8), false, 3, false>(a, grid, sm2, st);
            }
            return;
        }
        if (a.M <= 8 && ling_proj_opt()) {
            const size_t redb = (size_t)a.wk * rh * RC * sizeof(float);
            const size_t stg = (size_t)a.wk * 2 * (size_t)staged_words<K2, 8>() * sizeof(uint32_t);
            const size_t sm = redb > stg ? redb : stg;
            if (a.wk == 8) {
                launch_pair_k<K2, CB, 8, NT, H, (K2 == 8), true, 2, true>(a, grid, sm, st);
            } else {
                launch_pair_k<K2, CB, 4, NT, H, (K2 == 8), true, 4, true>(a, grid, sm, st);
            }
            return;
        }
    }
    if (a.wk == 8) {
        launch_pair_k<K2, CB, 8, NT, H>(a, grid, 8 * rh * RC * sizeof(float) + stage, st);
    } else {
        launch_pair_k<K2, CB, 4, NT, H>(a, grid, 4 * rh * RC * sizeof(float) + stage, st);
    }
}

template <int K2, int CB>
int launch_pair(const PairArgs& a, cudaStream_t st) {
    const dim3 grid((unsigned)((a.n0 + a.n1) / 128), (unsigned)a.SK);
    const int rh = a.M < 8 ? a.M : 8;
    switch (group_tiles(a.M)) {
        case 4: launch_pair_nt<K2, CB, 4, sweeps_of<K2, CB>(4)>(a, grid, rh, st); break;
        case 3: launch_pair_nt<K2, CB, 3, sweeps_of<K2, CB>(3)>(a, grid, rh, st); break;
        case 2: launch_pair_nt<K2, CB, 2, sweeps_of<K2, CB>(2)>(a, grid, rh, st); break;
        default: launch_pair_nt<K2, CB, 1, sweeps_of<K2, CB>(1)>(a, grid, rh, st); break;
    }
    return GB_CHECK_LAUNCH();
}

struct TripleArgs {
    const half* xh0;
    const half* xh1;
    const half* xh2;
    const uint32_t* T0; long long stride_k0, stride_nb0; const half* svh0; void* y0; int y_dtype0; int n0;
    const uint32_t* T1; long long stride_k1, stride_nb1; const half* svh1; void* y1; int y_dtype1; int n1;
    const uint32_t* T2; long long stride_k2, stride_nb2; const half* svh2; void* y2; int y_dtype2; int n2;
    float* Z;
    int M, K, SK, wk, zmode;
    bool pdl;
};

template <int K2_0, int K2_12, int CB, int WK, int NT, int H, bool SHUF, int NLOC, bool STAGE = false, int MINCTA = 0,
          bool LOW8 = false, bool PREF2 = false>
void launch_triple_kx(const TripleArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    constexpr int RC = (8 / H) * 16;
    // Exact-M stage sizing (hi_occ only): the stage only holds the rows of one group,
    // `min(16 * NT, M)`, so the H = 2 M <= 8 window keeps its dynamic smem within the 5-CTA/SM budget
    // under the 100 KiB carveout; the rollback keeps the original 16 * NT stage allocation.
    const int stage_rows = (ling_proj_hi_occ() && 16 * NT > a.M) ? a.M : 16 * NT;
    const size_t stage = (H > 1 && a.SK == 1 && !a.zmode) ? (size_t)stage_rows * 128 * sizeof(float) : 0;
    constexpr int STG_K2 = K2_0 > K2_12 ? K2_0 : K2_12;
    constexpr size_t stg = STAGE ? (size_t)WK * 2 * (size_t)staged_words<STG_K2, 8>() * sizeof(uint32_t) : 0;
    const size_t redb = (size_t)WK * NLOC * rh * RC * sizeof(float) + stage;
    const size_t sm = stg > redb ? stg : redb;
    launch_hi_k(a.pdl, ling_triple_linear_kernel<K2_0, K2_12, CB, WK, NT, H, SHUF, NLOC, STAGE, MINCTA, LOW8, PREF2>, grid, dim3(WK * 32),
             sm, st,
             a.xh0, a.xh1, a.xh2, a.T0, a.stride_k0, a.stride_nb0, a.svh0, a.y0, a.y_dtype0, a.n0,
             a.T1, a.stride_k1, a.stride_nb1, a.svh1, a.y1, a.y_dtype1, a.n1,
             a.T2, a.stride_k2, a.stride_nb2, a.svh2, a.y2, a.y_dtype2, a.n2,
             a.Z, a.M, a.K, a.SK, a.zmode);
}

// The triple launch: REXL3_LING_TRIPLE_PREF2 (default ON; "0" = rollback) selects the 2-step trellis prefetch
// pipeline of the triple linear kernel's k-loop. Only the non-staged scans with a prefetched step (K2 <= 12) have a
// second pipeline to pick between; every other launch keeps the single instantiation.
template <int K2_0, int K2_12, int CB, int WK, int NT, int H, bool SHUF, int NLOC, bool STAGE = false, int MINCTA = 0,
          bool LOW8 = false>
void launch_triple_k(const TripleArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    if constexpr (!STAGE && (K2_0 <= 12 || K2_12 <= 12)) {
        if (ling_triple_pref2()) {
            launch_triple_kx<K2_0, K2_12, CB, WK, NT, H, SHUF, NLOC, STAGE, MINCTA, LOW8, true>(a, grid, rh, st);
            return;
        }
    }
    launch_triple_kx<K2_0, K2_12, CB, WK, NT, H, SHUF, NLOC, STAGE, MINCTA, LOW8, false>(a, grid, rh, st);
}

template <int K2_0, int K2_12, int CB, int NT, int H, bool SHUF>
void launch_triple_nt(const TripleArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    if constexpr (K2_0 == 8 && K2_12 == 8 && NT == 2 && H == 1) {
        // REXL3_LING_TRIPLE_NT2_H1W4 (default ON; "0" = rollback): the Ling-3.3 triple's m = 17..32 window
        // (C = 4 verify) runs the 128-thread WK = 4 block with the SINGLE H = 1 xh sweep (JN = 8), PREF2 = false,
        // `__launch_bounds__(128, 2)`: half the `red` buffer (16,384 B at RH = 8), double the grid (320 CTAs),
        // 2 CTAs/SM with STACK: 0 instead of the plan's WK = 8 launch's 1 CTA/SM (8 warps, 240 registers, 32 KiB).
        // Bit-exact to the plan's H = 1 scan except the 4-vs-8 warp reassociation. See ling_triple_nt2_h1w4.
        if (ling_triple_nt2_h1w4() && a.wk == 8 && a.SK == 1 && a.zmode == 0 && a.M <= 32) {
            launch_triple_kx<K2_0, K2_12, CB, 4, NT, H, SHUF, 1, false, 2, false, false>(a, grid, rh, st);
            return;
        }
        // REXL3_LING_TRIPLE_NT2_2CTA (default OFF; "1" / "2" = opt in): WK = 8, MINCTA = 2, PREF2 = false at
        // H = 1 ("1") or H = 2 ("2"): 2 CTAs/SM (16 warps/SM) instead of the plan launch's 1 CTA/SM (8 warps).
        // See ling_triple_nt2_2cta.
        {
            const int m2 = ling_triple_nt2_2cta();
            if (m2 != 0 && a.wk == 8 && a.SK == 1 && a.zmode == 0 && a.M <= 32) {
                if (m2 == 1) {
                    launch_triple_kx<K2_0, K2_12, CB, 8, NT, 1, SHUF, 1, false, 2, false, false>(a, grid, rh, st);
                    return;
                }
                if (m2 == 2) {
                    launch_triple_kx<K2_0, K2_12, CB, 8, NT, 2, SHUF, 1, false, 2, false, false>(a, grid, rh, st);
                    return;
                }
            }
        }
        // REXL3_LING_TRIPLE_NT2_SLIM (default OFF; "1" = opt in): the Ling-3.3 triple's m = 17..32 window (C = 4
        // verify) runs the 128-thread WK = 4 block with the H = 2 (JN = 4) two-half sweep: 3 CTAs/SM (12 warps/SM,
        // `__launch_bounds__(128, 3)`, STACK: 0) instead of the plan's 256-thread WK = 8, H = 1 launch's 1 CTA/SM
        // (8 warps/SM, 240 registers). `red` = 4 * rh * 64 floats + `stage` = 16 * NT * 128 floats, exact-M sized
        // when hi_occ is on. See ling_triple_nt2_slim.
        if (ling_triple_nt2_slim() && a.wk == 8 && a.SK == 1 && a.zmode == 0 && a.M <= 32) {
            launch_triple_k<K2_0, K2_12, CB, 4, NT, 2, SHUF, 1, false, 3, false>(a, grid, rh, st);
            return;
        }
    }
    if constexpr (K2_0 == 8 && K2_12 == 8 && NT == 1 && H == 1) {
        if (ling_proj_h2() && a.SK == 1 && a.zmode == 0) {
            // H = 2 (JN = 4), WK = 4, NLOC = 1: 128 threads, LOW8 for the M <= 8 window (16 accumulator registers,
            // STACK: 0): REXL3_LING_TRIPLE_LOW8_5CTA (default ON; "0" = rollback) raises the occupancy target to
            // `__launch_bounds__(128, 5)` (<= 96 registers, 5 CTAs/SM = 20 warps/SM) and "0" keeps MINCTA = 4.
            // M 9..16 keeps all four accumulators (32 registers) without LOW8, still within the 128-register
            // 4-CTA/SM budget so the window stays at 4 CTAs/SM with STACK: 0. Each 64-column half reduces its WK
            // warps into `stage` (`red + WK * RH * 64`), and the post-pass fwht128 finish runs over all 128 columns
            // identically to H = 1.
            if (a.M <= 8) {
                if (ling_triple_5cta_zero_spill()) {
                    // REXL3_LING_TRIPLE_5CTA_ZERO_SPILL (default OFF; "1" = opt in): the spill-free 5-CTA/SM pair.
                    if constexpr (K2_0 == 8 && K2_12 == 8)
                        launch_triple_kx<K2_0, K2_12, CB, 4, NT, 2, true, 1, false, 5, true, false>(a, grid, rh, st);
                    else
                        launch_triple_kx<K2_0, K2_12, CB, 4, NT, 2, false, 1, false, 5, true, true>(a, grid, rh, st);
                    return;
                }
                if (ling_triple_low8_5cta()) {
                    launch_triple_k<K2_0, K2_12, CB, 4, NT, 2, SHUF, 1, false, 5, true>(a, grid, rh, st);
                } else {
                    launch_triple_k<K2_0, K2_12, CB, 4, NT, 2, SHUF, 1, false, 4, true>(a, grid, rh, st);
                }
            } else {
                launch_triple_k<K2_0, K2_12, CB, 4, NT, 2, SHUF, 1, false, 4, false>(a, grid, rh, st);
            }
            return;
        }
        // Bit-exact WK = 4 / NLOC = 2 launch (128 threads, `__launch_bounds__(128, 3)`) for the Ling-3.3 4-bit
        // triple's single-pass window: M <= 8 keeps one `red` slot per logical warp (M rows all fit the low 8 rows
        // of the mma accumulator), and the plan must be the 8-logical-warp one (a.wk == 8) so the reduction order is
        // unchanged. Other widths/packs keep their plan's launch. M 9..16 needs all four accumulator rows (LOW8 =
        // false, NLOC = 1): run the H = 2, WK = 4 loop (`red` = 4 * RH * 64 floats + 16 * NT * 128-float `stage`,
        // 16,384 B at rh = 8) so the window keeps 4 CTAs/SM instead of falling back to the WK = 8 plan.
        if (a.wk == 8 && ling_triple_wk4() && a.SK == 1 && a.zmode == 0 && a.M <= 16) {
            if (a.M <= 8) {
                if (ling_proj_opt()) {
                    // Staged shared-memory step + 128-register WK = 8 launch: 2 blocks/SM (16 warps) instead of 1,
                    // same eight logical K-partition warps and reduction order as the WK = 8 plan (bit-identical).
                    launch_triple_k<K2_0, K2_12, CB, 8, NT, H, SHUF, 1, true, 2, true>(a, grid, rh, st);
                } else {
                    launch_triple_k<K2_0, K2_12, CB, 4, NT, H, SHUF, 2, false, 0>(a, grid, rh, st);
                }
            } else {
                launch_triple_k<K2_0, K2_12, CB, 4, NT, 2, SHUF, 1, false, 4, false>(a, grid, rh, st);
            }
            return;
        }
    }
    if (a.wk == 8) {
        launch_triple_k<K2_0, K2_12, CB, 8, NT, H, SHUF, 1>(a, grid, rh, st);
    } else {
        launch_triple_k<K2_0, K2_12, CB, 4, NT, H, SHUF, 1>(a, grid, rh, st);
    }
}

template <int K2_0, int K2_12, int CB, bool SHUF>
int launch_triple_shuf(const TripleArgs& a, cudaStream_t st) {
    const dim3 grid((unsigned)((a.n0 + a.n1 + a.n2) / 128), (unsigned)a.SK);
    const int rh = a.M < 8 ? a.M : 8;
    switch (group_tiles(a.M)) {
        case 4: launch_triple_nt<K2_0, K2_12, CB, 4, sweeps_of<K2_12, CB>(4), SHUF>(a, grid, rh, st); break;
        case 3: launch_triple_nt<K2_0, K2_12, CB, 3, sweeps_of<K2_12, CB>(3), SHUF>(a, grid, rh, st); break;
        case 2: launch_triple_nt<K2_0, K2_12, CB, 2, sweeps_of<K2_12, CB>(2), SHUF>(a, grid, rh, st); break;
        default: launch_triple_nt<K2_0, K2_12, CB, 1, sweeps_of<K2_12, CB>(1), SHUF>(a, grid, rh, st); break;
    }
    return GB_CHECK_LAUNCH();
}

template <int K2_0, int K2_12, int CB>
int launch_triple(const TripleArgs& a, cudaStream_t st) {
    // only a K2 == 8 instantiation has a shuffled form to switch between; all other widths keep the scalar step
    if constexpr (K2_0 == 8 || K2_12 == 8) {
        if (ling_triple_opt()) return launch_triple_shuf<K2_0, K2_12, CB, true>(a, st);
        return launch_triple_shuf<K2_0, K2_12, CB, false>(a, st);
    } else {
        return launch_triple_shuf<K2_0, K2_12, CB, false>(a, st);
    }
}

// For a (K2, CB) pair the dispatcher needs. The KDA f/g decode pair (3.5-bit, mul1) and the dense gate/up pair
// (3-bit, mul1, bf16 out) run K2 6/7; the MLA q_a/kv_a pair runs K2 = 10 (5-bit, mul1). The table is kept small and
// only what the family launches is instantiated here.
int dispatch_pair(int k2, int cb, const PairArgs& a, cudaStream_t st) {
#define GB_PAIR(K2_, CB_) if (k2 == K2_ && cb == CB_) return launch_pair<K2_, CB_>(a, st);
    GB_PAIR(12, 2)   // Ling-3.2 6-bit (direct q_proj / KDA f,g / dense gate,up)
    GB_PAIR(10, 2)
    GB_PAIR(8, 2)
    GB_PAIR(7, 2)
    GB_PAIR(6, 2)
    GB_PAIR(5, 2)
#undef GB_PAIR
    return (int)cudaErrorInvalidValue;
}

int dispatch_triple(int k2_0, int k2_12, int cb, const TripleArgs& a, cudaStream_t st) {
#define GB_TRIPLE(K2_0_, K2_12_, CB_) if (k2_0 == K2_0_ && k2_12 == K2_12_ && cb == CB_) return launch_triple<K2_0_, K2_12_, CB_>(a, st);
    GB_TRIPLE(7, 6, 2)
    GB_TRIPLE(6, 6, 2)
    GB_TRIPLE(7, 7, 2)
    GB_TRIPLE(8, 8, 2)     // Ling-3.3 KDA (qkv, f, g) at 4 bits
    GB_TRIPLE(10, 10, 2)   // Ling-3.2 KDA (qkv, f, g) at 5 bits
    GB_TRIPLE(12, 10, 2)   // qkv at 6 bits, f/g at 5
    GB_TRIPLE(12, 12, 2)   // Ling-3.2 KDA at 6 bits
#undef GB_TRIPLE
    return (int)cudaErrorInvalidValue;
}

// The exact `ling_prerot_rot4` math of ling_kda_fused.cu (one 128-column block of the next sub-layer's input
// rotation from the bf16 codes of this epilogue's rmsnorm output), copied verbatim: the standalone
// `ling_rot_out_add_rmsnorm_k` runs it under --fmad=false, but every expression is a lone multiply or a
// fwht128 add/sub, so no FMA can form and the bits are the same under this TU's fmad=true.
__device__ __forceinline__ void ling_prerot_rot4(const uint16_t* sy, const half* suh, int col, int lane,
                                                 __half2 (&oh)[2]) {
    float v[4];
    v[0] = __uint_as_float((uint32_t)sy[col] << 16);
    v[1] = __uint_as_float((uint32_t)sy[col + 1] << 16);
    v[2] = __uint_as_float((uint32_t)sy[col + 2] << 16);
    v[3] = __uint_as_float((uint32_t)sy[col + 3] << 16);
    const uint2 us = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2* hs = reinterpret_cast<const half2*>(&us);
    const float2 sa = __half22float2(hs[0]);
    const float2 sb = __half22float2(hs[1]);
    float s[4] = {sa.x, sa.y, sb.x, sb.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    gbx::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
    oh[0] = __floats2half2_rn(v[0], v[1]);
    oh[1] = __floats2half2_rn(v[2], v[3]);
}

// Step A of the fused epilogue (`rot_out` finish) plus Step B1 (`hidden + res -> h_out`) of ONE
// 128-column block, run by the last split CTA of each column block (`col_blk = blockIdx.x`) once
// all SK splits' Z strips of that block are visible (the per-column `lin_cnt[col_blk]` handshake).
// The residual read-modify-write is race-free because exactly one CTA touches each column block
// (`hidden_out` aliases `hidden` in decode, and no other CTA ever reads `hidden`). Every expression
// is the standalone `ling_rot_out_add_rmsnorm_k`'s verbatim (explicit RN intrinsics so this TU's
// fmad=true cannot fuse a rounding away): each finish code is rounded to bf16 BEFORE the residual
// add, exactly like the reference's Step A -> s_buf -> Step B1 chain, so the bit patterns written to
// `h_out` are the reference's.
__device__ __forceinline__ void ling_single_fused_column_block(
    const float* __restrict__ Z, const half* __restrict__ svh,
    const uint16_t* __restrict__ hidden, uint16_t* __restrict__ h_out,
    int n, int sk, int M, int col_blk, int warp, int wk, int lane) {
    const int col = col_blk * 128 + 4 * lane;
    if (col >= n) return;                    // columns beyond the row's width do not exist (n <= 4096)
    for (int row = warp; row < M; row += wk) {
        const size_t at = (size_t)row * n + col;
        float4 s = __ldcg(reinterpret_cast<const float4*>(Z + at));
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldcg(reinterpret_cast<const float4*>(Z + (size_t)(q0 + d) * M * n + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) {
                    s.x = __fadd_rn(s.x, u[d].x);
                    s.y = __fadd_rn(s.y, u[d].y);
                    s.z = __fadd_rn(s.z, u[d].z);
                    s.w = __fadd_rn(s.w, u[d].w);
                }
        }
        float v[4] = {s.x, s.y, s.z, s.w};
        gbx::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], gbx::HAD_SCALE), __half2float(__ldg(svh + col + j)));
        // Round each finish code to bf16, then add the residual (same operands, order and roundings as
        // the standalone Step A -> s_buf -> Step B1).
        const float r0 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[0])) << 16);
        const float r1 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[1])) << 16);
        const float r2 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[2])) << 16);
        const float r3 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v[3])) << 16);
        const uint2 hu = *reinterpret_cast<const uint2*>(hidden + at);
        const float2 ha = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
        const float2 hb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
        uint2 ou;
        ou.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(ha.x, r0)))
             | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(ha.y, r1))) << 16);
        ou.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(hb.x, r2)))
             | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(hb.y, r3))) << 16);
        *reinterpret_cast<uint2*>(h_out + at) = ou;
    }
}

// Step B2 (glue.cu's rmsnorm_k<true> over the completed `h_out`) + Step C (the next sub-layer's
// input rotation from the rmsnorm output) of the fused epilogue, run by the last column-block CTA
// after every column block's `hidden + res` sums are visible in `h_out` (the `lin_cnt[32]` grid-wide
// handshake). Step B runs the 256-thread reduction as two halves t = tid and t = tid + 128 per
// physical warp (only float sm[8] shared, inside `red`), stages `h_out` into `s_buf` so the
// weighted-norm pass doesn't re-read global, and re-stages its output for Step C (prerot reads
// `s_buf`, never a global copy). Bit-identical to the standalone kernel per element.
template <int WK>
__device__ __forceinline__ void ling_single_fused_rmsnorm_row(
    const uint16_t* __restrict__ h_out, const float* __restrict__ norm_w,
    uint16_t* __restrict__ y, uint16_t* s_buf,
    int dim, float eps, int row,
    const half* __restrict__ suh_p0, const half* __restrict__ suh_p1, const half* __restrict__ suh_p2,
    half* __restrict__ xh_p0, half* __restrict__ xh_p1, half* __restrict__ xh_p2,
    float* sm) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * dim;

    // Step B: glue.cu's rmsnorm_k<true>, verbatim (explicit RN intrinsics where --fmad=false kept two roundings).
    // The 256-thread reduction is simulated on the WK * 32 physical threads: each physical warp w carries the
    // virtual warps w + WK * hb for hb in [0, 8 / WK), so with WK = 4 it is the two halves (t = tid, tid + 128;
    // sm[warp + 4 * hb]) and with WK = 8 it is the native one-pass 256-thread mapping. The weighted-norm pass
    // covers the same vec8 chunks a physical thread just summed (dim <= 4096 -> nvec <= 512, at most 2 chunks a
    // virtual thread, one per 256 -> at most `NJ = 512 / (WK * 32)` chunks a physical thread), so the sum pass
    // keeps its 8 unpacked floats in registers instead of staging h_out through `s_buf` and reading it back; the
    // norm pass writes `y` and re-stages `s_buf` for Step C exactly as before. The per-element values, the
    // per-thread ascending v order of the sum and the 8-warp sm order are unchanged: bit-identical.
    const int nvec = dim / 8;
    constexpr int HB = 8 / WK;
    constexpr int NSTRIDE = WK * 32;                  // == 256 / HB, the virtual-thread stride
    constexpr int NJ = 512 / NSTRIDE;                 // <= 16 / WK vec8 chunks a physical thread holds
    float fv[NJ][8];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) fv[j][i] = 0.f;
#pragma unroll
    for (int hb = 0; hb < HB; ++hb) {
        const int t = threadIdx.x + NSTRIDE * hb;
        float ss = 0.f;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int v = t + 256 * it;
            if (v < nvec) {
                const uint4 xu = *(const uint4*)(h_out + base + (size_t)v * 8);
                float* f = fv[hb + HB * it];
                f[0] = __uint_as_float(xu.x << 16); f[1] = __uint_as_float(xu.x & 0xFFFF0000u);
                f[2] = __uint_as_float(xu.y << 16); f[3] = __uint_as_float(xu.y & 0xFFFF0000u);
                f[4] = __uint_as_float(xu.z << 16); f[5] = __uint_as_float(xu.z & 0xFFFF0000u);
                f[6] = __uint_as_float(xu.w << 16); f[7] = __uint_as_float(xu.w & 0xFFFF0000u);
#pragma unroll
                for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
            }
        }
        ss = lpf_warp_sum(ss);
        if (lane == 0) sm[warp + WK * hb] = ss;
    }
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, (float)dim), eps)));
    __syncthreads();  // sm may be reused by the next row; fv holds this row's f values
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int v = threadIdx.x + NSTRIDE * j;
        if (v < nvec) {
            const float4 w0 = *(const float4*)(norm_w + (size_t)v * 8), w1 = *(const float4*)(norm_w + (size_t)v * 8 + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(fv[j][i], inv), wv[i]);
            const uint4 op = lpf_pack8(o);
            *(uint4*)(y + base + (size_t)v * 8) = op;
            *(uint4*)(s_buf + (size_t)v * 8) = op;
        }
    }
    __syncthreads();

    // Step C: the next sub-layer's input rotation from this row's rmsnorm output (staged in `s_buf`).
    // One `for (pp ...)` over the three suh/xh pairs instantiates the `fwht128` rotation once instead of
    // three times, cutting the epilogue's register pressure in `ling_single_linear_kernel`.
    const bool p0 = suh_p0 && xh_p0;
    const bool p1 = suh_p1 && xh_p1;
    const bool p2 = suh_p2 && xh_p2;
    if (p0 || p1 || p2) {
        const half* suh[3] = {suh_p0, suh_p1, suh_p2};
        half* xh[3] = {xh_p0, xh_p1, xh_p2};
        const bool p[3] = {p0, p1, p2};
        for (int blk = warp; blk < dim / 128; blk += WK) {
            const int col = blk * 128 + 4 * lane;
#pragma unroll
            for (int pp = 0; pp < 3; ++pp) {
                if (!p[pp]) continue;
                __half2 oh[2];
                ling_prerot_rot4(s_buf, suh[pp], col, lane, oh);
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(xh[pp] + base + col) = ou;
            }
        }
    }
}

// The one-projection linear kernel of `gb_ling_linear_add_rmsnorm`: the decode plan's
// `linear_kernel` over one projection, always writing the fp32 warp-order partial sums
// to Z (ZM = 1). When the fused epilogue is active (`norm_w` and `lin_cnt` given, block 128
// threads) the grid parallelizes its `ling_rot_out_add_rmsnorm_k` math across the 32 column
// blocks instead of serializing all of it onto one CTA: the last split CTA of each column
// block (`col_blk = blockIdx.x`, per-column self-resetting counter `lin_cnt[col_blk]`) finishes
// that block's rows and adds the residual in place (`hidden_out`), and the last column block to
// finish (grid-wide self-resetting counter `lin_cnt[32]`) runs the rmsnorm + prerot epilogue
// for every row. 224 of the 256 CTAs exit after touching only their own per-column counter;
// the counters live in a 512-byte region at the end of `prerot_ws` (zeroed at allocation,
// self-resetting so repeated launches reuse them). The linear phase itself is the plan's exact
// work with compile-time WK (bit-identical per element to the separate `rot_out_kernel` +
// `rmsnorm_k<true>`).
// MINCTA: the kernel's `__launch_bounds__` min-blocks/SM. The 1-pass 128-thread launch (WK = 4, NT = 1, H = 1: the
// KDA o_proj shape) defaults to MINCTA = 3, the exl3_linear.cu recipe: ptxas then fits it in 135-168 registers with
// no spill (2 blocks/SM on its own lands at 185 registers here) so 12 warps/SM pull the weight stream instead of 8,
// and a 128-CTA launch (sk 4 / wk 4) fills one GB10 wave. REXL3_LING_O_MINCTA=0 keeps MINCTA = 1 for A/B.
template <int K2, int CB, int WK, int NT, int H, int MINCTA = 1, bool SHUF = false, bool STAGE = false,
          bool LOW8 = false, bool PREF2 = false>
__global__ void __launch_bounds__(WK * 32, MINCTA) ling_single_linear_kernel(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T, long long stride_k, long long stride_nb, const half* __restrict__ svh,
    void* __restrict__ y, int y_dtype, int n,
    uint16_t* __restrict__ hidden_out,
    float* __restrict__ Z, int M, int K, int SK, int ZM,
    const uint16_t* __restrict__ hidden, const float* __restrict__ norm_w,
    int dim, float eps,
    const half* __restrict__ suh_p0, const half* __restrict__ suh_p1, const half* __restrict__ suh_p2,
    half* __restrict__ xh_p0, half* __restrict__ xh_p1, half* __restrict__ xh_p2,
    int* __restrict__ lin_cnt) {
    constexpr int RC = (8 / H) * 16;
    extern __shared__ __align__(16) float red[];
    const int RH = min(M, 8);
    const int colg = blockIdx.x * 128;
    run_linear_cta<K2, CB, NT, H, WK, SHUF, 1, STAGE, LOW8, PREF2>(xh, T, stride_k, stride_nb, svh, y, y_dtype, n, colg,
                            Z, M, K, SK, ZM, red, red + WK * RH * RC, RH);

    if (norm_w != nullptr && lin_cnt != nullptr && blockDim.x == WK * 32) {
        __syncthreads();
        __threadfence();
        __shared__ int s_last;
        const int col_blk = blockIdx.x;
        if (threadIdx.x == 0) {
            const int prev_s = atomicAdd(&lin_cnt[col_blk], 1);
            if (prev_s == (int)gridDim.y - 1) {
                lin_cnt[col_blk] = 0;
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        __syncthreads();
        if (!s_last) return;

        // Step A + B1: this column block's rot_out finish + residual add, all rows in parallel across
        // the 32 column-block CTAs (4 warps each). No shared memory needed (no cross-warp exchange).
        ling_single_fused_column_block(Z, svh, hidden, hidden_out, n, SK, M, col_blk,
                                       threadIdx.x >> 5, WK, threadIdx.x & 31);

        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            const int prev_c = atomicAdd(&lin_cnt[32], 1);
            if (prev_c == (int)gridDim.x - 1) {
                lin_cnt[32] = 0;
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        // Step B2 + Step C: the last column block runs the row-wise rmsnorm over the complete
        // `hidden_out` (already in global L2) and the next sub-layer's input rotation. The epilogue's
        // s_buf (8,192 B) + sm (32 B) overlay the dynamic `red` region (the linear phase is finished and
        // the leading __syncthreads has drained it), so the kernel has only 4 B of static shared
        // memory: total dynamic smem is max(linear red, 8,224 B) and 5 CTAs/SM fit the 100 KiB carveout.
        // `red` is 16-byte aligned and `s_buf` is at offset 0 (uint4/uint2 views stay aligned).
        uint16_t* s_buf = reinterpret_cast<uint16_t*>(red);
        float* sm = red + 2048;
        for (int row = 0; row < M; ++row) {
            ling_single_fused_rmsnorm_row<WK>(hidden_out, norm_w, (uint16_t*)y, s_buf,
                                               dim, eps, row,
                                               suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, sm);
            __syncthreads();
        }
    }
}

// The split-only single-projection kernel (REXL3_LING_SINGLE_SPLIT_SLIM): the SK > 1 launches of
// `ling_single_linear_kernel` never run its fused epilogue (every split CTA only writes its Z[split] partial; the
// epilogue is the last-split-CTA handshake in `ling_single_linear_kernel`), so this kernel runs the SAME linear
// sweep — the same `run_linear_cta` template arguments (WK/NT/H/SHUF/LOW8/PREF2) and the same RH = min(M, 8)
// reduction — with SPLIT_ONLY = true (the SK == 1 finish is compiled out) and none of the twelve epilogue
// arguments. The Z partials are bit-identical per element: an H = 2 sweep covers disjoint 64-column halves with
// the same k-tile partition, the same decode and the same per-column mma order as H = 1, and LOW8 only drops the
// accumulator rows above 7 (never stored for M <= 8). Dropping the epilogue alone leaves the H = 1 sweep at
// 165-166 registers; the occupancy gain comes from the two-half sweep (JN = 4: half the accumulators and half the
// step registers) plus LOW8, which ptxas fits in 91-92 registers (STACK: 0) -> 5 CTAs/SM for M <= 8 and
// 107-109 registers -> 4 CTAs/SM for M 9..16. The Z row stride is N = n = gridDim.x * 128 (grid.x is n / 128),
// so `n` needs no argument. `red` is the only shared memory (the exact-M reduction buffer
// `WK * min(M, 8) * RC` floats; no epilogue s_buf, no stage buffer).
//
// The same kernel serves the NT = 2 window (m = 17..32, fragment-order xh): the k sweep, the per-half flush and
// the Z[split] store are the generic run_linear_cta NT >= 2 path (FRAG = true), with the full accumulators
// (LOW8 requires NT == 1) on the H = 2 sweep. The Z partials keep the exact k-tile partition, decode and
// warp-order reduction per column half, so every Z bit is the full kernel's at the same plan.
template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool K2_IS_8, bool LOW8 = false, bool PREF2 = false>
__global__ void __launch_bounds__(WK * 32, MINCTA) ling_single_split_linear_kernel(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T, long long stride_k, long long stride_nb,
    float* __restrict__ Z, int M, int K, int SK, int ZM) {
    constexpr int RC = (8 / H) * 16;
    extern __shared__ __align__(16) float red[];
    const int RH = min(M, 8);
    const int N = (int)gridDim.x * 128;
    const int colg = blockIdx.x * 128;
    run_linear_cta<K2, CB, NT, H, WK, K2_IS_8, 1, false, LOW8, PREF2, true>(
        xh, T, stride_k, stride_nb, nullptr, nullptr, 0, N, colg, Z, M, K, SK, ZM, red, nullptr, RH);
}

// Slim zero-epilogue SK == 1 single-projection kernel (REXL3_LING_LMHEAD_5CTA): `ling_single_linear_kernel`
// carries its fused `rot_out + add_rmsnorm + prerot` epilogue code and twelve pointer arguments (~60 registers)
// even on the SK == 1 launches that never execute it (lin_cnt == nullptr, norm_w == nullptr: the trunk lm_head
// and the MLA q_b). This kernel runs the SAME linear sweep — the same run_linear_cta template arguments and the
// same `red` / `stage` layout as the H = 2 SK == 1 launch (WK = 4, LOW8 for M <= 8, PREF2 for K2 <= 12) — with
// the finish (fwht128 + svh + store4 to y) and none of the epilogue arguments. ptxas fits it in <= 96 registers
// with STACK: 0, so the 1,228-CTA lm_head launch runs 5 CTAs/SM (20 warps/SM) instead of 4 (r = 111). Every
// output bit is the full kernel's (same k order, decode, warp-order sum and finish).
template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool LOW8, bool PREF2>
__global__ void __launch_bounds__(WK * 32, MINCTA) ling_single_nosplit_linear_kernel(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T, long long stride_k, long long stride_nb, const half* __restrict__ svh,
    void* __restrict__ y, int y_dtype, int N, int M, int K) {
    constexpr int RC = (8 / H) * 16;
    extern __shared__ __align__(16) float red[];
    const int RH = min(M, 8);
    const int colg = blockIdx.x * 128;
    run_linear_cta<K2, CB, NT, H, WK, SHUF, 1, false, LOW8, PREF2, false>(
        xh, T, stride_k, stride_nb, svh, y, y_dtype, N, colg, nullptr, M, K, 1, 0, red, red + WK * RH * RC, RH);
}

struct SingleArgs {
    const half* xh;
    const uint32_t* T; long long stride_k, stride_nb; const half* svh; void* y; int y_dtype; int n;
    uint16_t* hidden_out;
    float* Z;
    int M, K, SK, wk, zm;
    bool pdl;
    const uint16_t* hidden;
    const float* norm_w;
    int dim; float eps;
    const half* suh_p0, *suh_p1, *suh_p2;
    half* xh_p0, *xh_p1, *xh_p2;
    int* lin_cnt;
};

template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool STAGE, bool LOW8, bool PREF2>
void launch_single_kx(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    launch_hi_k(a.pdl, ling_single_linear_kernel<K2, CB, WK, NT, H, MINCTA, SHUF, STAGE, LOW8, PREF2>, grid, dim3(WK * 32), smem, st,
                a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.y, a.y_dtype, a.n, a.hidden_out,
                a.Z, a.M, a.K, a.SK, a.zm,
                a.hidden, a.norm_w, a.dim, a.eps,
                a.suh_p0, a.suh_p1, a.suh_p2, a.xh_p0, a.xh_p1, a.xh_p2, a.lin_cnt);
}

// The single launch: REXL3_LING_SINGLE_PREF2 (default ON; "0" = rollback) selects the 2-step trellis prefetch
// pipeline of the single linear kernel's k-loop (STAGE launches keep the single instantiation, and run_linear_cta
// only takes the 2-step path when SR <= 4).
template <int K2, int CB, int WK, int NT, int H, int MINCTA = 1, bool SHUF = false, bool STAGE = false,
          bool LOW8 = false>
void launch_single_k(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    if constexpr (!STAGE && K2 <= 12) {
        if (ling_single_pref2()) {
            launch_single_kx<K2, CB, WK, NT, H, MINCTA, SHUF, STAGE, LOW8, true>(a, grid, smem, st);
            return;
        }
    }
    launch_single_kx<K2, CB, WK, NT, H, MINCTA, SHUF, STAGE, LOW8, false>(a, grid, smem, st);
}

// The split-only single-kernel launchers (REXL3_LING_SINGLE_SPLIT_SLIM): same two PREF2 instantiations as
// launch_single_k (PREF2 only for K2 <= 12), and the kernel takes only the linear-phase arguments.
template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool LOW8, bool PREF2>
void launch_split_kx(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    launch_hi_k(a.pdl, ling_single_split_linear_kernel<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, PREF2>,
                grid, dim3(WK * 32), smem, st,
                a.xh, a.T, a.stride_k, a.stride_nb, a.Z, a.M, a.K, a.SK, a.zm);
}

template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool LOW8>
void launch_split_k(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    if constexpr (K2 <= 12) {
        if (ling_single_pref2()) {
            launch_split_kx<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, true>(a, grid, smem, st);
            return;
        }
    }
    launch_split_kx<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, false>(a, grid, smem, st);
}

// The slim zero-epilogue SK == 1 launchers (REXL3_LING_LMHEAD_5CTA): the kernel takes only the linear-phase
// arguments (xh, trellis, svh, y, y_dtype, N, M, K), and PREF2 is selected for K2 <= 12 (K2 = 16 has no
// prefetched step path: run_linear_cta's PF is K2 <= 12, so it always instantiates PREF2 = false).
template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool LOW8, bool PREF2>
void launch_nosplit_kx(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    launch_hi_k(a.pdl, ling_single_nosplit_linear_kernel<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, PREF2>,
                grid, dim3(WK * 32), smem, st,
                a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.y, a.y_dtype, a.n, a.M, a.K);
}

template <int K2, int CB, int WK, int NT, int H, int MINCTA, bool SHUF, bool LOW8>
void launch_nosplit_k(const SingleArgs& a, const dim3& grid, size_t smem, cudaStream_t st) {
    if constexpr (K2 <= 12) {
        if (ling_single_pref2()) {
            launch_nosplit_kx<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, true>(a, grid, smem, st);
            return;
        }
    }
    launch_nosplit_kx<K2, CB, WK, NT, H, MINCTA, SHUF, LOW8, false>(a, grid, smem, st);
}

template <int K2, int CB, int NT, int H>
void launch_single_nt(const SingleArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    constexpr int RC = (8 / H) * 16;
    // The fused epilogue's s_buf (8,192 B) + sm (32 B) overlay the dynamic `red` region, so the epilogue
    // needs 8,224 B of dynamic smem and no static shared memory (see ling_single_linear_kernel).
    constexpr size_t kEpiSmem = 8192 + 32;
    const bool hi_occ = ling_proj_hi_occ();
    // Rollback keeps the pre-change per-CTA shared total by padding the removed 8,208 B of static s_buf back
    // into the dynamic request (occupancy and carveout then match HEAD exactly).
    const size_t epiPad = hi_occ ? 0 : 8208;
    auto adj = [&](size_t linear) -> size_t {
        return hi_occ ? (linear < kEpiSmem ? kEpiSmem : linear) : linear + epiPad;
    };
    // Exact-M stage sizing for H = 2 (hi_occ only): one group holds `min(16 * NT, M)` rows.
    const int stage_rows = (hi_occ && 16 * NT > a.M) ? a.M : 16 * NT;
    const size_t redb0 = (size_t)a.wk * rh * RC * sizeof(float);
    const size_t smem = adj(redb0);
    if constexpr ((NT == 1 || NT == 2) && H == 1 && K2 <= 16) {
        if (a.SK > 1 && a.wk == 4 && a.lin_cnt == nullptr && ling_single_split_slim() && a.M <= 16 * NT) {
            // REXL3_LING_SINGLE_SPLIT_SLIM (default ON; "0" = rollback): the SK > 1 launches (KDA o_proj,
            // dense down_proj 32 x 8 grids) write only the Z[split] partials, so run the slim zero-epilogue
            // `ling_single_split_linear_kernel` (same linear sweep, identical Z bits). The two-half sweep
            // (H = 2, JN = 4, `red` = WK * RH * 64 floats = 8,192 B at RH = 8) is what lets the split launches
            // reach the higher occupancy without spilling: the accumulators and the step buffers halve, so
            // ptxas fits `__launch_bounds__(128, 5)` with LOW8 at 91-92 registers, STACK: 0 (M <= 8, 5 CTAs/SM,
            // 5 x 8,192 B = 40 KiB shared) and `__launch_bounds__(128, 4)` with the full accumulators at
            // 107-109 registers, STACK: 0 (M 9..16, 4 CTAs/SM). The H = 1 sweep of the same slim kernel needs
            // 160-168 registers (3 CTAs/SM, no gain) and spills at MINCTA = 5. Dynamic smem is only the
            // exact-M `red` reduction buffer (no epilogue s_buf floor, no stage buffer).
            // NT = 2 (m = 17..32, fragment-order xh): LOW8 requires NT == 1, so the full accumulators run the
            // same H = 2 sweep at `__launch_bounds__(128, 3)` -> 3 CTAs/SM with STACK: 0.
            constexpr bool SHUF = (K2 == 8);
            constexpr int RC2 = (8 / 2) * 16;                    // H = 2: 64 columns a sweep
            const size_t sm = (size_t)a.wk * rh * RC2 * sizeof(float);
            if constexpr (NT == 1) {
                if (a.M <= 8) {
                    launch_split_k<K2, CB, 4, NT, 2, 5, SHUF, true>(a, grid, sm, st);
                } else {
                    launch_split_k<K2, CB, 4, NT, 2, 4, SHUF, false>(a, grid, sm, st);
                }
            } else {
                launch_split_k<K2, CB, 4, NT, 2, 3, SHUF, false>(a, grid, sm, st);
            }
            return;
        }
    }
    if constexpr (NT == 1 && H == 1 && K2 <= 16) {
        if (ling_lmhead_h1_slim() && a.SK == 1 && a.lin_cnt == nullptr && a.norm_w == nullptr &&
            a.M <= 8 && (a.wk == 4 || a.wk == 8)) {
            // REXL3_LING_LMHEAD_H1_SLIM (default ON; "0" = rollback): the SK == 1 decode launches that never run
            // ling_single_linear_kernel's fused epilogue (lin_cnt == nullptr, norm_w == nullptr: the trunk lm_head
            // and MLA q_b) run the slim zero-epilogue `ling_single_nosplit_linear_kernel` on the H = 1 single xh
            // sweep (WK = 4, NT = 1) with LOW8 (AC = 2) and `__launch_bounds__(128, 4)`: REG <= 112, STACK: 0 ->
            // 4 CTAs/SM, half the accumulator registers, zero epilogue code and a single xh pass (unlike the H = 2
            // launch that lost +112 us/call). Bit-identical to the H = 1 default (same k order, decode, warp-order
            // sum; LOW8 keeps the low 8 mma rows). `red` = 4 * rh * 128 floats = 16,384 B at rh = 8 (no stage).
            const size_t sm = (size_t)4 * rh * 128 * sizeof(float);
            launch_nosplit_k<K2, CB, 4, NT, 1, 4, (K2 == 8), true>(a, grid, sm, st);
            return;
        }
        if (ling_lmhead_5cta() && ling_proj_h2() && a.SK == 1 && a.lin_cnt == nullptr &&
            a.norm_w == nullptr && a.M <= 8 && (a.wk == 4 || a.wk == 8)) {
            // REXL3_LING_LMHEAD_5CTA (default ON; "0" = rollback): the SK == 1 decode launches that never run
            // ling_single_linear_kernel's fused epilogue (lin_cnt == nullptr, norm_w == nullptr: the trunk
            // lm_head through gb_ling_exl3_linear_prerot and the MLA q_b through gb_ling_rmsnorm_linear_bf16 /
            // gb_ling_mla_qkv_qb_fused) run the slim zero-epilogue `ling_single_nosplit_linear_kernel`: the same
            // H = 2, WK = 4, LOW8, PREF2 sweep as the SK == 1 H = 2 launch below (so every output bit is
            // unchanged), at `__launch_bounds__(128, 5)`: <= 96 registers, STACK: 0 -> 5 CTAs/SM instead of 4
            // (r = 111). plan_for gives wk = 8 for the wide lm_head / q_b shapes, and the SK == 1 H = 2 path
            // already launches the 128-thread WK = 4 sweep for every a.wk (no reduction-order change).
            constexpr int RC2 = (8 / 2) * 16;
            const size_t sm = (size_t)4 * rh * RC2 * sizeof(float) + (size_t)stage_rows * 128 * sizeof(float);
            launch_nosplit_k<K2, CB, 4, NT, 2, 5, (K2 == 8), true>(a, grid, sm, st);
            return;
        }
    }
    if constexpr (NT == 1 && H == 1) {
        const bool h2_sk1 = ling_proj_h2() && a.SK == 1;
        // REXL3_LING_SINGLE_H2_SK8: the split-K plans (kda.o / dense down_proj 32 x 8 grids) also run H = 2,
        // WK = 4 when the grid is wide enough to benefit; "0" rollback keeps them on the H = 1 sweep.
        const bool h2_sk8 = ling_proj_h2() && ling_single_h2_sk8() && a.SK >= 8 && (a.n / 256) * a.SK >= 96 &&
                            a.M <= 16;
        if (h2_sk1 || h2_sk8) {
            // SK == 1 only for the original gate: split-K plans previously kept H = 1 because the two-half
            // launch doubled xh reads; with SK >= 8 the H = 2 launch halves the accumulator registers so ptxas
            // fits 4 CTAs/SM (LOW8 for M <= 8) / 3 CTAs/SM (M 9..16), and the 32 x 8 = 256-CTA grid runs its
            // waves at 4 CTAs/SM instead of the 1-CTA/SM cliff.
            // H = 2 (JN = 4), WK = 4, 128 threads, `__launch_bounds__(128, 4)` with LOW8 for M <= 8 and
            // `__launch_bounds__(128, 3)` (all four accumulators) for M 9..16. `red` holds 4 * RH * 64 floats and
            // is followed by the 16 * NT * 128-float `stage` only when the kernel finishes in stage (SK == 1 and
            // not ZM; the single-projection callers otherwise write the Z partials in place).
            constexpr int RC2 = (8 / 2) * 16;
            const size_t stg2 = (a.SK == 1 && !a.zm) ? (size_t)stage_rows * 128 * sizeof(float) : 0;
            const size_t sm2a = (size_t)4 * rh * RC2 * sizeof(float) + stg2;
            const size_t sm2 = adj(sm2a);
            if (a.M <= 8) {
                launch_single_k<K2, CB, 4, NT, 2, 4, (K2 == 8), false, true>(a, grid, sm2, st);
            } else {
                launch_single_k<K2, CB, 4, NT, 2, 3, (K2 == 8), false, false>(a, grid, sm2, st);
            }
            return;
        }
    }
    if constexpr (NT == 1 && H == 1 && K2 <= 12) {
        if (a.SK >= 4 && a.M <= 8 && ling_single_low8()) {
            // REXL3_LING_SINGLE_LOW8: keep the single-pass H = 1 sweep (no doubled xh reads) but keep only the low 8
            // accumulator rows (LOW8, AC = 2: the persistent accumulators drop 64 -> 32 floats), so ptxas fits <= 128
            // registers with STACK: 0 and the split-K launches (SK >= 4: kda.o / dense_mlp.down 32 x 8) run at
            // 2 CTAs/SM (WK = 8, `__launch_bounds__(256, 2)`) or 4 CTAs/SM (WK = 4, `__launch_bounds__(128, 4)`)
            // instead of the 162..166-register 1-CTA/SM cliff. Bit-identical per element.
            if (a.wk == 8) {
                launch_single_k<K2, CB, 8, NT, H, 2, (K2 == 8), false, true>(a, grid, smem, st);
            } else if (ling_single_halfk_4cta()) {
                // Zero-spill 4-CTA/SM pair: staged shared-memory ("half-K") step + LOW8 (REG 114, STACK 0).
                const size_t stg = (size_t)a.wk * 2 * (size_t)staged_words<K2, 8>() * sizeof(uint32_t);
                const size_t sm = adj(redb0 > stg ? redb0 : stg);
                launch_single_k<K2, CB, 4, NT, H, 4, (K2 == 8), true, true>(a, grid, sm, st);
            } else {
                // Rollback (REXL3_LING_SINGLE_HALFK_4CTA=0): non-staged MINCTA = 3 full-accumulator launch (STACK 0).
                launch_single_k<K2, CB, 4, NT, H, 3, (K2 == 8), false, false>(a, grid, smem, st);
            }
            return;
        }
    }
    if constexpr (NT == 1 && H == 1 && K2 <= 12) {
        if (a.M <= 8 && ling_proj_opt()) {
            // REXL3_LING_PROJ_OPT: staged shared-memory step + 128-register launch bounds (WK = 4: 4 blocks/SM,
            // WK = 8: 2 blocks/SM). The stage buffers alias the linear phase's `red` region (unused until the
            // reduction after the k sweep), so the only change in dynamic shared memory is a floor of WK * 2 * step.
            const size_t redb = redb0;
            const size_t stg = (size_t)a.wk * 2 * (size_t)staged_words<K2, 8>() * sizeof(uint32_t);
            const size_t sma = redb > stg ? redb : stg;
            const size_t sm = adj(sma);
            if (a.wk == 8) {
                launch_single_k<K2, CB, 8, NT, H, 2, (K2 == 8), true, true>(a, grid, sm, st);
            } else {
                launch_single_k<K2, CB, 4, NT, H, 4, (K2 == 8), true, true>(a, grid, sm, st);
            }
            return;
        }
    }
    if constexpr (NT == 1 && H == 1 && K2 <= 16) {
        if (ling_proj_hi_occ() && a.wk == 4 && a.M <= 16) {
            // REXL3_LING_PROJ_HI_OCC: the single-pass 128-thread sweep on the 100 KiB carveout.
            // REXL3_LING_SINGLE_HALFK_4CTA (default ON; "0" = rollback):
            //  * M <= 8: the staged shared-memory ("half-K") step path (STAGE, K2 <= 12: cp.async.16 stages the
            //    trellis step in `red` so the step registers halve) + LOW8 (AC = 2) + `__launch_bounds__(128, 4)`
            //    -> REG 114, STACK 0, 4 CTAs/SM (replaces the spilled MINCTA = 5 non-staged launch, STACK 128).
            //    K2 > 12 (8-bit lm_head) has no staged path (STAGE requires K2 <= 12) and uses the M 9..16 launch.
            //  * M 9..16: the non-staged full-accumulator `__launch_bounds__(128, 3)` launch -> REG 162, STACK 0,
            //    3 CTAs/SM (replaces the spilled MINCTA = 4 non-staged launch, STACK 88).
            //  * "0" rollback: the same non-staged MINCTA = 3 launch (STACK 0), keeping the MaxShared carveout.
            if (ling_single_halfk_4cta() && a.M <= 8) {
                if constexpr (K2 <= 12) {
                    const size_t stg = (size_t)a.wk * 2 * (size_t)staged_words<K2, 8>() * sizeof(uint32_t);
                    const size_t sm = adj(redb0 > stg ? redb0 : stg);
                    launch_single_k<K2, CB, 4, NT, H, 4, (K2 == 8), true, true>(a, grid, sm, st);
                    return;
                }
            }
            launch_single_k<K2, CB, 4, NT, H, 3, (K2 == 8), false, false>(a, grid, smem, st);
            return;
        }
    }
    if (a.wk == 8) {
        launch_single_k<K2, CB, 8, NT, H, 1>(a, grid, smem, st);
    } else {
        // 1-pass 128-thread launch: three blocks/SM (the exl3_linear.cu recipe) unless REXL3_LING_O_MINCTA=0.
        if constexpr (NT == 1 && H == 1) {
            if (ling_o_mincta()) {
                launch_single_k<K2, CB, 4, NT, H, 3>(a, grid, smem, st);
            } else {
                launch_single_k<K2, CB, 4, NT, H, 1>(a, grid, smem, st);
            }
        } else {
            launch_single_k<K2, CB, 4, NT, H, 1>(a, grid, smem, st);
        }
    }
}

template <int K2, int CB>
int launch_single(const SingleArgs& a, cudaStream_t st) {
    const dim3 grid((unsigned)(a.n / 128), (unsigned)a.SK);
    const int rh = a.M < 8 ? a.M : 8;
    switch (group_tiles(a.M)) {
        case 4: launch_single_nt<K2, CB, 4, sweeps_of<K2, CB>(4)>(a, grid, rh, st); break;
        case 3: launch_single_nt<K2, CB, 3, sweeps_of<K2, CB>(3)>(a, grid, rh, st); break;
        case 2: launch_single_nt<K2, CB, 2, sweeps_of<K2, CB>(2)>(a, grid, rh, st); break;
        default: launch_single_nt<K2, CB, 1, sweeps_of<K2, CB>(1)>(a, grid, rh, st); break;
    }
    return GB_CHECK_LAUNCH();
}

int dispatch_single(int k2, int cb, const SingleArgs& a, cudaStream_t st) {
#define GB_SINGLE(K2_, CB_) if (k2 == K2_ && cb == CB_) return launch_single<K2_, CB_>(a, st);
    GB_SINGLE(16, 2)   // Ling-3.2 lm_head at 8 bits
    GB_SINGLE(12, 2)
    GB_SINGLE(10, 2)
    GB_SINGLE(7, 2)
#undef GB_SINGLE
    return (int)cudaErrorInvalidValue;
}

// The Ling-3.1 MoE router GEMV (`gb_ling_bf16_linear_f32`): y [rows, n] fp32 =
// x [rows, k] bf16 @ w [n, k]^T bf16, one warp per output column (16 warps per CTA,
// 32 CTAs = 512 columns = a single wave on GB10's 48 SMs). Per (row, column) the
// FMA chain and the warp reduction are exactly `gb_mlag_bf16_linear_f32_kernel`'s
// (same k order, same lane stride, same `warp_reduce_sum5`, fp32 store), so every
// logit's bits are unchanged; only the weight rows are loaded once per column across
// the rows of a chunk (rows <= 8 per chunk, any row count).
__device__ __forceinline__ float ling_fma8_bf16(float acc, const uint4 xu, const uint4 wu) {
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 xc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
    const float2 xd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
    const float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    const float2 wc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    const float2 wd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    acc = __fmaf_rn(xa.x, wa.x, acc);
    acc = __fmaf_rn(xa.y, wa.y, acc);
    acc = __fmaf_rn(xb.x, wb.x, acc);
    acc = __fmaf_rn(xb.y, wb.y, acc);
    acc = __fmaf_rn(xc.x, wc.x, acc);
    acc = __fmaf_rn(xc.y, wc.y, acc);
    acc = __fmaf_rn(xd.x, wd.x, acc);
    acc = __fmaf_rn(xd.y, wd.y, acc);
    return acc;
}

__device__ __forceinline__ float ling_warp_reduce_sum5(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

template <int ROWS>
__global__ void __launch_bounds__(512) ling_bf16_linear_f32_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y, int rows, int k, int n) {
    const int j = blockIdx.x * 16 + (threadIdx.x >> 5);
    if (j >= n) return;
    const int lane = threadIdx.x & 31;
    const int k8 = k >> 3;
    const int chunks = (rows + ROWS - 1) / ROWS;
    for (int ch = 0; ch < chunks; ++ch) {
        const int r0 = ch * ROWS;
        const int nr = min(ROWS, rows - r0);
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        for (int c8 = lane; c8 < k8; c8 += 32) {
            const uint4 wu = *reinterpret_cast<const uint4*>(w + (int64_t)j * k + c8 * 8);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (r >= nr) break;
                const uint4 xu = *reinterpret_cast<const uint4*>(x + (int64_t)(r0 + r) * k + c8 * 8);
                acc[r] = ling_fma8_bf16(acc[r], xu, wu);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= nr) break;
            const float v = ling_warp_reduce_sum5(acc[r]);
            if (lane == 0) y[(int64_t)(r0 + r) * n + j] = v;
        }
    }
}

// One launch replacing glue.cu's rmsnorm_k<false> (in place on x) + exl3_linear.cu's rot_in for a Ling MLA
// q_a -> q_b step: row r of x (bf16 [rows][k], k == dim <= 1536) is normalised in place with the exact
// rmsnorm_k<false> math (explicit RN ops: this TU compiles without --fmad=false), staged into shared memory,
// and the first 128 threads rotate each 128-column block of the normalised row with the exact rot_in_kernel
// math (suh fp16 scaling, the 128-point Walsh-Hadamard butterfly in the same fixed order, HAD_SCALE, fp16
// stores) into xh (fp16 [rows][k]). The rotation's shared s_had is reused across the k/128 blocks with a
// barrier between the stages (the butterfly order per output equals fwht128's: distances 1, 2, 4, ..., 64).
__global__ void __launch_bounds__(256) ling_rmsnorm_rot_in_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y, const half* __restrict__ suh, half* __restrict__ xh,
    int dim, int K, float eps) {
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 s_qa[1536];
    __shared__ float s_had[128];
    __shared__ float sm[8];
    const int r = blockIdx.x;
    const size_t base = (size_t)r * dim;
    const int nvec = dim / 8;
    float ss = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8];
        lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
    }
    ss = lpf_block_sum<256>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
        const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(y + base + (size_t)v * 8) = pk;
        *(uint4*)(s_qa + v * 8) = pk;
    }
    __syncthreads();
    const int tid = threadIdx.x;
    for (int nb = 0; nb < K / 128; ++nb) {
        if (tid < 128)
            s_had[tid] = lpf_bf2f(__bfloat16_as_ushort(s_qa[nb * 128 + tid])) * __half2float(suh[nb * 128 + tid]);
        __syncthreads();
        for (int d = 1; d < 128; d <<= 1) {
            const float o = tid < 128 ? s_had[tid ^ d] : 0.0f;
            __syncthreads();
            if (tid < 128) s_had[tid] = (tid & d) ? o - s_had[tid] : s_had[tid] + o;
            __syncthreads();
        }
        if (tid < 128) xh[(size_t)r * K + nb * 128 + tid] = __float2half_rn(s_had[tid] * HAD_SCALE);
        __syncthreads();
    }
}

// The MLA q_a/kv_a pair's split-K finishes plus the q_b input norm and rotation in ONE launch: CTA row r of
// grid (m, 1) (256 threads) reduces both projections' fp32 split partials of its row in exact rot_out_kernel
// order (Z1 -> y1 bf16; Z0 -> shared s_qa rounded to bf16), normalises s_qa with qa_w using the exact
// rmsnorm_k<false> math (writing the normalised bf16 to y0 AND back into s_qa), then rotates s_qa with qb_suh
// into qb_xh using the exact ling_rmsnorm_rot_in_kernel rotation math (the shared s_had butterfly, HAD_SCALE,
// fp16 stores). Bit-identical per element to the two separate `gb_exl3_rotate_out_sk` launches + the
// `ling_rmsnorm_rot_in_kernel` launch (so to the separate launches they replace).
__global__ void __launch_bounds__(256) ling_mla_rot_out_qnorm_qb_rot_in_kernel(
    const float* __restrict__ Z0, const float* __restrict__ Z1,
    const half* __restrict__ svh0, const half* __restrict__ svh1,
    __nv_bfloat16* __restrict__ y0, __nv_bfloat16* __restrict__ y1,
    const float* __restrict__ qa_w, const half* __restrict__ qb_suh, half* __restrict__ qb_xh,
    int m, int n0, int n1, int sk, float eps) {
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 s_qa[1536];
    __shared__ float s_had[128];
    __shared__ float sm[8];
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    // Step A1: Z1 [sk][m][n1] -> y1, exact rot_out_kernel order (one warp per 128-column block).
    if (warp < n1 / 128) {
        const int blk = warp, col = blk * 128 + 4 * lane;
        const size_t at = (size_t)row * n1 + col;
        float4 s = __ldcg(reinterpret_cast<const float4*>(Z1 + at));
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldcg(reinterpret_cast<const float4*>(Z1 + (size_t)(q0 + d) * m * n1 + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
        }
        pdl_trigger();
        float v[4] = {s.x, s.y, s.z, s.w};
        finish(v, lane, svh1, nullptr, col);
        store4(y1, BF16, at, v);
    }

    // Step A2: Z0 [sk][m][n0] -> s_qa (rounded bf16), the same finish; the 128-column blocks are spread over
    // the 8 warps so a row's whole Z0 strip is reduced by this CTA.
    for (int blk = warp; blk < n0 / 128; blk += 8) {
        const int col = blk * 128 + 4 * lane;
        const size_t at = (size_t)row * n0 + col;
        float4 s = __ldcg(reinterpret_cast<const float4*>(Z0 + at));
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldcg(reinterpret_cast<const float4*>(Z0 + (size_t)(q0 + d) * m * n0 + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
        }
        pdl_trigger();
        float v[4] = {s.x, s.y, s.z, s.w};
        finish(v, lane, svh0, nullptr, col);
        const uint2 u = {lpf_pack2(v[0], v[1]), lpf_pack2(v[2], v[3])};
        *(uint2*)(s_qa + col) = u;
    }
    __syncthreads();

    // Step B: the exact ling_rmsnorm_rot_in_kernel step-1 body (explicit RN ops, lpf_block_sum) over s_qa,
    // writing the normalised bf16 to y0 AND back into s_qa.
    {
        const size_t base = (size_t)row * n0;
        const int nvec = n0 / 8;
        float ss = 0.0f;
        for (int v = threadIdx.x; v < nvec; v += 256) {
            float f[8];
            lpf_unpack8(*(const uint4*)(s_qa + v * 8), f);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
        }
        ss = lpf_block_sum<256>(ss, sm);
        const float inv = 1.0f / sqrtf(ss / (float)n0 + eps);
        for (int v = threadIdx.x; v < nvec; v += 256) {
            float f[8], o[8];
            lpf_unpack8(*(const uint4*)(s_qa + v * 8), f);
            const float4 w0 = *(const float4*)(qa_w + (size_t)v * 8), w1 = *(const float4*)(qa_w + (size_t)v * 8 + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
            const uint4 pk = lpf_pack8(o);
            *(uint4*)(y0 + base + (size_t)v * 8) = pk;
            *(uint4*)(s_qa + v * 8) = pk;
        }
    }
    __syncthreads();

    // Step C: the exact ling_rmsnorm_rot_in_kernel step-2 rotation of s_qa with qb_suh into qb_xh.
    {
        const int tid = threadIdx.x;
        for (int nb = 0; nb < n0 / 128; ++nb) {
            if (tid < 128)
                s_had[tid] = lpf_bf2f(__bfloat16_as_ushort(s_qa[nb * 128 + tid])) * __half2float(__ldg(qb_suh + nb * 128 + tid));
            __syncthreads();
            for (int d = 1; d < 128; d <<= 1) {
                const float o = tid < 128 ? s_had[tid ^ d] : 0.0f;
                __syncthreads();
                if (tid < 128) s_had[tid] = (tid & d) ? o - s_had[tid] : s_had[tid] + o;
                __syncthreads();
            }
            if (tid < 128) qb_xh[(size_t)row * n0 + nb * 128 + tid] = __float2half_rn(s_had[tid] * HAD_SCALE);
            __syncthreads();
        }
    }
}


// SwiGLU fused into the input rotation of `gb_ling_linear_add_rmsnorm`'s rot_in stage: each warp loads four
// g/u bf16 pairs, computes the exact `ew_vec_k<OpSwiglu>` element (silu_f(g) * u rounded to bf16; glue.cu
// compiles --fmad=false, so the op sequence is explicit RN intrinsics here), then runs the identical rot_in
// math (suh fp16 scaling, the 128-point Walsh-Hadamard butterfly, HAD_SCALE, fp16 stores) into xh. Each output
// element is the separate `glue::swiglu` + rot_in's, bit for bit.
// FRAG = false: grid and block are ling_rot_in_kernel's, plain [M, K] stores (windows of up to 16 rows).
// FRAG = true: grid and stores are ling_rot_in_frag_kernel's (M rounded up to 16 rows, padding rows repeat row
// M - 1, MMA fragment order), the layout the decode plan reads once a window spans two or more 16-row groups
// (group_tiles(m) >= 2). The per-element math is the same in both.
template <bool FRAG>
__global__ void __launch_bounds__(128) ling_silu_mul_rot_in_kernel(
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
    const half* __restrict__ suh, half* __restrict__ xh, int K, int M) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float s[4], v[4];
    load4(suh, F16, k, s);
    const size_t at = (size_t)(FRAG ? min(row, M - 1) : row) * K + k;
    const uint2 gu = *reinterpret_cast<const uint2*>(g + at);
    const uint2 uu = *reinterpret_cast<const uint2*>(u + at);
    const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
    const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
    const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
    const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
    const float sg0 = __fdiv_rn(ga.x, __fadd_rn(1.0f, expf(-ga.x)));
    const float sg1 = __fdiv_rn(ga.y, __fadd_rn(1.0f, expf(-ga.y)));
    const float sg2 = __fdiv_rn(gb.x, __fadd_rn(1.0f, expf(-gb.x)));
    const float sg3 = __fdiv_rn(gb.y, __fadd_rn(1.0f, expf(-gb.y)));
    v[0] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg0, ua.x)));
    v[1] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg1, ua.y)));
    v[2] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg2, ub.x)));
    v[3] = lpf_bf2f(lpf_f2bf(__fmul_rn(sg3, ub.y)));
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    if constexpr (!FRAG) {
        store4(xh, F16, at, v);
    } else {
        uint32_t* xf = reinterpret_cast<uint32_t*>(xh);
        const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        const int mt = row >> 4, gq = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            xf[(((size_t)mt * KT + kt) * 32 + gq * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
                *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}


// The SwiGLU clamp of ling_fmoe.cu (`limit > 0`): post-SiLU (Ling-3.2/VL) is min(silu(g), L) * clamp(u, -L, L);
// pre-SiLU (Ling-3.1/flat) clamps g before the activation: silu(min(g, L)) * clamp(u, -L, L). Explicit RN ops +
// the accurate expf keep glue.cu's --fmad=false swiglu bit for bit (limit <= 0 is exactly silu_f(g) * u).
__device__ __forceinline__ float ling_swiglu_clamp_elem(float g, float u, float limit, int post_silu) {
    float sl;
    if (post_silu) {
        sl = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        if (limit > 0.0f) {
            sl = fminf(sl, limit);
            u = fmaxf(-limit, fminf(u, limit));
        }
    } else {
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(u, limit));
        }
        sl = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    }
    return __fmul_rn(sl, u);
}

// Clamped `ling_silu_mul_rot_in_kernel`: identical rotation, with the shared expert's SwiGLU clamp applied to the
// g/u element before the bf16 rounding (`glue::swiglu` with `ling_fmoe.cu`'s limit math; `limit <= 0` is the
// unclamped element bit for bit). FRAG selects the layout exactly as the unclamped kernel.
template <bool FRAG>
__global__ void __launch_bounds__(128) ling_silu_mul_clamp_rot_in_kernel(
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
    const half* __restrict__ suh, half* __restrict__ xh, int K, int M, float swiglu_limit, int post_silu) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float s[4], v[4];
    load4(suh, F16, k, s);
    const size_t at = (size_t)(FRAG ? min(row, M - 1) : row) * K + k;
    const uint2 gu = *reinterpret_cast<const uint2*>(g + at);
    const uint2 uu = *reinterpret_cast<const uint2*>(u + at);
    const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
    const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
    const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
    const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
    v[0] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.x, ua.x, swiglu_limit, post_silu)));
    v[1] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.y, ua.y, swiglu_limit, post_silu)));
    v[2] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.x, ub.x, swiglu_limit, post_silu)));
    v[3] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.y, ub.y, swiglu_limit, post_silu)));
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    if constexpr (!FRAG) {
        store4(xh, F16, at, v);
    } else {
        uint32_t* xf = reinterpret_cast<uint32_t*>(xh);
        const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        const int mt = row >> 4, gq = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            xf[(((size_t)mt * KT + kt) * 32 + gq * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
                *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}

// Zero-split shared-expert down_proj decode kernel (k = 1280, n = dim = 4096, m <= 16, codebook 2):
//   * grid = 32 CTAs (one per 128-column output block), block = 256 (8 warps: 4 column groups x 2 K halves),
//     __launch_bounds__(256, 2);
//   * all 8 warps cooperatively stage SwiGLU_clamp(g, u) * suh -> had128 into 20 KiB of smem (the exact
//     `ling_silu_mul_clamp_rot_in_kernel<false>` math), so the separate rot_in launch and every dirty global
//     partial disappear;
//   * warp (kh, cg) owns 32 output columns (2 16-col tiles) over its K half (kh = 0: k-tiles 0..39, kh = 1:
//     40..79) with the m16n8k16 accumulator: M <= 8 (M16 = false) keeps the LOW8 accumulator (AC = 2, 8
//     persistent floats -> REG <= 63), M 9..16 (M16 = true) keeps all four accumulator floats (AC = 4, 16
//     floats -> REG <= 88) so all 16 rows are produced; STACK: 0 for both;
//   * the two K halves are summed in 8 KiB of smem, then one warp per row runs the exact fused epilogue math
//     (`ling_single_fused_column_block`: fwht128, HAD_SCALE * svh, bf16 round, residual add into hidden_out);
//     for M16 each warp handles rows w and w + 8;
//   * M16 overlays s_red on s_xh after the K sweep's __syncthreads, so dynamic smem is max(M * 2560, M * 1024)
//     = M * 2560 B (<= 40,960 B at M = 16, 2 CTAs/SM) instead of M * 3584 B; M16 = false keeps the original
//     tail layout and exact-M smem.
// Zero global ws partials, zero lin_cnt atomics, zero L2 writeback. Numerically the reference SK = 5 plan with
// a different fp32 split grouping (cos >= 0.999999).
template <int K2, int CB, bool M16>
__global__ void __launch_bounds__(256, 2) ling_shared_down_nosplit_kernel(
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
    const half* __restrict__ suh, const uint32_t* __restrict__ T, const half* __restrict__ svh,
    const uint16_t* __restrict__ hidden, uint16_t* __restrict__ hidden_out,
    int M, float swiglu_limit, int post_silu) {
    constexpr int KK = 1280;                 // k: swiglu/rotated input width
    constexpr int NN = 4096;                 // n: down output width
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr int KT = KK / 16;              // 80 k-tiles
    constexpr int KTH = KT / 2;              // 40 k-tiles a K half
    extern __shared__ __align__(16) unsigned char lsmem[];      // dynamic: M * 2560 B (M16) or M * 3584 B
    half* const s_xh = reinterpret_cast<half*>(lsmem);   // M * KK halves staged rotated input (M * 2560 B)
    // 16-byte aligned: M * KK * sizeof(half) is a multiple of 16 for every M. M16 overlays s_red on s_xh after
    // the K sweep (smem = M * 2560 B); M16 = false keeps the original tail layout.
    float* const s_red = reinterpret_cast<float*>(M16 ? lsmem : lsmem + (size_t)M * KK * sizeof(half));  // 2 * M * 128 floats (M * 1024 B)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, t4 = lane & 3;
    pdl_wait();
    // Stage SwiGLU_clamp(g, u) * suh -> had128 for every (row, 128-block) into s_xh (bit-identical to the
    // standalone `ling_silu_mul_clamp_rot_in_kernel<false>` launch).
    const int nblocks = M * (KK / 128);
    for (int b = warp; b < nblocks; b += 8) {
        const int r = b / (KK / 128), blk = b % (KK / 128);
        const int col = blk * 128 + 4 * lane;
        float s4[4], v[4];
        load4(suh, F16, col, s4);
        const size_t at = (size_t)r * KK + col;
        const uint2 gu = *reinterpret_cast<const uint2*>(g + at);
        const uint2 uu = *reinterpret_cast<const uint2*>(u + at);
        const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
        const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
        v[0] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.x, ua.x, swiglu_limit, post_silu)));
        v[1] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.y, ua.y, swiglu_limit, post_silu)));
        v[2] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.x, ub.x, swiglu_limit, post_silu)));
        v[3] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.y, ub.y, swiglu_limit, post_silu)));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s4[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(s_xh, F16, at, v);
    }
    __syncthreads();

    const int kh = warp >> 2;                 // 0 or 1: K half
    const int cg = warp & 3;                  // 0..3: 32-column group
    const int col_blk = blockIdx.x;           // 0..31
    const long long stride_k = (long long)(NN / 16) * TW;
    const int n0 = col_blk * 8 + 2 * cg;      // first 16-column n-tile
    const half* srow0 = s_xh + (size_t)min(gq, M - 1) * KK;
    const half* srow1 = s_xh + (size_t)min(gq + 8, M - 1) * KK;
    int lw, lo;
    lane_start<K2>(lane, lw, lo);
    constexpr int AC = M16 ? 4 : 2;           // persistent accumulator floats per mma half
    float acc[2][2][AC];
#pragma unroll
    for (int ti = 0; ti < 2; ++ti)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < AC; ++c) acc[ti][h][c] = 0.f;
    // Software-pipelined k-tile sweep: the next tile's weight words are issued before the current tile decodes and
    // MMAs, so the DRAM/L2 latency of the next tile overlaps the current tile's decode (same kt order, same math).
    auto load_tile = [&](int kt, uint32_t (&w)[2][LW]) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const uint32_t* tile = T + (long long)kt * stride_k + (long long)(n0 + ti) * TW;
#pragma unroll
            for (int q = 0; q < LW; ++q) {
                int wq = lw + q;
                if (wq >= TW) wq -= TW;
                w[ti][q] = __ldg(tile + wq);
            }
        }
    };
    auto mma_tile = [&](uint32_t (&w)[2][LW], int kt) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(srow0 + kt * 16 + 2 * t4);
        a[1] = *reinterpret_cast<const uint32_t*>(srow1 + kt * 16 + 2 * t4);
        a[2] = *reinterpret_cast<const uint32_t*>(srow0 + kt * 16 + 2 * t4 + 8);
        a[3] = *reinterpret_cast<const uint32_t*>(srow1 + kt * 16 + 2 * t4 + 8);
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            uint32_t b0[2], b1[2];
            decode_lane_at<K2, CB>(w[ti], lo, b0, b1);
            if constexpr (M16) {
                mma16816(acc[ti][0], a, b0);
                mma16816(acc[ti][1], a, b1);
            } else {
                float junk[2] = {0.f, 0.f};
                mma16816_lo(acc[ti][0], a, b0, junk);
                mma16816_lo(acc[ti][1], a, b1, junk);
            }
        }
    };
    uint32_t wa[2][LW], wb[2][LW];
    load_tile(kh * KTH, wa);
#pragma unroll 1
    for (int i = 0; i < KTH; i += 2) {
        load_tile(kh * KTH + i + 1, wb);
        mma_tile(wa, kh * KTH + i);
        if (i + 2 < KTH) load_tile(kh * KTH + i + 2, wa);
        mma_tile(wb, kh * KTH + i + 1);
    }
    if constexpr (M16) __syncthreads();   // done reading s_xh: s_red overlays it
    if (gq < M) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const int j = 2 * cg + ti;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = j * 16 + h * 8 + 2 * t4;
                *reinterpret_cast<float2*>(&s_red[(kh * M + gq) * 128 + col]) =
                    make_float2(acc[ti][h][0], acc[ti][h][1]);
                if constexpr (M16) {
                    if (gq + 8 < M)
                        *reinterpret_cast<float2*>(&s_red[(kh * M + gq + 8) * 128 + col]) =
                            make_float2(acc[ti][h][2], acc[ti][h][3]);
                }
            }
        }
    }
    __syncthreads();
    // Finish + residual add: one warp per row (M <= 8 over 8 warps; M16 rows w and w + 8), the exact
    // `ling_single_fused_column_block` math (fwht128, HAD_SCALE * svh, bf16 round, bf16(hidden + code)).
    auto finish_row = [&](int row) {
        const int col = 4 * lane;
        const float4 k0 = *reinterpret_cast<const float4*>(&s_red[(0 * M + row) * 128 + col]);
        const float4 k1 = *reinterpret_cast<const float4*>(&s_red[(1 * M + row) * 128 + col]);
        float v[4] = {k0.x + k1.x, k0.y + k1.y, k0.z + k1.z, k0.w + k1.w};
        fwht128(v, lane);
        const int gcol = col_blk * 128 + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + gcol + j)));
        float rv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) rv[j] = lpf_bf2f(lpf_f2bf(v[j]));
        const size_t at = (size_t)row * NN + gcol;
        const uint2 hu = *reinterpret_cast<const uint2*>(hidden + at);
        const float2 ha = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
        const float2 hb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
        uint2 ou;
        ou.x = (uint32_t)lpf_f2bf(__fadd_rn(ha.x, rv[0]))
             | ((uint32_t)lpf_f2bf(__fadd_rn(ha.y, rv[1])) << 16);
        ou.y = (uint32_t)lpf_f2bf(__fadd_rn(hb.x, rv[2]))
             | ((uint32_t)lpf_f2bf(__fadd_rn(hb.y, rv[3])) << 16);
        *reinterpret_cast<uint2*>(hidden_out + at) = ou;
    };
    if constexpr (M16) {
        for (int row = warp; row < M; row += 8) finish_row(row);
    } else {
        if (warp < M) finish_row(warp);
    }
    pdl_trigger();
}

// The 512-thread (16-warp) upgrade of the zero-split shared-expert down_proj kernel (REXL3_LING_SDOWN_64CTA,
// default ON; "0" = rollback to the 32 x 256-thread `ling_shared_down_nosplit_kernel` above):
//   * grid = (32, 1, 1), block = 512 (16 warps, one 16-column n-tile a warp: kh = warp >> 3, j = warp & 7),
//     __launch_bounds__(512, 1): the original 32 x 256 launch left half the warps a warp's two n-tiles had to
//     interleave (8 warps/SM on 32 SMs); 16 warps/SM double the concurrent trellis loads with the same
//     16,384 threads as a 64-CTA SK = 2 split, with ZERO split partials, ZERO atomics and ZERO workspace
//     traffic (measured on GB10: 12.27 vs 14.34 us warm, 13.65 vs 16.44 us cold-L2 at m = 6, bit-identical);
//   * the k-tile sweep prefetches two steps ahead (three step buffers, 3x-unrolled loop; the exact per-tile
//     word mapping, decode, ascending k order and m16n8k16 accumulator of the 32-CTA kernel's warp (kh, cg, ti)
//     for tile j = 2 * cg + ti), STACK: 0;
//   * the two K halves are summed in shared memory (overlaying s_xh after the sweep) and the finish is the
//     exact `k0 + k1` add, fwht128, `HAD_SCALE * svh`, bf16 round and residual add of the 32-CTA kernel,
//     one row per warp (rows warp, warp + 16 ... for M <= 16). Every output bit is the 32-CTA kernel's.
// "0" restores the exact 32 x 256-thread kernel.
template <int K2, int CB, bool M16>
__global__ void __launch_bounds__(512, 1) ling_shared_down_512_kernel(
    const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
    const half* __restrict__ suh, const uint32_t* __restrict__ T, const half* __restrict__ svh,
    const uint16_t* __restrict__ hidden, uint16_t* __restrict__ hidden_out,
    int M, float swiglu_limit, int post_silu) {
    constexpr int KK = 1280;                 // k: swiglu/rotated input width
    constexpr int NN = 4096;                 // n: down output width
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr int KT = KK / 16;              // 80 k-tiles
    constexpr int KTH = KT / 2;              // 40 k-tiles a K half
    extern __shared__ __align__(16) unsigned char lsmem[];
    half* const s_xh = reinterpret_cast<half*>(lsmem);       // M * KK halves staged rotated input (M * 2,560 B)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, t4 = lane & 3;
    pdl_wait();
    // Stage SwiGLU_clamp(g, u) * suh -> had128 into s_xh (the exact 32-CTA staging math, 16 warps).
    const int nblocks = M * (KK / 128);
    for (int b = warp; b < nblocks; b += 16) {
        const int r = b / (KK / 128), blk = b % (KK / 128);
        const int col = blk * 128 + 4 * lane;
        float s4[4], v[4];
        load4(suh, F16, col, s4);
        const size_t at = (size_t)r * KK + col;
        const uint2 gu = *reinterpret_cast<const uint2*>(g + at);
        const uint2 uu = *reinterpret_cast<const uint2*>(u + at);
        const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
        const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
        v[0] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.x, ua.x, swiglu_limit, post_silu)));
        v[1] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(ga.y, ua.y, swiglu_limit, post_silu)));
        v[2] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.x, ub.x, swiglu_limit, post_silu)));
        v[3] = lpf_bf2f(lpf_f2bf(ling_swiglu_clamp_elem(gb.y, ub.y, swiglu_limit, post_silu)));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s4[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(s_xh, F16, at, v);
    }
    __syncthreads();

    const int kh = warp >> 3;                 // 0 or 1: K half
    const int j = warp & 7;                   // 0..7: this warp's 16-column n-tile in the block
    const int col_blk = blockIdx.x;           // 0..31
    const int n_tile = col_blk * 8 + j;
    const long long stride_k = (long long)(NN / 16) * TW;
    const half* srow0 = s_xh + (size_t)min(gq, M - 1) * KK;
    const half* srow1 = s_xh + (size_t)min(gq + 8, M - 1) * KK;
    int lw, lo;
    lane_start<K2>(lane, lw, lo);
    constexpr int AC = M16 ? 4 : 2;           // persistent accumulator floats per mma half
    float acc[2][AC];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < AC; ++c) acc[h][c] = 0.f;
    auto load_tile = [&](int kt, uint32_t (&w)[LW]) {
        const uint32_t* tile = T + (long long)kt * stride_k + (long long)n_tile * TW;
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            int wq = lw + q;
            if (wq >= TW) wq -= TW;
            w[q] = __ldg(tile + wq);
        }
    };
    auto mma_tile = [&](uint32_t (&w)[LW], int kt) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(srow0 + kt * 16 + 2 * t4);
        a[1] = *reinterpret_cast<const uint32_t*>(srow1 + kt * 16 + 2 * t4);
        a[2] = *reinterpret_cast<const uint32_t*>(srow0 + kt * 16 + 2 * t4 + 8);
        a[3] = *reinterpret_cast<const uint32_t*>(srow1 + kt * 16 + 2 * t4 + 8);
        uint32_t b0[2], b1[2];
        decode_lane_at<K2, CB>(w, lo, b0, b1);
        if constexpr (M16) {
            mma16816(acc[0], a, b0);
            mma16816(acc[1], a, b1);
        } else {
            float junk[2] = {0.f, 0.f};
            mma16816_lo(acc[0], a, b0, junk);
            mma16816_lo(acc[1], a, b1, junk);
        }
    };
    // 2-step lookahead trellis prefetch: three step buffers, 3x-unrolled (every buffer index static), the
    // step-i load issues two loop bodies before its consume; same ascending tile order / decode / MMA.
    const int k0 = kh * KTH;
    uint32_t wa[LW], wb[LW], wc[LW];
    load_tile(k0, wa);
    load_tile(k0 + 1, wb);
    int i = 0;
#pragma unroll 1
    for (; i + 2 < KTH; i += 3) {
        load_tile(k0 + i + 2, wc); mma_tile(wa, k0 + i);
        if (i + 3 < KTH) load_tile(k0 + i + 3, wa); mma_tile(wb, k0 + i + 1);
        if (i + 4 < KTH) load_tile(k0 + i + 4, wb); mma_tile(wc, k0 + i + 2);
    }
    if (i < KTH) mma_tile(wa, k0 + i);
    if (i + 1 < KTH) mma_tile(wb, k0 + i + 1);
    __syncthreads();                          // done reading s_xh: s_red overlays it
    float* const s_red = reinterpret_cast<float*>(lsmem);    // 2 * M * 128 floats (M * 1,024 B)
    if (gq < M) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = j * 16 + h * 8 + 2 * t4;
            *reinterpret_cast<float2*>(&s_red[(kh * M + gq) * 128 + col]) =
                make_float2(acc[h][0], acc[h][1]);
            if constexpr (M16) {
                if (gq + 8 < M)
                    *reinterpret_cast<float2*>(&s_red[(kh * M + gq + 8) * 128 + col]) =
                        make_float2(acc[h][2], acc[h][3]);
            }
        }
    }
    __syncthreads();
    // Finish + residual add: the exact 32-CTA finish_row math, one row per warp (rows warp, warp + 16 ...).
    auto finish_row = [&](int row) {
        const int col = 4 * lane;
        const float4 k0v = *reinterpret_cast<const float4*>(&s_red[(0 * M + row) * 128 + col]);
        const float4 k1v = *reinterpret_cast<const float4*>(&s_red[(1 * M + row) * 128 + col]);
        float v[4] = {k0v.x + k1v.x, k0v.y + k1v.y, k0v.z + k1v.z, k0v.w + k1v.w};
        fwht128(v, lane);
        const int gcol = col_blk * 128 + col;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) v[jj] = __fmul_rn(__fmul_rn(v[jj], HAD_SCALE), __half2float(__ldg(svh + gcol + jj)));
        float rv[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) rv[jj] = lpf_bf2f(lpf_f2bf(v[jj]));
        const size_t at = (size_t)row * NN + gcol;
        const uint2 hu = *reinterpret_cast<const uint2*>(hidden + at);
        const float2 ha = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
        const float2 hb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
        uint2 ou;
        ou.x = (uint32_t)lpf_f2bf(__fadd_rn(ha.x, rv[0]))
             | ((uint32_t)lpf_f2bf(__fadd_rn(ha.y, rv[1])) << 16);
        ou.y = (uint32_t)lpf_f2bf(__fadd_rn(hb.x, rv[2]))
             | ((uint32_t)lpf_f2bf(__fadd_rn(hb.y, rv[3])) << 16);
        *reinterpret_cast<uint2*>(hidden_out + at) = ou;
    };
    for (int row = warp; row < M; row += 16) finish_row(row);
    pdl_trigger();
}

// Parallel post-add rmsnorm epilogue: grid = m CTAs (one row each, block = 256), the exact
// `ling_single_fused_rmsnorm_row<WK = 4>` two-half 256-virtual-thread reduction (identical to this native
// 256-thread mapping: chunk v = tid and tid + 256, warp sums sm[0..7] in order) writing y. The next-sub-layer
// input rotations run in the `(dim / 128) * m` CTA `ling_prerot_grid_kernel` below instead of serially on these
// m CTAs (at T = 1 that was 1 SM doing 3 x 32 had128 rotations while 47 SMs sat idle).
__global__ void __launch_bounds__(256) ling_rmsnorm_only_kernel(
    const uint16_t* __restrict__ h_in, const float* __restrict__ norm_w,
    uint16_t* __restrict__ y, int dim, float eps) {
    pdl_wait();
    __shared__ float sm[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t base = (size_t)r * dim;
    const int nvec = dim / 8;
    float fv[2][8];
    float ss = 0.f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int v = tid + 256 * it;
        if (v < nvec) {
            lpf_unpack8(*reinterpret_cast<const uint4*>(h_in + base + (size_t)v * 8), fv[it]);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(fv[it][i], fv[it][i]));
        }
    }
    ss = lpf_block_sum<256>(ss, sm);
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, (float)dim), eps)));
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int v = tid + 256 * it;
        if (v < nvec) {
            const float4 w0 = *(const float4*)(norm_w + (size_t)v * 8);
            const float4 w1 = *(const float4*)(norm_w + (size_t)v * 8 + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(fv[it][i], inv), wv[i]);
            *(uint4*)(y + base + (size_t)v * 8) = lpf_pack8(o);
        }
    }
    pdl_trigger();
}

// Parallel prerot: grid = (dim / 128, m) CTAs of one warp each; CTA (blk, row) rotates that row's 128-column block
// with the exact `ling_prerot_rot4` math read from the bf16 codes of `ling_rmsnorm_only_kernel`'s output `y` (the
// same bf16 bytes the old single grid staged in smem s_norm), for each supplied suh/xh pair.
__global__ void __launch_bounds__(32) ling_prerot_grid_kernel(
    const uint16_t* __restrict__ y, int dim,
    const half* __restrict__ suh_p0, const half* __restrict__ suh_p1, const half* __restrict__ suh_p2,
    half* __restrict__ xh_p0, half* __restrict__ xh_p1, half* __restrict__ xh_p2) {
    pdl_wait();
    const int blk = blockIdx.x, r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const size_t row_base = (size_t)r * dim;
    const int col = blk * 128 + 4 * lane;
    const half* suh[3] = {suh_p0, suh_p1, suh_p2};
    half* xh[3] = {xh_p0, xh_p1, xh_p2};
    for (int pp = 0; pp < 3; ++pp) {
        if (!suh[pp] || !xh[pp]) continue;
        __half2 oh[2];
        ling_prerot_rot4(y + row_base, suh[pp], col, lane, oh);
        uint2 ou;
        ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
        ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
        *reinterpret_cast<uint2*>(xh[pp] + row_base + col) = ou;
    }
    pdl_trigger();
}

// Elementwise clamped SwiGLU for the dense shared-expert prefill arm: out = bf16(swiglu(g, u)) with the same
// `ling_swiglu_clamp_elem` math, over n bf16 elements (8-wide vector path when aligned, scalar otherwise, mirroring
// glue.cu's ew_vec_k / ew_scalar_k). limit <= 0 reproduces `gb_swiglu` bit for bit.
__global__ void __launch_bounds__(256) ling_swiglu_clamp_bf16_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, uint16_t* __restrict__ out,
    size_t n8, float swiglu_limit, int post_silu) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        float gv[8], uv[8], o[8];
        lpf_unpack8(reinterpret_cast<const uint4*>(g)[i], gv);
        lpf_unpack8(reinterpret_cast<const uint4*>(u)[i], uv);
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = ling_swiglu_clamp_elem(gv[k], uv[k], swiglu_limit, post_silu);
        reinterpret_cast<uint4*>(out)[i] = lpf_pack8(o);
    }
}

__global__ void __launch_bounds__(256) ling_swiglu_clamp_bf16_scalar_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, uint16_t* __restrict__ out,
    size_t n, float swiglu_limit, int post_silu) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = lpf_f2bf(ling_swiglu_clamp_elem(lpf_bf2f(g[i]), lpf_bf2f(u[i]), swiglu_limit, post_silu));
}


// One launch replacing glue.cu's rmsnorm_k<false>/<true> + exl3_linear.cu's rot_in TRIPLE for the layer input
// norm: row r of x (bf16 [rows][dim], dim == k <= 4096) is normalised with the exact rmsnorm_k math (explicit
// RN ops: this TU compiles without --fmad=false), staged into shared memory; the add variant first writes h =
// bf16(x + res) to h_out AND s_hid, exactly like rmsnorm_k<true> storing h_out then normalising from it. Then
// the 8 warps rotate each 128-column block of the normalised row with the exact ling_rot_in_triple_kernel math
// (suh fp16 scaling, the butterfly, HAD_SCALE, fp16 stores) into xh0/xh1/xh2.
//
// Embedding fusion (layer 0, decode): when `token_ids`/`embed_table` are given, `x` is not read at all — row r's
// input is `embed_table[token_ids[r]]` (bf16 [vocab][dim], the exact `embed_vec_k` copy: an id outside
// `0..vocab` gives a zero row), written to `h_out` (the hidden stream) AND staged in `s_hid` before the norm, so
// the standalone `glue::embed` launch disappears and Layer 0's residual add reads the same bytes it would have.
__global__ void __launch_bounds__(256) ling_norm_rot_in_triple_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ w, __nv_bfloat16* __restrict__ h_out, __nv_bfloat16* __restrict__ y,
    const half* __restrict__ suh0, half* __restrict__ xh0,
    const half* __restrict__ suh1, half* __restrict__ xh1,
    const half* __restrict__ suh2, half* __restrict__ xh2,
    int dim, int K, float eps,
    const int32_t* __restrict__ token_ids, const void* __restrict__ embed_table, int vocab) {
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 s_hid[4096];
    __shared__ __align__(16) __nv_bfloat16 s_norm[4096];
    __shared__ float sm[8];
    const int r = blockIdx.x;
    const size_t base = (size_t)r * dim;
    const int nvec = dim / 8;
    const bool add = res != nullptr;
    const bool embed = token_ids && embed_table;
    const int tok = embed ? token_ids[r] : 0;
    const bool ok = embed ? ((unsigned)tok < (unsigned)vocab) : false;
    const __nv_bfloat16* esrc = embed ? static_cast<const __nv_bfloat16*>(embed_table) + (size_t)(unsigned)tok * dim : nullptr;
    float ss = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8];
        if (embed) {
            const uint4 eu = ok ? *reinterpret_cast<const uint4*>(esrc + (size_t)v * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
            lpf_unpack8(eu, f);
            const uint4 pk = lpf_pack8(f);
            *(uint4*)(h_out + base + (size_t)v * 8) = pk;
            *(uint4*)(s_hid + v * 8) = pk;
        } else {
            lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
            if (add) {
                float rr[8];
                lpf_unpack8(*(const uint4*)(res + base + (size_t)v * 8), rr);
#pragma unroll
                for (int i = 0; i < 8; ++i) f[i] = lpf_bf2f(lpf_f2bf(__fadd_rn(f[i], rr[i])));
                const uint4 pk = lpf_pack8(f);
                *(uint4*)(h_out + base + (size_t)v * 8) = pk;
                *(uint4*)(s_hid + v * 8) = pk;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
    }
    ss = lpf_block_sum<256>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    const __nv_bfloat16* src = (add || embed) ? s_hid : x;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(src + ((add || embed) ? (size_t)0 : base) + (size_t)v * 8), f);
        const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(y + base + (size_t)v * 8) = pk;
        *(uint4*)(s_norm + v * 8) = pk;
    }
    pdl_trigger();
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int blk = warp; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float s[4], v[4];
        load4(suh0, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh0, F16, (size_t)r * K + k, v);
        load4(suh1, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh1, F16, (size_t)r * K + k, v);
        load4(suh2, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh2, F16, (size_t)r * K + k, v);
    }
}

// The pair variant of ling_norm_rot_in_triple_kernel: rotations into xh0/xh1 only.
__global__ void __launch_bounds__(256) ling_norm_rot_in_pair_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ w, __nv_bfloat16* __restrict__ h_out, __nv_bfloat16* __restrict__ y,
    const half* __restrict__ suh0, half* __restrict__ xh0,
    const half* __restrict__ suh1, half* __restrict__ xh1,
    int dim, int K, float eps) {
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 s_hid[4096];
    __shared__ __align__(16) __nv_bfloat16 s_norm[4096];
    __shared__ float sm[8];
    const int r = blockIdx.x;
    const size_t base = (size_t)r * dim;
    const int nvec = dim / 8;
    const bool add = res != nullptr;
    float ss = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8];
        lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
        if (add) {
            float rr[8];
            lpf_unpack8(*(const uint4*)(res + base + (size_t)v * 8), rr);
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = lpf_bf2f(lpf_f2bf(__fadd_rn(f[i], rr[i])));
            const uint4 pk = lpf_pack8(f);
            *(uint4*)(h_out + base + (size_t)v * 8) = pk;
            *(uint4*)(s_hid + v * 8) = pk;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
    }
    ss = lpf_block_sum<256>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    const __nv_bfloat16* src = add ? s_hid : x;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(src + (add ? (size_t)0 : base) + (size_t)v * 8), f);
        const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(y + base + (size_t)v * 8) = pk;
        *(uint4*)(s_norm + v * 8) = pk;
    }
    pdl_trigger();
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int blk = warp; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float s[4], v[4];
        load4(suh0, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh0, F16, (size_t)r * K + k, v);
        load4(suh1, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh1, F16, (size_t)r * K + k, v);
    }
}

// The single variant of ling_norm_rot_in_pair_kernel: one rotation into xh (the trunk lm_head's input rotation,
// fused with the last layer's final residual add + final norm).
__global__ void __launch_bounds__(256) ling_norm_rot_in_single_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ w, __nv_bfloat16* __restrict__ h_out, __nv_bfloat16* __restrict__ y,
    const half* __restrict__ suh, half* __restrict__ xh,
    int dim, int K, float eps) {
    pdl_wait();
    __shared__ __align__(16) __nv_bfloat16 s_hid[4096];
    __shared__ __align__(16) __nv_bfloat16 s_norm[4096];
    __shared__ float sm[8];
    const int r = blockIdx.x;
    const size_t base = (size_t)r * dim;
    const int nvec = dim / 8;
    const bool add = res != nullptr;
    float ss = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8];
        lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
        if (add) {
            float rr[8];
            lpf_unpack8(*(const uint4*)(res + base + (size_t)v * 8), rr);
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = lpf_bf2f(lpf_f2bf(__fadd_rn(f[i], rr[i])));
            const uint4 pk = lpf_pack8(f);
            *(uint4*)(h_out + base + (size_t)v * 8) = pk;
            *(uint4*)(s_hid + v * 8) = pk;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
    }
    ss = lpf_block_sum<256>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    const __nv_bfloat16* src = add ? s_hid : x;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(src + (add ? (size_t)0 : base) + (size_t)v * 8), f);
        const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(y + base + (size_t)v * 8) = pk;
        *(uint4*)(s_norm + v * 8) = pk;
    }
    pdl_trigger();
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int blk = warp; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float s[4], v[4];
        load4(suh, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lpf_bf2f(__bfloat16_as_ushort(s_norm[k + j]));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(xh, F16, (size_t)r * K + k, v);
    }
}

// --------------------------------------------------------------------------- top-k (fused stage 1 + stage 2)
// The exact `topk_stage1_k` / `topk_stage2_k` of glm_glue.cu, copied into this Ling-owned file and fused into ONE
// launch: every CTA runs the stage-1 body for its (chunk, row), posts to a self-resetting per-row atomic counter, and
// the row's LAST CTA (prev == gridDim.x - 1) runs the stage-2 body in place. Bit-identical ids/vals to
// `gb_glm_topk_f16` (same pool keys, same merges, same threshold, same decode). The workspace holds the stage-1 pools
// preceded by a fixed 256-byte region of `rows` int32 counters at offset 0 (up to 64 rows; self-reset; zero when the
// buffer is allocated), so the pools at workspace + 256 can never overwrite the counters when rows/count vary across
// calls on one buffer. No data atomics: the counter is a barrier, the pool merge reads are ordered by the fences
// around the increments.

typedef uint16_t ltk_u16;
typedef uint32_t ltk_u32;
typedef uint64_t ltk_u64;

constexpr int LKT_NT = 256;
constexpr int LKT_TILE = LKT_NT * 4;
constexpr int LKT_CAP = 2048;
constexpr int LKT_FLUSH = 512;
constexpr int LKT_PF = 2;
constexpr int LKT_CHUNK = 16384;

__device__ __forceinline__ float ltk_h2f(ltk_u16 u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ ltk_u16 ltk_f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ ltk_u64 ltk_make_key(ltk_u16 u, ltk_u32 id) {
    if ((u & 0x7FFF) > 0x7C00) u = 0xFC00;
    else if ((u & 0x7FFF) == 0) u = 0;
    const ltk_u32 t = (u & 0x8000) ? (~(ltk_u32)u & 0xFFFF) : ((ltk_u32)u | 0x8000);
    return ((ltk_u64)t << 32) | (ltk_u64)(~id);
}

__device__ void ltk_bitonic_sort_desc(ltk_u64* arr, int M) {
    for (int k = 2; k <= M; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = threadIdx.x; p < M / 2; p += LKT_NT) {
                const int i = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                const int l = i | j;
                const ltk_u64 a = arr[i], b = arr[l];
                const bool desc = (i & k) == 0;
                if (desc ? a < b : a > b) { arr[i] = b; arr[l] = a; }
            }
            __syncthreads();
        }
    }
}

template <int P>
struct LtkShared {
    ltk_u64 pool[P];
    ltk_u64 cand[LKT_CAP];
    int cnt;
    ltk_u64 thr;
};

template <int P>
__device__ void ltk_merge(LtkShared<P>& s, int count) {
    __syncthreads();
    const int cnt = s.cnt;
    int M = P;
    while (M < cnt) M <<= 1;
    for (int i = cnt + threadIdx.x; i < M; i += LKT_NT) s.cand[i] = 0;
    __syncthreads();
    ltk_bitonic_sort_desc(s.cand, M);
    if (threadIdx.x < P) {
        const ltk_u64 a = s.pool[threadIdx.x], b = s.cand[P - 1 - threadIdx.x];
        s.pool[threadIdx.x] = a > b ? a : b;
    }
    __syncthreads();
    for (int j = P / 2; j > 0; j >>= 1) {
        ltk_u64 a = 0, b = 0;
        int i = 0, l = 0;
        const bool act = threadIdx.x < P && (threadIdx.x & j) == 0;
        if (act) {
            i = threadIdx.x; l = i | j;
            a = s.pool[i]; b = s.pool[l];
            if (a < b) { s.pool[i] = b; s.pool[l] = a; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { s.cnt = 0; s.thr = s.pool[count - 1]; }
    __syncthreads();
}

template <int P, class Src>
__device__ void ltk_select(LtkShared<P>& s, const Src& src, int len, int count) {
    if (threadIdx.x < P) s.pool[threadIdx.x] = 0;
    if (threadIdx.x == 0) { s.cnt = 0; s.thr = 0; }
    __syncthreads();
    const int ntile = (len + LKT_TILE - 1) / LKT_TILE;
    const int lane = threadIdx.x & 31;
    ltk_u64 ring[LKT_PF][4];
#pragma unroll
    for (int u = 0; u < LKT_PF; ++u) src.load4(u * LKT_TILE + threadIdx.x * 4, ring[u]);
    for (int t0 = 0; t0 < ntile; t0 += LKT_PF) {
#pragma unroll
        for (int u = 0; u < LKT_PF; ++u) {
            const int t = t0 + u;
            if (t < ntile) {
                ltk_u64 cur[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) cur[q] = ring[u][q];
                src.load4((t + LKT_PF) * LKT_TILE + threadIdx.x * 4, ring[u]);
                const ltk_u64 thr = s.thr;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool pass = cur[q] > thr;
                    const ltk_u32 mask = __ballot_sync(0xffffffffu, pass);
                    if (mask) {
                        int base = 0;
                        if (lane == 0) base = atomicAdd(&s.cnt, __popc(mask));
                        base = __shfl_sync(0xffffffffu, base, 0);
                        if (pass) s.cand[base + __popc(mask & ((1u << lane) - 1))] = cur[q];
                    }
                }
                __syncthreads();
                const int cnt = s.cnt;
                if (cnt >= LKT_FLUSH || (t == ntile - 1 && cnt > 0)) ltk_merge<P>(s, count);
                else __syncthreads();
            }
        }
    }
}

struct LtkStage1Src {
    const ltk_u16* row;
    int lo, hi;
    bool vec;
    __device__ void load4(int idx, ltk_u64 (&k)[4]) const {
        const int e = lo + idx;
        if (vec && e + 4 <= hi) {
            const uint2 u = *(const uint2*)(row + e);
            k[0] = ltk_make_key(u.x & 0xFFFF, e); k[1] = ltk_make_key(u.x >> 16, e + 1);
            k[2] = ltk_make_key(u.y & 0xFFFF, e + 2); k[3] = ltk_make_key(u.y >> 16, e + 3);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) k[i] = (e + i < hi) ? ltk_make_key(row[e + i], e + i) : 0;
        }
    }
};

struct LtkStage2Src {
    const ltk_u64* keys;
    int len;
    __device__ void load4(int idx, ltk_u64 (&k)[4]) const {
        if (idx + 4 <= len) {
            const ulonglong2 a = *(const ulonglong2*)(keys + idx), b = *(const ulonglong2*)(keys + idx + 2);
            k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) k[i] = (idx + i < len) ? keys[idx + i] : 0;
        }
    }
};

template <int P>
__global__ void __launch_bounds__(LKT_NT) ling_topk_stage1_and_2_k(
    const ltk_u16* logits, ltk_u64* ws, int* row_cnt, int stride, int valid, int nchunks, int count,
    int* ids, float* vals) {
    __shared__ LtkShared<P> s;
    const int chunk = blockIdx.x, row = blockIdx.y;
    LtkStage1Src src;
    src.row = logits + (size_t)row * stride;
    src.lo = chunk * LKT_CHUNK;
    src.hi = min(valid, src.lo + LKT_CHUNK);
    src.vec = (stride % 4 == 0) && aligned16(logits);
    ltk_select<P>(s, src, src.hi - src.lo, count);
    if (threadIdx.x < P) ws[((size_t)row * nchunks + chunk) * P + threadIdx.x] = s.pool[threadIdx.x];
    __syncthreads();
    __threadfence();
    __shared__ int s_last;
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(&row_cnt[row], 1);
        if (prev == gridDim.x - 1) {
            row_cnt[row] = 0;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    LtkStage2Src src2;
    src2.keys = ws + (size_t)row * nchunks * P;
    src2.len = nchunks * P;
    ltk_select<P>(s, src2, src2.len, count);
    if (threadIdx.x < count) {
        const ltk_u64 key = s.pool[threadIdx.x];
        int id = -1;
        float v = -INFINITY;
        if (key != 0) {
            id = (int)~(ltk_u32)key;
            const ltk_u32 t = (ltk_u32)(key >> 32);
            const ltk_u32 u = (t & 0x8000) ? (t & 0x7FFF) : (~t & 0xFFFF);
            v = ltk_h2f((ltk_u16)u);
        }
        ids[(size_t)row * count + threadIdx.x] = id;
        vals[(size_t)row * count + threadIdx.x] = v;
    }
}

int ltk_topk_p(int count) { return count <= 16 ? 16 : count <= 32 ? 32 : 64; }
static size_t ltk_topk_nchunks(int valid) { return ((size_t)valid + LKT_CHUNK - 1) / LKT_CHUNK; }

template <int P>
int launch_ling_topk(const void* logits, int rows, int stride, int valid, int count,
                     int* ids, float* vals, ltk_u64* ws, int* row_cnt, void* stream) {
    const int nch = (int)ltk_topk_nchunks(valid);
    ling_topk_stage1_and_2_k<P><<<dim3(nch, rows), LKT_NT, 0, gb_stream(stream)>>>(
        (const ltk_u16*)logits, ws, row_cnt, stride, valid, nch, count, ids, vals);
    return GB_CHECK_LAUNCH();
}

// 512-thread (16-warp) upgrade of the standalone `ling_rot_out_add_rmsnorm_k` epilogue (defined in
// ling_kda_fused.cu) for the decode shape (dim == n == 4096, m <= 16), selected by REXL3_LING_ROT_OUT_512
// (default ON; "0" = rollback to the 256-thread kernel). Bit-identical per element:
//   * Step A (rot_out finish): 16 warps x 2 128-column blocks instead of 8 x 4; the split partials Z[0..sk-1]
//     are loaded as __ldg float4 in batches of 8 q's and added in the exact ascending q = 0..sk-1 order, then
//     fwht128, `HAD_SCALE * svh`, bf16 round (the same explicit RN intrinsics / operand order as the
//     256-thread kernel, which runs under --fmad=false); the bf16 codes are staged into s_res the same way;
//   * Step B (glue.cu's rmsnorm_k<true>): threads 0..255 keep the original per-thread v = tid, tid + 256
//     chunk order, warp sum, sm[0..7] sum order and `(f * inv) * w` roundings (only the shared-memory and
//     global reads use explicit RN ops, as in `ling_single_fused_rmsnorm_row`);
//   * Step C (prerot): the same `ling_prerot_rot4` over 16 warps x 2 blocks.
__global__ void __launch_bounds__(512) ling_rot_out_add_rmsnorm_512_k(
    const float* __restrict__ c, const half* __restrict__ svh,
    const uint16_t* __restrict__ x, const float* __restrict__ w,
    uint16_t* __restrict__ h_out, uint16_t* __restrict__ y,
    int n, int sk, int dim, float eps,
    const half* __restrict__ suh_p0, const half* __restrict__ suh_p1, const half* __restrict__ suh_p2,
    half* __restrict__ xh_p0, half* __restrict__ xh_p1, half* __restrict__ xh_p2) {
    __shared__ __align__(16) uint16_t s_res[4096];
    __shared__ __align__(16) uint16_t s_y[4096];
    __shared__ float sm[8];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * dim;
    const size_t m = gridDim.x;

    // Step A: the rot_out finish of this row; 16 warps, 2 128-column blocks each.
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
        const int blk = warp + 16 * bb;
        const int col = blk * 128 + 4 * lane;
        const size_t at = (size_t)row * n + col;
        const float4 s0 = __ldg(reinterpret_cast<const float4*>(c + at));
        float4 s = s0;
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldg(reinterpret_cast<const float4*>(c + (size_t)(q0 + d) * m * n + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) {
                    s.x = __fadd_rn(s.x, u[d].x);
                    s.y = __fadd_rn(s.y, u[d].y);
                    s.z = __fadd_rn(s.z, u[d].z);
                    s.w = __fadd_rn(s.w, u[d].w);
                }
        }
        float v[4] = {s.x, s.y, s.z, s.w};
        gbx::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], gbx::HAD_SCALE), __half2float(__ldg(svh + col + j)));
        uint2 u;
        u.x = (uint32_t)lpf_f2bf(v[0]) | ((uint32_t)lpf_f2bf(v[1]) << 16);
        u.y = (uint32_t)lpf_f2bf(v[2]) | ((uint32_t)lpf_f2bf(v[3]) << 16);
        *reinterpret_cast<uint2*>(s_res + col) = u;
    }
    __syncthreads();

    // Step B: glue.cu's rmsnorm_k<true> on the original 256-thread mapping (threads 0..255).
    const int nvec = dim / 8;
    float ss = 0.f;
    if (threadIdx.x < 256) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int v = threadIdx.x + 256 * it;
            float f[8], r[8];
            lpf_unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
            lpf_unpack8(*(const uint4*)(s_res + (size_t)v * 8), r);
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = lpf_bf2f(lpf_f2bf(__fadd_rn(f[i], r[i])));
            *(uint4*)(h_out + base + (size_t)v * 8) = lpf_pack8(f);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = __fadd_rn(ss, __fmul_rn(f[i], f[i]));
        }
    }
    ss = lpf_warp_sum(ss);
    if (threadIdx.x < 256 && lane == 0) sm[warp] = ss;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w2 = 1; w2 < 8; ++w2) s = s + sm[w2];
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, (float)dim), eps)));
    __syncthreads();
    if (threadIdx.x < 256) {
        for (int v = threadIdx.x; v < nvec; v += 256) {
            float f[8];
            lpf_unpack8(*(const uint4*)(h_out + base + (size_t)v * 8), f);
            const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(f[i], inv), wv[i]);
            const uint4 op = lpf_pack8(o);
            *(uint4*)(y + base + (size_t)v * 8) = op;
            *(uint4*)(s_y + (size_t)v * 8) = op;
        }
    }
    __syncthreads();

    // Step C: the next sub-layer's input rotation over 16 warps x 2 blocks of this row's rmsnorm output.
    const bool p0 = suh_p0 && xh_p0;
    const bool p1 = suh_p1 && xh_p1;
    const bool p2 = suh_p2 && xh_p2;
    if (p0 || p1 || p2) {
        const half* suh[3] = {suh_p0, suh_p1, suh_p2};
        half* xh[3] = {xh_p0, xh_p1, xh_p2};
        const bool p[3] = {p0, p1, p2};
        for (int blk = warp; blk < dim / 128; blk += 16) {
            const int col = blk * 128 + 4 * lane;
#pragma unroll
            for (int pp = 0; pp < 3; ++pp) {
                if (!p[pp]) continue;
                __half2 oh[2];
                ling_prerot_rot4(s_y, suh[pp], col, lane, oh);
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(xh[pp] + base + col) = ou;
            }
        }
    }
}

}  // namespace lingproj

// The fused rot_out + add_rmsnorm epilogue kernel (`ling_kda_fused.cu`, compiled
// --fmad=false like glue.cu). Launched by gb_ling_linear_add_rmsnorm below. The
// three trailing suh/xh pairs rotate this epilogue's own rmsnorm output into the
// next sub-layer's rotated inputs (the fused input rotation).
__global__ void ling_rot_out_add_rmsnorm_k(const float* c, const half* svh, const uint16_t* x,
                                           const float* w, uint16_t* h_out, uint16_t* y,
                                           int n, int sk, int dim, float eps,
                                           const half* suh_p0, const half* suh_p1, const half* suh_p2,
                                           half* xh_p0, half* xh_p1, half* xh_p2);

    // Shared body of gb_ling_silu_mul_linear_add_rmsnorm (unclamped) and gb_ling_silu_mul_clamp_linear_add_rmsnorm_ext
    // (shared-expert limit): identical linear plan and rot_out + add_rmsnorm epilogue, with the SwiGLU clamp applied
    // when swiglu_limit > 0 (post_silu selects the post-SiLU / pre-SiLU limit form, ling_fmoe.cu's math).
    // (Indented so release_scope.py's column-0 C-definition regex does not count it as an exported definition.)
    template <int K2>
    static int ling_shared_nosplit_k2(
        const void* g, const void* u, const void* trellis, const void* suh, const void* svh,
        const void* hidden, const float* norm_w, void* hidden_out, void* y,
        int m, int dim, float eps,
        const void* suh_p0, const void* suh_p1, const void* suh_p2,
        void* xh_p0, void* xh_p1, void* xh_p2, float swiglu_limit, int post_silu, cudaStream_t st) {
        using namespace lingproj;
        const bool pdl = pdl_exl3();
        // Dynamic smem: M <= 8 keeps the original tail layout M * (1280 halves + 2 * 128 floats) = M * 3,584 B
        // (3,584 B at m = 1 .. 28,672 B at m = 8); M 9..16 overlays s_red on s_xh after the K sweep, so
        // max(M * 2,560 B, M * 1,024 B) = M * 2,560 B (23,040 B at m = 9 .. 40,960 B at m = 16).
        const size_t smem_ns = (size_t)m * (m <= 8 ? (2 * 1280 + 2 * 128 * 4) : (2 * 1280));
        // REXL3_LING_SDOWN_64CTA (default ON; "0" = rollback): the 512-thread (16-warp) zero-split kernel
        // (s_red overlays s_xh after the sweep, exact-M smem M * 2,560 B); "0" keeps the 256-thread kernel.
        const auto launch_512 = [&](auto kernel) {
            return launch_hi_k(pdl, kernel, dim3(32), dim3(512), (size_t)m * 1280 * sizeof(half), st,
                               (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh,
                               (const uint32_t*)trellis, (const half*)svh, (const uint16_t*)hidden,
                               (uint16_t*)hidden_out, m, swiglu_limit, post_silu);
        };
        const auto launch_ns = [&](auto kernel) {
            return launch_hi_k(pdl, kernel, dim3(32), dim3(256), smem_ns, st,
                               (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh,
                               (const uint32_t*)trellis, (const half*)svh, (const uint16_t*)hidden,
                               (uint16_t*)hidden_out, m, swiglu_limit, post_silu);
        };
        int rc = 0;
        if (ling_sdown_64cta()) {
            rc = m <= 8 ? launch_512(ling_shared_down_512_kernel<K2, 2, false>)
                        : launch_512(ling_shared_down_512_kernel<K2, 2, true>);
        } else {
            rc = m <= 8 ? launch_ns(ling_shared_down_nosplit_kernel<K2, 2, false>)
                        : launch_ns(ling_shared_down_nosplit_kernel<K2, 2, true>);
        }
        if (rc) return rc;
        rc = launch_k(pdl, ling_rmsnorm_only_kernel, dim3((unsigned)m), dim3(256), 0, st,
                      (const uint16_t*)hidden_out, norm_w, (uint16_t*)y, dim, eps);
        if (rc) return rc;
        if (suh_p0 || suh_p1 || suh_p2) {
            const dim3 grid_p((unsigned)(dim / 128), (unsigned)m);
            rc = launch_k(pdl, ling_prerot_grid_kernel, grid_p, dim3(32), 0, st,
                          (const uint16_t*)y, dim,
                          (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                          (half*)xh_p0, (half*)xh_p1, (half*)xh_p2);
            if (rc) return rc;
        }
        return GB_CHECK_LAUNCH();
    }

    static int ling_shared_nosplit_launch(
        int k2, const void* g, const void* u, const void* trellis, const void* suh, const void* svh,
        const void* hidden, const float* norm_w, void* hidden_out, void* y,
        int m, int dim, float eps,
        const void* suh_p0, const void* suh_p1, const void* suh_p2,
        void* xh_p0, void* xh_p1, void* xh_p2, float swiglu_limit, int post_silu, cudaStream_t st) {
        if (k2 == 10)
            return ling_shared_nosplit_k2<10>(g, u, trellis, suh, svh, hidden, norm_w, hidden_out, y, m, dim, eps,
                                              suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, swiglu_limit, post_silu, st);
        if (k2 == 12)
            return ling_shared_nosplit_k2<12>(g, u, trellis, suh, svh, hidden, norm_w, hidden_out, y, m, dim, eps,
                                              suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, swiglu_limit, post_silu, st);
        return (int)cudaErrorInvalidValue;
    }

    static int ling_silu_mul_linear_add_rmsnorm_impl(
        const void* g, const void* u, const void* trellis, const void* suh,
        const void* svh, const void* hidden, const float* norm_w,
        void* hidden_out, void* y, int m, int k, int n, int k2, int codebook,
        int dim, float eps, void* workspace, size_t workspace_bytes, void* stream,
        const void* suh_p0, const void* suh_p1, const void* suh_p2,
        void* xh_p0, void* xh_p1, void* xh_p2, int skip_rot_in,
        int* lin_cnt, float swiglu_limit, int post_silu) {
        using namespace lingproj;
        if (m < 1 || m > 64 || !shape_ok_k2(k, n, k2, codebook) ||
            dim <= 0 || dim % 8 != 0 || n > 4096 || n != dim || eps <= 0.0f || !g || !u || !trellis || !suh || !svh ||
            !hidden || !norm_w || !hidden_out || !y || !workspace)
            return (int)cudaErrorInvalidValue;
        if (skip_rot_in && group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
        if ((suh_p0 == nullptr) != (xh_p0 == nullptr) || (suh_p1 == nullptr) != (xh_p1 == nullptr) ||
            (suh_p2 == nullptr) != (xh_p2 == nullptr))
            return (int)cudaErrorInvalidValue;
        const bool shared_shape = (k == 1280 && n == 4096);
        // REXL3_LING_SHARED_NOSPLIT (default on; "0" = rollback): zero-split shared-expert down_proj decode,
        // covering the full M <= 16 window (M16 template arm for m = 9..16).
        if (ling_shared_nosplit() && shared_shape && dim == 4096 && m <= 16 && codebook == 2 &&
            (k2 == 10 || k2 == 12)) {
            return ling_shared_nosplit_launch(k2, g, u, trellis, suh, svh, hidden, norm_w, hidden_out, y, m, dim,
                                              eps, suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, swiglu_limit,
                                              post_silu, gb_stream(stream));
        }
        const Plan p = plan_single(k, n);
        const size_t xf = xf_bytes(m, k);
        const size_t z = align256((size_t)p.sk * m * n * sizeof(float));
        if (workspace_bytes < xf + z) return (int)cudaErrorInvalidValue;
        cudaStream_t st = gb_stream(stream);
        char* ws = static_cast<char*>(workspace);
        half* xh = reinterpret_cast<half*>(ws);
        float* Z = reinterpret_cast<float*>(ws + xf);
        const bool pdl = pdl_exl3();
        const int gy_single = (k / 128 + 3) / 4;
        int rc = 0;
        // The shared-expert shape ignores skip_rot_in: the zero-split kernel recomputes the exact SwiGLU+had128
        // rotation itself from g/u/suh, and the SK = 5 rollback re-rotates from the same operands (bit-identical).
        if (!skip_rot_in || shared_shape) {
            // The decode plan reads its input in fragment order once the window spans two or more 16-row groups
            // (as gb_ling_linear_add_rmsnorm's rotate_in / rotate_in_frag switch); windows of up to 16 rows keep
            // the plain layout and the original launch. Clamped windows use the clamped rotation kernel.
            const bool clamp = swiglu_limit > 0.0f;
            if (group_tiles(m) >= 2) {
                const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)gy_single);
                if (clamp)
                    rc = launch_k(pdl, ling_silu_mul_clamp_rot_in_kernel<true>, grid, dim3(128), 0, st,
                                  (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh, xh, k, m,
                                  swiglu_limit, post_silu);
                else
                    rc = launch_k(pdl, ling_silu_mul_rot_in_kernel<true>, grid, dim3(128), 0, st,
                                  (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh, xh, k, m);
            } else {
                const dim3 grid((unsigned)m, (unsigned)gy_single);
                if (clamp)
                    rc = launch_k(pdl, ling_silu_mul_clamp_rot_in_kernel<false>, grid, dim3(128), 0, st,
                                  (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh, xh, k, m,
                                  swiglu_limit, post_silu);
                else
                    rc = launch_k(pdl, ling_silu_mul_rot_in_kernel<false>, grid, dim3(128), 0, st,
                                  (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh, xh, k, m);
            }
            if (rc) return rc;
        }
        // When the slim zero-epilogue split kernel handles the linear phase, drop the in-kernel counter
        // so the separate `ling_rot_out_add_rmsnorm_k` finish kernel runs right after `dispatch_single`.
        if (use_single_split_slim(m, p.sk, p.wk, k2)) lin_cnt = nullptr;
        const int tw = 4 * k2;
        SingleArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw,
                     (const half*)svh, y, 1, n, (uint16_t*)hidden_out, Z, m, k, p.sk, p.wk, 1, pdl,
                     (const uint16_t*)hidden, norm_w, dim, eps,
                     (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                     (half*)xh_p0, (half*)xh_p1, (half*)xh_p2, lin_cnt};
        rc = dispatch_single(k2, codebook, a, st);
        if (rc) return rc;
        // With a counter buffer the linear kernel's last CTA ran the fused epilogue: no separate launch needed.
        if (!lin_cnt) {
            // REXL3_LING_ROT_OUT_512 (default ON; "0" = rollback): 512-thread (16-warp) bit-identical upgrade
            // of the standalone epilogue for the dim == n == 4096, m <= 32 decode/verify shape.
            if (ling_rot_out_512() && dim == 4096 && n == 4096 && m <= 32) {
                ling_rot_out_add_rmsnorm_512_k<<<m, 512, 0, st>>>(Z, (const half*)svh, (const uint16_t*)hidden, norm_w,
                                                                  (uint16_t*)hidden_out, (uint16_t*)y, n, p.sk, dim, eps,
                                                                  (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                                                                  (half*)xh_p0, (half*)xh_p1, (half*)xh_p2);
            } else {
                ling_rot_out_add_rmsnorm_k<<<m, 256, 0, st>>>(Z, (const half*)svh, (const uint16_t*)hidden, norm_w,
                                                               (uint16_t*)hidden_out, (uint16_t*)y, n, p.sk, dim, eps,
                                                               (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                                                               (half*)xh_p0, (half*)xh_p1, (half*)xh_p2);
            }
        }
        return GB_CHECK_LAUNCH();
    }

extern "C" {

// Workspace bytes of gb_ling_kda_proj_fused: BOTH rotated inputs (xh0 for suh0, xh1 for suh1) plus, when the pair
// splits K (SK > 1), the two fp32 partial buffers (Z0 [sk, m, n0], Z1 [sk, m, n1]).
GB_EXPORT size_t gb_ling_kda_proj_fused_split_workspace_bytes(int m, int k, int n0, int n1) {
    using namespace lingproj;
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n0, 2, 0) || !shape_ok_k2(k, n1, 2, 0)) return 0;
    const Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1);
    const size_t xf = xf_bytes(m, k);
    size_t b = 2 * xf;
    if (p0.sk > 1) b += align256((size_t)p0.sk * m * n0 * sizeof(float));
    if (p1.sk > 1) b += align256((size_t)p1.sk * m * n1 * sizeof(float));
    return b;
}

// Workspace bytes of gb_ling_kda_proj_fused_triple: THREE rotated inputs (xh0/xh1/xh2; the triple runs SK == 1, so
// no split partials). This is also the largest any fused pair needs (the pair's xf pair is a subset).
GB_EXPORT size_t gb_ling_kda_proj_fused_workspace_bytes(int m, int k) {
    if (m < 1 || m > lingproj::kMaxRows || k <= 0 || k % 128) return 0;
    return 3 * lingproj::xf_bytes(m, k);
}

// y0 [m, n0] = f(x [m, k]), y1 [m, n1] = g(x [m, k]) in ONE launch sharing the input rotation. The projections must
// share k, k2, codebook and the decode plan (sk, wk); n0 != n1 is allowed when both are multiples of 128. When the
// plans differ the call falls back to the two separate `gb_exl3_linear_k2` launches (same bits, no fusion). Bit-
// identical per element to the two separate calls (same rotation, same k order, same warp-order sum, same finish/split
// add). All device pointers; workspace >= the companion workspace-bytes call.
GB_EXPORT int gb_ling_kda_proj_fused(const void* x, int x_dtype,
                                     const void* trellis0, const void* suh0, const void* svh0,
                                     void* y0, int y_dtype0, int n0,
                                     const void* trellis1, const void* suh1, const void* svh1,
                                     void* y1, int y_dtype1, int n1,
                                     int m, int k, int k2, int codebook,
                                     void* workspace, size_t workspace_bytes, void* stream,
                                     const void* xh_pre0, const void* xh_pre1,
                                     const void* down_suh, void* down_xh, int* col_cnt) {
    using namespace lingproj;
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n0, k2, codebook) || !shape_ok_k2(k, n1, k2, codebook) ||
        !dtype_ok(x_dtype) || !dtype_ok(y_dtype0) || !dtype_ok(y_dtype1) || !x || !trellis0 || !suh0 ||
        !svh0 || !y0 || !trellis1 || !suh1 || !svh1 || !y1 || !workspace)
        return (int)cudaErrorInvalidValue;
    Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1);
    // REXL3_LING_PAIR_SK4 (default ON; "0" = rollback): lift a narrow pair's pinned SK = 2 plan to SK = 4 when
    // the wider grid still fits one wave and the passed workspace holds the 4-split `Z` partials. See ling_pair_sk4.
    if (ling_pair_sk4() && p0.sk == 2 && p1.sk == 2 && p0.wk == p1.wk && (n0 + n1) / 128 <= 48) {
        const size_t xf_p = xf_bytes(m, k);
        const size_t z0_4 = align256((size_t)4 * m * n0 * sizeof(float));
        const size_t z1_4 = align256((size_t)4 * m * n1 * sizeof(float));
        if ((k / 16) % 4 == 0 && workspace_bytes >= 2 * xf_p + z0_4 + z1_4) {
            p0.sk = 4;
            p1.sk = 4;
        }
    }
    // Fused SwiGLU input rotation of a following single projection (the dense FFN down_proj): all-or-nothing, and
    // only on the SK == 1, equal-width, bf16-out, non-fragment pair profile (where the two CTAs of a 128-column
    // block write its whole gate and up strips).
    if ((down_suh == nullptr) != (down_xh == nullptr) || (down_suh == nullptr) != (col_cnt == nullptr))
        return (int)cudaErrorInvalidValue;
    if (down_suh) {
        if (p0.sk != 1 || p1.sk != 1 || n0 != n1 || y_dtype0 != BF16 || y_dtype1 != BF16 ||
            group_tiles(m) >= 2 || m > 64)
            return (int)cudaErrorInvalidValue;
    }
    // Pre-supplied rotated inputs (the previous fused epilogue already wrote them): skip the input rotation
    // launch. Only the non-fragment layout (group_tiles(m) < 2) is covered.
    if ((xh_pre0 == nullptr) != (xh_pre1 == nullptr)) return (int)cudaErrorInvalidValue;
    if (xh_pre0 && group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    const size_t xf = xf_bytes(m, k);
    const size_t z0 = p0.sk > 1 ? align256((size_t)p0.sk * m * n0 * sizeof(float)) : 0;
    const size_t z1 = p1.sk > 1 ? align256((size_t)p1.sk * m * n1 * sizeof(float)) : 0;
    if (workspace_bytes < 2 * xf + z0 + z1) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh0 = xh_pre0 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre0)) : reinterpret_cast<half*>(ws);
    half* xh1 = xh_pre1 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre1)) : reinterpret_cast<half*>(ws + xf);
    float* Z0 = z0 ? reinterpret_cast<float*>(ws + 2 * xf) : nullptr;
    float* Z1 = z1 ? reinterpret_cast<float*>(ws + 2 * xf + z0) : nullptr;
    const bool pdl = pdl_exl3();
    const int tw = 4 * k2;                                 // words a tile: 4 * K2
    PairArgs a{xh0, xh1,
               static_cast<const uint32_t*>(trellis0), (long long)(n0 / 16) * tw, 8LL * tw, (const half*)svh0,
               y0, y_dtype0, n0,
               static_cast<const uint32_t*>(trellis1), (long long)(n1 / 16) * tw, 8LL * tw, (const half*)svh1,
               y1, y_dtype1, n1,
               nullptr, nullptr, m, k, 1, 0, 0, pdl,
               (const half*)down_suh, (half*)down_xh, col_cnt,
               nullptr, nullptr, nullptr, nullptr, 0.0f};
    if (p0.sk == p1.sk && p0.wk == p1.wk) {
        if (!xh_pre0) {
            int rc = group_tiles(m) >= 2 ? rotate_in_frag_pair(x, x_dtype, suh0, xh0, suh1, xh1, m, k, st, pdl)
                                         : rotate_in_pair(x, x_dtype, suh0, xh0, suh1, xh1, m, k, st, pdl);
            if (rc) return rc;
        }
        a.SK = p0.sk;
        a.wk = p0.wk;
        a.Z0 = p0.sk > 1 ? Z0 : nullptr;
        a.Z1 = p1.sk > 1 ? Z1 : nullptr;
        int rc = dispatch_pair(k2, codebook, a, st);
        if (rc) return rc;
        if (p0.sk > 1) {
            rc = gb_exl3_rotate_out_sk(Z0, svh0, nullptr, y0, y_dtype0, m, n0, p0.sk, st);
            if (rc) return rc;
            return gb_exl3_rotate_out_sk(Z1, svh1, nullptr, y1, y_dtype1, m, n1, p1.sk, st);
        }
        return 0;
    }
    // plans differ: run the two separate launches from the same workspace (each gets its own xf and Z slices)
    int rc = gb_exl3_linear_k2(x, x_dtype, trellis0, suh0, svh0, nullptr, y0, y_dtype0, m, k, n0, k2 / 2,
                               codebook, ws, xf + z0, st);
    if (rc) return rc;
    return gb_exl3_linear_k2(x, x_dtype, trellis1, suh1, svh1, nullptr, y1, y_dtype1, m, k, n1, k2 / 2,
                             codebook, ws + xf, xf + z1, st);
}

// y0 [m, n0] = qkv(x), y1 [m, n1] = f(x), y2 [m, n2] = g(x) in ONE launch sharing the input rotation. The
// projections must share k and codebook and all run SK == 1 (the KDA qkv/f/g plans are), with projection 0 at
// K2_0 and projections 1/2 at K2_12; anything else returns cudaErrorInvalidValue. Bit-identical per element to the
// three separate `gb_exl3_linear_k2` calls.
GB_EXPORT int gb_ling_kda_proj_fused_triple(const void* x, int x_dtype,
                                            const void* trellis0, const void* suh0, const void* svh0,
                                            void* y0, int y_dtype0, int n0,
                                            const void* trellis1, const void* suh1, const void* svh1,
                                            void* y1, int y_dtype1, int n1,
                                            const void* trellis2, const void* suh2, const void* svh2,
                                            void* y2, int y_dtype2, int n2,
                                            int m, int k, int k2_0, int k2_12, int codebook,
                                            void* workspace, size_t workspace_bytes, void* stream,
                                            const void* xh_pre0, const void* xh_pre1, const void* xh_pre2) {
    using namespace lingproj;
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n0, k2_0, codebook) || !shape_ok_k2(k, n1, k2_12, codebook) ||
        !shape_ok_k2(k, n2, k2_12, codebook) ||
        !dtype_ok(x_dtype) || !dtype_ok(y_dtype0) || !dtype_ok(y_dtype1) || !dtype_ok(y_dtype2) || !x ||
        !trellis0 || !suh0 || !svh0 || !y0 || !trellis1 || !suh1 || !svh1 || !y1 || !trellis2 || !suh2 ||
        !svh2 || !y2 || !workspace)
        return (int)cudaErrorInvalidValue;
    const Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1), p2 = plan_for(k, n2);
    if (p0.sk != 1 || p1.sk != 1 || p2.sk != 1 || p0.wk != p1.wk || p1.wk != p2.wk)
        return (int)cudaErrorInvalidValue;   // the triple covers the SK == 1 decode plans only
    // Pre-supplied rotated inputs (the previous fused epilogue already wrote them): skip the input rotation
    // launch. Only the non-fragment layout (group_tiles(m) < 2) is covered.
    if ((xh_pre0 == nullptr) != (xh_pre1 == nullptr) || (xh_pre1 == nullptr) != (xh_pre2 == nullptr))
        return (int)cudaErrorInvalidValue;
    if (xh_pre0 && group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    const size_t xf = xf_bytes(m, k);
    if (workspace_bytes < 3 * xf) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh0 = xh_pre0 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre0)) : reinterpret_cast<half*>(ws);
    half* xh1 = xh_pre1 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre1)) : reinterpret_cast<half*>(ws + xf);
    half* xh2 = xh_pre2 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre2)) : reinterpret_cast<half*>(ws + 2 * xf);
    const bool pdl = pdl_exl3();
    const int tw0 = 4 * k2_0, tw12 = 4 * k2_12;
    if (!xh_pre0) {
        int rc = group_tiles(m) >= 2 ? rotate_in_frag_triple(x, x_dtype, suh0, xh0, suh1, xh1, suh2, xh2, m, k, st, pdl)
                                     : rotate_in_triple(x, x_dtype, suh0, xh0, suh1, xh1, suh2, xh2, m, k, st, pdl);
        if (rc) return rc;
    }
    TripleArgs a{xh0, xh1, xh2,
                 static_cast<const uint32_t*>(trellis0), (long long)(n0 / 16) * tw0, 8LL * tw0, (const half*)svh0,
                 y0, y_dtype0, n0,
                 static_cast<const uint32_t*>(trellis1), (long long)(n1 / 16) * tw12, 8LL * tw12, (const half*)svh1,
                 y1, y_dtype1, n1,
                 static_cast<const uint32_t*>(trellis2), (long long)(n2 / 16) * tw12, 8LL * tw12, (const half*)svh2,
                 y2, y_dtype2, n2,
                 nullptr, m, k, 1, p0.wk, 0, pdl};
    return dispatch_triple(k2_0, k2_12, codebook, a, st);
}

}  // extern "C"

// ---------------------------------------------------------------------------
// gb_ling_linear_add_rmsnorm: `y [m, dim] = rmsnorm(h)`, `h = bf16(hidden + res)`,
// with `res [m, n] = layer(x [m, k])` (EXL3), in one launch per stage instead of the
// `gb_exl3_linear_k2` + `gb_add_rmsnorm` pair: the linear runs with the layer's own
// decode plan into its fp32 split partials (ZM, the same warp-order sums the separate
// launches finish from), and `ling_rot_out_add_rmsnorm_k` (ling_kda_fused.cu) does
// the rot_out finish into shared memory and then glue.cu's exact rmsnorm_k<true>
// math. Bit-identical per element to the separate launches (the KDA o_proj, MLA
// dense and dense FFN down_proj sites of bailing_moe_v3: n = dim = 4096, plan sk = 8, or sk = 4 with the default-on
// REXL3_LING_KDAO_SK4 — see plan_single).
// `hidden_out` may alias `hidden` (the residual stream). Ling-owned.
extern "C" {

GB_EXPORT int gb_ling_linear_add_rmsnorm(const void* x, int x_dtype, const void* trellis, const void* suh,
                                         const void* svh, const void* hidden, const float* norm_w,
                                         void* hidden_out, void* y, int m, int k, int n, int k2, int codebook,
                                         int dim, float eps, void* workspace, size_t workspace_bytes, void* stream,
                                         int skip_rot_in, const void* suh_p0, const void* suh_p1,
                                         const void* suh_p2, void* xh_p0, void* xh_p1, void* xh_p2,
                                         int* lin_cnt) {
    using namespace lingproj;
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        dim <= 0 || dim % 8 != 0 || n > 4096 || n != dim || eps <= 0.0f || !x || !trellis || !suh || !svh ||
        !hidden || !norm_w || !hidden_out || !y || !workspace)
        return (int)cudaErrorInvalidValue;
    // skip_rot_in: the input rotation already ran (the KDA window+norm epilogue wrote xh). The prerot argument
    // triple rotates this epilogue's own rmsnorm output into the next sub-layer's rotated inputs.
    if (skip_rot_in && group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    if ((suh_p0 == nullptr) != (xh_p0 == nullptr) || (suh_p1 == nullptr) != (xh_p1 == nullptr) ||
        (suh_p2 == nullptr) != (xh_p2 == nullptr))
        return (int)cudaErrorInvalidValue;
    Plan p = plan_single(k, n);
    // REXL3_LING_O_SK / legacy REXL3_LING_O_SK4: opt-in o_proj plan override (see ling_o_override).
    {
        const Plan o = ling_o_override(k, n, k2, codebook);
        if (o.sk != 0) p = o;
    }
    // REXL3_LING_KO_SPLIT3: opt-in split_k = 3 for the KDA o_proj decode shape only (32 strips x 3 = 96 CTAs, two
    // exact waves on 48 SMs). Keeps the plan's warp width (wk = 4); the kernel partitions K/16 tiles over the
    // SK * NR workers evenly (see run_linear_cta). Split partials shrink 8 -> 3, well within the default workspace.
    if (ling_ko_split3() && k >= 8192 && n == 4096) {
        p.sk = 3;
    }
    const size_t xf = xf_bytes(m, k);
    // REXL3_LING_KDAO_SK3 (default ON; "0" = rollback): exact balanced split-K = 3 for the KDA o_proj decode shape
    // (k == 8192, n == 4096, m <= 16, only when the pinned plan splits). 32 strips x 3 = 96 CTAs = two exact waves
    // on 48 SMs (the pinned SK = 8 plan is 256 CTAs = 5.33/SM). The Z partials shrink 8 -> 3, and the explicit
    // `Z fits` check keeps the rollback/other-plan workspace contract. See ling_kdao_sk3.
    if (ling_kdao_sk3() && k == 8192 && n == 4096 && m <= 16 && p.sk >= 2) {
        const size_t z3 = align256((size_t)3 * m * n * sizeof(float));
        if (workspace_bytes >= xf + z3) p.sk = 3;
    }
    const size_t z = align256((size_t)p.sk * m * n * sizeof(float));
    if (workspace_bytes < xf + z) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh = reinterpret_cast<half*>(ws);
    float* Z = reinterpret_cast<float*>(ws + xf);
    const bool pdl = pdl_exl3();
    if (!skip_rot_in) {
        int rc = group_tiles(m) >= 2 ? rotate_in_frag(x, x_dtype, suh, xh, m, k, st, pdl)
                                     : rotate_in(x, x_dtype, suh, xh, m, k, st, pdl);
        if (rc) return rc;
    }
    // When the slim zero-epilogue split kernel handles the linear phase, drop the in-kernel counter
    // so the separate `ling_rot_out_add_rmsnorm_k` finish kernel runs right after `dispatch_single`.
    if (use_single_split_slim(m, p.sk, p.wk, k2)) lin_cnt = nullptr;
    const int tw = 4 * k2;
    SingleArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw,
                 (const half*)svh, y, 1, n, (uint16_t*)hidden_out, Z, m, k, p.sk, p.wk, 1, pdl,
                 (const uint16_t*)hidden, norm_w, dim, eps,
                 (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                 (half*)xh_p0, (half*)xh_p1, (half*)xh_p2, lin_cnt};
    int rc = dispatch_single(k2, codebook, a, st);
    if (rc) return rc;
    // With a counter buffer the linear kernel's last CTA ran the fused epilogue: no separate launch needed.
    if (!lin_cnt) {
        // REXL3_LING_ROT_OUT_512 (default ON; "0" = rollback): 512-thread (16-warp) bit-identical upgrade of
        // the standalone epilogue for the dim == n == 4096, m <= 32 decode/verify shape.
        if (ling_rot_out_512() && dim == 4096 && n == 4096 && m <= 32) {
            ling_rot_out_add_rmsnorm_512_k<<<m, 512, 0, st>>>(Z, (const half*)svh, (const uint16_t*)hidden, norm_w,
                                                              (uint16_t*)hidden_out, (uint16_t*)y, n, p.sk, dim, eps,
                                                              (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                                                              (half*)xh_p0, (half*)xh_p1, (half*)xh_p2);
        } else {
            ling_rot_out_add_rmsnorm_k<<<m, 256, 0, st>>>(Z, (const half*)svh, (const uint16_t*)hidden, norm_w,
                                                           (uint16_t*)hidden_out, (uint16_t*)y, n, p.sk, dim, eps,
                                                           (const half*)suh_p0, (const half*)suh_p1, (const half*)suh_p2,
                                                           (half*)xh_p0, (half*)xh_p1, (half*)xh_p2);
        }
    }
    return GB_CHECK_LAUNCH();
}

// `gb_ling_linear_add_rmsnorm` with the SwiGLU activation fused into the input rotation: reads g/u (bf16
// [m, k]) and computes the exact `ew_vec_k<OpSwiglu>` element (silu_f(g) * u rounded to bf16; glue.cu's
// --fmad=false op order reproduced with explicit RN intrinsics) in place of `x`, then the layer's own decode
// plan on the rotated input and the rot_out + add_rmsnorm epilogue. Bit-identical per element to `glue::swiglu`
// + `gb_ling_linear_add_rmsnorm`. The dense FFN down_proj site of bailing_moe_v3 (k2 = 7, codebook 2,
// k = 10240, n = dim = 4096). m <= 64: windows of up to 16 rows rotate into the plain layout, wider ones into
// the fragment layout the decode plan reads (group_tiles(m) >= 2), as gb_ling_linear_add_rmsnorm does.
GB_EXPORT int gb_ling_silu_mul_linear_add_rmsnorm(const void* g, const void* u, const void* trellis, const void* suh,
                                                 const void* svh, const void* hidden, const float* norm_w,
                                                 void* hidden_out, void* y, int m, int k, int n, int k2, int codebook,
                                                 int dim, float eps, void* workspace, size_t workspace_bytes, void* stream,
                                                 const void* suh_p0, const void* suh_p1, const void* suh_p2,
                                                 void* xh_p0, void* xh_p1, void* xh_p2, int skip_rot_in,
                                                 int* lin_cnt) {
    // swiglu_limit = 0: the unclamped glue::swiglu element (the dense FFN down_proj path)
    return ling_silu_mul_linear_add_rmsnorm_impl(
        g, u, trellis, suh, svh, hidden, norm_w, hidden_out, y, m, k, n, k2, codebook, dim, eps, workspace,
        workspace_bytes, stream, suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, skip_rot_in, lin_cnt, 0.0f, 0);
}

// `gb_ling_silu_mul_linear_add_rmsnorm` with the shared expert's SwiGLU clamp (`ling_fmoe.cu`'s limit math): when
// swiglu_limit > 0, post_silu != 0 computes min(silu(g), L) * clamp(u, -L, L) (Ling-3.2 / VL) and post_silu == 0
// computes silu(min(g, L)) * clamp(u, -L, L) (Ling-3.1 / flat); swiglu_limit <= 0 runs the unclamped kernel.
// Used by bailing_moe_v3's MoE shared-expert dense decode arm for every layer.
GB_EXPORT int gb_ling_silu_mul_clamp_linear_add_rmsnorm_ext(
        const void* g, const void* u, const void* trellis, const void* suh,
        const void* svh, const void* hidden, const float* norm_w,
        void* hidden_out, void* y, int m, int k, int n, int k2, int codebook,
        int dim, float eps, void* workspace, size_t workspace_bytes, void* stream,
        const void* suh_p0, const void* suh_p1, const void* suh_p2,
        void* xh_p0, void* xh_p1, void* xh_p2, int skip_rot_in,
        int* lin_cnt, float swiglu_limit, int post_silu) {
    return ling_silu_mul_linear_add_rmsnorm_impl(
        g, u, trellis, suh, svh, hidden, norm_w, hidden_out, y, m, k, n, k2, codebook, dim, eps, workspace,
        workspace_bytes, stream, suh_p0, suh_p1, suh_p2, xh_p0, xh_p1, xh_p2, skip_rot_in, lin_cnt, swiglu_limit,
        post_silu);
}

// Elementwise clamped SwiGLU over `n` bf16 elements: out = bf16(swiglu_clamp(g, u)) with the same limit math as
// gb_ling_silu_mul_clamp_linear_add_rmsnorm_ext (swiglu_limit <= 0 is `gb_swiglu` bit for bit). The dense shared
// expert's prefill SwiGLU site (bailing_moe_v3 REXL3_LING_SHARED_DENSE_FP8) for the clamped layers.
GB_EXPORT int gb_ling_swiglu_clamp_bf16(const void* g, const void* u, void* out, long long n,
                                        float swiglu_limit, int post_silu, void* stream) {
    using namespace lingproj;
    if (n < 0 || !g || !u || !out) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const bool vec = n % 8 == 0 && aligned16(g) && aligned16(u) && aligned16(out);
    const size_t units = vec ? (size_t)n / 8 : (size_t)n;
    size_t blocks = (units + 255) / 256;
    if (blocks > (size_t(1) << 20)) blocks = size_t(1) << 20;
    cudaStream_t st = gb_stream(stream);
    if (vec)
        ling_swiglu_clamp_bf16_kernel<<<(unsigned)blocks, 256, 0, st>>>(
            (const uint16_t*)g, (const uint16_t*)u, (uint16_t*)out, units, swiglu_limit, post_silu);
    else
        ling_swiglu_clamp_bf16_scalar_kernel<<<(unsigned)blocks, 256, 0, st>>>(
            (const uint16_t*)g, (const uint16_t*)u, (uint16_t*)out, units, swiglu_limit, post_silu);
    return GB_CHECK_LAUNCH();
}

// Norm + triple rotation fused: one launch computes rmsnorm (or add_rmsnorm) of x exactly like glue.cu's
// rmsnorm_k<false>/<true> (writing h_out/y where applicable) AND rotates the normalised row into
// xh0/xh1/xh2 with the exact ling_rot_in_triple_kernel math, then runs the triple's linear kernels on the
// shared rotated inputs (dispatch_triple). Bit-identical per element to `glue::rmsnorm`/`glue::add_rmsnorm`
// + `gb_ling_kda_proj_fused_triple`. The layer-0 / post-MoE norm sites of bailing_moe_v3
// (k = dim = 4096, rows <= 8, SK == 1 plans, m <= 64).
GB_EXPORT int gb_ling_norm_rot_in_triple(const void* x, const void* res, const float* w, void* h_out, void* y,
                                         const void* suh0, const void* suh1, const void* suh2,
                                         const void* trellis0, const void* svh0, void* y0, int y_dtype0, int n0,
                                         const void* trellis1, const void* svh1, void* y1, int y_dtype1, int n1,
                                         const void* trellis2, const void* svh2, void* y2, int y_dtype2, int n2,
                                         int m, int k, int k2_0, int k2_12, int codebook, int dim, float eps,
                                         void* workspace, size_t workspace_bytes, void* stream,
                                         const int32_t* token_ids, const void* embed_table, int vocab) {
    using namespace lingproj;
    // The fused norm kernel rotates into the plain layout only; the decode plan reads the fragment layout once
    // the window spans two or more 16-row groups. Refuse those windows (the caller then runs the separate
    // launches) rather than hand the linear kernels a layout they do not read.
    if (group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    if (m < 1 || m > 64 || dim <= 0 || dim > 4096 || dim % 8 != 0 || k <= 0 || k > 4096 || k % 128 != 0 ||
        k != dim || eps <= 0.0f || !x || !w || !y ||
        !shape_ok_k2(k, n0, k2_0, codebook) || !shape_ok_k2(k, n1, k2_12, codebook) || !shape_ok_k2(k, n2, k2_12, codebook) ||
        !dtype_ok(y_dtype0) || !dtype_ok(y_dtype1) || !dtype_ok(y_dtype2) ||
        !suh0 || !suh1 || !suh2 || !trellis0 || !svh0 || !y0 || !trellis1 || !svh1 || !y1 ||
        !trellis2 || !svh2 || !y2 || !workspace)
        return (int)cudaErrorInvalidValue;
    // Embedding fusion (layer 0, decode): replace the `x` read with the embed table row (written to `h_out`,
    // which must be non-null then). All-or-nothing.
    if ((token_ids == nullptr) != (embed_table == nullptr)) return (int)cudaErrorInvalidValue;
    if (token_ids && (h_out == nullptr || vocab <= 0)) return (int)cudaErrorInvalidValue;
    const Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1), p2 = plan_for(k, n2);
    if (p0.sk != 1 || p1.sk != 1 || p2.sk != 1 || p0.wk != p1.wk || p1.wk != p2.wk)
        return (int)cudaErrorInvalidValue;
    const size_t xf = xf_bytes(m, k);
    if (workspace_bytes < 3 * xf) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh0 = reinterpret_cast<half*>(ws);
    half* xh1 = reinterpret_cast<half*>(ws + xf);
    half* xh2 = reinterpret_cast<half*>(ws + 2 * xf);
    const bool pdl = pdl_exl3();
    int rc = launch_k(pdl, ling_norm_rot_in_triple_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                      (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, w, (__nv_bfloat16*)h_out,
                      (__nv_bfloat16*)y, (const half*)suh0, xh0, (const half*)suh1, xh1,
                      (const half*)suh2, xh2, dim, k, eps,
                      token_ids, embed_table, vocab);
    if (rc) return rc;
    const int tw0 = 4 * k2_0, tw12 = 4 * k2_12;
    TripleArgs a{xh0, xh1, xh2,
                 static_cast<const uint32_t*>(trellis0), (long long)(n0 / 16) * tw0, 8LL * tw0, (const half*)svh0,
                 y0, y_dtype0, n0,
                 static_cast<const uint32_t*>(trellis1), (long long)(n1 / 16) * tw12, 8LL * tw12, (const half*)svh1,
                 y1, y_dtype1, n1,
                 static_cast<const uint32_t*>(trellis2), (long long)(n2 / 16) * tw12, 8LL * tw12, (const half*)svh2,
                 y2, y_dtype2, n2,
                 nullptr, m, k, 1, p0.wk, 0, pdl};
    return dispatch_triple(k2_0, k2_12, codebook, a, st);
}

// The pair analogue of gb_ling_norm_rot_in_triple (q_a + kv_a / dense gate+up sitepairs): the fused norm launch,
// then the pair's linear kernels (dispatch_pair; the two projections must share the decode plan). Bit-identical
// per element to `glue::rmsnorm`/`glue::add_rmsnorm` + `gb_ling_kda_proj_fused`.
GB_EXPORT int gb_ling_norm_rot_in_pair(const void* x, const void* res, const float* w, void* h_out, void* y,
                                       const void* suh0, const void* suh1,
                                       const void* trellis0, const void* svh0, void* y0, int y_dtype0, int n0,
                                       const void* trellis1, const void* svh1, void* y1, int y_dtype1, int n1,
                                       int m, int k, int k2, int codebook, int dim, float eps,
                                       void* workspace, size_t workspace_bytes, void* stream) {
    using namespace lingproj;
    // The fused norm kernel rotates into the plain layout only; the decode plan reads the fragment layout once
    // the window spans two or more 16-row groups. Refuse those windows (the caller then runs the separate
    // launches) rather than hand the linear kernels a layout they do not read.
    if (group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    if (m < 1 || m > 64 || dim <= 0 || dim > 4096 || dim % 8 != 0 || k <= 0 || k > 4096 || k % 128 != 0 ||
        k != dim || eps <= 0.0f || !x || !w || !y ||
        !shape_ok_k2(k, n0, k2, codebook) || !shape_ok_k2(k, n1, k2, codebook) ||
        !dtype_ok(y_dtype0) || !dtype_ok(y_dtype1) ||
        !suh0 || !suh1 || !trellis0 || !svh0 || !y0 || !trellis1 || !svh1 || !y1 || !workspace)
        return (int)cudaErrorInvalidValue;
    const Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1);
    if (p0.sk != p1.sk || p0.wk != p1.wk) return (int)cudaErrorInvalidValue;
    const size_t xf = xf_bytes(m, k);
    const size_t z0 = p0.sk > 1 ? align256((size_t)p0.sk * m * n0 * sizeof(float)) : 0;
    const size_t z1 = p1.sk > 1 ? align256((size_t)p1.sk * m * n1 * sizeof(float)) : 0;
    if (workspace_bytes < 2 * xf + z0 + z1) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh0 = reinterpret_cast<half*>(ws);
    half* xh1 = reinterpret_cast<half*>(ws + xf);
    float* Z0 = z0 ? reinterpret_cast<float*>(ws + 2 * xf) : nullptr;
    float* Z1 = z1 ? reinterpret_cast<float*>(ws + 2 * xf + z0) : nullptr;
    const bool pdl = pdl_exl3();
    int rc = launch_k(pdl, ling_norm_rot_in_pair_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                      (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, w, (__nv_bfloat16*)h_out,
                      (__nv_bfloat16*)y, (const half*)suh0, xh0, (const half*)suh1, xh1, dim, k, eps);
    if (rc) return rc;
    const int tw = 4 * k2;
    PairArgs a{xh0, xh1,
               static_cast<const uint32_t*>(trellis0), (long long)(n0 / 16) * tw, 8LL * tw, (const half*)svh0,
               y0, y_dtype0, n0,
               static_cast<const uint32_t*>(trellis1), (long long)(n1 / 16) * tw, 8LL * tw, (const half*)svh1,
               y1, y_dtype1, n1,
               Z0, Z1, m, k, p0.sk, p0.wk, 0, pdl,
               nullptr, nullptr, nullptr};
    rc = dispatch_pair(k2, codebook, a, st);
    if (rc) return rc;
    if (p0.sk > 1) {
        rc = gb_exl3_rotate_out_sk(Z0, svh0, nullptr, y0, y_dtype0, m, n0, p0.sk, st);
        if (rc) return rc;
        rc = gb_exl3_rotate_out_sk(Z1, svh1, nullptr, y1, y_dtype1, m, n1, p1.sk, st);
        if (rc) return rc;
    }
    return 0;
}

// y [m, n] = q_b(x [m, k]) with the in-place rmsnorm of x folded into the input rotation: one launch for the
// norm (ling_rmsnorm_rot_in_kernel, glue.cu's exact rmsnorm_k<false> math, bf16 in place) + the rotation into
// xh, then the layer's own decode plan (the linear kernel finishing inline, SK == 1) => two launches instead of
// glue::rmsnorm + gb_exl3_linear_k2's three. Bit-identical per element to the separate launches (same norm
// bits, same xh bytes, same k order, same warp-order sum, same finish). The MLA q_b site of bailing_moe_v3
// (k2 = 7, codebook 2, k = 1536, n = 12288, rows <= 8). Workspace: the rotated input only (xf_bytes).
GB_EXPORT int gb_ling_rmsnorm_linear_bf16(
    const void* x, const float* norm_w,
    const void* trellis, const void* suh, const void* svh,
    void* y,
    int m, int k, int n, int k2, int codebook, float eps,
    void* workspace, size_t workspace_bytes, void* stream) {
    using namespace lingproj;
    if (m < 1 || m > 8 || k <= 0 || k % 128 != 0 || k > 1536 || eps <= 0.0f ||
        !shape_ok_k2(k, n, k2, codebook) || !x || !norm_w || !trellis || !suh || !svh || !y || !workspace)
        return (int)cudaErrorInvalidValue;
    // dispatch_single instantiates these pairs (GB_SINGLE: 16, 12, 10, 7 at codebook 2); check before any launch so an
    // uncovered shape never partially runs (the caller falls back to the separate launches).
    if (!((k2 == 16 || k2 == 12 || k2 == 10 || k2 == 7) && codebook == 2))
        return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(k, n);
    if (p.sk != 1) return (int)cudaErrorInvalidValue;   // the fusion covers the SK == 1 decode plans only
    const size_t xf = xf_bytes(m, k);
    if (workspace_bytes < xf) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    half* xh = reinterpret_cast<half*>(workspace);
    const bool pdl = pdl_exl3();
    int rc = launch_k(pdl, ling_rmsnorm_rot_in_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                      (const __nv_bfloat16*)x, norm_w, (__nv_bfloat16*)x, (const half*)suh, xh, k, k, eps);
    if (rc) return rc;
    const int tw = 4 * k2;
    SingleArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw,
                 (const half*)svh, y, 1, n, nullptr, nullptr, m, k, 1, p.wk, 0, pdl,
                 nullptr, nullptr, 0, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    return dispatch_single(k2, codebook, a, st);
}

// The MLA q_a/kv_a pair and the q_b step together (the `MixerDevice::Mla` site of bailing_moe_v3, decode):
// y0 [m, n0] = q_a(x), y1 [m, n1] = kv_a(x) run as the fused pair (same launches as
// `gb_ling_kda_proj_fused`: the rotate_in_pair / norm+rot_in_pair, then the pair linear into the split
// partials), and the two `gb_exl3_rotate_out_sk` finishes plus the q_b input norm/rotation of
// `gb_ling_rmsnorm_linear_bf16` collapse into ONE launch (`ling_mla_rot_out_qnorm_qb_rot_in_kernel`) that
// reduces the partials (Z1 -> y1, Z0 -> shared), normalises Z0's finish with qa_norm_w into y0 (and shared)
// and rotates it with qb_suh into qb_xh; the q_b linear (its own decode plan, SK == 1) then reads qb_xh.
// Bit-identical per element to `gb_ling_kda_proj_fused` + `gb_ling_rmsnorm_linear_bf16` (or
// `gb_ling_norm_rot_in_pair` + ... when norm_w runs the norm inside). q_a/kv_a: k2 = 10, codebook 2,
// n0 = 1536, n1 = 640 (split-K plans must match); q_b: k = n0, k2 = 7 (or 10), n = 12288, rows <= 8.
// Workspace: the pair's (`pair_workspace_bytes`); qb_xh is the caller's buffer (>= m * n0 * 2 bytes), separate
// from ws (the fused epilogue writes it while the pair's partials are still being read from ws). Returns an
// error for shapes the fusion does not cover: the caller falls back to the separate sequence.
GB_EXPORT int gb_ling_mla_qkv_qb_fused(
    const void* x, int x_dtype,
    const void* res, const float* norm_w, void* h_out, void* y_norm,
    const void* trellis0, const void* suh0, const void* svh0,
    void* y0, int y_dtype0, int n0,
    const void* trellis1, const void* suh1, const void* svh1,
    void* y1, int y_dtype1, int n1,
    const float* qa_norm_w,
    const void* qb_trellis, const void* qb_suh, const void* qb_svh, void* y2,
    int qb_k2, int n_qb,
    int m, int k, int k2, int codebook, float eps,
    void* workspace, size_t workspace_bytes,
    const void* xh_pre0, const void* xh_pre1,
    void* qb_xh, size_t qb_xh_bytes,
    void* stream,
    const int* pair_cnt) {
    using namespace lingproj;
    if (m < 1 || m > 8 || k <= 0 || k % 128 != 0 || n0 <= 0 || n0 % 128 != 0 || n0 > 1536 ||
        n1 <= 0 || n1 % 128 != 0 || n1 > 1024 || n_qb <= 0 || n_qb % 128 != 0 || eps <= 0.0f ||
        !shape_ok_k2(k, n0, k2, codebook) || !shape_ok_k2(k, n1, k2, codebook) ||
        !shape_ok_k2(n0, n_qb, qb_k2, codebook) ||
        !dtype_ok(x_dtype) || !dtype_ok(y_dtype0) || !dtype_ok(y_dtype1) ||
        !trellis0 || !suh0 || !svh0 || !y0 || !trellis1 || !suh1 || !svh1 || !y1 ||
        !qa_norm_w || !qb_trellis || !qb_suh || !qb_svh || !y2 || !workspace ||
        !qb_xh || qb_xh_bytes < (size_t)m * n0 * 2)
        return (int)cudaErrorInvalidValue;
    if (y_dtype0 != BF16 || y_dtype1 != BF16) return (int)cudaErrorInvalidValue;
    if (!((k2 == 10 && codebook == 2) || (k2 == 8 && codebook == 2) || (k2 == 7 && codebook == 2) ||
          (k2 == 6 && codebook == 2) || (k2 == 5 && codebook == 2)))
        return (int)cudaErrorInvalidValue;
    if (!((qb_k2 == 10 && codebook == 2) || (qb_k2 == 7 && codebook == 2)))
        return (int)cudaErrorInvalidValue;
    // The fused MLA epilogue's per-column-block counters are pair_cnt[0..32) + pair_cnt[32] (33 ints); require the
    // grid's column blocks to fit.
    if (pair_cnt && ((n0 + n1) / 128 > 32)) return (int)cudaErrorInvalidValue;
    const Plan p0 = plan_for(k, n0), p1 = plan_for(k, n1), pq = plan_for(n0, n_qb);
    if (p0.sk != p1.sk || p0.wk != p1.wk || p0.sk <= 1 || pq.sk != 1) return (int)cudaErrorInvalidValue;
    if ((xh_pre0 == nullptr) != (xh_pre1 == nullptr)) return (int)cudaErrorInvalidValue;
    if (xh_pre0 && group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;
    if (norm_w && (xh_pre0 || !x || !y_norm)) return (int)cudaErrorInvalidValue;
    if (!norm_w && !xh_pre0 && !x) return (int)cudaErrorInvalidValue;
    const size_t xf = xf_bytes(m, k);
    const size_t z0 = align256((size_t)p0.sk * m * n0 * sizeof(float));
    const size_t z1 = align256((size_t)p1.sk * m * n1 * sizeof(float));
    if (workspace_bytes < 2 * xf + z0 + z1) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh0 = xh_pre0 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre0)) : reinterpret_cast<half*>(ws);
    half* xh1 = xh_pre1 ? reinterpret_cast<half*>(const_cast<void*>(xh_pre1)) : reinterpret_cast<half*>(ws + xf);
    float* Z0 = reinterpret_cast<float*>(ws + 2 * xf);
    float* Z1 = reinterpret_cast<float*>(ws + 2 * xf + z0);
    const bool pdl = pdl_exl3();
    if (norm_w) {
        int rc = launch_k(pdl, ling_norm_rot_in_pair_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                          (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, norm_w, (__nv_bfloat16*)h_out,
                          (__nv_bfloat16*)y_norm, (const half*)suh0, xh0, (const half*)suh1, xh1, k, k, eps);
        if (rc) return rc;
    } else if (!xh_pre0) {
        int rc = group_tiles(m) >= 2 ? rotate_in_frag_pair(x, x_dtype, suh0, xh0, suh1, xh1, m, k, st, pdl)
                                     : rotate_in_pair(x, x_dtype, suh0, xh0, suh1, xh1, m, k, st, pdl);
        if (rc) return rc;
    }
    const int tw = 4 * k2;
    // The fused MLA epilogue runs inside the pair's last CTA when the plan's block is the native 128 threads
    // (WK = 4) and the caller supplied the self-resetting grid counter; otherwise the separate epilogue launch runs
    // (same bits, one launch more).
    const bool mla_epi = pair_cnt != nullptr && p0.wk == 4 && group_tiles(m) < 2;
    PairArgs a{xh0, xh1,
               static_cast<const uint32_t*>(trellis0), (long long)(n0 / 16) * tw, 8LL * tw, (const half*)svh0,
               y0, y_dtype0, n0,
               static_cast<const uint32_t*>(trellis1), (long long)(n1 / 16) * tw, 8LL * tw, (const half*)svh1,
               y1, y_dtype1, n1,
               Z0, Z1, m, k, p0.sk, p0.wk, 0, pdl,
               nullptr, nullptr, nullptr,
               mla_epi ? qa_norm_w : nullptr,
               mla_epi ? (const half*)qb_suh : nullptr,
               mla_epi ? (half*)qb_xh : nullptr,
               mla_epi ? const_cast<int*>(pair_cnt) : nullptr, eps};
    int rc = dispatch_pair(k2, codebook, a, st);
    if (rc) return rc;
    if (!mla_epi) {
        rc = launch_k(pdl, ling_mla_rot_out_qnorm_qb_rot_in_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                      Z0, Z1, (const half*)svh0, (const half*)svh1,
                      (__nv_bfloat16*)y0, (__nv_bfloat16*)y1, qa_norm_w, (const half*)qb_suh,
                      (half*)qb_xh, m, n0, n1, p0.sk, eps);
        if (rc) return rc;
    }
    const int twq = 4 * qb_k2;
    SingleArgs b{(half*)qb_xh, static_cast<const uint32_t*>(qb_trellis), (long long)(n_qb / 16) * twq, 8LL * twq,
                 (const half*)qb_svh, y2, 1, n_qb, nullptr, nullptr, m, n0, 1, pq.wk, 0, pdl,
                 nullptr, nullptr, 0, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    return dispatch_single(qb_k2, codebook, b, st);
}

// y [rows, n] fp32 = x [rows, k] bf16 @ w [n, k]^T bf16 for the Ling-3.1 MoE router
// (n = 512, k = 4096, rows any): one warp per output column, 16 warps per CTA, 32
// CTAs (single wave on GB10), rows processed in chunks of 8 with the weight row loaded
// once per column per chunk. Bit-identical per (row, column) to
// `gb_mlag_bf16_linear_f32_kernel` (same k order, same lane stride, same FMA chain,
// same warp reduction, same fp32 store).
GB_EXPORT int gb_ling_bf16_linear_f32(const void* x, const void* w, void* y, int rows, int k, int n,
                                       void* stream) {
    using namespace lingproj;
    if (rows < 0 || n < 1 || k <= 0 || k % 256 != 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    cudaStream_t st = gb_stream(stream);
    const dim3 grid((unsigned)((n + 15) / 16), 1);
    if (rows <= 8) {
        switch (rows) {
            case 1: ling_bf16_linear_f32_kernel<1><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 2: ling_bf16_linear_f32_kernel<2><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 3: ling_bf16_linear_f32_kernel<3><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 4: ling_bf16_linear_f32_kernel<4><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 5: ling_bf16_linear_f32_kernel<5><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 6: ling_bf16_linear_f32_kernel<6><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            case 7: ling_bf16_linear_f32_kernel<7><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
            default: ling_bf16_linear_f32_kernel<8><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n); break;
        }
    } else {
        ling_bf16_linear_f32_kernel<8><<<grid, 512, 0, st>>>((const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (float*)y, rows, k, n);
    }
    return GB_CHECK_LAUNCH();
}

// The trunk lm_head's input norm fused with its input rotation: one launch computes `h = bf16(hidden + res)` and
// `y = rmsnorm(h; w)` with the exact `rmsnorm_k<true>` math (writing both, exactly like `glue::add_rmsnorm`), then
// rotates the normalised row with `suh` into `xh` (fp16) with the exact `ling_rot_in_kernel` math. Bit-identical per
// element to `glue::add_rmsnorm` + the rot_in launch of `gb_exl3_linear_k2`; `gb_ling_exl3_linear_prerot` then runs
// the head's linear on `xh` (no rot_in launch). The last-layer post-MoE site of bailing_moe_v3 and the P2 prefill
// norm sites of the trunk (k = dim = 4096, rows <= 8192: one CTA per row, grid.x = rows, every byte offset is
// `size_t` so the row bound just covers the 8192-row prefill chunk; the per-row static shared arrays are dim-sized
// and independent of m). `res == nullptr` runs plain rmsnorm (no add).
GB_EXPORT int gb_ling_norm_rot_in_single(const void* x, const void* res, const float* w, void* h_out, void* y,
                                         const void* suh, void* xh,
                                         int m, int k, int dim, float eps, void* stream) {
    using namespace lingproj;
    if (m < 1 || m > 8192 || dim <= 0 || dim > 4096 || dim % 8 != 0 || k <= 0 || k > 4096 || k % 128 != 0 ||
        k != dim || eps <= 0.0f || !x || !w || !y || !suh || !xh || (h_out == nullptr) != (res == nullptr))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const bool pdl = pdl_exl3();
    return launch_k(pdl, ling_norm_rot_in_single_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                    (const __nv_bfloat16*)x, (const __nv_bfloat16*)res, w, (__nv_bfloat16*)h_out,
                    (__nv_bfloat16*)y, (const half*)suh, (half*)xh, dim, k, eps);
}

// The P2 q_a -> q_b step's rmsnorm fused with the q_b input rotation: one launch computes `y = rmsnorm(x; w)`
// with the exact `rmsnorm_k<false>` math (bf16 in place via `y` aliasing `x`) and rotates the normalised row with
// `suh` into `xh` (fp16) with the exact `ling_rot_in_kernel` math (the `ling_rmsnorm_rot_in_kernel` body).
// Bit-identical per element to `glue::rmsnorm` + the `gb_glm_p2_rotate` launch
// `glm_p2::ling_linear_parts` runs; the caller then runs `gb_ling_p2_gemm` on `xh`. The MLA q_b site of
// bailing_moe_v3 (k = dim = q_lora_rank <= 1536, rows <= 8192; one CTA per row, size_t offsets throughout).
GB_EXPORT int gb_ling_rmsnorm_rot_in(const void* x, const float* norm_w, void* y, const void* suh, void* xh,
                                     int m, int dim, float eps, void* stream) {
    using namespace lingproj;
    if (m < 1 || m > 8192 || dim <= 0 || dim > 1536 || dim % 8 != 0 || dim % 128 != 0 || eps <= 0.0f ||
        !x || !norm_w || !y || !suh || !xh)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const bool pdl = pdl_exl3();
    return launch_k(pdl, ling_rmsnorm_rot_in_kernel, dim3((unsigned)m, 1), dim3(256), 0, st,
                    (const __nv_bfloat16*)x, norm_w, (__nv_bfloat16*)y, (const half*)suh, (half*)xh, dim, dim, eps);
}

// The P2 dense FFN down_proj step's SwiGLU fused with the down input rotation: one launch computes the exact
// `ew_vec_k<OpSwiglu>` element of g/u (silu_f(g) * u rounded to bf16; the `ling_silu_mul_rot_in_kernel` body)
// and rotates it with `suh` into `xh` (fp16) with the exact `ling_rot_in_kernel` math. Bit-identical per element
// to `glue::swiglu` + the `gb_glm_p2_rotate` launch `glm_p2::ling_linear_parts` runs; the caller then runs
// `gb_ling_p2_gemm` on `xh`. The dense down_proj site of bailing_moe_v3 (k = dense_intermediate <= 10240,
// rows <= 8192; grid.x = m <= 8192 fits the grid limit and the store offsets are (size_t)).
GB_EXPORT int gb_ling_silu_mul_rot_in(const void* g, const void* u, const void* suh, void* xh,
                                      int m, int k, void* stream) {
    using namespace lingproj;
    if (m < 1 || m > 8192 || k <= 0 || k % 128 != 0 || !g || !u || !suh || !xh)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const bool pdl = pdl_exl3();
    const int gy_single = (k / 128 + 3) / 4;
    const dim3 grid((unsigned)m, (unsigned)gy_single);
    // the P2 GEMM reads the plain [m, k] layout (gb_glm_p2_rotate's), whatever m is
    return launch_k(pdl, ling_silu_mul_rot_in_kernel<false>, grid, dim3(128), 0, st,
                    (const __nv_bfloat16*)g, (const __nv_bfloat16*)u, (const half*)suh, (half*)xh, k, m);
}

// The linear half of `gb_exl3_linear_k2` on a caller-provided rotated input `xh` (fp16 [m, k], e.g. written by
// `gb_ling_norm_rot_in_single`): the same decode plan, the same k order, the same warp-order sum and the same finish,
// so `y` is bit-identical to `gb_exl3_linear_k2` on `x` after its own rot_in. Covers the non-fragment layout
// (m <= 16) and SK == 1 plans (the trunk lm_head: k2 = 12, codebook 2, n = vocab). `workspace` is the caller's decode
// workspace (>= the rotated input's bytes); `xh` may be `workspace` itself. Returns cudaErrorInvalidValue for a shape
// the fusion does not cover: the caller falls back to the separate launches.
GB_EXPORT int gb_ling_exl3_linear_prerot(const void* trellis, const void* svh, const void* bias, void* y, int y_dtype,
                                         int m, int k, int n, int k2, int codebook,
                                         const void* xh, void* workspace, size_t workspace_bytes, void* stream) {
    using namespace lingproj;
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(y_dtype) ||
        !trellis || !svh || !y || !xh || !workspace)
        return (int)cudaErrorInvalidValue;
    if (group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;   // the non-fragment rotation layout only
    cudaStream_t st = gb_stream(stream);
    const Plan p = plan_for(k, n);
    if (p.sk != 1) return (int)cudaErrorInvalidValue;             // finishes inline (no split partials)
    if (workspace_bytes < xf_bytes(m, k)) return (int)cudaErrorInvalidValue;
    const int tw = 4 * k2;
    SingleArgs a{(const half*)xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw,
                 (const half*)svh, y, y_dtype, n, nullptr, nullptr, m, k, 1, p.wk, 0, pdl_exl3(),
                 nullptr, nullptr, 0, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    return dispatch_single(k2, codebook, a, st);
}

// Bytes of workspace gb_ling_topk_f16 needs (0 for an unsupported shape, more than 64 rows included): 256 bytes of int32 fused-combine counters
// (64 rows max) at offset 0, then the stage-1 pools of `gb_glm_topk_f16_workspace_bytes`.
GB_EXPORT size_t gb_ling_topk_f16_workspace_bytes(int rows, int valid, int count) {
    using namespace lingproj;
    if (rows <= 0 || rows > 64 || valid <= 0 || count <= 0 || count > 64) return 0;
    // fixed layout: [0, 256) holds the 64 int32 self-resetting per-row combine counters and [256, ...) the stage-1
    // pools. The counters sit in a region the pools never touch, so varying `rows`/`count` across calls on one buffer
    // cannot leave candidate bits where `row_cnt` is read (the old row-tail layout put `row_cnt` inside a previous
    // call's pool when `rows` shrank between steps).
    return 256 + (size_t)rows * ltk_topk_nchunks(valid) * ltk_topk_p(count) * sizeof(ltk_u64);
}

// The exact per-row top-`count` of fp16 logits `[rows, stride]` over columns 0..valid by (value DESC, id ASC), in ONE
// launch: the stage-1 CTAs write their pool candidates and the row's LAST CTA folds them (the stage-2 body) in place.
// Bit-identical ids/vals to `gb_glm_topk_f16` on the same inputs. `workspace` is `gb_ling_topk_f16_workspace_bytes`
// bytes, 16-byte aligned.
GB_EXPORT int gb_ling_topk_f16(const void* logits, int rows, int stride, int valid, int count, int* ids, float* vals,
                               void* workspace, size_t ws_bytes, void* stream) {
    using namespace lingproj;
    // rows <= 64: the counter region at the head of the workspace holds 64 int32 counters, and row 64's would be the
    // first pool's candidates
    if (rows < 0 || rows > 64 || valid < 1 || valid > stride || count < 1 || count > 64 || count > valid)
        return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (!logits || !ids || !vals || !workspace || !aligned16(workspace)) return (int)cudaErrorInvalidValue;
    if (ws_bytes < gb_ling_topk_f16_workspace_bytes(rows, valid, count)) return (int)cudaErrorInvalidValue;
    int* row_cnt = (int*)workspace;
    ltk_u64* ws = (ltk_u64*)((char*)workspace + 256);
    const int p = ltk_topk_p(count);
    if (p == 16) return launch_ling_topk<16>(logits, rows, stride, valid, count, ids, vals, ws, row_cnt, stream);
    if (p == 32) return launch_ling_topk<32>(logits, rows, stride, valid, count, ids, vals, ws, row_cnt, stream);
    return launch_ling_topk<64>(logits, rows, stride, valid, count, ids, vals, ws, row_cnt, stream);
}

}  // extern "C"
