// gb-nvcc: --expt-relaxed-constexpr
// EXL3 linear layer: y = ((x * suh) H_K . W_q . H_N) * svh (+ bias), H = 128-block Sylvester Hadamard / sqrt(128).
//
// Ported from TensorFold's cuda/exl3/linear.cu (MIT, pinned 9cd52ab; see THIRD_PARTY_NOTICES.md) with the ATen
// wrappers replaced by plain C-ABI launchers. The device code (decode straight into mma B fragments, fixed K plan
// from (K, N) alone, fixed-order reductions) is TensorFold's; design cross-checked against ExLlamaV3's kernels.
//
// ROW INVARIANCE (decode path, gb_exl3_linear, 1..128 rows): a row's output bits do not depend on the other rows
// or on M. mma.sync keeps rows apart; the K split (SK) and warps per block (WK) come from (K, N) only; every sum
// (over k tiles in a warp, over warps, over splits) runs in a fixed order, and there are no atomics at all: a layer
// whose N is too narrow to fill the GPU splits K, writes the fp32 partials to the workspace and a second kernel
// adds them in split order.
//
// ABI conventions: x/y/xh pointers 16-byte aligned, K and N multiples of 128, dtype codes F16=0, BF16=1, F32=2,
// codebook codes 3INST=0, MCG=1, MUL1=2, `bits` an integer 1..8 (trellis [K/16, N/16, 16*bits] int16, row-major;
// the kernels read it as int32 words in place, no repack). The `k2` variants (gb_exl3_linear_k2 /
// gb_exl3_reconstruct_k2) take half-bit units: even k2 = 2 * bits in 2..16 with any codebook, odd k2 = 3 / 5
// / 7 (1.5 / 2.5 / 3.5 bits) with the mul1 codebook. Every launcher returns 0 or a cudaError_t and never
// allocates or synchronizes.

#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp8.h>

#include "common.cuh"
#include "cuda_caps.cuh"
#include "pdl.cuh"
#include "exl3_linear_decode.cuh"

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#define GB_EXL3_NVFP4 1
#else
#define GB_EXL3_NVFP4 0
#endif

using namespace gbx;

namespace {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

constexpr int kMaxRows = 128;

// Programmatic dependent launch (pdl.cuh): the decode chain rot_in -> linear -> rot_out; only timing changes.
using gbp_pdl::pdl_wait;
using gbp_pdl::pdl_trigger;
using gbp_pdl::prefetch_l2;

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

// The `glue::swiglu` element `bf16(silu(g) * u)` with the exact RN operations that TU's --fmad=false build uses (silu_f
// is `x / (1 + expf(-x))`, one rounding each; glue.cu's OpSwiglu rounds the product once to bf16).
__device__ __forceinline__ float swiglu_bf16(float g, float u) {
    const float sg = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
    const unsigned short h = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(sg, u)));
    return __uint_as_float((uint32_t)h << 16);
}

// The finished outputs of one row's 128 columns from their fp32 sums (4 a lane): H / sqrt(128), * svh, + bias.
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        if (bias) v[j] += __half2float(bias[col + j]);
    }
}

// A lane's words of one k step: at 1, 2, 3 (1.5 bpw), 5 (2.5 bpw) and 7 (3.5 bpw) bits the warp loads the step
// together and each lane takes its words by shuffle out of the step's 8 * TW words.
template <int K2>
__host__ __device__ constexpr bool step_shuffled() {
    return K2 == 2 || K2 == 4 || K2 == 3 || K2 == 5 || K2 == 7;
}

// Registers a lane holds for one k step of JN tiles (the whole 8-tile block row, or a column half of it). The
// shuffle form holds the step as whole 32-lane word rows, so `JN * TW` words round **up**: at 3 (1.5 bpw), 5 and 7 bits
// a half step is 48 / 80 / 112 words, i.e. 2 / 3 / 4 rows, not 1 / 2 / 3 — truncating there lost the words past the
// first row for tiles 1..JN-1 of the half (m = 64 at 1.5 bpw decoded to garbage).
template <int K2, int JN = 8>
__host__ __device__ constexpr int step_regs() {
    return step_shuffled<K2>() ? (JN * tile_words<K2>() + 31) / 32 : JN * lane_words<K2>();
}

template <int K2, int JN = 8>
__device__ __forceinline__ void load_step(const uint32_t* step, int lane, uint32_t (&raw)[step_regs<K2, JN>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (step_shuffled<K2>()) {
#pragma unroll
        // a rounded-up last row reads past the step's `JN * TW` words; those lanes hold the next tile's words, which the
        // shuffle never selects (and at the trellis' end would be out of bounds), so they read as zero
        for (int c = 0; c < step_regs<K2, JN>(); ++c) {
            const int i = c * 32 + lane;
            raw[c] = (i < JN * TW) ? __ldg(step + i) : 0u;
        }
    } else {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int j = 0; j < JN; ++j)
#pragma unroll
            for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + (word + q) % TW);
    }
}

// One j of a half-integer step (K2 = 3, 5, 7): the lane's words of tile j out of the step's 8 * TW words, two shuffles
// a word. `lane` fixes the lane's first word (`lane_start`), so the requested word is j * TW + (word + q) % TW — the
// words `step_lane_words`' inline form loads. TW < 32, so a tile starts in one of the step's 32-lane rows (compile time
// from j) and spans at most the next one: the shuffle source lane is the runtime index.
template <int K2, int J, int SR, int LW>
__device__ __forceinline__ void step_lane_words_half(const uint32_t (&raw)[SR], int lane, uint32_t (&w)[LW]) {
    constexpr int TW = tile_words<K2>();
    constexpr int W0 = (J * TW) / 32;
    if constexpr (W0 >= SR) {
        // Dead switch case of a shorter step (j < JN never reaches it): do not index raw past its end.
        (void)raw;
        (void)lane;
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = 0u;
    } else {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            const int idx = J * TW + (word + q) % TW;
            const uint32_t a = __shfl_sync(0xffffffffu, raw[W0], idx & 31);
            if constexpr (W0 + 1 < SR) {
                const uint32_t b = __shfl_sync(0xffffffffu, raw[W0 + 1], idx & 31);
                w[q] = (idx < (W0 + 1) * 32) ? a : b;
            } else {
                w[q] = a;
            }
        }
    }
}

// Tile j's lane words from a loaded step; prev: the lane's first window starts in the word before its own (K2 = 2, 4).
template <int K2, int JN = 8>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[step_regs<K2, JN>()], int j, int lane, bool prev,
                                                uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (K2 == 2 || K2 == 4) {
        static_assert(LW == 2, "a lane's windows span two words at 1 and 2 bits");
        constexpr int LPW = 8 / K2;                  // lanes whose windows end in the same word
        const uint32_t r = raw[j * TW / 32];
        const int base = (j * TW) % 32;
        const uint32_t own = __shfl_sync(0xffffffffu, r, base + lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, base + (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;                      // a window inside one word never reads w[1]
    } else if constexpr (K2 == 3 || K2 == 5 || K2 == 7) {
        (void)prev;
        constexpr int SR = step_regs<K2, JN>();
        switch (j) {
            case 0: step_lane_words_half<K2, 0, SR, LW>(raw, lane, w); break;
            case 1: step_lane_words_half<K2, 1, SR, LW>(raw, lane, w); break;
            case 2: step_lane_words_half<K2, 2, SR, LW>(raw, lane, w); break;
            case 3: step_lane_words_half<K2, 3, SR, LW>(raw, lane, w); break;
            case 4: step_lane_words_half<K2, 4, SR, LW>(raw, lane, w); break;
            case 5: step_lane_words_half<K2, 5, SR, LW>(raw, lane, w); break;
            case 6: step_lane_words_half<K2, 6, SR, LW>(raw, lane, w); break;
            default: step_lane_words_half<K2, 7, SR, LW>(raw, lane, w); break;
        }
    } else {
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = raw[j * LW + q];
    }
}

// xh [M, K] fp16 = (x * suh) H / sqrt(128), fp32 inside, fp16 out. One warp a 128-wide block of one row.
__global__ void __launch_bounds__(128) rot_in_kernel(const void* __restrict__ x, int x_dtype,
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

// Three rot_in rotations of ONE input x [M, K] (the Q/K/V projections share the layer's input): each output is
// rot_in_kernel's exact body (same 128-wide warp block, same arithmetic), so the bits equal three calls of rot_in_kernel
// with only one read of x and one launch.
__global__ void __launch_bounds__(128) rot_in_triple_kernel(const void* __restrict__ x, int x_dtype,
                                                            const half* __restrict__ suh_q, const half* __restrict__ suh_k,
                                                            const half* __restrict__ suh_v, half* __restrict__ xh_q,
                                                            half* __restrict__ xh_k, half* __restrict__ xh_v, int K) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * K + k;
    float raw[4], s[4], v[4];
    load4(x, x_dtype, at, raw);
    load4(suh_q, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh_q, F16, at, v);
    load4(suh_k, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh_k, F16, at, v);
    load4(suh_v, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh_v, F16, at, v);
}

// rot_in_kernel over the bf16 SwiGLU of two gate/up rows: xh [M, K] fp16 = rot_in(bf16(silu(gate) * up)). The SwiGLU
// element is glue::swiglu's `OpSwiglu` exactly (swiglu_bf16), the rotation is rot_in_kernel's body, so the result is
// `glue::swiglu` followed by `gb_exl3_rotate_in` bit for bit, with no `[M, K]` bf16 intermediate in DRAM.
__global__ void __launch_bounds__(128) rot_in_swiglu_kernel(const void* __restrict__ gate, const void* __restrict__ up,
                                                            const half* __restrict__ suh, half* __restrict__ xh, int K) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * K + k;
    float g[4], u[4], s[4], v[4];
    load4(gate, BF16, at, g);
    load4(up, BF16, at, u);
    load4(suh, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = swiglu_bf16(g[j], u[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, at, v);
}

// The same rotated input in the mma's A-fragment order, for the decode kernel: xf is [ceil(M / 16)][K / 16][32 lanes][4 words],
// lane (g, t) of a 16 x 16 tile holding the words a0 = (row g, columns 2t, 2t + 1), a1 = (row g + 8, same), a2 = (row g,
// columns 2t + 8, 2t + 9), a3 = (row g + 8, same), so a warp loads a tile's fragment in one 512-byte read instead of four
// scattered ones. Rows past M (the last tile's) repeat row M - 1; their outputs are dropped. The values are exactly rot_in's.
__global__ void __launch_bounds__(128) rot_in_frag_kernel(const void* __restrict__ x, int x_dtype,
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

// y [M, N] = (c H / sqrt(128)) * svh + bias, c the fp32 sum of SK partials c + q * M * N added in order q = 0, 1, ...
// (SK = 1 for the prefill epilogue, the K splits of the decode path otherwise). One warp a 128-wide block of one row.
__global__ void __launch_bounds__(128) rot_out_kernel(const float* __restrict__ c, const half* __restrict__ svh,
                                                      const half* __restrict__ bias, void* __restrict__ y,
                                                      int y_dtype, int M, int N, int SK) {
    pdl_wait();                                  // c is the predecessor's output; first, early exits included
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= N) return;
    const int col = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * N + col;
    float4 s = __ldcg(reinterpret_cast<const float4*>(c + at));
    for (int q0 = 1; q0 < SK; q0 += 8) {          // a chunk's loads are issued together, the adds stay in order
        float4 u[8];
#pragma unroll
        for (int d = 0; d < 8; ++d)
            if (q0 + d < SK) u[d] = __ldcg(reinterpret_cast<const float4*>(c + (size_t)(q0 + d) * M * N + at));
#pragma unroll
        for (int d = 0; d < 8; ++d)
            if (q0 + d < SK) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
    }
    pdl_trigger();
    float v[4] = {s.x, s.y, s.z, s.w};
    finish(v, lane, svh, bias, col);
    store4(y, y_dtype, at, v);
}

// Same arithmetic as rot_out_kernel, a block's worth of rows and 16 Hadamard blocks (2048 columns) at a time: the
// launch grid is (M / kRotRows, ceil(N / 2048)) instead of (M, ceil(N / 512)), so a wide prefill slice issues fewer
// blocks and each warp reuses its svh / bias columns across kRotRows rows (the loads stay L1 hot, the stores coalesce
// the same way). The per-row body is rot_out_kernel's source unchanged (finish(), same load and add order, same
// store), just 8 values a lane over a 16-lane half-warp (same butterfly stages, so the same bits). `rs` (when not
// null) multiplies the finish by rs[row] * wscale: the FP8 prefill's dequantization scale (per-row activation scale
// times the weight scale), which the narrow kernel never needs.
constexpr int kRotRows = 8;

__device__ __forceinline__ void finish_scaled(float (&v)[4], int lane, const half* svh, const half* bias, int col,
                                             float s) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * (HAD_SCALE * s) * __half2float(__ldg(svh + col + j));
        if (bias) v[j] += __half2float(bias[col + j]);
    }
}

// Streaming store of one row's 8 finished values (see rot_out_wide_kernel): `y` is read once by the next layer, so its
// lines should leave L2 first instead of displacing the `c` plane the same launch is still reading. One 16-byte
// vector store for bf16 / fp16, two for fp32.
__device__ __forceinline__ void store8_cs(void* p, int dtype, size_t i, const float (&v)[8]) {
    if (dtype == F32) {
        __stcs(reinterpret_cast<float4*>(static_cast<float*>(p) + i), make_float4(v[0], v[1], v[2], v[3]));
        __stcs(reinterpret_cast<float4*>(static_cast<float*>(p) + i + 4), make_float4(v[4], v[5], v[6], v[7]));
    } else {
        uint4 u;
        if (dtype == BF16) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 c = __floats2bfloat162_rn(v[4], v[5]), d = __floats2bfloat162_rn(v[6], v[7]);
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            u.z = *reinterpret_cast<const uint32_t*>(&c);
            u.w = *reinterpret_cast<const uint32_t*>(&d);
            __stcs(reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p) + i), u);
        } else {
            const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
            const half2 c = __floats2half2_rn(v[4], v[5]), d = __floats2half2_rn(v[6], v[7]);
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            u.z = *reinterpret_cast<const uint32_t*>(&c);
            u.w = *reinterpret_cast<const uint32_t*>(&d);
            __stcs(reinterpret_cast<uint4*>(static_cast<half*>(p) + i), u);
        }
    }
}

// One lane's four contiguous `c` elements, read with the streaming hint both epilogues use. The GEMM result is fp32 on
// the fp16 and decode arms and bf16 on the FP8 arm (cublasLt accumulates in fp32 and rounds once on the store, see
// run_fp8_gemm): the bf16 plane is the same numbers in half the bytes, and the conversion is exact in the direction that
// matters (bf16 -> float is lossless), so the Hadamard / scale / bias math below still runs entirely in float.
template <typename CT>
__device__ __forceinline__ float4 ldcg4(const CT* __restrict__ c, size_t at) {
    if constexpr (sizeof(CT) == 4) {
        return __ldcg(reinterpret_cast<const float4*>(c + at));
    } else {
        const uint2 u = __ldcg(reinterpret_cast<const uint2*>(c + at));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

template <typename CT>
__device__ __forceinline__ void ldcg8(const CT* __restrict__ c, size_t at, float (&v)[8]) {
    if constexpr (sizeof(CT) == 4) {
        const float4 a = __ldcg(reinterpret_cast<const float4*>(c + at));
        const float4 b = __ldcg(reinterpret_cast<const float4*>(c + at + 4));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const uint4 u = __ldcg(reinterpret_cast<const uint4*>(c + at));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    }
}

// Load 8 contiguous halfs (one uint4) into floats.
__device__ __forceinline__ void load8_half(const half* __restrict__ p, float (&f)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const half2* h2 = reinterpret_cast<const half2*>(&u);
    const float2 a = __half22float2(h2[0]);
    const float2 b = __half22float2(h2[1]);
    const float2 c = __half22float2(h2[2]);
    const float2 d = __half22float2(h2[3]);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

__device__ __forceinline__ void bfly2f(float& x, float& y) {
    const float a = x + y, b = x - y;
    x = a;
    y = b;
}

// 128-point Walsh-Hadamard on 8 values a lane across a 16-lane half-warp: the same butterfly stages as fwht128
// (element index bits 0..6 in order, `lo' = lo + hi`, `hi' = lo - hi`), with the bottom three bits local instead of
// two, so every result bit matches fwht128's. `mask` is the full warp (all 32 lanes stay converged; xor partners
// never cross the 16-lane half).
__device__ __forceinline__ void fwht128_x8(float (&v)[8], int lane16, unsigned mask) {
    bfly2f(v[0], v[1]); bfly2f(v[2], v[3]); bfly2f(v[4], v[5]); bfly2f(v[6], v[7]);
    bfly2f(v[0], v[2]); bfly2f(v[1], v[3]); bfly2f(v[4], v[6]); bfly2f(v[5], v[7]);
    bfly2f(v[0], v[4]); bfly2f(v[1], v[5]); bfly2f(v[2], v[6]); bfly2f(v[3], v[7]);
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float o = __shfl_xor_sync(mask, v[j], m);
            v[j] = (lane16 & m) ? o - v[j] : v[j] + o;
        }
    }
}

// Wide rot_out: 8 columns a lane, 16 lanes (a half-warp) a 128-wide Hadamard block, so each thread reads one 16-byte
// vector of `c` per row (uint4 bf16 / two float4 fp32) and writes one 16-byte vector of `y` (two for fp32) instead of
// half that, halving the LDG/STG instruction count and the per-column svh / bias loads. A block's 8 warps cover
// 16 blocks = 2048 columns and kRotRows rows; grid = (ceil(M / kRotRows), ceil(N / 2048)). Arithmetic is unchanged
// (same butterfly order, same scale / bias expression order), so the output bits equal rot_out_kernel's.
template <typename CT>
__global__ void __launch_bounds__(256) rot_out_wide_kernel(const CT* __restrict__ c, const half* __restrict__ svh,
                                                           const half* __restrict__ bias, void* __restrict__ y,
                                                           int y_dtype, int M, int N, int SK,
                                                           const float* __restrict__ rs, float wscale) {
    pdl_wait();                                  // c is the predecessor's output; first, early exits included
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb_warp = ((int)blockIdx.y * 8 + warp) * 2;   // this warp's two 128-column blocks
    if (nb_warp * 128 >= N) return;              // whole warp out of range
    const int r0 = (int)blockIdx.x * kRotRows;
    pdl_trigger();
    const int half = lane >> 4, lane16 = lane & 15;
    const int nb = nb_warp + half;
    const int col = nb * 128 + 8 * lane16;
    // A tail warp's second half can sit past N: those lanes stay in the warp (full-mask shuffles stay valid and their
    // xor partners are inside their own 16-lane half) but skip every load and store.
    const bool active = col < N;
    // finish() / finish_scaled()'s svh and bias columns depend only on `col`, not on the row: load each once for the
    // kRotRows rows instead of kRotRows times (same values, same expression order, same bits).
    float svcol[8] = {0, 0, 0, 0, 0, 0, 0, 0}, bcol[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
        load8_half(svh + col, svcol);
        if (bias) {
            load8_half(bias + col, bcol);
        }
    }
#pragma unroll
    for (int i = 0; i < kRotRows; ++i) {
        const int row = r0 + i;
        if (row >= M) break;
        const size_t at = (size_t)row * N + col;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (active) {
            ldcg8<CT>(c, at, v);
            for (int q0 = 1; q0 < SK; q0 += 4) {  // a chunk's loads are issued together, the adds stay in order
                float u[4][8];
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    if (q0 + d < SK) ldcg8<CT>(c, (size_t)(q0 + d) * M * N + at, u[d]);
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    if (q0 + d < SK) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] += u[d][j];
                    }
            }
        }
        fwht128_x8(v, lane16, 0xffffffffu);
        if (!active) continue;
        if (rs) {
            const float srow = rs[row] * wscale;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * (HAD_SCALE * srow) * svcol[j];
                if (bias) v[j] += bcol[j];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * HAD_SCALE * svcol[j];
                if (bias) v[j] += bcol[j];
            }
        }
        store8_cs(y, y_dtype, at, v);
    }
}

// --- rot_out + the query RoPE rotation in one pass (wave-4 minion 1) ----------------------------------------------
//
// The Q projection's epilogue was two launches and three full passes over the [M, N] query matrix: `rot_out` read the
// GEMM's fp32 `c`, wrote the fp16 query, and `q_rope_rot_f16` read that back and rewrote it in place. At N = 32768,
// M = 4096 that is 268 MB written and 268 MB read again per layer (40 layers: 21.4 GB of pure round trip, `rot_out_wide`
// 432 ms + `q_rope_rot_f16` 182 ms of a 7.5 s prefill on GB10). This kernel applies the second transform in registers: it
// reads each 128-column block of `c` once, runs `rot_out`'s Hadamard/scale/bias, rounds to fp16 exactly where the store
// would have (so the bytes the next stage sees are the bytes it always saw), redistributes the 64-column halves across the
// warp into `q_rope_rot_f16`'s lane layout through shuffles (the bits never leave registers), applies the 64-point Hadamard
// and the YaRN pair rotation, and stores the final query once. Output is bit for bit `rot_out` + `q_rope_rot_f16`.
//
// Geometry: a head is 512 halfs = 8 blocks of 64 halfs (`t = 0..7`); blocks `t = 0..6` take the 64-point Hadamard (equal to
// `H_64 / 8`), block `t = 7` takes only the pair rotation. A 128-column block is two of those 64-blocks (`t = 2 * (nb & 3) +
// s`), and each warp owns one 128-column block, so `nb & 3` is the block's index inside its head.
//
// `do_rot == 0` keeps the 64-point Hadamards out (the caller already rotated the query) and still applies the pair rotation
// to block `t = 7`, exactly as `q_rope_rot_f16` does. `row_pos` (when not null) carries one position a row; otherwise the
// positions are `pos0 + row * pos_step`.
template <typename CT>
__global__ void __launch_bounds__(256) rot_out_q_rope_f16_kernel(
    const CT* __restrict__ c, const half* __restrict__ svh, const half* __restrict__ bias, half* __restrict__ q,
    int M, int N, int SK, const float* __restrict__ rs, float wscale, const float* __restrict__ cos_t,
    const float* __restrict__ sin_t, int table_stride, int pos0, int pos_step, int do_rot,
    const int* __restrict__ row_pos) {
    pdl_wait();                                  // c is the predecessor's output; first, early exits included
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = (int)blockIdx.y * 8 + warp;               // the 128-column block
    const int col = nb * 128 + 4 * lane;
    if (col >= N) return;
    const int r0 = (int)blockIdx.x * kRotRows;
    const int nb_local = nb & 3;                             // the 128-block's index inside its head
    half2* q2 = reinterpret_cast<half2*>(q);
    const size_t q_row = (size_t)(N / 2);                    // half2 per query row
    pdl_trigger();
#pragma unroll
    for (int i = 0; i < kRotRows; ++i) {
        const int row = r0 + i;
        if (row >= M) break;
        const size_t at = (size_t)row * N + col;
        float4 s = ldcg4<CT>(c, at);
        for (int q0 = 1; q0 < SK; q0 += 8) {      // a chunk's loads are issued together, the adds stay in order
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < SK) u[d] = ldcg4<CT>(c, (size_t)(q0 + d) * M * N + at);
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < SK) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
        }
        float v[4] = {s.x, s.y, s.z, s.w};
        if (rs) finish_scaled(v, lane, svh, bias, col, rs[row] * wscale);
        else finish(v, lane, svh, bias, col);
        // the fp16 rounding the unfused chain's store does, so the 64-point Hadamard sees the same inputs
        const half2 pa = __floats2half2_rn(v[0], v[1]);
        const half2 pb = __floats2half2_rn(v[2], v[3]);
        uint32_t ua = *reinterpret_cast<const uint32_t*>(&pa), ub = *reinterpret_cast<const uint32_t*>(&pb);
        const int pos = row_pos ? __ldg(row_pos + row) : pos0 + row * pos_step;
        const float ci = __ldg(cos_t + (size_t)pos * table_stride + lane);
        const float si = __ldg(sin_t + (size_t)pos * table_stride + lane);
        const int sel = lane & 1, half_lane = lane >> 1;
        half2* qr = q2 + (size_t)row * q_row + (size_t)nb * 64;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            // q_rope_rot_f16's layout: a lane holds the half2 at index `lane` of the 64-block. This warp's lane holds
            // half2 2*lane and 2*lane+1 of the 128-block, so sub-block `sb`'s index `lane` lives in lane `sb * 16 +
            // (lane >> 1)` — taken by shuffle, so the fp16 bits move exactly as they are.
            const int src = sb * 16 + half_lane;
            const uint32_t x0 = __shfl_sync(0xffffffffu, ua, src);
            const uint32_t x1 = __shfl_sync(0xffffffffu, ub, src);
            uint32_t u = sel ? x1 : x0;
            half2 h = *reinterpret_cast<const half2*>(&u);
            const int t = 2 * nb_local + sb;
            if (t == 7) {                            // the pair rotation, no Hadamard (q_rope_rot_f16's `h[7]`)
                const float2 ab = __half22float2(h);
                h = __floats2half2_rn(ab.x * ci - ab.y * si, ab.y * ci + ab.x * si);
            } else if (do_rot) {                     // the 64-point Hadamard, H_64 / 8
                const float2 ab = __half22float2(h);
                float a = ab.x, b = ab.y;
                {
                    const float p = a + b;
                    b = a - b;
                    a = p;
                }
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const int d = 1 << k;
                    const float sh_a = __shfl_xor_sync(0xffffffffu, a, d);
                    const float sh_b = __shfl_xor_sync(0xffffffffu, b, d);
                    if ((lane >> k) & 1) {
                        a = sh_a - a;
                        b = sh_b - b;
                    } else {
                        a += sh_a;
                        b += sh_b;
                    }
                }
                h = __floats2half2_rn(a * 0.125f, b * 0.125f);
            }
            qr[sb * 32 + lane] = h;
        }
    }
}

// NT 16-row mma passes share every tile decode: a pass's rows only ever meet their own accumulators, so a row's sums
// (over k tiles, over warps, over splits) run in the same order whatever NT (and H) is and its bits do not depend on it.
// NT = 1 is the bandwidth-bound 1..16 row kernel; NT > 1 serves larger windows, where decoding a tile once per pass was
// the cost (the weights are re-read from L1/L2, but decoded into B fragments again every time).
//
// The accumulators of a warp are NT x 8 tiles x 8 floats: 64 NT registers, which is all the register file at NT = 3. With
// H = 2 the warp sweeps its k range twice, once over the left and once over the right 64 columns of the block (each tile
// still decoded exactly once and each accumulator still summed over the same k tiles in the same order), so the
// accumulators are half the size and NT = 3 and 4 fit without spilling. A sweep's per-warp sums are reduced across the
// warps in warp order into shared memory ("stage", 16 NT rows x 128 columns) and the block rotates and stores the rows once
// both halves are in; with split K (SK > 1) a sweep writes its columns of the partials straight to Z.
// (minBlocks = 1: left to itself ptxas caps a 128-thread block of the 2-pass kernel at 128 registers and the wide 3INST and MCG
// trellises then spill a few bytes; asked for one block it uses what the decode needs.)
// The decode kernel's block body: the 128-column tile `nb` of the K split `split` of one layer (the single kernel's block
// (blockIdx.x, blockIdx.y); the grouped kernel's block mapped to its layer's tile). Every sum runs in its fixed order and there
// are no atomics: a block's partials are its layer's whatever launch it came from.
template <int K2, int CB, int WK, int NT, int H, bool FUSE = false>
__device__ __forceinline__ void linear_block(
    const half* __restrict__ xh, const uint32_t* __restrict__ T, long long stride_k, long long stride_nb,
    const half* __restrict__ svh, const half* __restrict__ bias, void* __restrict__ y, int y_dtype,
    float* __restrict__ Z, int M, int K, int N, int SK, int ZM, int nb, int split,
    const void* __restrict__ x_raw = nullptr, int x_dtype = 0, const half* __restrict__ suh = nullptr) {
    // ZM (lane E, the TP splits): write every split's fp32 partials to Z and finish nothing, also when SK == 1 (a rank's share of a
    // parent's K splits can be one split). The partials are the same sums the finishing paths use: the warp-order sum per split.
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr bool FRAG = NT >= 2;                            // the A fragments come in fragment order (see rot_in_frag_kernel)
    constexpr int JN = 8 / H;                                 // 16-column tiles of a sweep
    constexpr int RC = JN * 16;                               // columns of a sweep
    static_assert(H == 1 || H == 2, "a block row is swept whole or in halves");
    static_assert(!FUSE || (NT == 1 && H == 1), "inline rot_in fusion applies only to one-pass decode launches");
    extern __shared__ __align__(16) float red[];              // WK * RH * RC floats, then (H > 1, SK == 1) 16 NT * 128 floats
    const int RH = min(M, 8);                                 // rows of red a warp
    float* stage = red + WK * RH * RC;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = T + nb * stride_nb;
    const int col0 = nb * 128;
    const int s_stride = FUSE ? (K / SK + 8) : 0;
    half* const s_xh = FUSE ? reinterpret_cast<half*>(red) : nullptr;
    if constexpr (FUSE) {
        // Inline Hadamard input rotation into shared memory (`red[]` is not written until the post-loop `__syncthreads()`).
        // Eliminates the separate `rot_in_kernel` launch and global `xh` round-trip with identical fp16 bits.
        pdl_wait();
        const int k_split = K / SK;
        const int k_base = split * k_split;
        const int nblk = k_split >> 7;
        const int total = M * nblk;
        for (int idx = warp; idx < total; idx += WK) {
            const int r = idx / nblk;
            const int b = idx - r * nblk;
            const int kg = k_base + b * 128 + 4 * lane;
            float v[4], s[4];
            load4(suh, F16, kg, s);
            load4(x_raw, x_dtype, (size_t)r * K + kg, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= s[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4(s_xh, F16, (size_t)r * s_stride + b * 128 + 4 * lane, v);
        }
        __syncthreads();
    }
    bool prev = false;
    // The lane's word index and bit offset are loop-invariant: `lane_start` depends only on `lane` and the compile-time
    // K2, so computing them once per block (instead of per k tile, 160-320 iterations) removes redundant integer work.
    int lane_word = 0, lane_offset = 0;
    lane_start<K2>(lane, lane_word, lane_offset);
    if constexpr (K2 == 2 || K2 == 4) {
        prev = lane_word != lane / (8 / K2);
    }

    for (int m0 = 0; m0 < M; m0 += 16 * NT) {
        // each pass's A fragments. One pass (M <= 16) reads its rows from the row-major rotated input, clamped so rows past the end
        // read inside the buffer; more passes read 16-row tiles of the fragment-order input (rot_in_frag_kernel), clamped so passes
        // past the last tile do (their outputs are dropped)
        const half* x0[FRAG ? 1 : NT];
        const half* x1[FRAG ? 1 : NT];
        const uint32_t* xp[FRAG ? NT : 1];
        if constexpr (FRAG) {
#pragma unroll
            for (int p = 0; p < NT; ++p)
                xp[p] = reinterpret_cast<const uint32_t*>(xh) + (size_t)min((m0 >> 4) + p, (M - 1) >> 4) * (K >> 4) * 128 + lane * 4;
        } else if constexpr (FUSE) {
            x0[0] = s_xh + (size_t)min(g, M - 1) * s_stride;
            x1[0] = s_xh + (size_t)min(g + 8, M - 1) * s_stride;
        } else {
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                x0[p] = xh + (size_t)min(m0 + 16 * p + g, M - 1) * K;
                x1[p] = xh + (size_t)min(m0 + 16 * p + g + 8, M - 1) * K;
            }
        }
#pragma unroll 1
        for (int hh = 0; hh < H; ++hh) {
            float acc[NT][JN][2][4];
#pragma unroll
            for (int p = 0; p < NT; ++p)
#pragma unroll
                for (int i = 0; i < JN; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;

            const uint32_t* tile = tiles + (size_t)kt0 * stride_k + (size_t)(hh * JN) * TW;
            // up to 6 bits the next k step's words are loaded while this one is decoded; 7 and 8 bits load per tile
            constexpr bool PF = K2 <= 12;
            constexpr int SR = step_regs<K2, JN>();
            uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
            if constexpr (PF) {
                load_step<K2, JN>(tile, lane, cur);
            } else {
                // 7 and 8 bits load per tile inside the loop: bring the first steps' tiles (a step's JN tiles are contiguous) into L2,
                // 128 bytes a lane, while the predecessor is still running
                constexpr int kLines = JN * TW * 4 / 128;
                static_assert(kLines <= 32, "a step's tiles fit one line a lane");
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    if (s < per_warp && lane < kLines) prefetch_l2(tile + (size_t)s * stride_k + lane * 32);
            }
            if constexpr (!FUSE) pdl_wait();  // xh is the predecessor's output
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i) {
                const int kt = kt0 + i;
                uint32_t a[NT][4];
#pragma unroll
                for (int p = 0; p < NT; ++p) {
                    if constexpr (FRAG) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)kt * 128));
                        a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                    } else if constexpr (FUSE) {
                        const int kt_loc = warp * per_warp + i;
                        a[0][0] = *reinterpret_cast<const uint32_t*>(x0[0] + kt_loc * 16 + 2 * t);
                        a[0][1] = *reinterpret_cast<const uint32_t*>(x1[0] + kt_loc * 16 + 2 * t);
                        a[0][2] = *reinterpret_cast<const uint32_t*>(x0[0] + kt_loc * 16 + 2 * t + 8);
                        a[0][3] = *reinterpret_cast<const uint32_t*>(x1[0] + kt_loc * 16 + 2 * t + 8);
                    } else {
                        a[p][0] = __ldg(reinterpret_cast<const uint32_t*>(x0[p] + kt * 16 + 2 * t));
                        a[p][1] = __ldg(reinterpret_cast<const uint32_t*>(x1[p] + kt * 16 + 2 * t));
                        a[p][2] = __ldg(reinterpret_cast<const uint32_t*>(x0[p] + kt * 16 + 2 * t + 8));
                        a[p][3] = __ldg(reinterpret_cast<const uint32_t*>(x1[p] + kt * 16 + 2 * t + 8));
                    }
                }
                if constexpr (PF) {
                    if (i + 1 < per_warp) load_step<K2, JN>(tile + (size_t)(i + 1) * stride_k, lane, nxt);
                }
#pragma unroll
                for (int j = 0; j < JN; ++j) {
                    uint32_t w[LW];
                    if constexpr (PF) step_lane_words<K2, JN>(cur, j, lane, prev, w);
                    else ldg_lane_words_at<K2>(tile + (size_t)i * stride_k + j * TW, lane_word, w);
                    uint32_t b0[2], b1[2];
                    decode_lane_at<K2, CB>(w, lane_offset, b0, b1);
#pragma unroll
                    for (int p = 0; p < NT; ++p) {
                        mma16816(acc[p][j][0], a[p], b0);
                        mma16816(acc[p][j][1], a[p], b1);
                    }
                }
                if constexpr (PF) {
#pragma unroll
                    for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                }
            }

            pdl_trigger();                                           // xh is read: the successor may launch

            // the warps' sums, added in warp order, one 16-row pass at a time: rows 0-7 and then rows 8-15 of it
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                const int mp = m0 + 16 * p;
                if (mp >= M) break;
                const int R = min(16, M - mp);
                for (int rlo = 0; rlo < R; rlo += 8) {
                    const int rn = min(R - rlo, 8);
                    __syncthreads();                     // red is reused by every half and pass
                    if (g < RH) {
#pragma unroll
                        for (int i = 0; i < JN; ++i)
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int col = i * 16 + h * 8 + 2 * t;
                                *reinterpret_cast<float2*>(red + (warp * RH + g) * RC + col) =
                                    rlo ? make_float2(acc[p][i][h][2], acc[p][i][h][3]) : make_float2(acc[p][i][h][0], acc[p][i][h][1]);
                            }
                    }
                    __syncthreads();

                    if constexpr (H == 1) {
                        if (SK == 1 && !ZM) {
                            for (int r = warp; r < rn; r += WK) {
                                float v[4];
                                const float4 u = *reinterpret_cast<const float4*>(red + r * RC + 4 * lane);
                                v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                                for (int w = 1; w < WK; ++w) {
                                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * RC + 4 * lane);
                                    v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                                }
                                finish(v, lane, svh, bias, col0 + 4 * lane);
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
                            const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * RC + c);
                            s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                        }
                        if (SK > 1 || ZM)
                            *reinterpret_cast<float4*>(Z + ((size_t)split * M + mp + rlo + r) * N + col0 + hh * RC + c) = s;
                        else
                            *reinterpret_cast<float4*>(stage + (16 * p + rlo + r) * 128 + hh * RC + c) = s;
                    }
                }
            }
        }
        if constexpr (H > 1) {
            if (SK == 1 && !ZM) {
                __syncthreads();                         // every sweep's sums are in stage
                const int rows = min(16 * NT, M - m0);
                for (int r = warp; r < rows; r += WK) {
                    const float4 u = *reinterpret_cast<const float4*>(stage + r * 128 + 4 * lane);
                    float v[4] = {u.x, u.y, u.z, u.w};
                    finish(v, lane, svh, bias, col0 + 4 * lane);
                    store4(y, y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
                }
            }
        }
        __syncthreads();                             // red and stage are reused in the next group
    }
}

// The 1-pass 128-thread decode kernel (NT = 1, H = 1, WK = 4) asks for three blocks an SM: ptxas then fits it in 135-168
// registers (203-238 asked for one) with no spill at any width, so a 144-CTA launch fills one GB10 wave instead of a wave
// and a half. Everything else keeps one block, which is where ptxas's own cap lands: asked for two a 256-thread block
// lands on 128 registers and spills 32 to 108 bytes at 5 and 6 bits, and the multi-pass kernels spill 100 to 450 bytes.
template <int K2, int CB, int WK, int NT, int H, bool FUSE = false>
__global__ void __launch_bounds__(WK * 32, (NT == 1 && H == 1 && WK == 4) ? 3 : 1) linear_kernel(
    const half* __restrict__ xh, const uint32_t* __restrict__ T, long long stride_k, long long stride_nb,
    const half* __restrict__ svh, const half* __restrict__ bias, void* __restrict__ y, int y_dtype,
    float* __restrict__ Z, int M, int K, int N, int SK, int ZM,
    const void* __restrict__ x_raw, int x_dtype, const half* __restrict__ suh) {
    linear_block<K2, CB, WK, NT, H, FUSE>(xh, T, stride_k, stride_nb, svh, bias, y, y_dtype, Z, M, K, N, SK, ZM, blockIdx.x, blockIdx.y,
                                          x_raw, x_dtype, suh);
}

struct LinDesc { const half* xh; const uint32_t* T; const half* svh; const half* bias; void* y; float* Z; int N; };
constexpr int kMaxGrouped = 8;
struct LinGroup { int n; int M; int K; int SK; int ZM; int y_dtype; LinDesc d[kMaxGrouped]; };

// n INDEPENDENT layers of one K, one plan (SK, WK), one width and one row count in one launch (Inkling-2-Mini's attention
// projections): block x is a (layer, 128-column tile) pair, layer by layer in order, block y the K split; each block runs the
// single kernel's block body on its layer's pointers, so the partials are the single launches' bit for bit. Five narrow layers
// launched one at a time each fill a fraction of the card (32 of 82 SMs for 2304 x 1024); together they fill it.
template <int K2, int CB, int WK, int NT, int H>
__global__ void __launch_bounds__(WK * 32, 1) linear_grouped_kernel(LinGroup g) {
    int layer = 0, nb = blockIdx.x;
    while (layer + 1 < g.n && nb >= g.d[layer].N / 128) {
        nb -= g.d[layer].N / 128;
        ++layer;
    }
    const LinDesc& r = g.d[layer];
    const long long tw = 8 * (K2 / 2);                   // the single launcher's strides: tiles of 4 * K2 words, 8 a row of 16
    linear_block<K2, CB, WK, NT, H>(r.xh, r.T, (long long)(r.N / 16) * tw, 8LL * tw, r.svh, r.bias, r.y, g.y_dtype, r.Z, g.M,
                                    g.K, r.N, g.SK, g.ZM, nb, blockIdx.y);
}

// W_q [K, N] fp16 from the trellis words (tile (kt, nt) at kt * stride_k + (nt / 8) * stride_nb): one warp per tile.
// The 16 x 16 tile is staged in shared memory (as unpack_e4m3_kernel's is) so its rows leave as coalesced 16-byte
// stores: all 32 lanes write 16 bytes each, the whole 512-byte tile in one wave instead of 8 scattered 2-byte stores
// a lane. Same values with the same bits.
template <int K2, int CB>
__global__ void __launch_bounds__(32) unpack_kernel(const uint32_t* __restrict__ T, half* __restrict__ W, int N,
                                                    int64_t stride_k, int64_t stride_nb) {
    const int kt = blockIdx.y, nt = blockIdx.x, lane = threadIdx.x;
    uint32_t w[lane_words<K2>()];
    ldg_lane_words<K2>(T + kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>(), lane, w);
    uint32_t b[2][2];
    decode_lane<K2, CB>(w, lane, b[0], b[1]);
    __shared__ __align__(16) half tile[16][16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = b[j >> 2][(j >> 1) & 1];
        const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
        tile[value_row(lane, j)][value_col(lane, j)] = __ushort_as_half(h);
    }
    __syncwarp();
    const int row = lane >> 1, half_row = lane & 1;   // N is a multiple of 128, so a tile row is two 16-byte stores
    *reinterpret_cast<uint4*>(W + (size_t)(kt * 16 + row) * N + nt * 16 + half_row * 8) =
        *reinterpret_cast<const uint4*>(&tile[row][half_row * 8]);
}

// (K splits, warps a block) for a K x N layer: the shape's alone, so a layer keeps one reduction for every row count.
struct Plan { int sk, wk; };

bool is_sm_89() { return gbx_cuda::compute_capability() == 809; }
bool is_sm_87() { return gbx_cuda::compute_capability() == 807; }  // Jetson AGX Orin

Plan plan_for(int k, int n) {
    if (is_sm_87()) {
        // Jetson AGX Orin (16 SMs): the 508 MB lm_head is faster with four warps.
        if (k == 2048 && n == 248192) return {1, 4};
    }
    const int blocks = 192, min_tiles = 8;
    const int kt = k / 16, nb = n / 128;
    if (is_sm_89()) {
        // L40S (142 SMs) cold-decode plans, measured at 6/7/8 bits and M=1..16. The old GB10 target of 192 CTAs
        // makes z/out two-wave launches; out is fastest with one 120-CTA wave, z with 96 CTAs and eight warps.
        // The tiny K/V and QSA layers need more (shorter) splits even though that leaves SMs idle. These plans intentionally
        // relax min_tiles: the kernel only needs each warp's positive, integral tile count (per_warp above), not eight tiles.
        if (k == 6144 && n == 2560) return {6, 8};
        if (k == 2560 && n == 6144) return {2, 8};
        if (k == 2560 && (n == 512 || n == 640)) return {10, 4};
    }
    int sk = 1, wk = nb >= 64 ? 8 : 4;
    if (nb < 64) {                                // a narrow layer needs K splits to fill the SMs at all
        while (nb * sk < blocks && sk < 64) sk *= 2;
    }
    while ((wk > 4 || sk > 1) && (kt % (sk * wk) || kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4;
        else if (sk > 1) sk /= 2;
        else break;
    }
    return {sk, wk};
}

size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

// bytes of the rotated input in fragment order: whole 16-row tiles
size_t xf_bytes(int m, int k) { return align256((size_t)((m + 15) / 16) * 16 * k * sizeof(half)); }

// workspace: [xf: ceil(M / 16) * 16 * K fp16][Z: SK*M*N fp32, only when SK > 1]; no initialization needed
size_t linear_ws_bytes(int m, int k, int n) {
    const Plan p = plan_for(k, n);
    size_t b = xf_bytes(m, k);
    if (p.sk > 1) b += align256((size_t)p.sk * m * n * sizeof(float));
    return b;
}

bool shape_ok(int k, int n, int bits, int codebook) {
    return k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0 && bits >= 1 && bits <= 8 && codebook >= 0 && codebook <= 2;
}

struct LinArgs {
    const half* xh; const uint32_t* T; long long stride_k, stride_nb; const half* svh; const half* bias; void* y;
    int y_dtype; float* Z; int M, K, N; Plan plan;
    int zmode = 0;                                           // 1: the split partials to Z, nothing finished (gb_exl3_linear_ex)
    bool pdl = false;                                        // the launches carry the programmatic-dependent-launch attribute (decode path)
    const void* x_raw = nullptr;                             // non-null: fuse rot_in inline inside linear_kernel (NT == 1, H == 1)
    int x_dtype = 0;
    const half* suh = nullptr;
};

// Tri-state test/debug hook for inline rot_in fusion: 0 = auto (default), < 0 = force unfused (separate rot_in_kernel),
// > 0 = force fused for any mathematically legal 1..16-row launch whose split tile fits default 44 KiB shared memory.
static std::atomic<int> g_rot_in_fuse_mode{0};

// Fuse rot_in directly into the compile-time specialized `FUSE = true` one-pass decode `linear_kernel` when each K
// split covers whole 128-wide Hadamard blocks and duplicating the input FWHT across `N / 128` CTAs is cheaper than a
// separate `rot_in_kernel` launch. Auto: `M <= 2` at `N <= 4096` (serial decode and MTP verify; wider N amortizes the
// single `rot_in_kernel` launch), and narrow matrices `N <= 2048` at `M = 3..16` (cold-DRAM GB10 sweep: at M = 16 the
// fuse wins on narrow N — N = 512 +15.4%, N = 2048 +1.8%, the DFlash2 k/v and q/o projections — and loses on wide N:
// N >= 6144 -14%..-17%, so M > 2 with N > 2048 stays unfused and `w1/w3/in_proj/lm_head` keep their occupancy).
// Leaves the `FUSE = false` kernel identical in machine code.
inline bool should_fuse_rot_in(int m, int k, int n, int sk, int wk) {
    const int mode = g_rot_in_fuse_mode.load(std::memory_order_relaxed);
    if (mode < 0) return false;
    if (m < 1 || m > 16 || sk < 1 || k % sk != 0) return false;
    const int ks = k / sk;
    if (ks % 128 != 0) return false;
    const size_t rot_smem = (size_t)m * (size_t)(ks + 8) * sizeof(half);
    if (mode > 0) return rot_smem <= 44 * 1024;
    if (n > 4096) return false;
    if (m > 2 && n > 2048) return false;
    const size_t cap = (m <= 2) ? ((wk == 4) ? (16 * 1024) : (24 * 1024)) : (16 * 1024);
    return rot_smem <= cap;
}

// The decode path's launches carry the PDL attribute when the mask has gbp_pdl::kExl3 (env REXL3_GLM_PDL, hook gb_pdl_set_mask).
inline bool pdl_exl3() { return gbp_pdl::on(gbp_pdl::kExl3); }
template <typename... KArgs, typename... Args>
int launch_k(bool pdl, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    return gbp_pdl::launch_pdl(pdl, kernel, grid, block, smem, st, args...);
}

// y from SK fp32 partial sums (see rot_out_kernel). `rs` (optional) carries the per-row dequantization scale of the FP8
// prefill, `wscale` its weight scale; the narrow kernel (rows < kRotWideMin) never takes them.
constexpr int kRotWideMin = 32;

int rotate_out(const float* c, const half* svh, const half* bias, void* y, int y_dtype, int m, int n, int sk,
               cudaStream_t st, bool pdl = false, const float* rs = nullptr, float wscale = 1.f) {
    // The narrow kernel never takes the FP8 dequantization scale, so that arm always uses the wide epilogue (its
    // per-row body is the narrow kernel's source unchanged, and it guards rows past m).
    if (m >= kRotWideMin || rs != nullptr) {
        const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 15) / 16));
        return launch_k(pdl, rot_out_wide_kernel<float>, grid, dim3(256), 0, st, c, svh, bias, y, y_dtype, m, n, sk, rs,
                        wscale);
    }
    const dim3 grid((unsigned)m, (unsigned)((n / 128 + 3) / 4));
    return launch_k(pdl, rot_out_kernel, grid, dim3(128), 0, st, c, svh, bias, y, y_dtype, m, n, sk);
}

// `rot_out` over a bf16 `c` (the FP8 prefill arm's GEMM result, see run_fp8_gemm): every row count, since the wide
// kernel guards rows past m and a row's epilogue is its own. The arithmetic is `rotate_out`'s source unchanged.
int rotate_out_bf16(const __nv_bfloat16* c, const half* svh, const half* bias, void* y, int y_dtype, int m, int n, int sk,
                    cudaStream_t st, const float* rs, float wscale) {
    const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 15) / 16));
    return launch_k(false, rot_out_wide_kernel<__nv_bfloat16>, grid, dim3(256), 0, st, c, svh, bias, y, y_dtype, m, n, sk,
                    rs, wscale);
}

// `rot_out` + `q_rope_rot_f16` as one launch (see rot_out_q_rope_f16_kernel): same grid shape as the wide kernel, and the
// narrow (m < kRotWideMin) case keeps the unfused pair (decode widths, where a row a block is the right shape).
int rotate_out_q(const float* c, const half* svh, const half* bias, half* q, int m, int n, int sk, const float* rs,
                 float wscale, const float* cos_t, const float* sin_t, int table_stride, int pos0, int pos_step,
                 int do_rot, const int* row_pos, cudaStream_t st) {
    const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 7) / 8));
    return launch_k(false, rot_out_q_rope_f16_kernel<float>, grid, dim3(256), 0, st, c, svh, bias, q, m, n, sk, rs,
                    wscale, cos_t, sin_t, table_stride, pos0, pos_step, do_rot, row_pos);
}

// `rotate_out_q` over a bf16 `c` (the FP8 Q arm's GEMM result). Same launch, same arithmetic, half the `c` bytes.
int rotate_out_q_bf16(const __nv_bfloat16* c, const half* svh, const half* bias, half* q, int m, int n, int sk,
                      const float* rs, float wscale, const float* cos_t, const float* sin_t, int table_stride, int pos0,
                      int pos_step, int do_rot, const int* row_pos, cudaStream_t st) {
    const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 7) / 8));
    return launch_k(false, rot_out_q_rope_f16_kernel<__nv_bfloat16>, grid, dim3(256), 0, st, c, svh, bias, q, m, n, sk,
                    rs, wscale, cos_t, sin_t, table_stride, pos0, pos_step, do_rot, row_pos);
}

// --- fused rot_out + rmsnorm_add_norm epilogue (prefill wave 9) ---------------------------------------------------
//
// The decoder layer's post-projection norm was two launches and a [M, N] bf16 plane of DRAM: `rot_out` finished the
// GEMM sum, stored bf16 to `o_out` / `conv_out` / `mlp_out`, and `lfm3_ops::rmsnorm_add_norm_k` read it back to add
// the residual and produce the next layer's normed input. The fused kernel keeps the finished values in registers
// (rounded to bf16 with the same instruction `store4` uses) and runs both norm reductions in the same CTA:
//
//   1. per-row rot_out in the warp's 128-column Hadamard blocks, rounded to bf16 (exact bits of the `rot_out` store);
//   2. stage 2-5 of `rmsnorm_add_norm_k` (lfm3_ops.cu) in that kernel's exact element ownership, reduction order and
//      arithmetic (the intrinsics below pin each op to its own rounding, matching the --fmad=false build of
//      lfm3_ops.cu), so the output is bit-identical to `rot_out` storing bf16 followed by `rmsnorm_add_norm`.
//
// Fast path (N <= 2048, N % 128 == 0, 16-byte-aligned bf16 buffers): one CTA per row, 256 threads (8 warps). Warp w
// owns the 128-blocks 2w and 2w+1 (the 256 columns of thread blocks 32w..32w+31 of `rmsnorm_add_norm_k`); after the
// two rot_out passes each lane holds its 4 values of block 2w and 4 of block 2w+1, and a warp shuffle transpose
// gives thread t exactly the 8 contiguous columns 8t..8t+7 that `rmsnorm_add_norm_k`'s uint4 path owns, so both
// reductions reproduce its block_sum order with the values held in registers (no smem beyond the 8 warp sums).
// Larger N (or an unaligned pointer) falls back to a dynamic-smem kernel: stage 1 writes the row's bf16 values to the
// same shared buffer and stages 2-5 are `rmsnorm_add_norm_k`'s loops over it, unchanged.

__device__ __forceinline__ float lfm3_bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t lfm3_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float lfm3_rbf(float f) { return lfm3_bf2f(lfm3_f2bf(f)); }  // round to bf16 precision

// lfm3_ops.cu's load_bf16x8 / store_bf16x8 (same uint4 words, same per-element bf16 rounding).
__device__ __forceinline__ void lfm3_load_bf16x8(const uint16_t* __restrict__ p, float (&out)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    out[0] = lfm3_bf2f((uint16_t)(raw.x & 0xffffu));
    out[1] = lfm3_bf2f((uint16_t)(raw.x >> 16));
    out[2] = lfm3_bf2f((uint16_t)(raw.y & 0xffffu));
    out[3] = lfm3_bf2f((uint16_t)(raw.y >> 16));
    out[4] = lfm3_bf2f((uint16_t)(raw.z & 0xffffu));
    out[5] = lfm3_bf2f((uint16_t)(raw.z >> 16));
    out[6] = lfm3_bf2f((uint16_t)(raw.w & 0xffffu));
    out[7] = lfm3_bf2f((uint16_t)(raw.w >> 16));
}

__device__ __forceinline__ void lfm3_store_bf16x8(uint16_t* __restrict__ p, const float (&v)[8]) {
    const uint32_t w0 = (uint32_t)lfm3_f2bf(v[0]) | ((uint32_t)lfm3_f2bf(v[1]) << 16);
    const uint32_t w1 = (uint32_t)lfm3_f2bf(v[2]) | ((uint32_t)lfm3_f2bf(v[3]) << 16);
    const uint32_t w2 = (uint32_t)lfm3_f2bf(v[4]) | ((uint32_t)lfm3_f2bf(v[5]) << 16);
    const uint32_t w3 = (uint32_t)lfm3_f2bf(v[6]) | ((uint32_t)lfm3_f2bf(v[7]) << 16);
    *reinterpret_cast<uint4*>(p) = make_uint4(w0, w1, w2, w3);
}

// lfm3_ops.cu's block_sum<256>: xor butterfly 16..1, one barrier, warp sums added in warp order 0..7, one barrier.
__device__ __forceinline__ float lfm3_block_sum256(float v, float* sm) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    __syncthreads();
    return s;
}

// inv = 1 / sqrtf(ss / dim + eps), each op rounded once (the --fmad=false reference).
__device__ __forceinline__ float lfm3_norm_inv(float ss, int dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)dim), eps)));
}

// The attention output head gate of `attn_head_gate_k` (lfm3_ops.cu) for one (row, head): fp32 dot of h_in[row] and
// gate_proj[head] over `hidden` (the same 8-element lane blocks, element order, warp butterfly and fp32 sigmoid), the
// gate rounded to bf16. Every mul and add is pinned with the RN intrinsics so this TU without --fmad=false matches the
// --fmad=false reference bit for bit.
__device__ __forceinline__ float lfm3_gate_head(const uint16_t* __restrict__ h_in, const uint16_t* __restrict__ gate_proj,
                                                int row, int head, int hidden, int lane) {
    const uint16_t* hr = h_in + (size_t)row * hidden;
    const uint16_t* gr = gate_proj + (size_t)head * hidden;
    float acc = 0.f;
    if (((hidden & 7) == 0) && ((((uintptr_t)hr) & 15u) == 0) && ((((uintptr_t)gr) & 15u) == 0)) {
        const int nb = hidden >> 3;
        for (int b = lane; b < nb; b += 32) {
            float f[8], gv[8];
            lfm3_load_bf16x8(hr + 8 * b, f);
            lfm3_load_bf16x8(gr + 8 * b, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = __fadd_rn(acc, __fmul_rn(f[k], gv[k]));
        }
    } else {
        for (int d = lane; d < hidden; d += 32)
            acc = __fadd_rn(acc, __fmul_rn(lfm3_bf2f(hr[d]), lfm3_bf2f(gr[d])));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-acc)));
    return lfm3_rbf(sig);
}

// The gated element of `attn_head_gate_k`'s store: bf16(bf16(ao) * g), as a float holding the exact bf16 value.
__device__ __forceinline__ float lfm3_gated_ao(float a, float g) { return lfm3_rbf(__fmul_rn(a, g)); }

// Fast path: N <= 2048, N % 128 == 0, 16-byte-aligned bf16 buffers (see the section comment).
template <typename CT>
__global__ void __launch_bounds__(256) rot_out_rmsnorm_add_norm_fast_kernel(
    const CT* __restrict__ c, const half* __restrict__ svh, const half* __restrict__ bias,
    const float* __restrict__ rs, float wscale, uint16_t* __restrict__ resid, const uint16_t* __restrict__ gamma1,
    const uint16_t* __restrict__ gamma2, uint16_t* __restrict__ normed, int N, float eps) {
    __shared__ float sm[8];
    const int row = (int)blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * N;
    const int b0 = 2 * w, b1 = 2 * w + 1;
    const bool has0 = b0 * 128 < N, has1 = b1 * 128 < N;
    // rot_out pass for the warp's two 128-blocks, each rounded to the bf16 store's bits: lo = block 2w, hi = block 2w+1
    uint32_t lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
    if (has0) {
        const int col = b0 * 128 + 4 * lane;
        const float4 s = ldcg4<CT>(c, base + col);
        float v[4] = {s.x, s.y, s.z, s.w};
        if (rs) finish_scaled(v, lane, svh, bias, col, rs[row] * wscale);
        else finish(v, lane, svh, bias, col);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
        lo0 = *reinterpret_cast<const uint32_t*>(&p0);
        lo1 = *reinterpret_cast<const uint32_t*>(&p1);
    }
    if (has1) {
        const int col = b1 * 128 + 4 * lane;
        const float4 s = ldcg4<CT>(c, base + col);
        float v[4] = {s.x, s.y, s.z, s.w};
        if (rs) finish_scaled(v, lane, svh, bias, col, rs[row] * wscale);
        else finish(v, lane, svh, bias, col);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
        hi0 = *reinterpret_cast<const uint32_t*>(&p0);
        hi1 = *reinterpret_cast<const uint32_t*>(&p1);
    }
    // Transpose the warp's two 4-element packs per lane into rmsnorm_add_norm_k's 8-contiguous-element ownership:
    // thread t = 32w + lane gets columns 8t..8t+7, i.e. lanes 2*(lane & 15) and +1 of block 2w (lanes 0..15) or of
    // block 2w+1 (lanes 16..31). Both packs are shuffled from every source, then the destination's half is picked.
    const int sel = lane >> 4, s0 = (lane & 15) * 2, s1 = s0 + 1;
    const uint32_t l00 = __shfl_sync(0xffffffffu, lo0, s0), l01 = __shfl_sync(0xffffffffu, lo1, s0);
    const uint32_t l10 = __shfl_sync(0xffffffffu, lo0, s1), l11 = __shfl_sync(0xffffffffu, lo1, s1);
    const uint32_t h00 = __shfl_sync(0xffffffffu, hi0, s0), h01 = __shfl_sync(0xffffffffu, hi1, s0);
    const uint32_t h10 = __shfl_sync(0xffffffffu, hi0, s1), h11 = __shfl_sync(0xffffffffu, hi1, s1);
    const uint4 xw = sel ? make_uint4(h00, h01, h10, h11) : make_uint4(l00, l01, l10, l11);
    float xv[8];
    xv[0] = lfm3_bf2f((uint16_t)(xw.x & 0xffffu));
    xv[1] = lfm3_bf2f((uint16_t)(xw.x >> 16));
    xv[2] = lfm3_bf2f((uint16_t)(xw.y & 0xffffu));
    xv[3] = lfm3_bf2f((uint16_t)(xw.y >> 16));
    xv[4] = lfm3_bf2f((uint16_t)(xw.z & 0xffffu));
    xv[5] = lfm3_bf2f((uint16_t)(xw.z >> 16));
    xv[6] = lfm3_bf2f((uint16_t)(xw.w & 0xffffu));
    xv[7] = lfm3_bf2f((uint16_t)(xw.w >> 16));
    const int t = (int)threadIdx.x;
    const bool active = t < (N >> 3);
    float ss = 0.f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) ss = __fadd_rn(ss, __fmul_rn(xv[k], xv[k]));
    }
    ss = lfm3_block_sum256(ss, sm);
    const float inv1 = lfm3_norm_inv(ss, N, eps);
    float h[8];
    float ss2 = 0.f;
    if (active) {
        float g[8], r[8];
        lfm3_load_bf16x8(gamma1 + 8 * t, g);
        lfm3_load_bf16x8(resid + base + 8 * t, r);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float n = lfm3_rbf(__fmul_rn(__fmul_rn(xv[k], inv1), g[k]));
            h[k] = lfm3_rbf(__fadd_rn(r[k], n));
            ss2 = __fadd_rn(ss2, __fmul_rn(h[k], h[k]));
        }
        lfm3_store_bf16x8(resid + base + 8 * t, h);
    }
    ss2 = lfm3_block_sum256(ss2, sm);
    const float inv2 = lfm3_norm_inv(ss2, N, eps);
    if (gamma2 != nullptr && normed != nullptr && active) {
        float g[8], y[8];
        lfm3_load_bf16x8(gamma2 + 8 * t, g);
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = __fmul_rn(__fmul_rn(h[k], inv2), g[k]);
        lfm3_store_bf16x8(normed + base + 8 * t, y);
    }
}

// General path: the same stages, stage 1 into a shared bf16 row buffer and stages 2-5 rmsnorm_add_norm_k's own
// element ownership and (vec / scalar) arithmetic over it. Dynamic shared memory: N * 2 bytes (u16 xbuf).
template <typename CT>
__global__ void __launch_bounds__(256) rot_out_rmsnorm_add_norm_generic_kernel(
    const CT* __restrict__ c, const half* __restrict__ svh, const half* __restrict__ bias,
    const float* __restrict__ rs, float wscale, uint16_t* __restrict__ resid, const uint16_t* __restrict__ gamma1,
    const uint16_t* __restrict__ gamma2, uint16_t* __restrict__ normed, int N, float eps) {
    extern __shared__ __align__(16) uint16_t xbuf[];
    __shared__ float sm[8];
    const int row = (int)blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * N;
    for (int blk = w; blk < N / 128; blk += 8) {
        const int col = blk * 128 + 4 * lane;
        const float4 s = ldcg4<CT>(c, base + col);
        float v[4] = {s.x, s.y, s.z, s.w};
        if (rs) finish_scaled(v, lane, svh, bias, col, rs[row] * wscale);
        else finish(v, lane, svh, bias, col);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&p0);
        u.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(xbuf + col) = u;
    }
    __syncthreads();
    const bool with2 = gamma2 != nullptr && normed != nullptr;
    const bool vec = ((N & 7) == 0) && ((((uintptr_t)gamma1) & 15u) == 0) && ((((uintptr_t)resid) & 15u) == 0) &&
                     (!with2 || ((((uintptr_t)gamma2) & 15u) == 0 && ((((uintptr_t)normed) & 15u) == 0)));
    const int nb = N >> 3;
    float ss = 0.f;
    if (vec) {
        for (int b = (int)threadIdx.x; b < nb; b += 256) {
            float v[8];
            lfm3_load_bf16x8(xbuf + 8 * b, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = __fadd_rn(ss, __fmul_rn(v[k], v[k]));
        }
    } else {
        for (int b = (int)threadIdx.x; 8 * b < N; b += 256) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < N) {
                    const float v = lfm3_bf2f(xbuf[i]);
                    ss = __fadd_rn(ss, __fmul_rn(v, v));
                }
            }
        }
    }
    ss = lfm3_block_sum256(ss, sm);
    const float inv1 = lfm3_norm_inv(ss, N, eps);
    float ss2 = 0.f;
    if (vec) {
        for (int b = (int)threadIdx.x; b < nb; b += 256) {
            float v[8], g[8], r[8], h[8];
            lfm3_load_bf16x8(xbuf + 8 * b, v);
            lfm3_load_bf16x8(gamma1 + 8 * b, g);
            lfm3_load_bf16x8(resid + base + 8 * b, r);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float n = lfm3_rbf(__fmul_rn(__fmul_rn(v[k], inv1), g[k]));
                h[k] = lfm3_rbf(__fadd_rn(r[k], n));
                ss2 = __fadd_rn(ss2, __fmul_rn(h[k], h[k]));
            }
            lfm3_store_bf16x8(resid + base + 8 * b, h);
        }
    } else {
        for (int b = (int)threadIdx.x; 8 * b < N; b += 256) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < N) {
                    const float n = lfm3_rbf(__fmul_rn(__fmul_rn(lfm3_bf2f(xbuf[i]), inv1), lfm3_bf2f(gamma1[i])));
                    const float hv = lfm3_rbf(__fadd_rn(lfm3_bf2f(resid[base + i]), n));
                    resid[base + i] = lfm3_f2bf(hv);
                    ss2 = __fadd_rn(ss2, __fmul_rn(hv, hv));
                }
            }
        }
    }
    ss2 = lfm3_block_sum256(ss2, sm);
    const float inv2 = lfm3_norm_inv(ss2, N, eps);
    if (with2) {
        if (vec) {
            for (int b = (int)threadIdx.x; b < nb; b += 256) {
                float h[8], g[8];
                lfm3_load_bf16x8(resid + base + 8 * b, h);
                lfm3_load_bf16x8(gamma2 + 8 * b, g);
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = __fmul_rn(__fmul_rn(h[k], inv2), g[k]);
                lfm3_store_bf16x8(normed + base + 8 * b, h);
            }
        } else {
            for (int b = (int)threadIdx.x; 8 * b < N; b += 256) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int i = 8 * b + k;
                    if (i < N) normed[base + i] = lfm3_f2bf(__fmul_rn(__fmul_rn(lfm3_bf2f(resid[base + i]), inv2), lfm3_bf2f(gamma2[i])));
                }
            }
        }
    }
}

template <typename CT>
int rotate_out_rmsnorm_add_norm(const CT* c, const half* svh, const half* bias, const float* rs, float wscale,
                                uint16_t* resid, const uint16_t* gamma1, const uint16_t* gamma2, uint16_t* normed,
                                int m, int n, float eps, cudaStream_t st) {
    const bool aligned = ((((uintptr_t)resid) & 15u) == 0) && ((((uintptr_t)gamma1) & 15u) == 0) &&
                         ((gamma2 == nullptr || normed == nullptr ||
                           ((((uintptr_t)gamma2) & 15u) == 0 && ((((uintptr_t)normed) & 15u) == 0))));
    if (n <= 2048 && (n & 127) == 0 && aligned)
        return launch_k(false, rot_out_rmsnorm_add_norm_fast_kernel<CT>, dim3((unsigned)m), dim3(256), 0, st, c, svh,
                        bias, rs, wscale, resid, gamma1, gamma2, normed, n, eps);
    return launch_k(false, rot_out_rmsnorm_add_norm_generic_kernel<CT>, dim3((unsigned)m), dim3(256),
                    (size_t)n * 2, st, c, svh, bias, rs, wscale, resid, gamma1, gamma2, normed, n, eps);
}

// --- fused rot_out_wide + residual add + rmsnorm (N == 4096) -----------------------------------------------------
//
// The prefill attn.o epilogue is three memory-bound launches over the same [M, N] bf16 plane:
//   `rot_out_wide_kernel` (read c, write attn_out), `ew_vec_k<OpAdd>` (read hidden + attn_out, write hidden),
//   `rmsnorm_k<false>` (read hidden, write norm).
// At N = 4096 that is 403 MB of DRAM traffic per layer (29 GB across 72 layers). This kernel keeps the finished
// attn_out in registers (rounded to bf16 with `store8_cs`'s exact instruction), adds it to `hidden` with the exact
// `ew_vec_k<OpAdd>` rounding, writes `hidden` once, accumulates `ss` over the bf16-rounded residual and normalises
// it into `norm_out` without re-reading anything.
//
// Geometry: grid = (M, 1, 1), block = 256 (8 warps x 16 half-warps of 8 columns). Each thread owns TWO 8-column
// slices, `nb = (warp * 2 + half) + 16 * s`, `col = nb * 128 + 8 * lane16`: slice s = 0 is the uint4 vector
// `v = tid` of glue.cu's `rmsnorm_k<false>` and s = 1 its `v = tid + 256`, so the running `ss` accumulation order,
// the `block_sum<256>` xor-butterfly + warp-sum order, `inv = 1 / sqrtf(ss / dim + eps)` and `(f * inv) * w` are
// `rmsnorm_k`'s, instruction for instruction (explicit RN intrinsics, since this TU is not compiled with
// --fmad=false). All 256 threads are in range (N == 4096 exactly), so the full-mask shuffles stay converged.
__device__ __forceinline__ void lfm3_unpack_u4(const uint4& raw, float (&out)[8]) {
    out[0] = lfm3_bf2f((uint16_t)(raw.x & 0xffffu));
    out[1] = lfm3_bf2f((uint16_t)(raw.x >> 16));
    out[2] = lfm3_bf2f((uint16_t)(raw.y & 0xffffu));
    out[3] = lfm3_bf2f((uint16_t)(raw.y >> 16));
    out[4] = lfm3_bf2f((uint16_t)(raw.z & 0xffffu));
    out[5] = lfm3_bf2f((uint16_t)(raw.z >> 16));
    out[6] = lfm3_bf2f((uint16_t)(raw.w & 0xffffu));
    out[7] = lfm3_bf2f((uint16_t)(raw.w >> 16));
}

// The bf16 store of 8 values, the same __floats2bfloat162_rn packs store8_cs / pack8 use.
__device__ __forceinline__ void pack8_bf16_u4(const float (&v)[8], uint4& u) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 c = __floats2bfloat162_rn(v[4], v[5]), d = __floats2bfloat162_rn(v[6], v[7]);
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    u.z = *reinterpret_cast<const uint32_t*>(&c);
    u.w = *reinterpret_cast<const uint32_t*>(&d);
}

template <typename CT>
__global__ void __launch_bounds__(256) rot_out_wide_add_rmsnorm_kernel(
    const CT* __restrict__ c, const half* __restrict__ svh, const half* __restrict__ bias,
    uint16_t* __restrict__ hidden, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    const float* __restrict__ rs, float wscale, int N, float eps) {
    __shared__ float sm[8];
    const int row = (int)blockIdx.x;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int half = lane >> 4, lane16 = lane & 15;
    const int nb0 = warp * 2 + half;                 // slice s = 0 block; + 16 for s = 1
    const size_t base = (size_t)row * N;
    uint4 hnew[2];
    float ss = 0.f;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int col = (nb0 + s * 16) * 128 + 8 * lane16;
        const size_t at = base + col;
        float v[8];
        ldcg8<CT>(c, at, v);
        fwht128_x8(v, lane16, 0xffffffffu);
        if (rs) {
            const float srow = rs[row] * wscale;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * (HAD_SCALE * srow) * __half2float(__ldg(svh + col + j));
                if (bias) v[j] += __half2float(__ldg(bias + col + j));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
                if (bias) v[j] += __half2float(__ldg(bias + col + j));
            }
        }
        // rot_out's bf16 store bits, then glue.cu's ew_vec_k<OpAdd>: bf16(bf16(hidden) + bf16(attn_out)).
        uint4 yb;
        pack8_bf16_u4(v, yb);
        const uint4 hb = *reinterpret_cast<const uint4*>(hidden + at);
        float yf[8], hf[8];
        lfm3_unpack_u4(yb, yf);
        lfm3_unpack_u4(hb, hf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float h = lfm3_rbf(__fadd_rn(hf[j], yf[j]));
            v[j] = h;
            ss = __fadd_rn(ss, __fmul_rn(h, h));
        }
        pack8_bf16_u4(v, hnew[s]);
        *reinterpret_cast<uint4*>(hidden + at) = hnew[s];
    }
    ss = lfm3_block_sum256(ss, sm);
    const float inv = lfm3_norm_inv(ss, N, eps);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int col = (nb0 + s * 16) * 128 + 8 * lane16;
        const size_t at = base + col;
        float f[8], g[8];
        lfm3_unpack_u4(hnew[s], f);
        lfm3_load_bf16x8(norm_w + col, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = __fmul_rn(__fmul_rn(f[j], inv), g[j]);
        uint4 ob;
        pack8_bf16_u4(f, ob);
        *reinterpret_cast<uint4*>(norm_out + at) = ob;
    }
}

template <typename CT>
int rot_out_wide_add_rmsnorm_launch(const CT* c, const half* svh, const half* bias, uint16_t* hidden,
                                    const uint16_t* norm_w, uint16_t* norm_out, const float* rs, float wscale,
                                    int m, int n, float eps, cudaStream_t st) {
    return launch_k(false, rot_out_wide_add_rmsnorm_kernel<CT>, dim3((unsigned)m), dim3(256), 0, st, c, svh,
                    bias, hidden, norm_w, norm_out, rs, wscale, n, eps);
}

// 16-row passes that share a tile decode: one per 16 rows up to 4 (a 64 row window decodes each tile once). Past that, groups
// as even as they can be (80 rows are two groups of 40, 3 passes each, not 64 and a straggler of 16).
constexpr int kMaxGroup = 4;

int group_tiles(int m) {
    const int groups = (m + 16 * kMaxGroup - 1) / (16 * kMaxGroup);
    return (((m + groups - 1) / groups) + 15) / 16;
}

// Column sweeps a group of NT passes takes: 3 and 4 passes keep their accumulators half a block row at a time (3 passes in one
// sweep spill 100 to 240 bytes of registers, 4 cannot be built), and so do 2 passes where the wider 3INST/MCG decode of
// 5 bits and up leaves too few registers for them (a small spill). No instantiation spills (the build test reads ptxas).
template <int K2, int CB>
constexpr int sweeps_of(int nt) {
    return nt >= 3 || (nt == 2 && K2 >= 10 && CB != 2) ? 2 : 1;
}

template <int K2, int CB, int NT, int H>
void launch_linear_nt(const LinArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    constexpr int RC = (8 / H) * 16;
    // the stage of finished sums (16 NT rows x 128 columns) exists when a block rotates and stores the rows itself
    const size_t stage = (H > 1 && a.plan.sk == 1 && !a.zmode) ? (size_t)16 * NT * 128 * sizeof(float) : 0;
    if constexpr (NT == 1 && H == 1) {
        if (a.x_raw != nullptr) {
            const size_t rot_smem = (size_t)a.M * (size_t)(a.K / a.plan.sk + 8) * sizeof(half);
            if (a.plan.wk == 4) {
                const size_t red_smem = (size_t)4 * rh * RC * sizeof(float);
                const size_t smem = red_smem > rot_smem ? red_smem : rot_smem;
                launch_k(a.pdl, linear_kernel<K2, CB, 4, 1, 1, true>, grid, dim3(128), smem, st, a.xh, a.T,
                         a.stride_k, a.stride_nb, a.svh, a.bias, a.y, a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode,
                         a.x_raw, a.x_dtype, a.suh);
            } else {
                const size_t red_smem = (size_t)8 * rh * RC * sizeof(float);
                const size_t smem = red_smem > rot_smem ? red_smem : rot_smem;
                launch_k(a.pdl, linear_kernel<K2, CB, 8, 1, 1, true>, grid, dim3(256), smem, st, a.xh, a.T,
                         a.stride_k, a.stride_nb, a.svh, a.bias, a.y, a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode,
                         a.x_raw, a.x_dtype, a.suh);
            }
            return;
        }
    }
    if (a.plan.wk == 4) {
        launch_k(a.pdl, linear_kernel<K2, CB, 4, NT, H, false>, grid, dim3(128), (size_t)4 * rh * RC * sizeof(float) + stage, st,
                 a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.bias, a.y, a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode,
                 nullptr, 0, nullptr);
    } else {
        launch_k(a.pdl, linear_kernel<K2, CB, 8, NT, H, false>, grid, dim3(256), (size_t)8 * rh * RC * sizeof(float) + stage, st,
                 a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.bias, a.y, a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode,
                 nullptr, 0, nullptr);
    }
}

template <int K2, int CB>
int launch_linear(const LinArgs& a, cudaStream_t st) {
    const int nt = group_tiles(a.M);
    if (a.x_raw != nullptr && (nt != 1 || sweeps_of<K2, CB>(1) != 1)) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)(a.N / 128), (unsigned)a.plan.sk);
    const int rh = a.M < 8 ? a.M : 8;
    // 8-bit MUL1 two-pass decode (K2 = 16, CB = 2, NT = 2): one sweep (H = 1) is 221-222 registers (two blocks an SM),
    // two sweeps (H = 2) are 154 registers (three blocks an SM). On the GB10 the extra residency wins when it saves a
    // wave (w1/w3 N=7680 SK=4, 240 CTAs: 87.9 -> 85.2 us; w2 N=2048 SK=8, 128 CTAs: 91.8 -> 85.4 us), and loses
    // slightly without a wave saved (z 192 CTAs: 70.0 -> 71.7 us; q/kv neutral). Take H = 2 only when the CTA count
    // fits fewer waves at 144 than at 96 blocks; the column sweeps change no sum order, so the bits are identical.
    const int ctas = (a.N / 128) * a.plan.sk;
    const bool h2 = K2 == 16 && CB == 2 && a.plan.wk == 4 && nt == 2 && (ctas + 95) / 96 > (ctas + 143) / 144;
    switch (nt) {
        case 4: launch_linear_nt<K2, CB, 4, sweeps_of<K2, CB>(4)>(a, grid, rh, st); break;
        case 3: launch_linear_nt<K2, CB, 3, sweeps_of<K2, CB>(3)>(a, grid, rh, st); break;
        case 2:
            if (h2) {
                if constexpr (K2 == 16 && CB == 2) {
                    launch_linear_nt<K2, CB, 2, 2>(a, grid, rh, st);
                    break;
                }
            }
            launch_linear_nt<K2, CB, 2, sweeps_of<K2, CB>(2)>(a, grid, rh, st);
            break;
        default: launch_linear_nt<K2, CB, 1, sweeps_of<K2, CB>(1)>(a, grid, rh, st); break;
    }
    const int rc = GB_CHECK_LAUNCH();
    if (rc || a.plan.sk == 1 || a.zmode) return rc;
    return rotate_out(a.Z, a.svh, a.bias, a.y, a.y_dtype, a.M, a.N, a.plan.sk, st, a.pdl);   // the K splits, added in order
}

template <int K2, int CB>
int launch_unpack(const uint32_t* T, half* W, int k, int n, cudaStream_t st) {
    const dim3 grid((unsigned)(n / 16), (unsigned)(k / 16));
    constexpr int tw = tile_words<K2>();
    unpack_kernel<K2, CB><<<grid, 32, 0, st>>>(T, W, n, (int64_t)(n / 16) * tw, 8 * tw);
    return GB_CHECK_LAUNCH();
}

#define GB_EXL3_FOR_CB(X, K2) X(K2, 0) X(K2, 1) X(K2, 2)
#ifdef GB_EXL3_ONLY
// Microbenchmark builds (tools/exl3_bench.cu) name the (K2, CB) pairs they instantiate: `-D'GB_EXL3_ONLY(X)=X(8, 2)'`.
#define GB_EXL3_FOR_ALL(X) GB_EXL3_ONLY(X)
#else
#define GB_EXL3_FOR_ALL(X)                                                                                          \
    GB_EXL3_FOR_CB(X, 2) GB_EXL3_FOR_CB(X, 4) GB_EXL3_FOR_CB(X, 6) GB_EXL3_FOR_CB(X, 8) GB_EXL3_FOR_CB(X, 10)       \
    GB_EXL3_FOR_CB(X, 12) GB_EXL3_FOR_CB(X, 14) GB_EXL3_FOR_CB(X, 16) X(3, 2) X(5, 2) X(7, 2)
#endif

int dispatch_linear(int bits, int cb, const LinArgs& a, cudaStream_t st) {
#define GB_L(K2_, CB_) if (2 * bits == K2_ && cb == CB_) return launch_linear<K2_, CB_>(a, st);
    GB_EXL3_FOR_ALL(GB_L)
#undef GB_L
    return (int)cudaErrorInvalidValue;
}

int dispatch_unpack(int bits, int cb, const uint32_t* T, half* W, int k, int n, cudaStream_t st) {
#define GB_U(K2_, CB_) if (2 * bits == K2_ && cb == CB_) return launch_unpack<K2_, CB_>(T, W, k, n, st);
    GB_EXL3_FOR_ALL(GB_U)
#undef GB_U
    return (int)cudaErrorInvalidValue;
}

// Half-integer rates: k2 = 2 * bits for integer 1..8 bits; odd k2 = 3, 5, 7 are the 1.5 / 2.5 / 3.5 bit
// rates (mul1 codebook only). Even k2 accepts every codebook.
bool shape_ok_k2(int k, int n, int k2, int codebook) {
    if (!(k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0 && codebook >= 0 && codebook <= 2)) return false;
    if (k2 & 1) return (k2 == 3 || k2 == 5 || k2 == 7) && codebook == 2;
    return k2 >= 2 && k2 <= 16;
}

// dispatch_linear / dispatch_unpack keyed by k2 (half-bit units) instead of bits: k2 is the template K2
// directly, so the odd mul1 instantiations are reachable.
int dispatch_linear_k2(int k2, int cb, const LinArgs& a, cudaStream_t st) {
#define GB_L(K2_, CB_) if (k2 == K2_ && cb == CB_) return launch_linear<K2_, CB_>(a, st);
    GB_EXL3_FOR_ALL(GB_L)
#undef GB_L
    return (int)cudaErrorInvalidValue;
}

int dispatch_unpack_k2(int k2, int cb, const uint32_t* T, half* W, int k, int n, cudaStream_t st) {
#define GB_U(K2_, CB_) if (k2 == K2_ && cb == CB_) return launch_unpack<K2_, CB_>(T, W, k, n, st);
    GB_EXL3_FOR_ALL(GB_U)
#undef GB_U
    return (int)cudaErrorInvalidValue;
}

int rotate_in(const void* x, int x_dtype, const void* suh, void* xh, int m, int k, cudaStream_t st, bool pdl = false) {
    const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4));
    return launch_k(pdl, rot_in_kernel, grid, dim3(128), 0, st, x, x_dtype, (const half*)suh, (half*)xh, k);
}

// the same, into the decode kernel's fragment order (see rot_in_frag_kernel)
int rotate_in_frag(const void* x, int x_dtype, const void* suh, void* xf, int m, int k, cudaStream_t st, bool pdl = false) {
    const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)((k / 128 + 3) / 4));
    return launch_k(pdl, rot_in_frag_kernel, grid, dim3(128), 0, st, x, x_dtype, (const half*)suh, (uint32_t*)xf, k, m);
}

bool dtype_ok(int d) { return d >= 0 && d <= 2; }

// ---------------------------------------------------------------------------------------------------------------
// n-batch of the chain's two rotation stages: n INDEPENDENT layers side by side in one launch, for a caller that runs several
// layers of one K at once (Inkling-2-Mini's attention projections of a visit). blockIdx.z is the layer; a block does exactly what
// the single-layer kernel does for its (layer, row, 128-block), so a layer's xh / y bits are its single launch's bits. The layers
// share m and k (rot_in) or m (rot_out); a block past its layer's extent leaves after pdl_wait. The descriptors travel as kernel
// parameters (no device copy): at most kMaxBatch layers.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kMaxBatch = 8;
struct RotInDesc { const void* x; const half* suh; half* xh; };
struct RotOutDesc { const float* c; const half* svh; const half* bias; void* y; int n; int sk; };
struct RotInBatch { int n; int k; RotInDesc d[kMaxBatch]; };
struct RotOutBatch { int n; int m; RotOutDesc d[kMaxBatch]; };

// rot_out_kernel's finish exactly as cicc compiles it from finish() for this toolchain (the single kernel's PTX, nvcc 13.0.88).
// With a bias, sm_86, sm_89 and sm_90 round the first lane's `(v H) * svh` and then add the bias (the null test sits between
// the two statements, so that lane is mul, mul, add) and contract the other three into fma; sm_120 and sm_121 hoist the test
// and contract all four lanes into fma. Without a bias every lane is two multiplies on all five.
// A kernel whose svh / bias come from a struct rather than __restrict__ kernel parameters compiles the same source to four
// mul-mul-add lanes (no contraction), a one-ulp difference on a fraction of a biased layer's outputs, so the batch spells the
// single kernel's arithmetic out with intrinsics instead of sharing finish(). The bit test in tests/exl3_split.rs is the guard
// should the single kernel's codegen ever change.
__device__ __forceinline__ void finish_like_single(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
    if (bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        constexpr int first_fma = 0;             // sm_120 / sm_121: every lane contracts
#else
        constexpr int first_fma = 1;             // sm_86 / sm_89 / sm_90: the first lane is mul, mul, add
        v[0] = __fadd_rn(__fmul_rn(__fmul_rn(v[0], HAD_SCALE), __half2float(__ldg(svh + col))),
                         __half2float(__ldg(bias + col)));
#endif
#pragma unroll
        for (int j = first_fma; j < 4; ++j)
            v[j] = __fmaf_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)), __half2float(__ldg(bias + col + j)));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)));
    }
}

__global__ void __launch_bounds__(128) rot_in_n_kernel(RotInBatch b, int x_dtype) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if ((int)blockIdx.z >= b.n || blk * 128 >= b.k) return;
    const RotInDesc r = b.d[blockIdx.z];
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(r.suh, F16, k, s);
    load4(r.x, x_dtype, (size_t)row * b.k + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(r.xh, F16, (size_t)row * b.k + k, v);
}

// rot_in_n_kernel into the decode kernel's fragment order (rot_in_frag_kernel's tile layout): row 0..ceil(m/16)*16-1,
// the padded rows clamped to the last input row as the single launch does.
__global__ void __launch_bounds__(128) rot_in_frag_n_kernel(RotInBatch b, int x_dtype, int m) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if ((int)blockIdx.z >= b.n || blk * 128 >= b.k) return;
    const RotInDesc r = b.d[blockIdx.z];
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(r.suh, F16, k, s);
    load4(r.x, x_dtype, (size_t)min(row, m - 1) * b.k + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = b.k >> 4;
    uint32_t* xf = reinterpret_cast<uint32_t*>(r.xh);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
            *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

__global__ void __launch_bounds__(128) rot_out_n_kernel(RotOutBatch b, int y_dtype) {
    pdl_wait();                                  // c is the predecessor's output; first, early exits included
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if ((int)blockIdx.z >= b.n) return;
    const RotOutDesc r = b.d[blockIdx.z];
    if (blk * 128 >= r.n) return;
    const int col = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * r.n + col;
    float4 s = __ldcg(reinterpret_cast<const float4*>(r.c + at));
    for (int q0 = 1; q0 < r.sk; q0 += 8) {       // a chunk's loads are issued together, the adds stay in order
        float4 u[8];
#pragma unroll
        for (int d = 0; d < 8; ++d)
            if (q0 + d < r.sk) u[d] = __ldcg(reinterpret_cast<const float4*>(r.c + (size_t)(q0 + d) * b.m * r.n + at));
#pragma unroll
        for (int d = 0; d < 8; ++d)
            if (q0 + d < r.sk) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
    }
    pdl_trigger();
    float v[4] = {s.x, s.y, s.z, s.w};
    finish_like_single(v, lane, r.svh, r.bias, col);
    store4(r.y, y_dtype, at, v);
}

// n independent rot_in of one k in one launch: xh[i] [m, k] fp16 = (x[i] * suh[i]) H / sqrt(128), the plain (1..16-row) form;
// bit for bit n calls of gb_exl3_rotate_in.
GB_EXPORT int gb_exl3_rotate_in_n(const void* const* x, int x_dtype, const void* const* suh, void* const* xh, int n, int m, int k,
                                  void* stream) {
    if (n < 1 || n > kMaxBatch || m < 1 || m > 16 || k <= 0 || k % 128 || !dtype_ok(x_dtype)) return (int)cudaErrorInvalidValue;
    RotInBatch b;
    b.n = n;
    b.k = k;
    for (int i = 0; i < n; ++i) {
        if (!x[i] || !suh[i] || !xh[i]) return (int)cudaErrorInvalidValue;
        b.d[i] = RotInDesc{x[i], (const half*)suh[i], (half*)xh[i]};
    }
    const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4), (unsigned)n);
    return launch_k(pdl_exl3(), rot_in_n_kernel, grid, dim3(128), 0, gb_stream(stream), b, x_dtype);
}

// n independent rot_in of one k in the decode kernel's fragment order (rot_in_frag_kernel's layout, as
// gb_exl3_linear_ex uses above 16 rows): xh[i] [ceil(m/16)*16, k] fp16; bit for bit n calls of the fragment form.
GB_EXPORT int gb_exl3_rotate_in_frag_n(const void* const* x, int x_dtype, const void* const* suh, void* const* xh, int n,
                                       int m, int k, void* stream) {
    if (n < 1 || n > kMaxBatch || m < 1 || m > 32 || k <= 0 || k % 128 || !dtype_ok(x_dtype)) return (int)cudaErrorInvalidValue;
    RotInBatch b;
    b.n = n;
    b.k = k;
    for (int i = 0; i < n; ++i) {
        if (!x[i] || !suh[i] || !xh[i]) return (int)cudaErrorInvalidValue;
        b.d[i] = RotInDesc{x[i], (const half*)suh[i], (half*)xh[i]};
    }
    const dim3 grid((unsigned)(((m + 15) / 16) * 16), (unsigned)((k / 128 + 3) / 4), (unsigned)n);
    return launch_k(pdl_exl3(), rot_in_frag_n_kernel, grid, dim3(128), 0, gb_stream(stream), b, x_dtype, m);
}

// n independent finishes in one launch: y[i] [m, n_i] = (the q = 0 .. sk_i - 1 partials c[i][q] [m, n_i] added in order) H /
// sqrt(128) * svh[i] + bias[i] (bias may be null per layer): gb_exl3_rotate_out_sk's arithmetic per layer.
GB_EXPORT int gb_exl3_rotate_out_sk_n(const void* const* c, const void* const* svh, const void* const* bias, void* const* y,
                                      const int* ns, const int* sks, int n, int m, int y_dtype, void* stream) {
    if (n < 1 || n > kMaxBatch || m < 1 || !dtype_ok(y_dtype) || !ns || !sks) return (int)cudaErrorInvalidValue;
    RotOutBatch b;
    b.n = n;
    b.m = m;
    int nmax = 0;
    for (int i = 0; i < n; ++i) {
        if (!c[i] || !svh[i] || !y[i] || ns[i] <= 0 || ns[i] % 128 || sks[i] < 1 || sks[i] > 64)
            return (int)cudaErrorInvalidValue;
        b.d[i] = RotOutDesc{(const float*)c[i], (const half*)svh[i], (const half*)bias[i], y[i], ns[i], sks[i]};
        nmax = ns[i] > nmax ? ns[i] : nmax;
    }
    const dim3 grid((unsigned)m, (unsigned)((nmax / 128 + 3) / 4), (unsigned)n);
    return launch_k(pdl_exl3(), rot_out_n_kernel, grid, dim3(128), 0, gb_stream(stream), b, y_dtype);
}

// One cuBLAS handle and one cublasLt handle per host thread, created on first use and destroyed when the thread exits.
// Pool threads come and go, and a handle that is never destroyed keeps its library resources for the life of the
// process. A thread-local destructor can run after the CUDA runtime has been unloaded at process exit, and a handle
// must not be touched then, so each destructor destroys only while cudaGetDevice still answers: it returns
// cudaErrorCudartUnloading once the runtime is gone.
bool cuda_runtime_alive() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess;
}

struct ThreadCublasHandle {
    cublasHandle_t h = nullptr;
    ~ThreadCublasHandle() {
        if (h && cuda_runtime_alive()) cublasDestroy(h);
        h = nullptr;
    }
};

struct ThreadCublasLtHandle {
    cublasLtHandle_t h = nullptr;
    ~ThreadCublasLtHandle() {
        if (h && cuda_runtime_alive()) cublasLtDestroy(h);
        h = nullptr;
    }
};

cublasHandle_t cublas_handle() {
    static thread_local ThreadCublasHandle t;
    if (!t.h && cublasCreate(&t.h) != CUBLAS_STATUS_SUCCESS) t.h = nullptr;
    return t.h;
}

cublasLtHandle_t lt_handle() {
    static thread_local ThreadCublasLtHandle t;
    if (!t.h && cublasLtCreate(&t.h) != CUBLAS_STATUS_SUCCESS) t.h = nullptr;
    return t.h;
}

// The pinned prefill GEMM. cublasGemmEx picks its kernel per call from (M, N, K): above 16 rows the picks agree to the
// bit on this device and cuBLAS version, but at 1-16 rows (and 33-64 for K = 17408) they switch to split-K and CUDA-core
// kernels, which sum K in another order, and nothing in the API says the picks keep agreeing. Here the algorithm is ours
// instead: cublasLt algo 67 (the tensor-core GEMM family), SPLIT-K 1, no reduction scheme, no workspace, and a tile, stage
// count and custom option fixed per (K, N). With one K split and no stream-K every output element is one sequential chain
// of m16n8k16 MMAs over K, whatever M is, whichever row of the call it is, and however many CTAs the grid has: M only changes
// how many tiles are launched. Algorithms are not interchangeable in general (the 64x64-tile ones of this family differ in
// every row), which is why the algorithm is pinned here and the sweep test (M = 1..4096, every prefill shape, the bits of
// each row against a 4096-row call) is what proves the claim on a given cuBLAS. The tile choices below are the fastest of the
// algorithms that were bit-identical to cublasGemmEx's output at M = 4096 (measured per shape at M = 129 .. 4096 on GB10).
struct Pin {
    int algo_id;
    uint32_t tile, stages, custom, swizzle;
};
constexpr Pin kPinDefault = {67, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_64xAUTO, 30, 0};
// down_proj (K = 17408, N = 5120): 128x224 tiles are 10% faster than 128x128 at M = 4096.
constexpr Pin kPinDown = {67, CUBLASLT_MATMUL_TILE_128x224, CUBLASLT_MATMUL_STAGES_64xAUTO, 22, 0};
// Ada / Ampere (sm_80 / sm_89, where cublasLt lacks Blackwell's algo 67): CUTLASS m16n8k16 multistage algo 21, split-K 1,
// no reduction, no workspace, verified row-invariant across M = 1..4096 on L40S.
constexpr Pin kPinAdaDefault = {21, CUBLASLT_MATMUL_TILE_128x256, CUBLASLT_MATMUL_STAGES_32x3, 0, 0};
constexpr Pin kPinAdaDown = {21, CUBLASLT_MATMUL_TILE_256x128, CUBLASLT_MATMUL_STAGES_32x3, 0, 0};
// Cyberfrost shapes on the 142-SM L40S. These choices won an algo-21 tile/stage/swizzle sweep at M=512, 2048 and
// 4096; each was also bit-identical for the first 17 rows of the same candidate's 4096-row call. Split-K stays one.
constexpr Pin kPinAdaCfQkv = {21, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, 0, 0};
constexpr Pin kPinAdaCfZ = {21, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, 0, 1};
constexpr Pin kPinAdaCfOut = {21, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x5, 0, 0};
constexpr Pin kPinAdaCfQ = {21, CUBLASLT_MATMUL_TILE_128x128, CUBLASLT_MATMUL_STAGES_32x4, 0, 0};
constexpr Pin kPinAdaCfHead = {21, CUBLASLT_MATMUL_TILE_256x128, CUBLASLT_MATMUL_STAGES_32x3, 0, 1};

bool has_algo_67() {
    static std::atomic<int> cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return true;  // keep the required algo-67 pin on probe failure
    int available = cached[dev].load(std::memory_order_relaxed);
    if (available == 0) {
        cublasLtHandle_t lt = lt_handle();
        cublasLtMatmulAlgo_t probe;
        const bool ok = lt && cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                                                     CUDA_R_32F, CUDA_R_32F, 67, &probe) == CUBLAS_STATUS_SUCCESS;
        available = ok ? 1 : -1;
        cached[dev].store(available, std::memory_order_relaxed);
    }
    return available > 0;
}

bool use_ada_prefill_pin() {
    // Jetson AGX Orin (sm_87): algo 21 is pinned directly, without probing for algo 67 first.
    if (is_sm_87()) return true;
    const int major = gbx_cuda::compute_capability_major();
    // Algo 21 is qualified only as the pre-Hopper fallback. Other pre-Hopper devices keep the default dispatch: algo 21 only
    // when cublasLt lacks algo 67. On sm_90+ (including GB10), or when the capability cannot be established, keep algo 67
    // selected so LtProblem::init fails with cudaErrorNotSupported if it is absent.
    return major >= 0 && major < 9 && !has_algo_67();
}

Pin pin_for(int k, int n) {
    if (use_ada_prefill_pin()) {
        if (is_sm_89()) {
            if (k == 2560 && n == 10240) return kPinAdaCfQkv;
            if (k == 2560 && n == 6144) return kPinAdaCfZ;
            if (k == 6144 && n == 2560) return kPinAdaCfOut;
            if (k == 2560 && n == 12288) return kPinAdaCfQ;
            if (k == 2560 && n == 248320) return kPinAdaCfHead;
        }
        return (k == 17408 && n == 5120) ? kPinAdaDown : kPinAdaDefault;
    }
    return (k == 17408 && n == 5120) ? kPinDown : kPinDefault;
}
constexpr const char* kPinName =
    "cublasLt algo 67, split-K 1, no reduction, no workspace; tiles 128x128 stages 64xAUTO custom 30, "
    "K=17408 N=5120: 128x224 stages 64xAUTO custom 22";
constexpr const char* kPinAdaName =
    "cublasLt algo 21, split-K 1, no reduction, no workspace; default tiles 128x256 stages 32x3 custom 0 swizzle 0, "
    "K=17408 N=5120: 256x128 stages 32x3; sm_89 Cyberfrost shapes: measured tiles/stages/swizzle";

// One fp16 GEMM problem as cublasLt sees it: c [n, m] (column-major, i.e. [m, n] row-major) = w [n, k] @ xh [k, m].
struct LtProblem {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo;
    LtProblem() = default;
    LtProblem(const LtProblem&) = delete;
    LtProblem& operator=(const LtProblem&) = delete;
    ~LtProblem() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
    int init(cublasLtHandle_t lt, int m, int k, int n) {
        const cublasOperation_t no = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, n, k, n) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        const Pin pin = pin_for(k, n);
        if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F,
                                   pin.algo_id, &algo) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorNotSupported;
        const uint32_t splitk = 1, red = CUBLASLT_REDUCTION_SCHEME_NONE, swizzle = pin.swizzle;
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t attr, const uint32_t& v) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
        };
        if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, pin.tile) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, pin.stages) ||
            !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, pin.custom) || !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splitk) ||
            !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red) || !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, swizzle))
            return (int)cudaErrorNotSupported;
        return 0;
    }
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Decode path: 1..128 rows, row-invariant.
// ---------------------------------------------------------------------------------------------------------------

// Bytes of workspace gb_exl3_linear needs (rotated input, split-K partials); contents on entry do not matter, so
// one workspace serves every layer on a stream. Returns 0 for an unsupported shape.
GB_EXPORT size_t gb_exl3_linear_workspace_bytes(int m, int k, int n, int bits) {
    if (m < 1 || m > kMaxRows || !shape_ok(k, n, bits, 0)) return 0;
    return linear_ws_bytes(m, k, n);
}

// Test/debug hook: 0 = auto (default), < 0 = force unfused (separate rot_in_kernel), > 0 = force fused when legal.
// Returns the previous mode.
GB_EXPORT int gb_exl3_set_fused_rot_in(int mode) {
    return g_rot_in_fuse_mode.exchange(mode, std::memory_order_relaxed);
}

// y [m, n] = EXL3 layer applied to x [m, k], for 1 <= m <= 128. bias may be null. All device pointers.
GB_EXPORT int gb_exl3_linear(const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh,
                             const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook,
                             void* workspace, size_t workspace_bytes, void* stream) {
    if (m < 1 || m > kMaxRows || !shape_ok(k, n, bits, codebook) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x ||
        !trellis || !suh || !svh || !y || !workspace)
        return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(k, n);
    if (workspace_bytes < linear_ws_bytes(m, k, n)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh = reinterpret_cast<half*>(ws);
    float* Z = p.sk > 1 ? reinterpret_cast<float*>(ws + xf_bytes(m, k)) : nullptr;
    const bool fuse = should_fuse_rot_in(m, k, n, p.sk, p.wk);
    if (!fuse) {
        // more than one 16-row pass reads its A fragments in fragment order; one pass (up to 16 rows, the bandwidth-bound case) reads
        // the rows themselves, which for a handful of rows is less to fetch than whole padded tiles
        int rc = group_tiles(m) >= 2 ? rotate_in_frag(x, x_dtype, suh, xh, m, k, st, pdl_exl3()) : rotate_in(x, x_dtype, suh, xh, m, k, st, pdl_exl3());
        if (rc) return rc;
    }
    const int tw = 8 * bits;                                 // words a tile: 4 * K2
    LinArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw, (const half*)svh,
              (const half*)bias, y, y_dtype, Z, m, k, n, p};
    a.pdl = pdl_exl3();
    if (fuse) { a.x_raw = x; a.x_dtype = x_dtype; a.suh = (const half*)suh; }
    return dispatch_linear(bits, codebook, a, st);
}

// gb_exl3_linear keyed by k2 (half-bit units) instead of bits: even k2 = 2..16 for every codebook, odd k2 =
// 3 / 5 / 7 (1.5 / 2.5 / 3.5 bits) for the mul1 codebook. Same workspace layout as gb_exl3_linear.
GB_EXPORT int gb_exl3_linear_k2(const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh,
                                const void* bias, void* y, int y_dtype, int m, int k, int n, int k2, int codebook,
                                void* workspace, size_t workspace_bytes, void* stream) {
    if (m < 1 || m > kMaxRows || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x ||
        !trellis || !suh || !svh || !y || !workspace)
        return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(k, n);
    if (workspace_bytes < linear_ws_bytes(m, k, n)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* ws = static_cast<char*>(workspace);
    half* xh = reinterpret_cast<half*>(ws);
    float* Z = p.sk > 1 ? reinterpret_cast<float*>(ws + xf_bytes(m, k)) : nullptr;
    const bool fuse = should_fuse_rot_in(m, k, n, p.sk, p.wk);
    if (!fuse) {
        int rc = group_tiles(m) >= 2 ? rotate_in_frag(x, x_dtype, suh, xh, m, k, st, pdl_exl3()) : rotate_in(x, x_dtype, suh, xh, m, k, st, pdl_exl3());
        if (rc) return rc;
    }
    const int tw = 4 * k2;                                 // words a tile: 4 * K2
    LinArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(n / 16) * tw, 8LL * tw, (const half*)svh,
              (const half*)bias, y, y_dtype, Z, m, k, n, p};
    a.pdl = pdl_exl3();
    if (fuse) { a.x_raw = x; a.x_dtype = x_dtype; a.suh = (const half*)suh; }
    return dispatch_linear_k2(k2, codebook, a, st);
}

// ---------------------------------------------------------------------------------------------------------------
// The tensor-parallel splits of a layer (lane E, GLM Phase 2: docs in exl3_linear.rs, "Strips and K splits"). Two exact cuts of a K x N
// layer, both run by the decode kernel above with the PARENT's plan (sk, wk) instead of their own shape's:
//   * a COLUMN STRIP (whole 128-column blocks): the parent's trellis read in place (stride_n = the parent's N, trellis / svh / bias at the
//     strip's first block) or a copy of the strip; every column's reduction is the parent's, so its bits are the parent's at any width;
//   * a K RANGE of whole splits [s0, s1) of the parent's plan: the trellis rows of those splits (contiguous: tile rows are stride_k apart),
//     the matching input columns and suh, and the plan (s1 - s0, wk): its splits' partials are the parent's partials s0 .. s1 - 1, bit for
//     bit, so partials gathered from every range and added in split order (gb_exl3_rotate_out_sk) are the parent's output.
// ---------------------------------------------------------------------------------------------------------------

namespace {

bool plan_ok(int k, int sk, int wk) {
    const int kt = k / 16;
    return sk >= 1 && sk <= 64 && (wk == 4 || wk == 8) && kt % (sk * wk) == 0;
}

}  // namespace

// Workspace of gb_exl3_linear_ex: the rotated input, plus the split partials when sk > 1 and they are not written to a caller's z.
GB_EXPORT size_t gb_exl3_linear_ex_workspace_bytes(int m, int k, int n, int sk, int partials) {
    if (m < 1 || m > kMaxRows || !shape_ok(k, n, 1, 0) || sk < 1) return 0;
    size_t b = xf_bytes(m, k);
    if (!partials && sk > 1) b += align256((size_t)sk * m * n * sizeof(float));
    return b;
}

// gb_exl3_linear_ex and gb_exl3_linear_ex_pre: rotate = whether this call rotates x into the workspace (false: xh is there
// already, the caller's gb_exl3_rotate_in_n).
static int linear_ex_impl(const void* x, int x_dtype, const void* trellis, int stride_n, const void* suh, const void* svh,
                          const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook, int sk, int wk,
                          void* z, void* workspace, size_t workspace_bytes, cudaStream_t st, bool rotate) {
    if (m < 1 || m > kMaxRows || !shape_ok(k, n, bits, codebook) || !dtype_ok(y_dtype) || !trellis || !svh || (!y && !z) ||
        !workspace || stride_n < n || stride_n % 128 || (rotate && (!dtype_ok(x_dtype) || !x || !suh)))
        return (int)cudaErrorInvalidValue;
    const Plan p = (sk == 0 && wk == 0) ? plan_for(k, n) : Plan{sk, wk};
    if (!plan_ok(k, p.sk, p.wk)) return (int)cudaErrorInvalidValue;
    if (workspace_bytes < gb_exl3_linear_ex_workspace_bytes(m, k, n, p.sk, z != nullptr)) return (int)cudaErrorInvalidValue;
    char* ws = static_cast<char*>(workspace);
    half* xh = reinterpret_cast<half*>(ws);
    float* Z = z ? static_cast<float*>(z) : (p.sk > 1 ? reinterpret_cast<float*>(ws + xf_bytes(m, k)) : nullptr);
    const bool fuse = rotate && should_fuse_rot_in(m, k, n, p.sk, p.wk);
    if (rotate && !fuse) {
        const int rc = group_tiles(m) >= 2 ? rotate_in_frag(x, x_dtype, suh, xh, m, k, st, pdl_exl3())
                                           : rotate_in(x, x_dtype, suh, xh, m, k, st, pdl_exl3());
        if (rc) return rc;
    } else if (!rotate && group_tiles(m) >= 2) {
        return (int)cudaErrorInvalidValue;
    }
    const int tw = 8 * bits;
    LinArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(stride_n / 16) * tw, 8LL * tw, (const half*)svh,
              (const half*)bias, y, y_dtype, Z, m, k, n, p};
    a.zmode = z != nullptr;
    a.pdl = pdl_exl3();
    if (fuse) { a.x_raw = x; a.x_dtype = x_dtype; a.suh = (const half*)suh; }
    return dispatch_linear(bits, codebook, a, st);
}

// y [m, n] (or the partials z) of an EXL3 layer on x [m, k], 1 <= m <= 128, with the plan (sk, wk) (0, 0: plan_for(k, n), the plain
// layer). stride_n: N of the trellis rows (n for a layer stored whole; a column strip of a wider parent read in place passes the parent's
// N, with trellis, svh and bias pointing at the strip's first 128-column block). z: when not null, the sk fp32 partials go to z[s][m][n]
// (s = 0 .. sk-1, the warp-order sum of split s) and nothing is finished, also when sk == 1; when null the layer finishes into y
// (gb_exl3_linear's path). All device pointers; bias may be null.
GB_EXPORT int gb_exl3_linear_ex(const void* x, int x_dtype, const void* trellis, int stride_n, const void* suh, const void* svh,
                                const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook, int sk, int wk,
                                void* z, void* workspace, size_t workspace_bytes, void* stream) {
    return linear_ex_impl(x, x_dtype, trellis, stride_n, suh, svh, bias, y, y_dtype, m, k, n, bits, codebook, sk, wk, z, workspace,
                          workspace_bytes, gb_stream(stream), true);
}

// gb_exl3_linear_ex on an input the caller rotated already: xh [m, k] fp16 sits in the workspace's first bytes (gb_exl3_rotate_in_n
// writes it there for a batch), the plain 1..16-row form only (above 16 rows the decode kernel reads rot_in_frag's order, which
// the batch does not write; refused). The same kernel, plan and partials as gb_exl3_linear_ex on the same trellis and svh, so the
// same bits; the rest of the contract is gb_exl3_linear_ex's (z: the partials, nothing finished; null: finished into y).
GB_EXPORT int gb_exl3_linear_ex_pre(const void* trellis, int stride_n, const void* svh, const void* bias, void* y, int y_dtype,
                                    int m, int k, int n, int bits, int codebook, int sk, int wk, void* z, void* workspace,
                                    size_t workspace_bytes, void* stream) {
    return linear_ex_impl(nullptr, 0, trellis, stride_n, nullptr, svh, bias, y, y_dtype, m, k, n, bits, codebook, sk, wk, z,
                          workspace, workspace_bytes, gb_stream(stream), false);
}

// The decode kernel over an input the caller ALREADY rotated and placed in the layout the kernel reads:
// 1 <= m <= 16: `xh` is `[m, k]` fp16 row-major (rot_in / rot_in_n's output);
// 17 <= m <= 32: `xh` is `[32, k]` fp16 in the mma A-fragment order (rot_in_frag / rot_in_frag_n's output; the
// NT = 2 kernel reads fragment order and its padded rows repeat row m - 1). `ws` only holds the split partials
// when sk > 1 (at its first bytes, 256-byte aligned); no rotated input is written to it. The same block body,
// same plan (sk, wk), same split order and same rot_out (sk > 1) dispatch as gb_exl3_linear_ex -- so
// the finished y [m, n] is that call's bit for bit.
GB_EXPORT int gb_exl3_linear_prerotated_plan(const void* xh, const void* trellis, int stride_n, const void* svh,
                                             const void* bias, void* y, int y_dtype, int m, int k, int n, int bits,
                                             int codebook, int sk, int wk, void* workspace, size_t workspace_bytes,
                                             void* stream) {
    if (m < 1 || m > 32 || !shape_ok(k, n, bits, codebook) || !dtype_ok(y_dtype) || !xh || !trellis || !svh ||
        !y || !workspace || stride_n < n || stride_n % 128 || !plan_ok(k, sk, wk))
        return (int)cudaErrorInvalidValue;
    if (sk > 1 && workspace_bytes < align256((size_t)sk * m * n * sizeof(float))) return (int)cudaErrorInvalidValue;
    float* Z = sk > 1 ? static_cast<float*>(workspace) : nullptr;
    const int tw = 8 * bits;
    LinArgs a{static_cast<const half*>(xh), static_cast<const uint32_t*>(trellis), (long long)(stride_n / 16) * tw,
              8LL * tw, static_cast<const half*>(svh), static_cast<const half*>(bias), y, y_dtype, Z, m, k, n,
              Plan{sk, wk}};
    a.pdl = pdl_exl3();
    return dispatch_linear(bits, codebook, a, gb_stream(stream));
}

// n independent layers of one K and one width in ONE launch of the decode kernel's blocks (linear_grouped_kernel):
// 1 <= m <= 32 (NT = 1 over rot_in_n's row-major input up to 16 rows; NT = 2 over rot_in_frag_n's fragment layout
// above), the plan (sk, wk) explicit, and zm = sk > 1. With sk == 1 every block rotates and stores its rows itself
// straight into y (no Z partials, no gb_exl3_rotate_out_sk_n); with sk > 1 the partials go to z[i] [sk][m][n_i] and
// nothing is finished. Every block runs the single launch's block body for its (layer, 128-column tile, K split) with
// the same plan, so the outputs (or partials) are n calls of gb_exl3_linear_ex_pre's bit for bit. When NT == 2 the
// 8-bit MUL1 (K2 = 16, CB = 2, wk = 4) launch takes launch_linear's H = 2 wave gate: only when the CTA count fits
// fewer 144-CTA waves than 96-CTA ones (w1 + w3, 120 CTAs: one wave at three blocks an SM).
namespace {
template <int K2, int CB, int WK, int NT, int H>
int launch_linear_grouped(const LinGroup& g, const dim3& grid, int rh, cudaStream_t st) {
    constexpr int RC = (8 / H) * 16;
    // the stage of finished sums (16 NT rows x 128 columns) exists when a block finishes its rows itself
    const size_t stage = (H > 1 && g.SK == 1 && !g.ZM) ? (size_t)16 * NT * 128 * sizeof(float) : 0;
    const size_t smem = (size_t)WK * rh * RC * sizeof(float) + stage;
    return launch_k(pdl_exl3(), linear_grouped_kernel<K2, CB, WK, NT, H>, grid, dim3(WK * 32), smem, st, g);
}

template <int K2, int CB, int WK>
int launch_linear_grouped_nt2(const LinGroup& g, const dim3& grid, int rh, int ctas, cudaStream_t st) {
    if constexpr (K2 == 16 && CB == 2 && WK == 4) {
        // the Wave-6 H gate (launch_linear's): the second sweep halves the accumulators so three blocks fit an SM;
        // taken only when that fits the CTAs into fewer waves (144-CTA waves against 96)
        if ((ctas + 95) / 96 > (ctas + 143) / 144) return launch_linear_grouped<K2, CB, WK, 2, 2>(g, grid, rh, st);
        return launch_linear_grouped<K2, CB, WK, 2, 1>(g, grid, rh, st);
    } else if constexpr (sweeps_of<K2, CB>(2) == 2) {
        return launch_linear_grouped<K2, CB, WK, 2, 2>(g, grid, rh, st);
    } else {
        return launch_linear_grouped<K2, CB, WK, 2, 1>(g, grid, rh, st);
    }
}

int linear_grouped_impl(const void* const* xh, const void* const* trellis, const int* ns, const void* const* svh,
                        const void* const* bias, void* const* y, void* const* z, int n, int m, int k, int bits,
                        int codebook, int sk, int wk, int y_dtype, int zm, bool plan_from_shape, void* stream) {
    if (n < 1 || n > kMaxGrouped || m < 1 || m > 32 || !shape_ok(k, 128, bits, codebook) || !dtype_ok(y_dtype) || !ns ||
        !plan_ok(k, sk, wk) || (zm && !z))
        return (int)cudaErrorInvalidValue;
    LinGroup g;
    g.n = n;
    g.M = m;
    g.K = k;
    g.SK = sk;
    g.ZM = zm;
    g.y_dtype = y_dtype;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        if (!xh[i] || !trellis[i] || !svh[i] || !y[i] || ns[i] <= 0 || ns[i] % 128 || !shape_ok(k, ns[i], bits, codebook) ||
            (zm && !z[i]))
            return (int)cudaErrorInvalidValue;
        if (plan_from_shape) {
            const Plan p = plan_for(k, ns[i]);
            if (p.sk != sk || p.wk != wk) return (int)cudaErrorInvalidValue;
        }
        g.d[i] = LinDesc{(const half*)xh[i], (const uint32_t*)trellis[i], (const half*)svh[i], (const half*)bias[i], y[i],
                         zm ? (float*)z[i] : nullptr, ns[i]};
        tiles += ns[i] / 128;
    }
    const dim3 grid((unsigned)tiles, (unsigned)sk);
    const int rh = m < 8 ? m : 8;
    const int nt = m <= 16 ? 1 : 2;
    const int ctas = tiles * sk;
    cudaStream_t st = gb_stream(stream);
#define GB_G(K2_, CB_)                                                                                                    \
    if (2 * bits == K2_ && codebook == CB_) {                                                                             \
        if (nt == 1) {                                                                                                    \
            if (wk == 4) return launch_linear_grouped<K2_, CB_, 4, 1, 1>(g, grid, rh, st);                                \
            return launch_linear_grouped<K2_, CB_, 8, 1, 1>(g, grid, rh, st);                                             \
        }                                                                                                                 \
        if (wk == 4) return launch_linear_grouped_nt2<K2_, CB_, 4>(g, grid, rh, ctas, st);                                 \
        return launch_linear_grouped_nt2<K2_, CB_, 8>(g, grid, rh, ctas, st);                                             \
    }
    GB_EXL3_FOR_ALL(GB_G)
#undef GB_G
    return (int)cudaErrorInvalidValue;
}
}  // namespace

// n independent layers of one K, one plan (sk, wk) and one width, 1 <= m <= 16, in ONE launch of the decode kernel's blocks
// (linear_grouped_kernel): xh[i] [m, K] fp16 rotated already (the batch's gb_exl3_rotate_in_n), the partials to z[i] [sk][m][n_i],
// nothing finished (gb_exl3_rotate_out_sk_n finishes them). Every layer's plan must be (sk, wk) (its own, so the block body
// reduces as its single launch would); anything else, or m above 16, is refused. Same bits as n calls of gb_exl3_linear_ex_pre.
GB_EXPORT int gb_exl3_linear_grouped_pre(const void* const* xh, const void* const* trellis, const int* ns, const void* const* svh,
                                         const void* const* bias, void* const* y, void* const* z, int n, int m, int k, int bits,
                                         int codebook, int sk, int wk, int y_dtype, void* stream) {
    if (m < 1 || m > 16 || group_tiles(m) >= 2) return (int)cudaErrorInvalidValue;   // the plain rotation form only
    return linear_grouped_impl(xh, trellis, ns, svh, bias, y, z, n, m, k, bits, codebook, sk, wk, y_dtype, 1, true, stream);
}

// gb_exl3_linear_grouped_pre for 1 <= m <= 32 with an explicit plan (sk, wk) and zm = sk > 1: xh[i] is the batch's
// rotation (gb_exl3_rotate_in_n up to 16 rows, gb_exl3_rotate_in_frag_n above — the NT = 2 kernel reads fragment order);
// with sk == 1 nothing is finished by a later launch (the blocks store y[i] themselves, z unused and may be null),
// with sk > 1 the partials go to z[i] [sk][m][n_i] (y unused) and gb_exl3_rotate_out_sk_n finishes them. Same bits as n
// calls of gb_exl3_linear_ex_pre with the same plan and input form.
GB_EXPORT int gb_exl3_linear_grouped_plan(const void* const* xh, const void* const* trellis, const int* ns, const void* const* svh,
                                          const void* const* bias, void* const* y, void* const* z, int n, int m, int k, int bits,
                                          int codebook, int sk, int wk, int y_dtype, void* stream) {
    if (sk < 1) return (int)cudaErrorInvalidValue;
    return linear_grouped_impl(xh, trellis, ns, svh, bias, y, z, n, m, k, bits, codebook, sk, wk, y_dtype, sk > 1 ? 1 : 0, false,
                               stream);
}

// y [m, n] = (c H / sqrt(128)) * svh + bias from sk fp32 partials c [sk][m][n] added in split order (the decode path's second kernel):
// the finish of partials gathered from the K ranges of a layer. bias may be null.
GB_EXPORT int gb_exl3_rotate_out_sk(const void* c, const void* svh, const void* bias, void* y, int y_dtype, int m, int n, int sk,
                                    void* stream) {
    if (m < 1 || n <= 0 || n % 128 || sk < 1 || sk > 64 || !dtype_ok(y_dtype) || !c || !svh || !y) return (int)cudaErrorInvalidValue;
    return rotate_out((const float*)c, (const half*)svh, (const half*)bias, y, y_dtype, m, n, sk, gb_stream(stream));
}

// ---------------------------------------------------------------------------------------------------------------
// Prefill path (heuristic GEMM, used by the draft and the vision encoder): reconstruct W_q, rotate, cublasGemmEx, rotate. Not
// row-invariant (cuBLAS picks its kernel by shape). The target model's prefill uses the pinned path further down.
// ---------------------------------------------------------------------------------------------------------------

// W_q [k, n] fp16 row-major from the trellis.
GB_EXPORT int gb_exl3_reconstruct(const void* trellis, void* w, int k, int n, int bits, int codebook, void* stream) {
    if (!shape_ok(k, n, bits, codebook) || !trellis || !w) return (int)cudaErrorInvalidValue;
    return dispatch_unpack(bits, codebook, static_cast<const uint32_t*>(trellis), static_cast<half*>(w), k, n,
                           gb_stream(stream));
}

// gb_exl3_reconstruct keyed by k2 (half-bit units) instead of bits: even k2 = 2..16 for every codebook, odd
// k2 = 3 / 5 / 7 (1.5 / 2.5 / 3.5 bits) for the mul1 codebook.
GB_EXPORT int gb_exl3_reconstruct_k2(const void* trellis, void* w, int k, int n, int k2, int codebook, void* stream) {
    if (!shape_ok_k2(k, n, k2, codebook) || !trellis || !w) return (int)cudaErrorInvalidValue;
    return dispatch_unpack_k2(k2, codebook, static_cast<const uint32_t*>(trellis), static_cast<half*>(w), k, n,
                              gb_stream(stream));
}

// xh [m, k] fp16 = (x * suh) H / sqrt(128).
GB_EXPORT int gb_exl3_rotate_in(const void* x, int x_dtype, const void* suh, void* xh, int m, int k, void* stream) {
    if (m < 1 || k <= 0 || k % 128 || !dtype_ok(x_dtype) || !x || !suh || !xh) return (int)cudaErrorInvalidValue;
    return rotate_in(x, x_dtype, suh, xh, m, k, gb_stream(stream));
}

// y [m, n] = (c H / sqrt(128)) * svh + bias from fp32 sums c [m, n]; bias may be null.
GB_EXPORT int gb_exl3_rotate_out(const void* c, const void* svh, const void* bias, void* y, int y_dtype, int m, int n,
                                 void* stream) {
    if (m < 1 || n <= 0 || n % 128 || !dtype_ok(y_dtype) || !c || !svh || !y) return (int)cudaErrorInvalidValue;
    return rotate_out((const float*)c, (const half*)svh, (const half*)bias, y, y_dtype, m, n, 1, gb_stream(stream));
}

// Create this thread's cuBLAS handle (the first prefill call does it otherwise; it allocates, so not under graph capture).
GB_EXPORT int gb_exl3_prefill_init() {
    return cublas_handle() && lt_handle() ? 0 : (int)cudaErrorUnknown;
}

// Scratch of gb_exl3_prefill: [xh: m*k fp16][W_q: k*n fp16][c: m*n fp32], each part 256-byte aligned.
GB_EXPORT size_t gb_exl3_prefill_scratch_bytes(int m, int k, int n) {
    if (m < 1 || k <= 0 || n <= 0) return 0;
    return align256((size_t)m * k * 2) + align256((size_t)k * n * 2) + align256((size_t)m * n * 4);
}

// The prefill GEMM on an already reconstructed W_q [k, n] fp16: c [m, n] fp32 = xh [m, k] fp16 @ W_q, fp32 accumulate.
GB_EXPORT int gb_exl3_prefill_gemm(const void* xh, const void* w, void* c, int m, int k, int n, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || !xh || !w || !c) return (int)cudaErrorInvalidValue;
    cublasHandle_t h = cublas_handle();
    if (!h) return (int)cudaErrorUnknown;
    if (cublasSetStream(h, gb_stream(stream)) != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
    // row-major c = xh @ w is, column-major, c^T [n, m] = w^T [n, k] @ xh^T [k, m]
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16F, n, xh, CUDA_R_16F, k,
                                          &zero, c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return s == CUBLAS_STATUS_SUCCESS ? 0 : (int)cudaErrorUnknown;
}

// y [m, n] = EXL3 layer applied to x [m, k] for any m: reconstruct W_q, rotate, GEMM, rotate. Row invariance is not
// guaranteed here (cublasGemmEx's pick depends on m); gb_exl3_prefill_pinned has it. bias may be null; scratch needs gb_exl3_prefill_scratch_bytes(m, k, n).
GB_EXPORT int gb_exl3_prefill(const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh,
                              const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook,
                              void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || !shape_ok(k, n, bits, codebook) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !trellis ||
        !suh || !svh || !y || !scratch || scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* w = s + align256((size_t)m * k * 2);
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    int rc = gb_exl3_rotate_in(x, x_dtype, suh, xh, m, k, stream);
    if (!rc) rc = gb_exl3_reconstruct(trellis, w, k, n, bits, codebook, stream);
    if (!rc) rc = gb_exl3_prefill_gemm(xh, w, c, m, k, n, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svh, bias, y, y_dtype, m, n, stream);
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------
// Pinned prefill path: the same four steps with the GEMM on a fixed cublasLt algorithm (see kPinName). ROW INVARIANT for
// every m >= 1: a row's output bits do not depend on m, on the row's index in the call, or on the other rows.
// ---------------------------------------------------------------------------------------------------------------

// Human-readable identity of the pinned algorithm (a static string).
GB_EXPORT const char* gb_exl3_prefill_pin_name() { return use_ada_prefill_pin() ? kPinAdaName : kPinName; }
// 1 when cublasLt exposes algo 67 on the current device, else 0: the probe behind the default pre-Hopper dispatch. Test hook.
GB_EXPORT int gb_exl3_prefill_algo67_available() { return has_algo_67() ? 1 : 0; }

// The pinned algorithm's tile, stage count and custom option for a K x N layer (the cublasLt ids of pin_for): what the sweeps
// (tests, tools) report and assert per shape. 0, or an error for a shape the pinned path does not take.
GB_EXPORT int gb_exl3_prefill_pin_for(int k, int n, unsigned* tile, unsigned* stages, unsigned* custom) {
    if (k <= 0 || n <= 0 || !tile || !stages || !custom) return (int)cudaErrorInvalidValue;
    const Pin p = pin_for(k, n);
    *tile = p.tile;
    *stages = p.stages;
    *custom = p.custom;
    return 0;
}

// The decode path's plan of a K x N layer: K splits and warps a block. The shape's alone (never the number of rows), so a layer
// keeps one reduction order for every window width; the sweeps assert it per shape.
// Test hook: which kernel families the GLM decode path launches with the programmatic-dependent-launch attribute (pdl.cuh): bit 1 the EXL3
// chain (rot_in, the linear kernel, rot_out), bit 2 mHC, bit 4 the routed MoE chain, bit 8 the DeepSeek-V4.1 chain; 15 all, 0 none (the library
// default; the Flash-Next loader sets 7 for Qwen4-35B-A3B and 0 for Flash-Next, and REXL3_GLM_PDL overrides at start). The bits do not depend on
// it; only the speed.
GB_EXPORT int gb_pdl_set_mask(int mask) {
    gbp_pdl::g_mask = mask & gbp_pdl::kAll;
    return 0;
}

GB_EXPORT int gb_exl3_plan(int k, int n, int* sk, int* wk) {
    if (!shape_ok(k, n, 1, 0) || !sk || !wk) return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(k, n);
    *sk = p.sk;
    *wk = p.wk;
    return 0;
}

// 0 when the pinned algorithm runs a [m, k] x [k, n] problem on this device and cuBLAS with no workspace; an error otherwise.
// Start-up calls it for every prefill shape so a cuBLAS that lacks the algorithm is a boot error, not a bit change.
GB_EXPORT int gb_exl3_prefill_pin_check(int m, int k, int n) {
    if (m < 1 || k <= 0 || n <= 0) return (int)cudaErrorInvalidValue;
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    LtProblem p;
    int rc = p.init(lt, m, k, n);
    if (rc) return rc;
    cublasLtMatmulHeuristicResult_t r;
    if (cublasLtMatmulAlgoCheck(lt, p.desc, p.a, p.b, p.c, p.c, &p.algo, &r) != CUBLAS_STATUS_SUCCESS)
        return (int)cudaErrorNotSupported;
    return r.workspaceSize == 0 ? 0 : (int)cudaErrorNotSupported;
}

// c [m, n] fp32 = xh [m, k] fp16 @ W_q [k, n] fp16 on the pinned algorithm.
GB_EXPORT int gb_exl3_prefill_gemm_pinned(const void* xh, const void* w, void* c, int m, int k, int n, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || !xh || !w || !c) return (int)cudaErrorInvalidValue;
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    LtProblem p;
    int rc = p.init(lt, m, k, n);
    if (rc) return rc;
    const float one = 1.f, zero = 0.f;
    // no workspace: an algorithm that needed one would be refused here, never swapped for another
    const cublasStatus_t s = cublasLtMatmul(lt, p.desc, &one, w, p.a, xh, p.b, &zero, c, p.c, c, p.c, &p.algo, nullptr, 0,
                                            gb_stream(stream));
    return s == CUBLAS_STATUS_SUCCESS ? 0 : (int)cudaErrorNotSupported;
}

// gb_exl3_prefill with the pinned GEMM. Same scratch.
GB_EXPORT int gb_exl3_prefill_pinned(const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh,
                                     const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook,
                                     void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || !shape_ok(k, n, bits, codebook) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !trellis ||
        !suh || !svh || !y || !scratch || scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* w = s + align256((size_t)m * k * 2);
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    int rc = gb_exl3_rotate_in(x, x_dtype, suh, xh, m, k, stream);
    if (!rc) rc = gb_exl3_reconstruct(trellis, w, k, n, bits, codebook, stream);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, c, m, k, n, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svh, bias, y, y_dtype, m, n, stream);
    return rc;
}

// gb_exl3_prefill_pinned with W_q from the CALLER: the same rotate_in, the same pinned GEMM, the same rotate_out, on a
// W_q [k, n] fp16 the caller keeps reconstructed (gb_exl3_reconstruct's own output, wherever it lives) instead of one
// reconstructed into the scratch this call. Row invariant for the same reason the pinned path is (one algorithm, one K
// split: see the block comment above), and bit-identical to gb_exl3_prefill_pinned on the same weights: the reconstruct
// is a pure function of the trellis, so a kept W_q holds the bits the per-call one would have held. NOT the same as
// gb_exl3_prefill + gb_exl3_prefill_gemm: that pair runs the heuristic cublasGemmEx, which is not row invariant.
// Same scratch layout as gb_exl3_prefill_pinned (its W_q section is unused; xh and c sit at the same offsets, so one
// scratch serves either path for the same m, k, n).
GB_EXPORT int gb_exl3_prefill_pinned_with_w(const void* x, int x_dtype, const void* w, const void* suh, const void* svh,
                                            const void* bias, void* y, int y_dtype, int m, int k, int n, void* scratch,
                                            size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !w ||
        !suh || !svh || !y || !scratch || scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    int rc = gb_exl3_rotate_in(x, x_dtype, suh, xh, m, k, stream);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, c, m, k, n, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svh, bias, y, y_dtype, m, n, stream);
    return rc;
}

// gb_exl3_prefill_pinned over the bf16 SwiGLU of gate/up: `gate` and `up` are [m, k] bf16, and the first step
// (rotate_in on bf16(silu(gate) * up)) is `rot_in_swiglu_kernel`, which computes glue::swiglu's element and the exact
// rot_in_kernel rotation in one launch with no `[m, k]` intermediate in DRAM. Everything after (reconstruct, the
// pinned GEMM, rotate_out) is gb_exl3_prefill_pinned's, so the output is `glue::swiglu` followed by that call bit for
// bit. Same scratch layout and size as gb_exl3_prefill_pinned (the xh section is written by the fused kernel).
GB_EXPORT int gb_exl3_prefill_pinned_swiglu(const void* gate, const void* up, const void* trellis, const void* suh,
                                            const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                                            int n, int bits, int codebook, void* scratch, size_t scratch_bytes,
                                            void* stream) {
    if (m < 1 || !shape_ok(k, n, bits, codebook) || !dtype_ok(y_dtype) || !gate || !up || !trellis || !suh || !svh ||
        !y || !scratch || scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* w = s + align256((size_t)m * k * 2);
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4));
    rot_in_swiglu_kernel<<<grid, 128, 0, gb_stream(stream)>>>(gate, up, static_cast<const half*>(suh),
                                                              static_cast<half*>(xh), k);
    int rc = GB_CHECK_LAUNCH();
    if (!rc) rc = gb_exl3_reconstruct(trellis, w, k, n, bits, codebook, stream);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, c, m, k, n, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svh, bias, y, y_dtype, m, n, stream);
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------
// FP8 (E4M3) prefill: the same four steps with W_q and the rotated input quantized to E4M3 and the GEMM on cublasLt's
// FP8 tensor cores (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> bf16, fp32 accumulation). On a GB10 the FP8 shape runs 1.25x-2.2x
// the fp16 one (185.6 vs 103.4 TFLOP/s peak measured), and unpacking the trellis straight into E4M3 halves the
// weight-buffer write of the fp16 reconstruct.
//
// THE `c` PLANE IS BF16. The GEMM still accumulates 100% in fp32 (`CUBLAS_COMPUTE_32F`) and rounds only the element it
// stores, so a bf16 `c` costs one rounding at 7 mantissa bits against E4M3's 3 (measured cos 0.99999 against the fp32
// intermediate) and buys half the epilogue's read bandwidth and half the scratch: at 4,096 rows of a 32,768-wide query
// that is 536 MB -> 268 MB of DRAM traffic a layer and 268 MiB back from the arena. bf16 carries fp32's exponent range
// (unlike fp16's 65,504), so an unscaled E4M3 x E4M3 product cannot overflow it. Devices whose cublasLt refuses the
// bf16 form keep the fp32 plane (`fp8_c_bf16`, probed once per device, and `gb_exl3_prefill_fp8_scratch_bytes` prices
// whichever form the device takes).
//
// SCALES. E4M3 is a floating point format with 3 mantissa bits, so a scale only has to keep every value inside +/-448:
// a loose scale costs subnormal range, never relative precision. That makes both scales cheap:
//   * weights: a compile-time-free HOST constant per codebook, the exact alphabet bound of decode2 (2^16 states
//     enumerated once, see codebook_absmax), so the unpack quantizes as it decodes with no second pass and no atomics;
//   * activations: the row's own max-abs, reduced while the row is quantized (one block a row, the row staged in shared
//     memory so it is read once and written once).
// The dequantization is a per-row scalar rs[row] * wscale folded into the rot_out epilogue, which the Hadamard commutes
// with, so no CUDA-side scale vector or extra pass is needed.
//
// ACCURACY. E4M3 rounds both operands to 3 mantissa bits: measured on this box against the fp16 pinned GEMM, layer
// outputs come out at cosine 0.99935 and relative L2 3.6% (random N(0,1) operands, every DSV4.1 prefill shape, M =
// 1024..4096). That is the format's floor, not a bug in the path: a 1% relative-L2 target is unreachable for a plain
// E4M3 GEMM (per-operand relative error is 2^-4/sqrt(3) ~ 2.4%), and the compensated 2- or 3-GEMM variants that would
// reach it cost more than the fp16 path they replace. Row invariance holds exactly (each row's scale, GEMM chain and
// epilogue are its own), so a row's bits do not depend on m or on its index.
// ---------------------------------------------------------------------------------------------------------------

namespace {

// fp16 bit pattern -> double (for the codebook alphabet enumeration below; host only).
double half_bits_to_double(uint32_t h) {
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    const double v = (e == 0) ? (double)m * ldexp(1.0, -24) : ldexp(1.0 + m / 1024.0, e - 15);
    return (h >> 15) ? -v : v;
}

// The largest |value| decode2 can emit for a codebook: E4M3's scale is bound/448 (see SCALES above).
double codebook_absmax(int cb) {
    if (cb == 2) {                                  // MUL1: hfma2(half(1024 + dp4a bytes), 0x1eee, 0xc931)
        const double a = half_bits_to_double(0x1eeeu), b = half_bits_to_double(0xc931u);
        double mx = 0.0;
        for (int sum = 0; sum <= 1020; ++sum) {     // __dp4a of unsigned bytes: 0 .. 255 each
            const double v = std::fabs(a * (1024.0 + sum) + b);
            mx = v > mx ? v : mx;
        }
        return mx;
    }
    double mx = 0.0;                                // 3INST / MCG: hadd2 of two masked 16-bit halves
    for (uint32_t u = 0; u < 65536u; ++u) {
        const double v = std::fabs(half_bits_to_double((u & 0x8fffu) ^ 0x3b60u));
        mx = v > mx ? v : mx;
    }
    return 2.0 * mx;
}

float fp8_weight_scale(int cb) {
    const double vmax = codebook_absmax(cb);
    return vmax > 0.0 ? (float)(vmax / 448.0) : 1.f;
}

// Bit-exact specialization of gbx::lane_states_at for K2 <= 4 (1, 1.5 and 2 bits): every 16-bit state window
// lies inside the lane's first funnel-shifted word (`hi`), so one funnel shift feeds all eight extracts
// (the `(hi >> shift) & 0xffff` bfe.u32 form). K2 > 4 keeps gbx::lane_states_at. The verifier in
// tools/ checks this equals the unspecialized form for every lane and random words.
template <int K2>
__device__ __forceinline__ void lane_states_unpack(const uint32_t (&w)[lane_words<K2>()], int offset,
                                                   uint32_t (&s)[8]) {
    if constexpr (K2 <= 4) {
        static_assert(lane_words<K2>() >= 2, "the hi window spans two words");
        const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s[j] = (hi >> (16 - (stream_end<K2>(j) - stream_end<K2>(0)))) & 0xffffu;
    } else {
        lane_states_at<K2>(w, offset, s);
    }
}

template <int K2, int CB>
__device__ __forceinline__ void decode_lane_unpack(const uint32_t (&w)[lane_words<K2>()], int lane,
                                                   uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
    uint32_t s[8];
    lane_states_unpack<K2>(w, offset, s);
    b0[0] = decode2<CB>(s[0], s[1]);
    b0[1] = decode2<CB>(s[2], s[3]);
    b1[0] = decode2<CB>(s[4], s[5]);
    b1[1] = decode2<CB>(s[6], s[7]);
}

// W_q [K, N] as E4M3: one warp a 16x16 tile (the trellis words decode exactly as unpack_kernel's), the tiles staged
// in shared memory so each k row leaves as a contiguous 128-byte coalesced sweep instead of sixteen scattered 16-byte
// stores. `inv` = 1 / s_w. 4 warps (128 threads) a CTA: each warp handles two 16x16 tiles (128 columns per CTA,
// grid.x = N / 128; N is a multiple of 128), and after the barrier the 128 threads write 16 rows x 8 uint4 chunks = 2 KiB
// with each group of 8 lanes covering one full 128-byte row (four sectors), bit-identical output.
template <int K2, int CB>
__global__ void __launch_bounds__(128) unpack_e4m3_kernel(const uint32_t* __restrict__ T, __nv_fp8_e4m3* __restrict__ W,
                                                         int N, int64_t stride_k, int64_t stride_nb, float inv) {
    const int kt = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ncol0 = blockIdx.x * 128;
    __shared__ __align__(16) __nv_fp8_storage_t tile[16][144];   // 144-byte stride: 16-byte aligned, spreads banks
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int nt = blockIdx.x * 8 + warp * 2 + t;
        uint32_t w[lane_words<K2>()];
        ldg_lane_words<K2>(T + kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>(), lane, w);
        uint32_t b[2][2];
        decode_lane_unpack<K2, CB>(w, lane, b[0], b[1]);
        const int col0 = (warp * 2 + t) * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t v = b[j >> 2][(j >> 1) & 1];
            const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
            tile[value_row(lane, j)][col0 + value_col(lane, j)] =
                __nv_cvt_float_to_fp8(__half2float(__ushort_as_half(h)) * inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncthreads();
    const int row = threadIdx.x >> 3;               // 0..15: the tile's 16 k rows
    const int chunk = threadIdx.x & 7;              // 0..7: 16-byte chunks of the 128-column row
    *reinterpret_cast<uint4*>(W + (size_t)(kt * 16 + row) * N + ncol0 + chunk * 16) =
        *reinterpret_cast<const uint4*>(&tile[row][chunk * 16]);
}

// xh [M, K] fp16 -> E4M3 with the row's max-abs as its scale (rs [M]); the row is staged in shared memory (K * 2 bytes,
// refused above kQuantMaxK) so it is read once, reduced once and written once.
constexpr int kQuantMaxK = 46000 / 2;

__global__ void __launch_bounds__(256) quant_rows_e4m3_kernel(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ q,
                                                              float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[256];
    const int row = blockIdx.x;
    const half* src = x + (size_t)row * K;
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x)
        *reinterpret_cast<uint4*>(rowbuf + i * 8) = *reinterpret_cast<const uint4*>(src + i * 8);
    __syncthreads();
    float mx = 0.f;
    for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8)
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__half2float(rowbuf[i + j])));
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + o]);
        __syncthreads();
    }
    const float s = sh[0];
    if (threadIdx.x == 0) rs[row] = s;
    const float inv = 448.f / fmaxf(s, 1e-30f);      // an all-zero row scales to 0 (its outputs are 0 anyway)
    __nv_fp8_e4m3* dst = q + (size_t)row * K;
    for (int i = threadIdx.x * 4; i < K; i += blockDim.x * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(rowbuf + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const uint32_t packed = (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
                                ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
                                ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
                                ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
        *reinterpret_cast<uint32_t*>(dst + i) = packed;
    }
}

// Tail of a row-quantize over a row already staged in `rowbuf`: block-wide max reduction (warp butterfly, one
// __syncthreads, 8 warp maxima) and the packed E4M3 store, identical per element to quant_rows_e4m3_kernel's tail
// (the max order is fmaxf, so it is the same value; the store loop is the same code).
__device__ __forceinline__ void rowbuf_quant_e4m3_tail(const half* rowbuf, float* sh, int K, float mx, float* rs_row,
                                                       __nv_fp8_e4m3* dst) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    float s = sh[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = fmaxf(s, sh[i]);
    if (threadIdx.x == 0) rs_row[0] = s;
    const float inv = 448.f / fmaxf(s, 1e-30f);      // an all-zero row scales to 0 (its outputs are 0 anyway)
    // 8 halves (one 16-byte shared load) -> one packed 8-byte E4M3 store: same per-element convert and byte
    // order as the 4-wide loop, half the shared loads and store instructions. K is a multiple of 128.
    for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(rowbuf + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        const uint32_t p0 = (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
        const uint32_t p1 = (uint32_t)__nv_cvt_float_to_fp8(c.x * inv, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(c.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(d.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(d.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
        uint2 o;
        o.x = p0;
        o.y = p1;
        *reinterpret_cast<uint2*>(dst + i) = o;
    }
}

// Fused rot_in + quant_rows_e4m3: x [M, K] (any dtype) -> suh-rotated fp16 values staged in shared memory (as
// rot_in_kernel rounds them: __floats2half2_rn per pair) -> per-row max-abs E4M3 quantize. One launch, no xh in
// DRAM; the bits are rot_in_kernel followed by quant_rows_e4m3_kernel's, 0 ULP: same 128-wide block lane ownership,
// same fp16 rounding, same max-abs over those fp16 values, same scale and packed store.
__global__ void __launch_bounds__(256) rot_in_quant_e4m3_kernel(const void* __restrict__ x, int x_dtype,
                                                                const half* __restrict__ suh, __nv_fp8_e4m3* __restrict__ q,
                                                                float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    float mx = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float v[4], s[4];
        load4(suh, F16, k, s);
        load4(x, x_dtype, base + k, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&a);
        u.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(rowbuf + k) = u;
        const float2 fa = __half22float2(a), fb = __half22float2(b);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    rowbuf_quant_e4m3_tail(rowbuf, sh, K, mx, rs + row, q + base);
}

// Two rot_in_quant_e4m3 kernels over ONE input matrix: the FFN's w1 and w3 share the same x [M, K] and differ only in
// their rotation (suh1 / suh3). Reading x once and rotating against both scales in the same CTA removes the second
// 16 MB x pass (and launch) per chunk. Each half of dynamic shared memory stages one rotated row, and each output
// runs the exact tail of rot_in_quant_e4m3_kernel, so both (q1, rs1) and (q3, rs3) are its output bit for bit.
// Dynamic shared memory: 2 * K halves (4 * K bytes).
__global__ void __launch_bounds__(256) rot_in_quant_e4m3_pair_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ suh1, const half* __restrict__ suh3,
    __nv_fp8_e4m3* __restrict__ q1, float* __restrict__ rs1, __nv_fp8_e4m3* __restrict__ q3, float* __restrict__ rs3,
    int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[16];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    half* rb1 = rowbuf;
    half* rb3 = rowbuf + K;
    float mx1 = 0.f, mx3 = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float raw[4], s1[4], s3[4], v1[4], v3[4];
        load4(x, x_dtype, base + k, raw);
        load4(suh1, F16, k, s1);
        load4(suh3, F16, k, s3);
#pragma unroll
        for (int j = 0; j < 4; ++j) v1[j] = raw[j] * s1[j];
        fwht128(v1, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v1[j] *= HAD_SCALE;
        const half2 a1 = __floats2half2_rn(v1[0], v1[1]), b1 = __floats2half2_rn(v1[2], v1[3]);
        uint2 u1;
        u1.x = *reinterpret_cast<const uint32_t*>(&a1);
        u1.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(rb1 + k) = u1;
        const float2 fa1 = __half22float2(a1), fb1 = __half22float2(b1);
        mx1 = fmaxf(mx1, fmaxf(fmaxf(fabsf(fa1.x), fabsf(fa1.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y))));
#pragma unroll
        for (int j = 0; j < 4; ++j) v3[j] = raw[j] * s3[j];
        fwht128(v3, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v3[j] *= HAD_SCALE;
        const half2 a3 = __floats2half2_rn(v3[0], v3[1]), b3 = __floats2half2_rn(v3[2], v3[3]);
        uint2 u3;
        u3.x = *reinterpret_cast<const uint32_t*>(&a3);
        u3.y = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint2*>(rb3 + k) = u3;
        const float2 fa3 = __half22float2(a3), fb3 = __half22float2(b3);
        mx3 = fmaxf(mx3, fmaxf(fmaxf(fabsf(fa3.x), fabsf(fa3.y)), fmaxf(fabsf(fb3.x), fabsf(fb3.y))));
    }
    rowbuf_quant_e4m3_tail(rb1, sh, K, mx1, rs1 + row, q1 + base);
    rowbuf_quant_e4m3_tail(rb3, sh + 8, K, mx3, rs3 + row, q3 + base);
}

// Three rot_in_quant_e4m3 kernels over ONE input matrix (the attention Q/K/V projections share the layer's input and
// differ only in their rotation suh_q / suh_k / suh_v). Reading x once and rotating against all three scales in the same
// CTA removes two reads of x and two launches per chunk. Each third of dynamic shared memory stages one rotated row and
// each output runs the exact tail of rot_in_quant_e4m3_kernel, so (q0, rs0), (q1, rs1) and (q2, rs2) are three single
// launches' outputs bit for bit. Dynamic shared memory: 3 * K halves (6 * K bytes).
__global__ void __launch_bounds__(256) rot_in_quant_e4m3_triple_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ suh0, const half* __restrict__ suh1,
    const half* __restrict__ suh2, __nv_fp8_e4m3* __restrict__ q0, float* __restrict__ rs0,
    __nv_fp8_e4m3* __restrict__ q1, float* __restrict__ rs1, __nv_fp8_e4m3* __restrict__ q2,
    float* __restrict__ rs2, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[24];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    half* rb0 = rowbuf;
    half* rb1 = rowbuf + K;
    half* rb2 = rowbuf + 2 * K;
    float mx0 = 0.f, mx1 = 0.f, mx2 = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float raw[4], s[4], v[4];
        load4(x, x_dtype, base + k, raw);
        load4(suh0, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a0 = __floats2half2_rn(v[0], v[1]), b0 = __floats2half2_rn(v[2], v[3]);
        uint2 u0;
        u0.x = *reinterpret_cast<const uint32_t*>(&a0);
        u0.y = *reinterpret_cast<const uint32_t*>(&b0);
        *reinterpret_cast<uint2*>(rb0 + k) = u0;
        const float2 fa0 = __half22float2(a0), fb0 = __half22float2(b0);
        mx0 = fmaxf(mx0, fmaxf(fmaxf(fabsf(fa0.x), fabsf(fa0.y)), fmaxf(fabsf(fb0.x), fabsf(fb0.y))));
        load4(suh1, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a1 = __floats2half2_rn(v[0], v[1]), b1 = __floats2half2_rn(v[2], v[3]);
        uint2 u1;
        u1.x = *reinterpret_cast<const uint32_t*>(&a1);
        u1.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(rb1 + k) = u1;
        const float2 fa1 = __half22float2(a1), fb1 = __half22float2(b1);
        mx1 = fmaxf(mx1, fmaxf(fmaxf(fabsf(fa1.x), fabsf(fa1.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y))));
        load4(suh2, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = raw[j] * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a2 = __floats2half2_rn(v[0], v[1]), b2 = __floats2half2_rn(v[2], v[3]);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&a2);
        u2.y = *reinterpret_cast<const uint32_t*>(&b2);
        *reinterpret_cast<uint2*>(rb2 + k) = u2;
        const float2 fa2 = __half22float2(a2), fb2 = __half22float2(b2);
        mx2 = fmaxf(mx2, fmaxf(fmaxf(fabsf(fa2.x), fabsf(fa2.y)), fmaxf(fabsf(fb2.x), fabsf(fb2.y))));
    }
    rowbuf_quant_e4m3_tail(rb0, sh, K, mx0, rs0 + row, q0 + base);
    rowbuf_quant_e4m3_tail(rb1, sh + 8, K, mx1, rs1 + row, q1 + base);
    rowbuf_quant_e4m3_tail(rb2, sh + 16, K, mx2, rs2 + row, q2 + base);
}

// Fused attn_head_gate + rot_in: attn_head_gate_k's per-(row, head) gate scales head `h = blk / (head_dim / 128)`
// exactly as that kernel does (same dot, warp_sum, bf16 rounding), the gated element enters rot_in_kernel's rotation
// with suh, and the result is xh [M, K] fp16. Each head is a whole number of 128-wide Hadamard blocks (head_dim a
// multiple of 128), so the gate is computed once per block the warp owns; the bits equal attn_head_gate followed by
// gb_exl3_rotate_in.
__global__ void __launch_bounds__(128) rot_in_gated_kernel(
    const uint16_t* __restrict__ ao, const uint16_t* __restrict__ gate_x, const uint16_t* __restrict__ gate_w,
    const half* __restrict__ suh, half* __restrict__ xh, int K, int hidden, int head_dim) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int h = blk / (head_dim >> 7);
    const float g = lfm3_gate_head(gate_x, gate_w, row, h, hidden, lane);
    const int k = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * K + k;
    float a[4], s[4], v[4];
    load4(ao, BF16, at, a);
    load4(suh, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = lfm3_gated_ao(a[j], g) * s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, at, v);
}

// Fused attn_head_gate + rot_in_quant_e4m3: rot_in_gated_kernel's gate and rotation staged in shared memory as
// rot_in_quant_e4m3_kernel does, then the same per-row max-abs E4M3 quantize. The bits equal attn_head_gate followed by
// gb_exl3_rotate_in and quant_rows_e4m3. Dynamic shared memory: K halves (2 * K bytes).
__global__ void __launch_bounds__(256) rot_in_gated_quant_e4m3_kernel(
    const uint16_t* __restrict__ ao, const uint16_t* __restrict__ gate_x, const uint16_t* __restrict__ gate_w,
    const half* __restrict__ suh, __nv_fp8_e4m3* __restrict__ q, float* __restrict__ rs, int K, int hidden,
    int head_dim) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    const int bph = head_dim >> 7;
    float mx = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int h = blk / bph;
        const float g = lfm3_gate_head(gate_x, gate_w, row, h, hidden, lane);
        const int k = blk * 128 + 4 * lane;
        float a[4], s[4], v[4];
        load4(ao, BF16, base + k, a);
        load4(suh, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = lfm3_gated_ao(a[j], g) * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 pa = __floats2half2_rn(v[0], v[1]), pb = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&pa);
        u.y = *reinterpret_cast<const uint32_t*>(&pb);
        *reinterpret_cast<uint2*>(rowbuf + k) = u;
        const float2 fa = __half22float2(pa), fb = __half22float2(pb);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    rowbuf_quant_e4m3_tail(rowbuf, sh, K, mx, rs + row, q + base);
}

// Both rotations and E4M3 quantizes of x [m, K] for the FFN pair (suh1 -> q1, rs1; suh3 -> q3, rs3), padding rows
// [m, m_pad) of both quantized planes with zeros. The pair kernel stages 2 * K halves (4 * K bytes of shared memory)
// and is used while that fits the 48 KiB default; a wider K falls back to two single launches (same bits).
int rot_in_quant_e4m3_pair(const void* x, int x_dtype, const half* suh1, const half* suh3, __nv_fp8_e4m3* q1,
                           float* rs1, __nv_fp8_e4m3* q3, float* rs3, int m, int m_pad, int k, cudaStream_t st) {
    if ((size_t)k * 4 <= 48 * 1024) {
        rot_in_quant_e4m3_pair_kernel<<<m, 256, (size_t)k * 4, st>>>(x, x_dtype, suh1, suh3, q1, rs1, q3, rs3, k);
    } else {
        rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, suh1, q1, rs1, k);
        int rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, suh3, q3, rs3, k);
    }
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    const size_t pad = (size_t)(m_pad - m);
    if (pad) {
        if (cudaMemsetAsync(q1 + (size_t)m * k, 0, pad * k, st) != cudaSuccess) return (int)cudaErrorUnknown;
        if (cudaMemsetAsync(q3 + (size_t)m * k, 0, pad * k, st) != cudaSuccess) return (int)cudaErrorUnknown;
    }
    return 0;
}

// Three rotations and E4M3 quantizes of x [m, K] for Q/K/V (suh0 -> q0, rs0; suh1 -> q1, rs1; suh2 -> q2, rs2),
// padding rows [m, m_pad) of all three quantized planes with zeros. The triple kernel stages 3 * K halves (6 * K bytes
// of shared memory) and is used while that fits the 48 KiB default; a wider K falls back to three single launches (same
// bits).
int rot_in_quant_e4m3_triple(const void* x, int x_dtype, const half* suh0, const half* suh1, const half* suh2,
                             __nv_fp8_e4m3* q0, float* rs0, __nv_fp8_e4m3* q1, float* rs1, __nv_fp8_e4m3* q2,
                             float* rs2, int m, int m_pad, int k, cudaStream_t st) {
    if ((size_t)k * 6 <= 48 * 1024) {
        rot_in_quant_e4m3_triple_kernel<<<m, 256, (size_t)k * 6, st>>>(x, x_dtype, suh0, suh1, suh2, q0, rs0, q1, rs1,
                                                                       q2, rs2, k);
    } else {
        rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, suh0, q0, rs0, k);
        int rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, suh1, q1, rs1, k);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, suh2, q2, rs2, k);
    }
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    const size_t pad = (size_t)(m_pad - m);
    if (pad) {
        if (cudaMemsetAsync(q0 + (size_t)m * k, 0, pad * k, st) != cudaSuccess) return (int)cudaErrorUnknown;
        if (cudaMemsetAsync(q1 + (size_t)m * k, 0, pad * k, st) != cudaSuccess) return (int)cudaErrorUnknown;
        if (cudaMemsetAsync(q2 + (size_t)m * k, 0, pad * k, st) != cudaSuccess) return (int)cudaErrorUnknown;
    }
    return 0;
}

// The same fused kernel over the bf16 SwiGLU of gate/up: rot_in_swiglu_kernel followed by quant_rows_e4m3_kernel's
// bits in one launch, with neither the swiglu output nor xh in DRAM.
__global__ void __launch_bounds__(256) rot_in_swiglu_quant_e4m3_kernel(
    const void* __restrict__ gate, const void* __restrict__ up, const half* __restrict__ suh,
    __nv_fp8_e4m3* __restrict__ q, float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    float mx = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float g[4], u[4], s[4], v[4];
        load4(gate, BF16, base + k, g);
        load4(up, BF16, base + k, u);
        load4(suh, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = swiglu_bf16(g[j], u[j]);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 ub;
        ub.x = *reinterpret_cast<const uint32_t*>(&a);
        ub.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(rowbuf + k) = ub;
        const float2 fa = __half22float2(a), fb = __half22float2(b);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    rowbuf_quant_e4m3_tail(rowbuf, sh, K, mx, rs + row, q + base);
}

// --- fused SwiGLU FFN mega-epilogue (prefill wave 7) -------------------------------------------------------------
//
// The FFN's three middle planes (gate, up, act: [m, inter] each — 3 x 62.9 MB at m = 4096, inter = 7680) never touch
// DRAM when w1 and w3 run back-to-back and their two GEMM outputs (c_gate, c_up) are finished together:
//
//   unfused : rot_out(w1) -> gate -> rot_out(w3) -> up -> SwiGLU -> act -> rot_in(w2)
//   fused   : rot_out(w1) + rot_out(w3) + SwiGLU + rot_in(w2)  (one launch, all four live in 4 registers a lane)
//
// Every stage works on an independent 128-element block of `inter` (60 blocks at 7680), and w1's svh, w3's svh, the
// SwiGLU element and w2's suh all belong to that same block, so the per-warp loop of the unfused rot_in_* kernels owns
// exactly the data the two rot_out epilogues would have produced. Bit identity is by construction:
//   * w1 / w3 epilogues call the same `finish` / `finish_scaled` helpers (`rotate_out_kernel` / `rot_out_wide_kernel`),
//     then round to BF16 with `__floats2bfloat162_rn` and back (what the unfused chain's BF16 store + BF16 load does);
//   * the SwiGLU is `swiglu_bf16` (glue.cu's `OpSwiglu` element), the rotation is `rot_in_swiglu_kernel`'s body, and
//     the FP8 arm's per-row max-abs E4M3 quantize is `rowbuf_quant_e4m3_tail` (rot_in_swiglu_quant_e4m3_kernel's tail).

// Round a lane's 4 fp32 values exactly as a BF16 store followed by a BF16 load would (bf16 -> float is lossless).
__device__ __forceinline__ void round_bf16(float (&v)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    v[0] = fa.x; v[1] = fa.y; v[2] = fb.x; v[3] = fb.y;
}

// FP16 arm: c_gate / c_up are the fp16 pinned GEMMs' fp32 [m, inter] outputs; xh is w2's fp16 rotated input [m, inter].
// One warp a 128-wide block, block = 128 (4 warps), grid = (m, ceil((inter / 128) / 4)), no shared memory.
__global__ void __launch_bounds__(128) rot_out_pair_swiglu_rot_in_kernel(
    const float* __restrict__ c_gate, const float* __restrict__ c_up, const half* __restrict__ svh1,
    const half* __restrict__ b1, const half* __restrict__ svh3, const half* __restrict__ b3,
    const half* __restrict__ suh2, half* __restrict__ xh, int inter) {
    const int blk = (int)blockIdx.y * 4 + (threadIdx.x >> 5), row = (int)blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= inter) return;
    const int col = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * inter + col;
    const float4 g4 = ldcg4<float>(c_gate, at), u4 = ldcg4<float>(c_up, at);
    float g[4] = {g4.x, g4.y, g4.z, g4.w};
    float u[4] = {u4.x, u4.y, u4.z, u4.w};
    finish(g, lane, svh1, b1, col);
    finish(u, lane, svh3, b3, col);
    round_bf16(g);
    round_bf16(u);
    float v[4], s[4];
    load4(suh2, F16, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = swiglu_bf16(g[j], u[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, at, v);
}

// FP8 arm: same four stages plus w2's per-row E4M3 quantize (rowbuf staged in shared memory, `inter * 2` bytes).
// c_gate / c_up are CT (bf16 when the device takes the bf16 `c` plane, fp32 otherwise), scaled by rs1 / rs3 and the
// host's wscale / 448 per row exactly as rotate_out_bf16 / rotate_out do; q and rs are w2's quantized input and scales.
template <typename CT>
__global__ void __launch_bounds__(256) rot_out_pair_swiglu_rot_in_quant_e4m3_kernel(
    const CT* __restrict__ c_gate, const CT* __restrict__ c_up, const half* __restrict__ svh1,
    const half* __restrict__ b1, const float* __restrict__ rs1, float ws1, const half* __restrict__ svh3,
    const half* __restrict__ b3, const float* __restrict__ rs3, float ws3, const half* __restrict__ suh2,
    __nv_fp8_e4m3* __restrict__ q, float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * K;
    const float s1 = rs1[row] * ws1, s3 = rs3[row] * ws3;
    float mx = 0.f;
    for (int blk = w; blk < K / 128; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const size_t at = base + k;
        const float4 g4 = ldcg4<CT>(c_gate, at), u4 = ldcg4<CT>(c_up, at);
        float g[4] = {g4.x, g4.y, g4.z, g4.w};
        float u[4] = {u4.x, u4.y, u4.z, u4.w};
        finish_scaled(g, lane, svh1, b1, k, s1);
        finish_scaled(u, lane, svh3, b3, k, s3);
        round_bf16(g);
        round_bf16(u);
        float v[4], s[4];
        load4(suh2, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = swiglu_bf16(g[j], u[j]);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 ub;
        ub.x = *reinterpret_cast<const uint32_t*>(&a);
        ub.y = *reinterpret_cast<const uint32_t*>(&b);
        *reinterpret_cast<uint2*>(rowbuf + k) = ub;
        const float2 fa = __half22float2(a), fb = __half22float2(b);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    rowbuf_quant_e4m3_tail(rowbuf, sh, K, mx, rs + row, q + base);
}

int dispatch_unpack_e4m3_k2(int k2, int cb, const uint32_t* T, __nv_fp8_e4m3* W, int k, int n, float inv,
                            cudaStream_t st) {
    const dim3 grid((unsigned)(n / 128), (unsigned)(k / 16));   // 8 16x16 tiles (128 columns) a CTA
    const int tw = 4 * k2;                          // words a 16 x 16 tile (exl3_linear_decode.cuh)
#define GB_U8(K2_, CB_)                                                                                        \
    if (k2 == K2_ && cb == CB_) {                                                                              \
        unpack_e4m3_kernel<K2_, CB_><<<grid, 128, 0, st>>>(T, W, n, (int64_t)(n / 16) * tw, 8LL * tw, inv);      \
        return GB_CHECK_LAUNCH();                                                                              \
    }
    GB_EXL3_FOR_ALL(GB_U8)
#undef GB_U8
    return (int)cudaErrorInvalidValue;
}

#if GB_EXL3_NVFP4
// --- opt-in NVFP4 (E2M1 x UE4M3 block-16, cuBLASLt VEC16_UE4M3) prefill kernels -------------------------------
//
// A value x in a block whose max-abs is `amax` is mapped to normalized units q = x * inv_norm, where `inv_norm`
// is 448 / (the tensor's or row's max-abs) exactly as the E4M3 arm normalizes. The block's UE4M3 scale is
// s = amax * inv_norm / 6 (so the largest |q| is 6, E2M1's maximum) and the stored E2M1 code is round_e2m1(q / s_dec)
// where s_dec is the decoded UE4M3 byte (so the code is correct for the scale cuBLASLt will actually apply). The
// scale layout is cuBLASLt's 128-row x 4-scale-column (32x4x4 internal) tile:
//   byte offset(n, col) = ((n >> 7) * (K / 64) + (col >> 2)) * 512 + (n & 31) * 16 + ((n >> 5) & 3) * 4 + (col & 3)
// for logical scale [rows, K/16], which is the layout NVIDIA's cuBLAS docs specify for CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3.

__device__ __forceinline__ uint8_t nvfp4_scale_bits(float amax, float inv_norm) {
    if (!(amax > 0.f)) return 0;
    return (uint8_t)__nv_cvt_float_to_fp8(amax * inv_norm * (1.f / 6.f), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float nvfp4_scale_value(uint8_t b) {
    if (b == 0) return 0.f;
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}

// Two floats -> one E2M1x2 byte, first element in the low nibble (torch.float4_e2m1fn_x2 convention).
__device__ __forceinline__ uint8_t nvfp4_pack2(float a, float b) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

// Trellis -> packed E2M1 W [N, K/2] (K contiguous, low nibble = even k) + 128x4-swizzled UE4M3 scales [N, K/16].
// One warp decodes a 16-column x 64-k block (four adjacent 16x16 trellis tiles), so each column emits 32 packed
// bytes (two whole 16-byte chunks) and one uint32 of four block scales. Four warps (128 threads) a CTA cover 64
// columns; grid = (N / 64, K / 64). `inv` = 448 / codebook_absmax (the E4M3 arm's 1 / wscale).
//
// Inner-loop layout: within each tile's 8 column bytes the two k-pairs a lane produces (pair r and pair r+4) are
// stored adjacent (byte order [0,4,1,5,2,6,3,7]), so a lane writes one 16-bit shared store per column instead of two
// byte stores (half the store instructions, 2-way instead of 4-way shared bank conflicts, since the 4 r-lanes now
// pair up on 16 words). The final read restores the natural k order with two __byte_perm per 8-byte group before the
// same coalesced uint4 global store. Trellis words are double-buffered (the next tile loads while the current tile
// decodes) so the scattered 32-bit tile reads overlap the decode/pack. Every decoded value, scale and byte position
// is bit-identical to the byte-store form.
// One 16-column x 16-k tile of a warp's 64-k block: decode the lane's 8 values, per-16-element UE4M3 scale and E2M1
// packing, and stage the 16 columns' 8 bytes in the permuted layout described above. Split out so the four tile
// steps (with the next tile's trellis words double-buffered) always index compile-time register arrays.
template <int K2, int CB>
__device__ __forceinline__ void unpack_nvfp4_tile(const uint32_t (&w)[lane_words<K2>()], int offset, int t, int warp,
                                                  int r, int c, uint8_t (&nvb)[4][16][40], float inv,
                                                  uint32_t& sc0, uint32_t& sc1) {
    uint32_t s[8];
    lane_states_unpack<K2>(w, offset, s);
    uint32_t b[2][2];
    b[0][0] = decode2<CB>(s[0], s[1]);
    b[0][1] = decode2<CB>(s[2], s[3]);
    b[1][0] = decode2<CB>(s[4], s[5]);
    b[1][1] = decode2<CB>(s[6], s[7]);
    float v[2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t wv = b[j >> 2][(j >> 1) & 1];
        const unsigned short h = (j & 1) ? (unsigned short)(wv >> 16) : (unsigned short)(wv & 0xffffu);
        v[j >> 2][j & 3] = __half2float(__ushort_as_half(h));
    }
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        float amax = fmaxf(fmaxf(fabsf(v[cc][0]), fabsf(v[cc][1])), fmaxf(fabsf(v[cc][2]), fabsf(v[cc][3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t scode = nvfp4_scale_bits(amax, inv);
        const float sd = nvfp4_scale_value(scode);
        const float qmul = (sd > 0.f) ? (inv / sd) : 0.f;
        const int col = c + cc * 8;
        const uint8_t p0 = nvfp4_pack2(v[cc][0] * qmul, v[cc][1] * qmul);
        const uint8_t p1 = nvfp4_pack2(v[cc][2] * qmul, v[cc][3] * qmul);
        *reinterpret_cast<uint16_t*>(&nvb[warp][col][t * 8 + 2 * r]) = (uint16_t)p0 | ((uint16_t)p1 << 8);
        if (cc == 0) sc0 |= (uint32_t)scode << (8 * t);
        else sc1 |= (uint32_t)scode << (8 * t);
    }
}

template <int K2, int CB>
__global__ void __launch_bounds__(128) unpack_nvfp4_kernel(const uint32_t* __restrict__ T, uint8_t* __restrict__ Wd,
                                                          uint8_t* __restrict__ Wsc, int K, int64_t stride_k,
                                                          int64_t stride_nb, float inv) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int kt0 = blockIdx.y * 4;
    const int nt = blockIdx.x * 4 + warp;
    const int r = lane & 3, c = lane >> 2;
    // 40-byte row stride (10 words): the 16 columns x 2 words map to all 32 banks (10c and 10c+1 stay
    // disjoint across c = 0..15), so only the paired r-lanes sharing a 16-bit half-word conflict.
    __shared__ __align__(16) uint8_t nvb[4][16][40];
    uint32_t sc0 = 0, sc1 = 0;
    const int64_t tile_base = (int64_t)(nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>();
    const uint32_t* Trow = T + (int64_t)kt0 * stride_k + tile_base;
    int word, offset;
    lane_start<K2>(lane, word, offset);
    uint32_t wa[lane_words<K2>()], wb[lane_words<K2>()];
    ldg_lane_words_at<K2>(Trow, word, wa);
    ldg_lane_words_at<K2>(Trow + stride_k, word, wb);
    unpack_nvfp4_tile<K2, CB>(wa, offset, 0, warp, r, c, nvb, inv, sc0, sc1);
    ldg_lane_words_at<K2>(Trow + 2 * stride_k, word, wa);
    unpack_nvfp4_tile<K2, CB>(wb, offset, 1, warp, r, c, nvb, inv, sc0, sc1);
    ldg_lane_words_at<K2>(Trow + 3 * stride_k, word, wb);
    unpack_nvfp4_tile<K2, CB>(wa, offset, 2, warp, r, c, nvb, inv, sc0, sc1);
    unpack_nvfp4_tile<K2, CB>(wb, offset, 3, warp, r, c, nvb, inv, sc0, sc1);
    if (r == 0) {
        const int nct = K / 64;
        const int c0 = n0 + c, c1 = n0 + c + 8;
        const size_t off0 = ((size_t)(c0 >> 7) * nct + blockIdx.y) * 512 + (c0 & 31) * 16 + ((c0 >> 5) & 3) * 4;
        const size_t off1 = ((size_t)(c1 >> 7) * nct + blockIdx.y) * 512 + (c1 & 31) * 16 + ((c1 >> 5) & 3) * 4;
        *reinterpret_cast<uint32_t*>(Wsc + off0) = sc0;
        *reinterpret_cast<uint32_t*>(Wsc + off1) = sc1;
    }
    __syncwarp();
    {
        const int row = lane >> 1, half = lane & 1;
        const size_t at = (size_t)(n0 + row) * (K / 2) + (size_t)blockIdx.y * 32 + half * 16;
        const uint8_t* src = &nvb[warp][row][half * 16];
        const uint2 lo = *reinterpret_cast<const uint2*>(src);
        const uint2 hi = *reinterpret_cast<const uint2*>(src + 8);
        uint4 out;
        out.x = __byte_perm(lo.x, lo.y, 0x6420);
        out.y = __byte_perm(lo.x, lo.y, 0x7531);
        out.z = __byte_perm(hi.x, hi.y, 0x6420);
        out.w = __byte_perm(hi.x, hi.y, 0x7531);
        *reinterpret_cast<uint4*>(Wd + at) = out;
    }
}

// Trellis -> packed E2M1 W [N, K/2] and 128x4-swizzled UE4M3 scales [N, K/16], fast form (REXL3_EXL3_UNPACK4_FAST,
// default OFF; =1 opts in, default keeps the double-buffered kernel above): the same four 16-column x 16-k tiles
// and the same decode,
// quantization and output addressing, but
//   * all four tiles' trellis words are loaded before any tile is decoded (raw[4][NR], NR = 1 or 2 words a lane), so
//     four independent stride_k-apart memory streams are in flight per warp instead of the legacy loop's two-deep
//     double buffer;
//   * each tile is read cooperatively once (TW words across the warp, coalesced) and redistributed to every lane's
//     windows with __shfl_sync, instead of up to lane_words() scattered, duplicated __ldg per lane per tile.
// The word values and their order are identical, so every byte of Wd and Wsc matches the legacy kernel.
template <int K2>
__device__ __forceinline__ void unpack_tile_lane_words(const uint32_t (&raw)[(tile_words<K2>() + 31) / 32], int word,
                                                       uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>();
    constexpr int NR = (TW + 31) / 32;
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) {
        const int idx = (word + q) % TW;
        if constexpr (NR == 1) {
            w[q] = __shfl_sync(0xffffffffu, raw[0], idx);
        } else {
            static_assert(NR == 2, "tile_words() is at most 64 for K2 <= 16");
            const uint32_t a = __shfl_sync(0xffffffffu, raw[0], idx & 31);
            const uint32_t b = __shfl_sync(0xffffffffu, raw[1], idx & 31);
            w[q] = (idx < 32) ? a : b;
        }
    }
}

template <int K2, int CB>
__global__ void __launch_bounds__(128) unpack_nvfp4_fast_kernel(const uint32_t* __restrict__ T,
                                                                uint8_t* __restrict__ Wd, uint8_t* __restrict__ Wsc,
                                                                int K, int64_t stride_k, int64_t stride_nb, float inv) {
    constexpr int TW = tile_words<K2>();
    constexpr int NR = (TW + 31) / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 64 + warp * 16;
    const int kt0 = blockIdx.y * 4;
    const int nt = blockIdx.x * 4 + warp;
    const int r = lane & 3, c = lane >> 2;
    __shared__ __align__(16) uint8_t nvb[4][16][40];
    uint32_t sc0 = 0, sc1 = 0;
    const int64_t tile_base = (int64_t)(nt >> 3) * stride_nb + (nt & 7) * TW;
    const uint32_t* Trow = T + (int64_t)kt0 * stride_k + tile_base;
    int word, offset;
    lane_start<K2>(lane, word, offset);
    uint32_t raw[4][NR];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int q = 0; q < NR; ++q) {
            const int i = q * 32 + lane;
            raw[t][q] = (i < TW) ? __ldg(Trow + (int64_t)t * stride_k + i) : 0u;
        }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t w[lane_words<K2>()];
        unpack_tile_lane_words<K2>(raw[t], word, w);
        unpack_nvfp4_tile<K2, CB>(w, offset, t, warp, r, c, nvb, inv, sc0, sc1);
    }
    if (r == 0) {
        const int nct = K / 64;
        const int c0 = n0 + c, c1 = n0 + c + 8;
        const size_t off0 = ((size_t)(c0 >> 7) * nct + blockIdx.y) * 512 + (c0 & 31) * 16 + ((c0 >> 5) & 3) * 4;
        const size_t off1 = ((size_t)(c1 >> 7) * nct + blockIdx.y) * 512 + (c1 & 31) * 16 + ((c1 >> 5) & 3) * 4;
        *reinterpret_cast<uint32_t*>(Wsc + off0) = sc0;
        *reinterpret_cast<uint32_t*>(Wsc + off1) = sc1;
    }
    __syncwarp();
    {
        const int row = lane >> 1, half = lane & 1;
        const size_t at = (size_t)(n0 + row) * (K / 2) + (size_t)blockIdx.y * 32 + half * 16;
        const uint8_t* src = &nvb[warp][row][half * 16];
        const uint2 lo = *reinterpret_cast<const uint2*>(src);
        const uint2 hi = *reinterpret_cast<const uint2*>(src + 8);
        uint4 out;
        out.x = __byte_perm(lo.x, lo.y, 0x6420);
        out.y = __byte_perm(lo.x, lo.y, 0x7531);
        out.z = __byte_perm(hi.x, hi.y, 0x6420);
        out.w = __byte_perm(hi.x, hi.y, 0x7531);
        *reinterpret_cast<uint4*>(Wd + at) = out;
    }
}

// rot_in_quant_e4m3_kernel's rotation and fp16 rounding staged in shared memory, then each 16-element k block is
// quantized to E2M1 + a 128x4-swizzled UE4M3 scale (same row-max normalization as the E4M3 arm, so the existing
// per-row epilogue factor rs[row] * wscale / 448 still dequantizes), writing [m, K/2] packed bytes and the
// swizzled scale plane. Rows [m, m128) are zero-filled by the caller (see gb_exl3_prefill_pinned_fp8).
//
// Vectorized form: 8 values a lane over a half-warp (16 lanes) cover a 128-column block, so each warp handles two
// adjacent 128-blocks (512 contiguous bytes) per step with one 128-bit load of x and of suh and one 128-bit shared
// store of the rotated fp16 values; the second (quantize) pass reads 8 values with one 128-bit shared load and
// writes 4 packed bytes with one 32-bit store. The 128-point transform is the same bit-order butterfly as
// gbx::fwht128 (local stages for element bits 0..2, half-warp xor masks 1, 2, 4, 8 for bits 3..6), so every element
// gets the identical sequence of additions. Row-max reduction and per-16-element amax (2 lanes a block, xor 1) are
// exact maxima of the same values, and the scale byte / packed byte positions per k are unchanged: bit-identical.
__device__ __forceinline__ void fwht128_halfwarp8(float (&v)[8], int l16) {
    // element bits 0..2: local butterflies (low = lo + hi, high = lo - hi)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a + b;
        v[2 * i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = v[4 * i + j], b = v[4 * i + j + 2];
            v[4 * i + j] = a + b;
            v[4 * i + j + 2] = a - b;
        }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
    // element bits 3..6: half-warp xor masks 1, 2, 4, 8
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (l16 & m) ? o - v[j] : v[j] + o;
        }
    }
}

__device__ __forceinline__ void load8_suh(const half* __restrict__ p, size_t i, float (&v)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p + i));
    const half2* h2 = reinterpret_cast<const half2*>(&u);
    const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
    const float2 c = __half22float2(h2[2]), d = __half22float2(h2[3]);
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
}

template <int DTYPE>
__device__ __forceinline__ void load8_x(const void* __restrict__ p, size_t i, float (&v)[8]) {
    if constexpr (DTYPE == F32) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + i));
        const float4 b = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + i + 4));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else if constexpr (DTYPE == BF16) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(p) + i));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 a = __bfloat1622float2(b2[0]), b = __bfloat1622float2(b2[1]);
        const float2 c = __bfloat1622float2(b2[2]), d = __bfloat1622float2(b2[3]);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
    } else {
        load8_suh(static_cast<const half*>(p), i, v);
    }
}

template <int DTYPE>
__device__ __forceinline__ void rot_in_quant_nvfp4_body(const void* __restrict__ x, const half* __restrict__ suh,
                                                        uint8_t* __restrict__ xd, uint8_t* __restrict__ xsc,
                                                        float* __restrict__ rs, half* rowbuf, float* sh, int K,
                                                        int row, int w, int lane) {
    const int l16 = lane & 15, hh = lane >> 4;
    const size_t base = (size_t)row * K;
    const int nb = K >> 7;                 // 128-element blocks in a row
    float mx = 0.f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int blk = b0 + 2 * w + hh;
        const bool valid = blk < nb;
        const int k = blk * 128 + 8 * l16;
        float v[8], s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = 0.f; s[j] = 0.f; }
        if (valid) {
            load8_suh(suh, (size_t)k, s);
            load8_x<DTYPE>(x, base + (size_t)k, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= s[j];
        }
        fwht128_halfwarp8(v, l16);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= HAD_SCALE;
        const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        const half2 c = __floats2half2_rn(v[4], v[5]), d = __floats2half2_rn(v[6], v[7]);
        if (valid) {
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            u.z = *reinterpret_cast<const uint32_t*>(&c);
            u.w = *reinterpret_cast<const uint32_t*>(&d);
            *reinterpret_cast<uint4*>(rowbuf + k) = u;
            const float2 fa = __half22float2(a), fb = __half22float2(b);
            const float2 fc = __half22float2(c), fd = __half22float2(d);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fc.x), fabsf(fc.y)), fmaxf(fabsf(fd.x), fabsf(fd.y))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    float srow = sh[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) srow = fmaxf(srow, sh[i]);
    if (threadIdx.x == 0) rs[row] = srow;
    const float inv_norm = (srow > 0.f) ? (448.f / srow) : 0.f;
    uint8_t* xrow = xd + (size_t)row * (K / 2);
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int blk = b0 + 2 * w + hh;
        const bool valid = blk < nb;
        const int k = blk * 128 + 8 * l16;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
        if (valid) {
            const uint4 u = *reinterpret_cast<const uint4*>(rowbuf + k);
            const half2* h2 = reinterpret_cast<const half2*>(&u);
            const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]), d = __half22float2(h2[3]);
            v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
            v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (valid) {
            const uint8_t scode = nvfp4_scale_bits(amax, inv_norm);
            const float sd = nvfp4_scale_value(scode);
            const float qmul = (sd > 0.f) ? (inv_norm / sd) : 0.f;
            const uint8_t p0 = nvfp4_pack2(v[0] * qmul, v[1] * qmul);
            const uint8_t p1 = nvfp4_pack2(v[2] * qmul, v[3] * qmul);
            const uint8_t p2 = nvfp4_pack2(v[4] * qmul, v[5] * qmul);
            const uint8_t p3 = nvfp4_pack2(v[6] * qmul, v[7] * qmul);
            const uint32_t pk = (uint32_t)p0 | ((uint32_t)p1 << 8) | ((uint32_t)p2 << 16) | ((uint32_t)p3 << 24);
            *reinterpret_cast<uint32_t*>(xrow + (size_t)blk * 64 + 4 * l16) = pk;
            if ((l16 & 1) == 0) {
                const int blk16 = blk * 8 + (l16 >> 1);
                const int nct = K / 64;
                const size_t off = ((size_t)(row >> 7) * nct + (blk16 >> 2)) * 512 + (row & 31) * 16 +
                                   ((row >> 5) & 3) * 4 + (blk16 & 3);
                xsc[off] = scode;
            }
        }
    }
}

__global__ void __launch_bounds__(256) rot_in_quant_nvfp4_kernel(const void* __restrict__ x, int x_dtype,
                                                                 const half* __restrict__ suh,
                                                                 uint8_t* __restrict__ xd, uint8_t* __restrict__ xsc,
                                                                 float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[8];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (x_dtype == BF16)
        rot_in_quant_nvfp4_body<BF16>(x, suh, xd, xsc, rs, rowbuf, sh, K, row, w, lane);
    else if (x_dtype == F32)
        rot_in_quant_nvfp4_body<F32>(x, suh, xd, xsc, rs, rowbuf, sh, K, row, w, lane);
    else
        rot_in_quant_nvfp4_body<F16>(x, suh, xd, xsc, rs, rowbuf, sh, K, row, w, lane);
}

// Zero-rowbuf form of rot_in_quant_nvfp4_kernel (REXL3_EXL3_ROTIN_NOSMEM, default OFF; =1 opts in, default keeps
// the shared-memory form): the rotated, fp16-rounded values stay in registers -- four 32-bit words a lane per 128-element block, the
// exact bytes the legacy kernel stages in `rowbuf` -- instead of a K * 2-byte shared row buffer, so the 16 KiB
// dynamic shared allocation, its STS/LDS round trip and the MaxShared carveout that capped occupancy all disappear.
// A CTA covers 2 * NWARPS Hadamard blocks per iteration (8 warps / 16 blocks for nb <= 32, 16 warps / 32 blocks
// above that), so the per-lane register array is ceil(nb / (2 * NWARPS)) uint4: 4 registers for K <= 2048, 8 for
// K <= 4096, 12 at K = 12288 and at most 6 uint4 = 24 registers at K = kQuantMaxK. `ITERS` and `NWARPS` are template arguments, so
// every rv[it] index is a compile-time constant after unrolling and the array stays in registers (STACK: 0), while
// the narrow-K CTA stays at 256 threads (the legacy kernel's geometry) for full occupancy. Lane ownership
// (half-warp, 8 values a lane), butterfly order, fp16 rounding, row max, inv_norm and output addressing are the
// legacy body's: every byte of xd, xsc and rs is identical. Only the cross-warp row-max exchange uses shared memory
// (64 bytes), replacing 16,416 bytes.
template <int DTYPE, int ITERS, int NWARPS>
__device__ __forceinline__ void rot_in_quant_nvfp4_nosmem_body(const void* __restrict__ x,
                                                               const half* __restrict__ suh, uint8_t* __restrict__ xd,
                                                               uint8_t* __restrict__ xsc, float* __restrict__ rs,
                                                               float* sh, int K, int row, int w, int lane) {
    const int l16 = lane & 15, hh = lane >> 4;
    const size_t base = (size_t)row * K;
    const int nb = K >> 7;                 // 128-element blocks in a row
    float mx = 0.f;
    uint4 rv[ITERS];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) rv[it] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b0 = it * (2 * NWARPS);
        if (b0 + 2 * w < nb) {             // warp-uniform, keeps the full-warp shuffles converged
            const int blk = b0 + 2 * w + hh;
            const bool valid = blk < nb;
            const int k = blk * 128 + 8 * l16;
            float v[8], s[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = 0.f; s[j] = 0.f; }
            if (valid) {
                load8_suh(suh, (size_t)k, s);
                load8_x<DTYPE>(x, base + (size_t)k, v);
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] *= s[j];
            }
            fwht128_halfwarp8(v, l16);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= HAD_SCALE;
            const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
            const half2 c = __floats2half2_rn(v[4], v[5]), d = __floats2half2_rn(v[6], v[7]);
            uint4 u;
            u.x = *reinterpret_cast<const uint32_t*>(&a);
            u.y = *reinterpret_cast<const uint32_t*>(&b);
            u.z = *reinterpret_cast<const uint32_t*>(&c);
            u.w = *reinterpret_cast<const uint32_t*>(&d);
            rv[it] = u;
            if (valid) {
                const float2 fa = __half22float2(a), fb = __half22float2(b);
                const float2 fc = __half22float2(c), fd = __half22float2(d);
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(fc.x), fabsf(fc.y)), fmaxf(fabsf(fd.x), fabsf(fd.y))));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    float srow = sh[0];
#pragma unroll
    for (int i = 1; i < NWARPS; ++i) srow = fmaxf(srow, sh[i]);
    if (threadIdx.x == 0) rs[row] = srow;
    const float inv_norm = (srow > 0.f) ? (448.f / srow) : 0.f;
    uint8_t* xrow = xd + (size_t)row * (K / 2);
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b0 = it * (2 * NWARPS);
        if (b0 + 2 * w >= nb) continue;    // warp-uniform, same guard as pass 1
        const int blk = b0 + 2 * w + hh;
        const bool valid = blk < nb;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
        if (valid) {
            const uint4 u = rv[it];
            const half2* h2 = reinterpret_cast<const half2*>(&u);
            const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]), d = __half22float2(h2[3]);
            v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
            v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (valid) {
            const uint8_t scode = nvfp4_scale_bits(amax, inv_norm);
            const float sd = nvfp4_scale_value(scode);
            const float qmul = (sd > 0.f) ? (inv_norm / sd) : 0.f;
            const uint8_t p0 = nvfp4_pack2(v[0] * qmul, v[1] * qmul);
            const uint8_t p1 = nvfp4_pack2(v[2] * qmul, v[3] * qmul);
            const uint8_t p2 = nvfp4_pack2(v[4] * qmul, v[5] * qmul);
            const uint8_t p3 = nvfp4_pack2(v[6] * qmul, v[7] * qmul);
            const uint32_t pk = (uint32_t)p0 | ((uint32_t)p1 << 8) | ((uint32_t)p2 << 16) | ((uint32_t)p3 << 24);
            *reinterpret_cast<uint32_t*>(xrow + (size_t)blk * 64 + 4 * l16) = pk;
            if ((l16 & 1) == 0) {
                const int blk16 = blk * 8 + (l16 >> 1);
                const int nct = K / 64;
                const size_t off = ((size_t)(row >> 7) * nct + (blk16 >> 2)) * 512 + (row & 31) * 16 +
                                   ((row >> 5) & 3) * 4 + (blk16 & 3);
                xsc[off] = scode;
            }
        }
    }
}

template <int ITERS, int NWARPS>
__global__ void __launch_bounds__(512) rot_in_quant_nvfp4_nosmem_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ suh, uint8_t* __restrict__ xd,
    uint8_t* __restrict__ xsc, float* __restrict__ rs, int K) {
    __shared__ float sh[16];
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (x_dtype == BF16)
        rot_in_quant_nvfp4_nosmem_body<BF16, ITERS, NWARPS>(x, suh, xd, xsc, rs, sh, K, row, w, lane);
    else if (x_dtype == F32)
        rot_in_quant_nvfp4_nosmem_body<F32, ITERS, NWARPS>(x, suh, xd, xsc, rs, sh, K, row, w, lane);
    else
        rot_in_quant_nvfp4_nosmem_body<F16, ITERS, NWARPS>(x, suh, xd, xsc, rs, sh, K, row, w, lane);
}

// Raw-output input quantizer for gb_exl3_linear_fp8_raw_out: the same rotated fp16-rounded values as
// rot_in_quant_nvfp4_kernel, quantized at inv_norm = 1 so each 16-element block's own UE4M3 scale carries its
// max / 6. The GEMM then produces the dequantized rotated product W @ rot_in(x) directly (no per-row rs[row] and no
// wscale / 448 factor to fold back in), which is exactly the scale convention rot_out_wide_kernel sees from the fp16
// decode arm: had128(y_raw) * HAD_SCALE * svh is the full EXL3 layer output. No row-max reduction and no shared
// memory. Every block's scale is the old path's scale times srow / 448 (a constant per row), so the E2M1 codes are
// the old ones up to blocks whose max is below E4M3's subnormal floor (~0.012, negligible against the row's O(1)
// values). Same 8-values-a-lane half-warp vectorization as rot_in_quant_nvfp4_kernel: one 128-bit load of x and of
// suh per 256 elements, half-warp bit-order FWHT (bit-exact to fwht128), one 32-bit packed store and xor-1 amax.
template <int DTYPE>
__device__ __forceinline__ void rot_in_quant_nvfp4_raw_body(const void* __restrict__ x, const half* __restrict__ suh,
                                                            uint8_t* __restrict__ xd, uint8_t* __restrict__ xsc,
                                                            int K, int row, int w, int lane) {
    const int l16 = lane & 15, hh = lane >> 4;
    const size_t base = (size_t)row * K;
    const int nb = K >> 7;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int blk = b0 + 2 * w + hh;
        const bool valid = blk < nb;
        const int k = blk * 128 + 8 * l16;
        float v[8], s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = 0.f; s[j] = 0.f; }
        if (valid) {
            load8_suh(suh, (size_t)k, s);
            load8_x<DTYPE>(x, base + (size_t)k, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= s[j];
        }
        fwht128_halfwarp8(v, l16);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= HAD_SCALE;
        const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        const half2 c = __floats2half2_rn(v[4], v[5]), d = __floats2half2_rn(v[6], v[7]);
        const float2 fa = __half22float2(a), fb = __half22float2(b);
        const float2 fc = __half22float2(c), fd = __half22float2(d);
        const float v0 = fa.x, v1 = fa.y, v2 = fb.x, v3 = fb.y;
        const float v4 = fc.x, v5 = fc.y, v6 = fd.x, v7 = fd.y;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (valid) {
            const uint8_t scode = nvfp4_scale_bits(amax, 1.f);
            const float sd = nvfp4_scale_value(scode);
            const float qmul = (sd > 0.f) ? (1.f / sd) : 0.f;
            const uint8_t p0 = nvfp4_pack2(v0 * qmul, v1 * qmul);
            const uint8_t p1 = nvfp4_pack2(v2 * qmul, v3 * qmul);
            const uint8_t p2 = nvfp4_pack2(v4 * qmul, v5 * qmul);
            const uint8_t p3 = nvfp4_pack2(v6 * qmul, v7 * qmul);
            const uint32_t pk = (uint32_t)p0 | ((uint32_t)p1 << 8) | ((uint32_t)p2 << 16) | ((uint32_t)p3 << 24);
            *reinterpret_cast<uint32_t*>(xd + base / 2 + (size_t)blk * 64 + 4 * l16) = pk;
            if ((l16 & 1) == 0) {
                const int blk16 = blk * 8 + (l16 >> 1);
                const int nct = K / 64;
                const size_t off = ((size_t)(row >> 7) * nct + (blk16 >> 2)) * 512 + (row & 31) * 16 +
                                   ((row >> 5) & 3) * 4 + (blk16 & 3);
                xsc[off] = scode;
            }
        }
    }
}

__global__ void __launch_bounds__(256) rot_in_quant_nvfp4_raw_kernel(const void* __restrict__ x, int x_dtype,
                                                                     const half* __restrict__ suh,
                                                                     uint8_t* __restrict__ xd, uint8_t* __restrict__ xsc,
                                                                     int K) {
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (x_dtype == BF16)
        rot_in_quant_nvfp4_raw_body<BF16>(x, suh, xd, xsc, K, row, w, lane);
    else if (x_dtype == F32)
        rot_in_quant_nvfp4_raw_body<F32>(x, suh, xd, xsc, K, row, w, lane);
    else
        rot_in_quant_nvfp4_raw_body<F16>(x, suh, xd, xsc, K, row, w, lane);
}
#endif  // GB_EXL3_NVFP4

// One FP8 GEMM problem: c [n, m] = W_q [n, k] E4M3 @ xq [k, m] E4M3, stored as CUDA_R_32F or CUDA_R_16BF (the FP8 arm's
// `c` is bf16: cublasLt still accumulates in fp32 and rounds the stored element once, and bf16 has fp32's exponent range,
// so the epilogue reads the same values out of half the bytes). The algorithm is cached per (device, padded m, k, n,
// c_dtype) in a 64-entry ring, so a prefill's 61 layers of one chunk shape ask for it once and a wide shape sweep evicts
// the oldest entry instead of dropping a new one (or returning a wrong shape).
// Every entry runs on ONE lazily allocated 32 MiB workspace buffer owned by the cache (never per-entry cudaMalloc /
// cudaFree on ring eviction, whose allocator stalls showed up as ~160 ms of GPU idle gaps between unpack and nvjet).
//
// Algorithm choice: cublasLt's heuristic ordering is only an estimate, and on sm_121 it puts a slower candidate first
// (picking res[0] blindly regressed qkv_proj 2,615 us -> 4,471 us vs the smallest-workspace candidate). On the first
// touch of a shape, when NOT inside CUDA graph capture and REXL3_LTFP8_AUTOTUNE=1 (default OFF, opt-in), the top
// min(nret, 8) heuristic candidates whose workspace fits the shared buffer are timed on the caller's stream with
// cudaEventRecord (1 warmup + 2 timed launches each, beta = 0 so every launch cleanly overwrites `c`) and the fastest
// is cached; the output `c` written by run_fp8_gemm afterwards is thus always the chosen algorithm's own result.
// Fallback (capturing, REXL3_LTFP8_AUTOTUNE unset/0, or every candidate failed): the smallest-workspace candidate — the
// Wave-5 choice, never blind res[0]. REXL3_LTFP8_DEBUG=1 logs the winning algo / us / ws per shape.
struct LtFp8 {
    static constexpr int kEntries = 64;
    static constexpr size_t kWsBytes = 32u << 20;
    static constexpr int kMaxCand = 8;
    struct Entry {
        int dev = -1, m = 0, k = 0, n = 0, c_bf16 = 0;
        cublasLtMatmulAlgo_t algo;
        size_t ws = 0;
    };
    Entry e[kEntries];
    int used = 0;
    int next_evict = 0;
    int wsp_dev = -1;
    void* wsp = nullptr;
    ~LtFp8() {
        if (!wsp || !cuda_runtime_alive()) return;
        cudaFree(wsp);
        wsp = nullptr;
    }
    static bool autotune_on() {
        static const int v = [] {
            const char* s = getenv("REXL3_LTFP8_AUTOTUNE");
            return (s != nullptr && s[0] == '1' && s[1] == '\0') ? 1 : 0;
        }();
        return v != 0;
    }
    static bool debug_on() {
        static const int v = [] {
            const char* s = getenv("REXL3_LTFP8_DEBUG");
            return (s != nullptr && s[0] != '\0' && s[0] != '0') ? 1 : 0;
        }();
        return v != 0;
    }
    // The single shared workspace of this cache, allocated once for `dev` and reused by every entry.
    bool ensure_ws(int dev) {
        if (wsp && wsp_dev == dev) return true;
        if (wsp) {
            if (cuda_runtime_alive()) cudaFree(wsp);
            wsp = nullptr;
            wsp_dev = -1;
        }
        if (cudaMalloc(&wsp, kWsBytes) != cudaSuccess) {
            wsp = nullptr;
            return false;
        }
        wsp_dev = dev;
        return true;
    }
    const Entry* get(cublasLtHandle_t lt, const void* w, const void* xq, void* cptr, int m, int k, int n, int c_bf16,
                     cudaStream_t st) {
        int dev = 0;
        cudaGetDevice(&dev);
        for (int i = 0; i < used; ++i)
            if (e[i].dev == dev && e[i].m == m && e[i].k == k && e[i].n == n && e[i].c_bf16 == c_bf16) return &e[i];
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        const cublasOperation_t no = CUBLAS_OP_N;
        Entry out;
        do {
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS)
                break;
            if (cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, n, k, n) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&c, c_bf16 ? CUDA_R_16BF : CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS)
                break;
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
            const size_t want = kWsBytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &want, sizeof(want));
            cublasLtMatmulHeuristicResult_t res[kMaxCand];
            int nret = 0;
            const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, kMaxCand, res, &nret);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || nret < 1) break;
            const int ncand = nret > kMaxCand ? kMaxCand : nret;
            // Wave-5 fallback: smallest-workspace candidate that fits the shared buffer.
            int best = -1;
            int nfit = 0;
            size_t need_ws = 0;
            for (int i = 0; i < ncand; ++i) {
                if (res[i].workspaceSize > kWsBytes) continue;
                ++nfit;
                if (best < 0 || res[i].workspaceSize < res[best].workspaceSize) best = i;
                if (res[i].workspaceSize > need_ws) need_ws = res[i].workspaceSize;
            }
            if (best < 0) break;
            if (need_ws && !ensure_ws(dev)) break;
            bool tuned = false;
            float best_us = 0.f;
            int best_i = best;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            // Treat a failed capture query as capturing (skip autotune): never create events or launch while a graph
            // might be recording.
            const bool capturing =
                st != nullptr && !(cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone);
            if (autotune_on() && !capturing && cptr != nullptr && nfit > 1) {
                const float one = 1.f, zero = 0.f;
                cudaEvent_t ev[kMaxCand][2][2];
                bool okc[kMaxCand];
                int live = 0;
                for (int i = 0; i < ncand; ++i) {
                    okc[i] = res[i].workspaceSize <= kWsBytes;
                    for (int r = 0; r < 2; ++r) {
                        ev[i][r][0] = nullptr;
                        ev[i][r][1] = nullptr;
                        if (okc[i] && (cudaEventCreate(&ev[i][r][0]) != cudaSuccess ||
                                       cudaEventCreate(&ev[i][r][1]) != cudaSuccess))
                            okc[i] = false;
                    }
                    if (okc[i]) ++live;
                }
                auto launch_cand = [&](int i) -> bool {
                    void* cw = res[i].workspaceSize ? wsp : nullptr;
                    return cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, cptr, c, cptr, c, &res[i].algo, cw,
                                          res[i].workspaceSize, st) == CUBLAS_STATUS_SUCCESS;
                };
                // 1 warmup launch per candidate, then 2 stream-ordered timed launches (events enqueue back to back,
                // one host sync at the end reads every pair).
                if (live > 0) {
                    for (int i = 0; i < ncand; ++i)
                        if (okc[i] && !launch_cand(i)) okc[i] = false;
                    for (int r = 0; r < 2; ++r)
                        for (int i = 0; i < ncand; ++i) {
                            if (!okc[i]) continue;
                            if (cudaEventRecord(ev[i][r][0], st) != cudaSuccess || !launch_cand(i) ||
                                cudaEventRecord(ev[i][r][1], st) != cudaSuccess)
                                okc[i] = false;
                        }
                    cudaEvent_t last = nullptr;
                    for (int r = 0; r < 2; ++r)
                        for (int i = 0; i < ncand; ++i)
                            if (okc[i] && ev[i][r][1]) last = ev[i][r][1];
                    if (last != nullptr && cudaEventSynchronize(last) == cudaSuccess) {
                        float best_ms = 1e30f;
                        for (int i = 0; i < ncand; ++i) {
                            if (!okc[i]) continue;
                            float min_ms = 1e30f;
                            bool good = true;
                            for (int r = 0; r < 2; ++r) {
                                float ms = 0.f;
                                if (cudaEventElapsedTime(&ms, ev[i][r][0], ev[i][r][1]) != cudaSuccess) {
                                    good = false;
                                    break;
                                }
                                if (ms < min_ms) min_ms = ms;
                            }
                            if (good && min_ms < best_ms) {
                                best_ms = min_ms;
                                best_i = i;
                                tuned = true;
                            }
                        }
                        if (tuned) best_us = best_ms * 1000.f;
                    }
                }
                for (int i = 0; i < ncand; ++i)
                    for (int r = 0; r < 2; ++r) {
                        if (ev[i][r][0]) cudaEventDestroy(ev[i][r][0]);
                        if (ev[i][r][1]) cudaEventDestroy(ev[i][r][1]);
                    }
            }
            best = best_i;
            out.algo = res[best].algo;
            out.ws = res[best].workspaceSize;
            if (out.ws && !ensure_ws(dev)) break;
            out.dev = dev;
            out.m = m;
            out.k = k;
            out.n = n;
            out.c_bf16 = c_bf16;
            if (debug_on())
                fprintf(stderr, "[ltfp8] m=%d n=%d k=%d c_bf16=%d cand=%d%s algo=%d ws=%zu us=%.1f\n", m, n, k, c_bf16,
                        best, tuned ? " tuned" : " fallback", best, out.ws, (double)best_us);
        } while (false);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (out.m != m) return nullptr;
        if (used < kEntries) {
            int slot = used++;
            e[slot] = out;
            return &e[slot];
        }
        int slot = next_evict;
        next_evict = (next_evict + 1) % kEntries;
        e[slot] = out;
        return &e[slot];
    }
};

int run_fp8_gemm(const void* w, const void* xq, void* c, int m, int k, int n, int c_bf16, cudaStream_t st) {
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    static thread_local LtFp8 cache;
    const LtFp8::Entry* e = cache.get(lt, w, xq, c, m, k, n, c_bf16, st);
    if (!e) return (int)cudaErrorNotSupported;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
    int rc = 0;
    const cublasOperation_t no = CUBLAS_OP_N;
    void* wsp = e->ws ? cache.wsp : nullptr;
    do {
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) { rc = (int)cudaErrorUnknown; break; }
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS) {
            rc = (int)cudaErrorUnknown;
            break;
        }
        if (cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, n, k, n) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&cl, c_bf16 ? CUDA_R_16BF : CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS) {
            rc = (int)cudaErrorUnknown;
            break;
        }
        const float one = 1.f, zero = 0.f;
        if (cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, c, cl, c, cl, &e->algo, wsp, e->ws, st) != CUBLAS_STATUS_SUCCESS)
            rc = (int)cudaErrorNotSupported;
    } while (false);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (cl) cublasLtMatrixLayoutDestroy(cl);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return rc;
}

// Whether cublasLt here takes an E4M3 x E4M3 -> bf16 GEMM (CUBLAS_COMPUTE_32F, so the accumulation stays fp32 and only the
// stored element is rounded). Probed once per device with a 128 x 256 problem, the same way `gb_exl3_prefill_fp8_ok`
// probes the fp32 form; a device that refuses keeps the fp32 `c` and the larger scratch.
bool fp8_c_bf16() {
    static std::atomic<int> cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cublasLtHandle_t lt = lt_handle();
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res[2];
        const cublasOperation_t no = CUBLAS_OP_N;
        int nret = 0;
        bool ok = false;
        if (lt && cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, 128, 128, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, 128, 256, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&cl, CUDA_R_16BF, 128, 256, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, cl, cl, pref, 2, res, &nret) == CUBLAS_STATUS_SUCCESS && nret > 0)
            ok = true;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (cl) cublasLtMatrixLayoutDestroy(cl);
        if (desc) cublasLtMatmulDescDestroy(desc);
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

// The FP8 arm's `c` is CUDA_R_16BF when this device's cublasLt takes the E4M3 x E4M3 -> bf16 form (probed once per
// device, see `fp8_c_bf16`): 2 bytes an element instead of 4. Every other arm keeps fp32.
size_t fp8_c_bytes(int m, int n) {
    return align256((size_t)m * n * (fp8_c_bf16() ? 2 : 4));
}

// cuBLASLt's E4M3 heuristics pick a different kernel below ~128 rows, so a row's bits would depend on the call's row
// count (row invariance is what lets Tiled prefill chunk a prompt arbitrarily). Padding every problem to at least 256
// rows — rounded up to a multiple of 16 — keeps every call in one kernel family: rows below `m` are zero in `xq` and
// the epilogue writes only rows below `m`.
int fp8_m_pad(int m) {
    int p = (m + 15) & ~15;
    return p < 256 ? 256 : p;
}

// [xh: m*k fp16][W_q8: k*n E4M3][xq: m_pad*k E4M3][c: m_pad*n bf16 (fp32 if the device refuses)][rs: m fp32], each 256-aligned.
size_t fp8_scratch_bytes(int m, int k, int n) {
    const size_t mp = (size_t)fp8_m_pad(m);
    return align256((size_t)m * k * 2) + align256((size_t)k * n) + align256(mp * k) + fp8_c_bytes((int)mp, n) +
           align256((size_t)m * 4);
}

#if GB_EXL3_NVFP4
// --- opt-in NVFP4 prefill dispatch (REXL3_EXL3_PREFILL_NVFP4=1) ----------------------------------------------------
//
// The NVFP4 weights and activations fit inside the E4M3 arm's existing scratch sections, with no extra allocation:
//   W region (k*n bytes): packed E2M1 data [n, k/2] = n*k/2 bytes + 128x4-swizzled UE4M3 scales [n, k/16] = n*k/16
//                         bytes (9/16 of the E4M3 weight plane's k*n bytes).
//   X region (m_pad*k bytes): packed E2M1 data [m128, k/2] + swizzled scales [m128, k/16] = 9/16 * m128*k, where
//                         m128 = round_up(m_pad, 128) (the scale layout's row tile). For m_pad >= 256 this is always
//                         below m_pad*k, so the 128-row scale padding stays in the E4M3 scratch section.
// The `c` plane is bf16 (same as the E4M3 arm) and the epilogue is the existing rotate_out with rs[row] * wscale/448,
// because both quantizers normalize to the same 448 / max-abs frame as E4M3.

bool nvfp4_prefill_requested() {
    static const int v = [] {
        const char* s = getenv("REXL3_EXL3_PREFILL_NVFP4");
        if (s != nullptr && s[0] == '1' && s[1] == '\0') return 1;
        if (s != nullptr && s[0] == '0' && s[1] == '\0') return 0;
        // Default OFF: strictly opt-in via REXL3_EXL3_PREFILL_NVFP4=1 so every other model family that rides this
        // shared exl3_linear.cu (Qwen4, LFM3, DeepSeek-V4, Hy4) keeps its bit-exact E4M3 prefill on Blackwell
        // (sm_120 / sm_121). `nvfp4_prefill_use` additionally requires nvfp4_lt_ok() (sm_100+ and a cuBLASLt that
        // accepts the layout), so older devices keep the E4M3 arm untouched either way.
        return 0;
    }();
    return v != 0;
}

// Zero-rowbuf rot_in_quant_nvfp4 path (REXL3_EXL3_ROTIN_NOSMEM): default OFF (=1 opts in); the shared-memory row
// staging kernel is the default because the live ab25 prefill A/B measured the rowbuf path winning
// (1,331.6 tok/s vs 1,321.5 tok/s for the zero-rowbuf form). Read once per process like nvfp4_prefill_requested.
bool rotin_nosmem_on() {
    static const int v = [] {
        const char* s = getenv("REXL3_EXL3_ROTIN_NOSMEM");
        if (s != nullptr && s[0] == '1' && s[1] == '\0') return 1;
        return 0;
    }();
    return v != 0;
}

// Four-tile prefetch + cooperative trellis load form of unpack_nvfp4_kernel (REXL3_EXL3_UNPACK4_FAST): default OFF
// (=1 opts in); the double-buffered kernel is the default because the live ab25 prefill A/B measured it winning
// (1,331.6 tok/s vs 1,321.5 tok/s for UNPACK4_FAST = 1).
bool unpack4_fast_on() {
    static const int v = [] {
        const char* s = getenv("REXL3_EXL3_UNPACK4_FAST");
        if (s != nullptr && s[0] == '1' && s[1] == '\0') return 1;
        return 0;
    }();
    return v != 0;
}

// One cublasLt NVFP4 problem in the EXL3 weight/input orientation:
//   C [n, m] (bf16, ld n, row-major [m, n]) = A [n, k] (packed E2M1, k contiguous in memory) @ B [k, m] (packed E2M1,
//   k contiguous, row-major [m, k/2]); op(A) = ATT, op(B) = N, block-16 UE4M3 scales in the 128x4 swizzled layout.
// A's physical layout is (k rows, n cols, ld=k) so its memory is [n][k/2] with k contiguous; B's is (k rows, m cols,
// ld=k) = [m][k/2] with k contiguous. Scale tensors are indexed [n, k/16] (A) and [m, k/16] (B).
bool lt_nvfp4_desc_layouts(cublasLtMatmulDesc_t& desc, cublasLtMatrixLayout_t& a, cublasLtMatrixLayout_t& b,
                           cublasLtMatrixLayout_t& c, int m, int k, int n, const void* wsc, const void* xsc) {
    desc = nullptr;
    a = b = c = nullptr;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wsc, sizeof(wsc)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xsc, sizeof(xsc)) !=
            CUBLAS_STATUS_SUCCESS)
        return false;
    if (cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS)
        return false;
    return true;
}

// Algorithm cache for the NVFP4 GEMM, the same shape as LtFp8: per (device, padded m, k, n), a 64-entry ring, one
// shared lazily allocated 32 MiB workspace, heuristic candidates timed on first touch when not capturing
// (REXL3_NVFP4_AUTOTUNE=1, default OFF / opt-in) and the smallest-workspace candidate as the fallback. REXL3_NVFP4_DEBUG=1
// logs the pick. (cublasLt heuristic ordering is only an estimate on sm_121, see LtFp8.)
struct LtNvfp4 {
    static constexpr int kEntries = 64;
    static constexpr size_t kWsBytes = 32u << 20;
    static constexpr int kMaxCand = 8;
    struct Entry {
        int dev = -1, m = 0, k = 0, n = 0;
        cublasLtMatmulAlgo_t algo;
        size_t ws = 0;
    };
    Entry e[kEntries];
    int used = 0;
    int next_evict = 0;
    int wsp_dev = -1;
    void* wsp = nullptr;
    ~LtNvfp4() {
        if (!wsp || !cuda_runtime_alive()) return;
        cudaFree(wsp);
        wsp = nullptr;
    }
    static bool autotune_on() {
        static const int v = [] {
            const char* s = getenv("REXL3_NVFP4_AUTOTUNE");
            return (s != nullptr && s[0] == '1' && s[1] == '\0') ? 1 : 0;
        }();
        return v != 0;
    }
    static bool debug_on() {
        static const int v = [] {
            const char* s = getenv("REXL3_NVFP4_DEBUG");
            return (s != nullptr && s[0] != '\0' && s[0] != '0') ? 1 : 0;
        }();
        return v != 0;
    }
    bool ensure_ws(int dev) {
        if (wsp && wsp_dev == dev) return true;
        if (wsp) {
            if (cuda_runtime_alive()) cudaFree(wsp);
            wsp = nullptr;
            wsp_dev = -1;
        }
        if (cudaMalloc(&wsp, kWsBytes) != cudaSuccess) {
            wsp = nullptr;
            return false;
        }
        wsp_dev = dev;
        return true;
    }
    const Entry* get(cublasLtHandle_t lt, const void* w, const void* xq, void* cptr, const void* wsc, const void* xsc,
                     int m, int k, int n, cudaStream_t st) {
        int dev = 0;
        cudaGetDevice(&dev);
        for (int i = 0; i < used; ++i)
            if (e[i].dev == dev && e[i].m == m && e[i].k == k && e[i].n == n) return &e[i];
        Entry out;
        do {
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulHeuristicResult_t res[kMaxCand];
            int nret = 0;
            const bool made = lt_nvfp4_desc_layouts(desc, a, b, c, m, k, n, wsc, xsc);
            if (!made) {
                if (a) cublasLtMatrixLayoutDestroy(a);
                if (b) cublasLtMatrixLayoutDestroy(b);
                if (c) cublasLtMatrixLayoutDestroy(c);
                if (desc) cublasLtMatmulDescDestroy(desc);
                break;
            }
            bool placed = false;
            do {
                if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
                const size_t want = kWsBytes;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &want, sizeof(want));
                const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, kMaxCand, res, &nret);
                if (hs != CUBLAS_STATUS_SUCCESS || nret < 1) break;
                const int ncand = nret > kMaxCand ? kMaxCand : nret;
                int best = -1;
                int nfit = 0;
                size_t need_ws = 0;
                for (int i = 0; i < ncand; ++i) {
                    if (res[i].workspaceSize > kWsBytes) continue;
                    ++nfit;
                    if (best < 0 || res[i].workspaceSize < res[best].workspaceSize) best = i;
                    if (res[i].workspaceSize > need_ws) need_ws = res[i].workspaceSize;
                }
                if (best < 0) break;
                if (need_ws && !ensure_ws(dev)) break;
                bool tuned = false;
                float best_us = 0.f;
                int best_i = best;
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                const bool capturing =
                    st != nullptr && !(cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone);
                if (autotune_on() && !capturing && cptr != nullptr && nfit > 1) {
                    const float one = 1.f, zero = 0.f;
                    cudaEvent_t ev[kMaxCand][2][2];
                    bool okc[kMaxCand];
                    int live = 0;
                    for (int i = 0; i < ncand; ++i) {
                        okc[i] = res[i].workspaceSize <= kWsBytes;
                        for (int r = 0; r < 2; ++r) {
                            ev[i][r][0] = nullptr;
                            ev[i][r][1] = nullptr;
                            if (okc[i] && (cudaEventCreate(&ev[i][r][0]) != cudaSuccess ||
                                           cudaEventCreate(&ev[i][r][1]) != cudaSuccess))
                                okc[i] = false;
                        }
                        if (okc[i]) ++live;
                    }
                    auto launch_cand = [&](int i) -> bool {
                        void* cw = res[i].workspaceSize ? wsp : nullptr;
                        return cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, cptr, c, cptr, c, &res[i].algo, cw,
                                              res[i].workspaceSize, st) == CUBLAS_STATUS_SUCCESS;
                    };
                    if (live > 0) {
                        for (int i = 0; i < ncand; ++i)
                            if (okc[i] && !launch_cand(i)) okc[i] = false;
                        for (int r = 0; r < 2; ++r)
                            for (int i = 0; i < ncand; ++i) {
                                if (!okc[i]) continue;
                                if (cudaEventRecord(ev[i][r][0], st) != cudaSuccess || !launch_cand(i) ||
                                    cudaEventRecord(ev[i][r][1], st) != cudaSuccess)
                                    okc[i] = false;
                            }
                        cudaEvent_t last = nullptr;
                        for (int r = 0; r < 2; ++r)
                            for (int i = 0; i < ncand; ++i)
                                if (okc[i] && ev[i][r][1]) last = ev[i][r][1];
                        if (last != nullptr && cudaEventSynchronize(last) == cudaSuccess) {
                            float best_ms = 1e30f;
                            for (int i = 0; i < ncand; ++i) {
                                if (!okc[i]) continue;
                                float min_ms = 1e30f;
                                bool good = true;
                                for (int r = 0; r < 2; ++r) {
                                    float ms = 0.f;
                                    if (cudaEventElapsedTime(&ms, ev[i][r][0], ev[i][r][1]) != cudaSuccess) {
                                        good = false;
                                        break;
                                    }
                                    if (ms < min_ms) min_ms = ms;
                                }
                                if (good && min_ms < best_ms) {
                                    best_ms = min_ms;
                                    best_i = i;
                                    tuned = true;
                                }
                            }
                            if (tuned) best_us = best_ms * 1000.f;
                        }
                    }
                    for (int i = 0; i < ncand; ++i)
                        for (int r = 0; r < 2; ++r) {
                            if (ev[i][r][0]) cudaEventDestroy(ev[i][r][0]);
                            if (ev[i][r][1]) cudaEventDestroy(ev[i][r][1]);
                        }
                }
                best = best_i;
                out.algo = res[best].algo;
                out.ws = res[best].workspaceSize;
                if (out.ws && !ensure_ws(dev)) break;
                out.dev = dev;
                out.m = m;
                out.k = k;
                out.n = n;
                if (debug_on())
                    fprintf(stderr, "[ltnvfp4] m=%d n=%d k=%d cand=%d%s algo=%d ws=%zu us=%.1f\n", m, n, k, best,
                            tuned ? " tuned" : " fallback", best, out.ws, (double)best_us);
                placed = true;
            } while (false);
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (a) cublasLtMatrixLayoutDestroy(a);
            if (b) cublasLtMatrixLayoutDestroy(b);
            if (c) cublasLtMatrixLayoutDestroy(c);
            if (desc) cublasLtMatmulDescDestroy(desc);
            if (!placed) return nullptr;
        } while (false);
        if (out.m != m) return nullptr;
        if (used < kEntries) {
            int slot = used++;
            e[slot] = out;
            return &e[slot];
        }
        int slot = next_evict;
        next_evict = (next_evict + 1) % kEntries;
        e[slot] = out;
        return &e[slot];
    }
};

int run_nvfp4_gemm(const void* w, const void* xq, void* c, const void* wsc, const void* xsc, int m, int k, int n,
                   cudaStream_t st) {
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    static thread_local LtNvfp4 cache;
    const LtNvfp4::Entry* e = cache.get(lt, w, xq, c, wsc, xsc, m, k, n, st);
    if (!e) return (int)cudaErrorNotSupported;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
    int rc = 0;
    if (!lt_nvfp4_desc_layouts(desc, a, b, cl, m, k, n, wsc, xsc))
        rc = (int)cudaErrorUnknown;
    else {
        const float one = 1.f, zero = 0.f;
        void* wsp = e->ws ? cache.wsp : nullptr;
        if (cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, c, cl, c, cl, &e->algo, wsp, e->ws, st) !=
            CUBLAS_STATUS_SUCCESS)
            rc = (int)cudaErrorNotSupported;
    }
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (cl) cublasLtMatrixLayoutDestroy(cl);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return rc;
}

// Trellis -> NVFP4 weight planes; grid = (N / 64, K / 64), 128 threads.
int dispatch_unpack_nvfp4_k2(int k2, int cb, const uint32_t* T, uint8_t* Wd, uint8_t* Wsc, int k, int n, float inv,
                             cudaStream_t st) {
    const dim3 grid((unsigned)(n / 64), (unsigned)(k / 64));
    const int tw = 4 * k2;
    const int64_t stride_k = (int64_t)(n / 16) * tw;
    const int64_t stride_nb = 8LL * tw;
    const bool fast = unpack4_fast_on();
#define GB_NV4(K2_, CB_)                                                                                       \
    if (k2 == K2_ && cb == CB_) {                                                                              \
        if (fast)                                                                                              \
            unpack_nvfp4_fast_kernel<K2_, CB_><<<grid, 128, 0, st>>>(T, Wd, Wsc, k, stride_k, stride_nb, inv); \
        else                                                                                                   \
            unpack_nvfp4_kernel<K2_, CB_><<<grid, 128, 0, st>>>(T, Wd, Wsc, k, stride_k, stride_nb, inv);      \
        return GB_CHECK_LAUNCH();                                                                              \
    }
    GB_EXL3_FOR_ALL(GB_NV4)
#undef GB_NV4
    return (int)cudaErrorInvalidValue;
}
#endif  // GB_EXL3_NVFP4

// Device-level capability probe: sm_100+, cuBLASLt accepting CUDA_R_4F_E2M1 with VEC16_UE4M3 scales. Cached per
// device; a device that refuses keeps the E4M3 arm.
bool nvfp4_lt_ok() {
#if GB_EXL3_NVFP4
    static std::atomic<int> cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        bool ok = gbx_cuda::compute_capability_major() >= 10;
        cublasLtHandle_t lt = lt_handle();
        void* dummy = nullptr;
        if (ok && lt && cudaMalloc(&dummy, 16384) == cudaSuccess) {
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulHeuristicResult_t res[2];
            int nret = 0;
            if (lt_nvfp4_desc_layouts(desc, a, b, c, 256, 256, 256, dummy, dummy) &&
                cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 2, res, &nret) == CUBLAS_STATUS_SUCCESS &&
                nret > 0)
                ok = true;
            else
                ok = false;
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (a) cublasLtMatrixLayoutDestroy(a);
            if (b) cublasLtMatrixLayoutDestroy(b);
            if (c) cublasLtMatrixLayoutDestroy(c);
            if (desc) cublasLtMatmulDescDestroy(desc);
            cudaFree(dummy);
        } else {
            ok = false;
        }
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
#else
    return false;
#endif
}

// Whether gb_exl3_prefill_pinned_fp8 should take the opt-in NVFP4 arm for this call: the env switch, m >= 512,
// k % 64 == 0, n % 128 == 0, bf16 `c`, a device that takes the format, and both NVFP4 planes fitting the E4M3
// arm's existing weight / input scratch sections with no extra allocation.
bool nvfp4_prefill_use(int m, int k, int n, int m_pad, int c_bf16) {
#if GB_EXL3_NVFP4
    if (!c_bf16 || m < 512 || (k % 64) != 0 || (n % 128) != 0 || !nvfp4_prefill_requested()) return false;
    const int m128 = (m_pad + 127) & ~127;
    const size_t nk = (size_t)n * (size_t)k;
    const size_t mk = (size_t)m128 * (size_t)k;
    if (align256(nk / 2) + nk / 16 > nk) return false;
    if (align256(mk / 2) + mk / 16 > (size_t)m_pad * (size_t)k) return false;
    return nvfp4_lt_ok();
#else
    (void)m;
    (void)k;
    (void)n;
    (void)m_pad;
    (void)c_bf16;
    return false;
#endif
}

// Whether the NVFP4 raw-out prefill arm may run: the NVFP4 switch (REXL3_EXL3_PREFILL_NVFP4=1, default OFF / opt-in)
// and the device probe (sm_100+ with a cuBLASLt that accepts VEC16_UE4M3). False on a build without NVFP4 headers.
bool exl3_prefill_nvfp4_enabled() {
#if GB_EXL3_NVFP4
    return nvfp4_prefill_requested() && nvfp4_lt_ok();
#else
    return false;
#endif
}

}  // namespace

// 1 when this device's cublasLt takes an E4M3 x E4M3 -> fp32 GEMM with a workspace-free algorithm (sm_120 / sm_121 and
// later). Probed once per device; a device that refuses keeps the fp16 pinned path.
GB_EXPORT int gb_exl3_prefill_fp8_ok() {
    static std::atomic<int> cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cublasLtHandle_t lt = lt_handle();
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
        const cublasOperation_t no = CUBLAS_OP_N;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t res[2];
        int nret = 0;
        bool ok = false;
        if (lt && cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, 128, 128, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, 128, 256, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&cl, CUDA_R_32F, 128, 256, 128) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, cl, cl, pref, 2, res, &nret) == CUBLAS_STATUS_SUCCESS && nret > 0)
            ok = true;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (cl) cublasLtMatrixLayoutDestroy(cl);
        if (desc) cublasLtMatmulDescDestroy(desc);
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? 1 : 0;
}

// The E4M3 weight scale gb_exl3_prefill_pinned_fp8 uses for a codebook (codebook codes: 0 3INST, 1 MCG, 2 MUL1). Test hook.
GB_EXPORT float gb_exl3_fp8_weight_scale(int codebook) {
    if (codebook < 0 || codebook > 2) return 1.f;
    return fp8_weight_scale(codebook);
}

// Rows from which the FP8 arm takes over. The measured crossover is below this (the arm is already 1.46x to 1.73x at
// 256 rows on every DSV4.1 shape), but `crates/cuda/tests/exl3_k2_forward_any.rs` pins the pinned path's output at 256
// rows to a 5e-3 elementwise bound against an f64 reference, i.e. to the fp16 path's bits; a real prefill slice is a
// whole chunk (2,048 rows and up), so the boundary sits above the exactness tests and no test's expected bits move.
GB_EXPORT int gb_exl3_prefill_fp8_min_rows() { return 512; }

// Scratch of gb_exl3_prefill_pinned_fp8: [xh: m*k fp16][W_q8: k*n E4M3][xq: m_pad*k E4M3][c: m_pad*n bf16][rs: m fp32],
// each 256-aligned, with `m_pad = fp8_m_pad(m)`. Not always smaller than gb_exl3_prefill_scratch_bytes (xq, the padded
// `c` and `rs` can outweigh the halved weight buffer at large m), so a caller taking this arm sizes for this function.
GB_EXPORT size_t gb_exl3_prefill_fp8_scratch_bytes(int m, int k, int n) {
    if (m < 1 || k <= 0 || n <= 0) return 0;
    return fp8_scratch_bytes(m, k, n);
}

// Whether the FP8 arm's `c` is bf16 on this device (2 bytes an element instead of 4): the scratch layout above, which
// `gb_exl3_prefill_fp8_scratch_bytes` prices, already answers for whichever form the device takes. Test hook.
GB_EXPORT int gb_exl3_prefill_fp8_c_bf16() { return fp8_c_bf16() ? 1 : 0; }

// y [m, n] = EXL3 layer applied to x [m, k] with W_q and the rotated input in E4M3 and the GEMM on cublasLt's FP8 tensor
// cores: rotate_in, quantize the rotated input (per-row scale), unpack the trellis to E4M3 (per-codebook scale), FP8
// GEMM (fp32 accumulate; the problem is padded to `fp8_m_pad(m)` rows with zero xq rows so every call takes one
// cuBLASLt kernel family), rotate_out with the dequantization folded in over rows < m. Row invariant for every m >= 1;
// numerics ~cos 0.9994 / 3.6% relative L2 against the fp16 pinned path (see the section comment). Any k2 (1.0 .. 8.0
// bits, half-integer included).
GB_EXPORT int gb_exl3_prefill_pinned_fp8(const void* x, int x_dtype, const void* trellis, const void* suh,
                                         const void* svh, const void* bias, void* y, int y_dtype, int m, int k, int n,
                                         int k2, int codebook, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        !dtype_ok(y_dtype) || k > kQuantMaxK || !x || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const float wscale = fp8_weight_scale(codebook);
    // Opt-in NVFP4 arm (REXL3_EXL3_PREFILL_NVFP4=1): E2M1 x E2M1 block-16 UE4M3 on cuBLASLt's tensor cores, reusing
    // the E4M3 arm's weight and input scratch sections with zero extra memory. Falls through to E4M3 if cuBLASLt
    // refuses the shape (nvfp4_prefill_use already checked the device and the scratch fit).
    if (nvfp4_prefill_use(m, k, n, m_pad, c_bf16)) {
#if GB_EXL3_NVFP4
        const int m128 = (m_pad + 127) & ~127;
        const size_t nk = (size_t)n * (size_t)k;
        const size_t mk128 = (size_t)m128 * (size_t)k;
        uint8_t* wd = reinterpret_cast<uint8_t*>(wq8);
        uint8_t* wsc = wd + align256(nk / 2);
        uint8_t* xd = reinterpret_cast<uint8_t*>(xq);
        uint8_t* xsc = xd + align256(mk128 / 2);
        if (cudaMemsetAsync(xd + (size_t)m * (size_t)(k / 2), 0, (size_t)(m128 - m) * (size_t)(k / 2), st) !=
                cudaSuccess ||
            cudaMemsetAsync(xsc, 0, mk128 / 16, st) != cudaSuccess)
            return (int)cudaErrorUnknown;
        // Max-shared carveout: the row staging buffer is 2 KiB per row-block step (k*2 bytes dynamic per CTA),
        // which under the default 48 KiB carveout capped occupancy at 3 CTAs/SM; MaxShared lets the SMs hold the
        // register-limited occupancy instead (one static so the attribute call never runs inside a graph capture).
        // The zero-rowbuf path (REXL3_EXL3_ROTIN_NOSMEM, default OFF; =1 opts in) needs no dynamic shared memory and no
        // carveout: 8 warps (256 threads) with <= 2 iters below K = 4224 keep the legacy CTA geometry and occupancy,
        // 16 warps (512 threads) cover K = 4224..kQuantMaxK with ITERS = ceil((K / 128) / 32) in 2..6.
        const int nosmem_nb = k / 128;
        bool nosmem_done = false;
        if (rotin_nosmem_on() && nosmem_nb >= 1) {
            const half* sh = static_cast<const half*>(suh);
            if (nosmem_nb <= 16) {
                rot_in_quant_nvfp4_nosmem_kernel<1, 8><<<m, 256, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                nosmem_done = true;
            } else if (nosmem_nb <= 32) {
                rot_in_quant_nvfp4_nosmem_kernel<2, 8><<<m, 256, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                nosmem_done = true;
            } else {
                const int it = (nosmem_nb + 31) / 32;
                if (it >= 2 && it <= 6) {
                    switch (it) {
                        case 2:
                            rot_in_quant_nvfp4_nosmem_kernel<2, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 3:
                            rot_in_quant_nvfp4_nosmem_kernel<3, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 4:
                            rot_in_quant_nvfp4_nosmem_kernel<4, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 5:
                            rot_in_quant_nvfp4_nosmem_kernel<5, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        default:
                            rot_in_quant_nvfp4_nosmem_kernel<6, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                    }
                    nosmem_done = true;
                }
            }
        }
        if (!nosmem_done) {
            static const cudaError_t nvfp4_carveout = cudaFuncSetAttribute(
                rot_in_quant_nvfp4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            (void)nvfp4_carveout;
            rot_in_quant_nvfp4_kernel<<<m, 256, (size_t)k * 2, st>>>(
                x, x_dtype, static_cast<const half*>(suh), xd, xsc, rs, k);
        }
        int nrc = GB_CHECK_LAUNCH();
        if (!nrc)
            nrc = dispatch_unpack_nvfp4_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wd, wsc, k, n,
                                           1.f / wscale, st);
        if (!nrc) nrc = run_nvfp4_gemm(wd, xd, c, wsc, xsc, m_pad, k, n, st);
        if (!nrc) {
            const half* sv = static_cast<const half*>(svh);
            const half* bi = static_cast<const half*>(bias);
            return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, 1, st, rs,
                                   wscale / 448.f);
        }
        // cuBLASLt refused the NVFP4 shape: fall through and run the E4M3 arm in the same scratch.
#endif
    }
    rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        x, x_dtype, static_cast<const half*>(suh), xq, rs, k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);  // A = W_q [n, k], B = xq [k, m_pad], C [n, m_pad]
    if (rc) return rc;
    // dequantization: xq holds q = x * 448 / s, W_q8 holds w * 448 / s_w (= w / s_w), so the epilogue's factor is
    // (s / 448) * s_w
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, 1, st, rs, wscale / 448.f);
    return rotate_out(reinterpret_cast<const float*>(c), sv, bi, y, y_dtype, m, n, 1, st, false, rs, wscale / 448.f);
}

// Fused E4M3/NVFP4 prefill + rot_out_wide + residual add + rmsnorm for an N == 4096 projection: the same steps, scratch
// and bits as `gb_exl3_prefill_pinned_fp8` followed by `gb_exl3_rot_out_wide_add_rmsnorm`, except the GEMM's `c` plane
// (bf16 on the NVFP4 / bf16-c arms, fp32 otherwise) is finished straight into `hidden` / `norm_out` by
// `rot_out_wide_add_rmsnorm_kernel` (the intermediate never round-trips DRAM). `x` is F16 or BF16 `[m, k]` (F16 for
// the KDA `kda.o` projections, BF16 for `csa.o`); `hidden` and `norm_out` are BF16 `[m, n]`; `norm_w` is BF16 `[n]`.
// Returns `cudaErrorNotSupported` when `n != 4096` so the caller keeps the unfused chain.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_add_rmsnorm(
    const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh, const void* bias, void* hidden,
    const void* norm_w, void* norm_out, float eps, int m, int k, int n, int k2, int codebook, void* scratch,
    size_t scratch_bytes, void* stream) {
    if (n != 4096) return (int)cudaErrorNotSupported;
    if (m < 1 || k <= 0 || k % 128 || !shape_ok_k2(k, n, k2, codebook) || (x_dtype != BF16 && x_dtype != F16) ||
        k > kQuantMaxK || !x || !trellis || !suh || !svh || !hidden || !norm_w || !norm_out || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const float wscale = fp8_weight_scale(codebook);
    // Opt-in NVFP4 arm, identical to gb_exl3_prefill_pinned_fp8's (see there for the scratch reuse and carveout).
    if (nvfp4_prefill_use(m, k, n, m_pad, c_bf16)) {
#if GB_EXL3_NVFP4
        const int m128 = (m_pad + 127) & ~127;
        const size_t nk = (size_t)n * (size_t)k;
        const size_t mk128 = (size_t)m128 * (size_t)k;
        uint8_t* wd = reinterpret_cast<uint8_t*>(wq8);
        uint8_t* wsc = wd + align256(nk / 2);
        uint8_t* xd = reinterpret_cast<uint8_t*>(xq);
        uint8_t* xsc = xd + align256(mk128 / 2);
        if (cudaMemsetAsync(xd + (size_t)m * (size_t)(k / 2), 0, (size_t)(m128 - m) * (size_t)(k / 2), st) !=
                cudaSuccess ||
            cudaMemsetAsync(xsc, 0, mk128 / 16, st) != cudaSuccess)
            return (int)cudaErrorUnknown;
        const int nosmem_nb = k / 128;
        bool nosmem_done = false;
        if (rotin_nosmem_on() && nosmem_nb >= 1) {
            const half* sh = static_cast<const half*>(suh);
            if (nosmem_nb <= 16) {
                rot_in_quant_nvfp4_nosmem_kernel<1, 8><<<m, 256, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                nosmem_done = true;
            } else if (nosmem_nb <= 32) {
                rot_in_quant_nvfp4_nosmem_kernel<2, 8><<<m, 256, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                nosmem_done = true;
            } else {
                const int it = (nosmem_nb + 31) / 32;
                if (it >= 2 && it <= 6) {
                    switch (it) {
                        case 2:
                            rot_in_quant_nvfp4_nosmem_kernel<2, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 3:
                            rot_in_quant_nvfp4_nosmem_kernel<3, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 4:
                            rot_in_quant_nvfp4_nosmem_kernel<4, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        case 5:
                            rot_in_quant_nvfp4_nosmem_kernel<5, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                        default:
                            rot_in_quant_nvfp4_nosmem_kernel<6, 16><<<m, 512, 0, st>>>(x, x_dtype, sh, xd, xsc, rs, k);
                            break;
                    }
                    nosmem_done = true;
                }
            }
        }
        if (!nosmem_done) {
            static const cudaError_t nvfp4_carveout = cudaFuncSetAttribute(
                rot_in_quant_nvfp4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            (void)nvfp4_carveout;
            rot_in_quant_nvfp4_kernel<<<m, 256, (size_t)k * 2, st>>>(
                x, x_dtype, static_cast<const half*>(suh), xd, xsc, rs, k);
        }
        int nrc = GB_CHECK_LAUNCH();
        if (!nrc)
            nrc = dispatch_unpack_nvfp4_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wd, wsc, k, n,
                                           1.f / wscale, st);
        if (!nrc) nrc = run_nvfp4_gemm(wd, xd, c, wsc, xsc, m_pad, k, n, st);
        if (!nrc) {
            const half* sv = static_cast<const half*>(svh);
            const half* bi = static_cast<const half*>(bias);
            return rot_out_wide_add_rmsnorm_launch<__nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, static_cast<uint16_t*>(hidden),
                static_cast<const uint16_t*>(norm_w), static_cast<uint16_t*>(norm_out), rs, wscale / 448.f, m, n, eps,
                st);
        }
        // cuBLASLt refused the NVFP4 shape: fall through and run the E4M3 arm in the same scratch.
#endif
    }
    rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        x, x_dtype, static_cast<const half*>(suh), xq, rs, k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rot_out_wide_add_rmsnorm_launch<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, static_cast<uint16_t*>(hidden),
            static_cast<const uint16_t*>(norm_w), static_cast<uint16_t*>(norm_out), rs, wscale / 448.f, m, n, eps, st);
    return rot_out_wide_add_rmsnorm_launch<float>(
        reinterpret_cast<const float*>(c), sv, bi, static_cast<uint16_t*>(hidden), static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(norm_out), rs, wscale / 448.f, m, n, eps, st);
}

// Raw prefill GEMM for the fused KDA rot_out: y_raw [m, n] BF16 = the EXL3 layer's GEMM result BEFORE the output
// rotation, i.e. W @ rot_in(x) in the exact scale convention rot_out_wide_kernel applies (no per-row rs / wscale
// factor: the rotation had128(y_raw) * HAD_SCALE * svh is the full EXL3 layer). Both NVFP4 operands are quantized at
// inv_norm = 1 (each block's UE4M3 scale carries its max / 6), so run_nvfp4_gemm's BF16 `c` is already dequantized:
// no rot_out_wide_kernel launch and the caller reads y_raw once inside its own rotation, deleting the GEMM-output
// write + rot_out read + rot_out write DRAM traffic the unfused chain pays per projection. The workspace is the FP8
// arm's own scratch layout (gb_exl3_prefill_fp8_scratch_bytes). Accepts ANY m >= 256, not only multiples of 16 (93.75%
// of real prompts and prefill tail chunks have m % 16 != 0): the GEMM problem is padded to m_pad = fp8_m_pad(m) (a
// 16-row multiple with a 256-row floor), the input quantizer covers rows 0..m-1, and rows m..m128-1 are zeroed in the
// scratch so the padded rows contribute zero. The caller's y_raw must hold [m_pad, n] BF16: the GEMM writes the
// padded rows too (the Rust wrapper forward_fp8_raw_out enforces that, failing closed on an under-sized buffer).
// Returns cudaErrorNotSupported for any shape outside m >= 256, k % 128 == 0, n % 128 == 0, BF16 x, an enabled NVFP4
// arm, a workspace too small for fp8_m_pad(m) rows, or a supported (bits, codebook), so the caller falls back to the
// standard prefill arm unchanged.
GB_EXPORT int gb_exl3_linear_fp8_raw_out(const void* x, int x_dtype, const void* trellis, const void* suh,
                                         void* y_raw, int m, int k, int n, int bits, int codebook,
                                         void* workspace, size_t workspace_bytes, void* stream) {
#if GB_EXL3_NVFP4
    if (m < 256 || k <= 0 || n <= 0 || (k % 128) != 0 || (n % 128) != 0 || x_dtype != BF16 ||
        !shape_ok(k, n, bits, codebook) || !x || !trellis || !suh || !y_raw || !workspace ||
        !exl3_prefill_nvfp4_enabled())
        return (int)cudaErrorNotSupported;
    const int m_pad = fp8_m_pad(m);
    const int m128 = (m_pad + 127) & ~127;
    const size_t nk = (size_t)n * (size_t)k;
    const size_t mk128 = (size_t)m128 * (size_t)k;
    if (workspace_bytes < fp8_scratch_bytes(m, k, n)) return (int)cudaErrorNotSupported;
    if (align256(nk / 2) + nk / 16 > nk) return (int)cudaErrorNotSupported;
    if (align256(mk128 / 2) + mk128 / 16 > (size_t)m_pad * (size_t)k) return (int)cudaErrorNotSupported;
    cudaStream_t st = gb_stream(stream);
    char* s = static_cast<char*>(workspace);
    // The FP8 arm's scratch: [xh (unused)][W planes: packed E2M1 k*n/2 + swizzled UE4M3 k*n/16]
    // [X planes: packed E2M1 m128*k/2 + swizzled UE4M3 m128*k/16][c (unused)][rs (unused)].
    uint8_t* wd = reinterpret_cast<uint8_t*>(s + align256((size_t)m * k * 2));
    uint8_t* wsc = wd + align256(nk / 2);
    uint8_t* xd = reinterpret_cast<uint8_t*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    uint8_t* xsc = xd + align256(mk128 / 2);
    if (cudaMemsetAsync(xd + (size_t)m * (size_t)(k / 2), 0, (size_t)(m128 - m) * (size_t)(k / 2), st) != cudaSuccess ||
        cudaMemsetAsync(xsc, 0, mk128 / 16, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    rot_in_quant_nvfp4_raw_kernel<<<m, 256, 0, st>>>(x, x_dtype, static_cast<const half*>(suh), xd, xsc, k);
    int rc = GB_CHECK_LAUNCH();
    if (!rc)
        rc = dispatch_unpack_nvfp4_k2(2 * bits, codebook, static_cast<const uint32_t*>(trellis), wd, wsc, k, n, 1.f, st);
    if (!rc) rc = run_nvfp4_gemm(wd, xd, y_raw, wsc, xsc, m_pad, k, n, st);
    return rc;
#else
    (void)x; (void)x_dtype; (void)trellis; (void)suh; (void)y_raw; (void)m; (void)k; (void)n; (void)bits;
    (void)codebook; (void)workspace; (void)workspace_bytes; (void)stream;
    return (int)cudaErrorNotSupported;
#endif  // GB_EXL3_NVFP4
}

// gb_exl3_prefill_pinned_fp8 over the bf16 SwiGLU of gate/up: the input stage is `rot_in_swiglu_quant_e4m3_kernel`
// (glue::swiglu's element, the rot_in rotation, and the per-row E4M3 quantize in one launch: neither the swiglu output
// nor xh touches DRAM), everything after is gb_exl3_prefill_pinned_fp8's. Output is `glue::swiglu` followed by that
// call bit for bit. Same scratch layout and size as gb_exl3_prefill_pinned_fp8 (the xh section is unused).
GB_EXPORT int gb_exl3_prefill_pinned_fp8_swiglu(const void* gate, const void* up, const void* trellis, const void* suh,
                                                const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                                                int n, int k2, int codebook, void* scratch, size_t scratch_bytes,
                                                void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(y_dtype) ||
        k > kQuantMaxK || !gate || !up || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    rot_in_swiglu_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        gate, up, static_cast<const half*>(suh), xq, rs, k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, 1, st, rs, wscale / 448.f);
    return rotate_out(reinterpret_cast<const float*>(c), sv, bi, y, y_dtype, m, n, 1, st, false, rs, wscale / 448.f);
}

// --- fused Q/K/V prefill entry points (prefill wave 11) ------------------------------------------------------------
//
// Q, K and V share the layer's input x [m, k] and differ only in their weights and rotation scales. `rot_in_triple`
// reads x once and produces all three rotated inputs in one launch (each output is rot_in_kernel's bits), then each
// projection runs the single arms' exact unpack / pinned GEMM / rotate_out, so the three outputs are three separate
// `forward_prefill_pinned*` calls bit for bit with two fewer reads of x and two fewer launches. Any width / codebook per
// weight; n may differ between the projections.

static size_t qkv_scratch_bytes(int m, int k, int nq, int nk, int nv) {
    const int nmax = nq > nk ? (nq > nv ? nq : nv) : (nk > nv ? nk : nv);
    return 3 * align256((size_t)m * k * 2) + align256((size_t)k * nmax * 2) + align256((size_t)m * nmax * 4);
}

GB_EXPORT size_t gb_exl3_prefill_qkv_scratch_bytes(int m, int k, int nq, int nk, int nv) {
    if (m < 1 || k <= 0 || nq <= 0 || nk <= 0 || nv <= 0) return 0;
    return qkv_scratch_bytes(m, k, nq, nk, nv);
}

GB_EXPORT int gb_exl3_prefill_pinned_qkv(
    const void* tq, const void* suhq, const void* svhq, const void* bq, const void* tk, const void* suhk,
    const void* svhk, const void* bk, const void* tv, const void* suhv, const void* svhv, const void* bv,
    const void* x, int x_dtype, void* yq, void* yk, void* yv, int y_dtype, int m, int k, int nq, int nk, int nv,
    int bits_q, int cb_q, int bits_k, int cb_k, int bits_v, int cb_v, void* scratch, size_t scratch_bytes,
    void* stream) {
    if (m < 1 || !shape_ok(k, nq, bits_q, cb_q) || !shape_ok(k, nk, bits_k, cb_k) || !shape_ok(k, nv, bits_v, cb_v) ||
        !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !tq || !suhq || !svhq || !tk || !suhk || !svhk || !tv || !suhv ||
        !svhv || !x || !yq || !yk || !yv || !scratch || scratch_bytes < qkv_scratch_bytes(m, k, nq, nk, nv))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int nmax = nq > nk ? (nq > nv ? nq : nv) : (nk > nv ? nk : nv);
    char* s = static_cast<char*>(scratch);
    const size_t xh_bytes = align256((size_t)m * k * 2);
    half* xhq = reinterpret_cast<half*>(s);
    half* xhk = reinterpret_cast<half*>(s + xh_bytes);
    half* xhv = reinterpret_cast<half*>(s + 2 * xh_bytes);
    void* w = s + 3 * xh_bytes;
    void* c = s + 3 * xh_bytes + align256((size_t)k * nmax * 2);
    const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4));
    rot_in_triple_kernel<<<grid, 128, 0, st>>>(x, x_dtype, static_cast<const half*>(suhq),
                                              static_cast<const half*>(suhk), static_cast<const half*>(suhv), xhq, xhk,
                                              xhv, k);
    int rc = GB_CHECK_LAUNCH();
    if (!rc) rc = dispatch_unpack(bits_q, cb_q, static_cast<const uint32_t*>(tq), reinterpret_cast<half*>(w), k, nq, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xhq, w, c, m, k, nq, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svhq, bq, yq, y_dtype, m, nq, stream);
    if (!rc) rc = dispatch_unpack(bits_k, cb_k, static_cast<const uint32_t*>(tk), reinterpret_cast<half*>(w), k, nk, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xhk, w, c, m, k, nk, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svhk, bk, yk, y_dtype, m, nk, stream);
    if (!rc) rc = dispatch_unpack(bits_v, cb_v, static_cast<const uint32_t*>(tv), reinterpret_cast<half*>(w), k, nv, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xhv, w, c, m, k, nv, stream);
    if (!rc) rc = gb_exl3_rotate_out(c, svhv, bv, yv, y_dtype, m, nv, stream);
    return rc;
}

// Scratch of gb_exl3_prefill_pinned_fp8_qkv: three quantized input planes [m_pad, k] E4M3, one W_q8 [k, max n] E4M3,
// one c [m_pad, max n] (bf16 or fp32) and three per-row scale vectors [m] fp32, each 256-aligned.
static size_t qkv_fp8_scratch_bytes(int m, int k, int nq, int nk, int nv) {
    const size_t mp = (size_t)fp8_m_pad(m);
    const int nmax = nq > nk ? (nq > nv ? nq : nv) : (nk > nv ? nk : nv);
    return 3 * align256(mp * k) + align256((size_t)k * nmax) + fp8_c_bytes((int)mp, nmax) + 3 * align256((size_t)m * 4);
}

GB_EXPORT size_t gb_exl3_prefill_fp8_qkv_scratch_bytes(int m, int k, int nq, int nk, int nv) {
    if (m < 1 || k <= 0 || nq <= 0 || nk <= 0 || nv <= 0) return 0;
    return qkv_fp8_scratch_bytes(m, k, nq, nk, nv);
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_qkv(
    const void* tq, const void* suhq, const void* svhq, const void* bq, const void* tk, const void* suhk,
    const void* svhk, const void* bk, const void* tv, const void* suhv, const void* svhv, const void* bv,
    const void* x, int x_dtype, void* yq, void* yk, void* yv, int y_dtype, int m, int k, int nq, int nk, int nv,
    int k2_q, int cb_q, int k2_k, int cb_k, int k2_v, int cb_v, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || nq <= 0 || nk <= 0 || nv <= 0 || k % 128 || nq % 128 || nk % 128 || nv % 128 ||
        !shape_ok_k2(k, nq, k2_q, cb_q) || !shape_ok_k2(k, nk, k2_k, cb_k) || !shape_ok_k2(k, nv, k2_v, cb_v) ||
        !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || k > kQuantMaxK || !tq || !suhq || !svhq || !tk || !suhk ||
        !svhk || !tv || !suhv || !svhv || !x || !yq || !yk || !yv || !scratch ||
        scratch_bytes < qkv_fp8_scratch_bytes(m, k, nq, nk, nv))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    const int nmax = nq > nk ? (nq > nv ? nq : nv) : (nk > nv ? nk : nv);
    char* s = static_cast<char*>(scratch);
    const size_t xq_bytes = align256((size_t)m_pad * k);
    __nv_fp8_e4m3* xqq = reinterpret_cast<__nv_fp8_e4m3*>(s);
    __nv_fp8_e4m3* xqk = reinterpret_cast<__nv_fp8_e4m3*>(s + xq_bytes);
    __nv_fp8_e4m3* xqv = reinterpret_cast<__nv_fp8_e4m3*>(s + 2 * xq_bytes);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + 3 * xq_bytes);
    char* c = reinterpret_cast<char*>(wq8) + align256((size_t)k * nmax);
    const size_t c_bytes = fp8_c_bytes(m_pad, nmax);
    float* rsq = reinterpret_cast<float*>(c + c_bytes);
    float* rsk = reinterpret_cast<float*>(reinterpret_cast<char*>(rsq) + align256((size_t)m * 4));
    float* rsv = reinterpret_cast<float*>(reinterpret_cast<char*>(rsk) + align256((size_t)m * 4));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    int rc = rot_in_quant_e4m3_triple(x, x_dtype, static_cast<const half*>(suhq), static_cast<const half*>(suhk),
                                      static_cast<const half*>(suhv), xqq, rsq, xqk, rsk, xqv, rsv, m, m_pad, k, st);
    if (rc) return rc;
    const float wscale_q = fp8_weight_scale(cb_q), wscale_k = fp8_weight_scale(cb_k),
                wscale_v = fp8_weight_scale(cb_v);
    rc = dispatch_unpack_e4m3_k2(k2_q, cb_q, static_cast<const uint32_t*>(tq), wq8, k, nq, 1.f / wscale_q, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xqq, c, m_pad, k, nq, c_bf16, st);
    if (rc) return rc;
    const half* svq = static_cast<const half*>(svhq);
    const half* biq = static_cast<const half*>(bq);
    if (c_bf16)
        rc = rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), svq, biq, yq, y_dtype, m, nq, 1, st, rsq,
                             wscale_q / 448.f);
    else
        rc = rotate_out(reinterpret_cast<const float*>(c), svq, biq, yq, y_dtype, m, nq, 1, st, false, rsq,
                        wscale_q / 448.f);
    if (rc) return rc;
    rc = dispatch_unpack_e4m3_k2(k2_k, cb_k, static_cast<const uint32_t*>(tk), wq8, k, nk, 1.f / wscale_k, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xqk, c, m_pad, k, nk, c_bf16, st);
    if (rc) return rc;
    const half* svk = static_cast<const half*>(svhk);
    const half* bik = static_cast<const half*>(bk);
    if (c_bf16)
        rc = rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), svk, bik, yk, y_dtype, m, nk, 1, st, rsk,
                             wscale_k / 448.f);
    else
        rc = rotate_out(reinterpret_cast<const float*>(c), svk, bik, yk, y_dtype, m, nk, 1, st, false, rsk,
                        wscale_k / 448.f);
    if (rc) return rc;
    rc = dispatch_unpack_e4m3_k2(k2_v, cb_v, static_cast<const uint32_t*>(tv), wq8, k, nv, 1.f / wscale_v, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xqv, c, m_pad, k, nv, c_bf16, st);
    if (rc) return rc;
    const half* svv = static_cast<const half*>(svhv);
    const half* biv = static_cast<const half*>(bv);
    if (c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), svv, biv, yv, y_dtype, m, nv, 1, st, rsv,
                               wscale_v / 448.f);
    return rotate_out(reinterpret_cast<const float*>(c), svv, biv, yv, y_dtype, m, nv, 1, st, false, rsv,
                      wscale_v / 448.f);
}

// --- fused attn_head_gate + o_proj + post-operator residual/norm sandwich (prefill wave 11) ------------------------
//
// The attention output gate (`attn_head_gate_k`, lfm3_ops.cu) scaled each head of attn_out by its sigmoid gate, stored
// the gated bf16 plane to DRAM, and o_proj's input rotation read it straight back. `rot_in_gated_kernel` /
// `rot_in_gated_quant_e4m3_kernel` fuse the gate, the rotation against o_proj's suh, and the E4M3 quantize into one
// launch (head_dim is a multiple of 128, so each head is whole 128-wide Hadamard blocks and its gate is computed once
// per block), then the single arms' exact GEMM and fused `rotate_out_rmsnorm_add_norm` epilogue finish the layer.
// Bits: attn_head_gate on `ao`, then `gb_exl3_prefill_pinned[_fp8]_rmsnorm_add_norm`, bit for bit.

GB_EXPORT int gb_exl3_prefill_pinned_gated_rmsnorm_add_norm(
    const void* ao, const void* gate_x, const void* gate_w, int heads, int head_dim, const void* trellis,
    const void* suh, const void* svh, const void* bias, void* resid, const void* gamma1, const void* gamma2,
    void* normed, float eps, int m, int n, int bits, int codebook, void* scratch, size_t scratch_bytes, void* stream) {
    const int k = heads * head_dim;
    if (m < 1 || heads <= 0 || head_dim <= 0 || (head_dim & 127) || n <= 0 || n > kQuantMaxK || k % 128 ||
        !shape_ok(k, n, bits, codebook) || !ao || !gate_x || !gate_w || !trellis || !suh || !svh || !resid ||
        !gamma1 || (gamma2 != nullptr && !normed) || !scratch || scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* w = s + align256((size_t)m * k * 2);
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4));
    rot_in_gated_kernel<<<grid, 128, 0, st>>>(static_cast<const uint16_t*>(ao), static_cast<const uint16_t*>(gate_x),
                                              static_cast<const uint16_t*>(gate_w), static_cast<const half*>(suh),
                                              static_cast<half*>(xh), k, n, head_dim);
    int rc = GB_CHECK_LAUNCH();
    if (!rc) rc = dispatch_unpack(bits, codebook, static_cast<const uint32_t*>(trellis), static_cast<half*>(w), k, n, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, c, m, k, n, stream);
    if (!rc)
        rc = rotate_out_rmsnorm_add_norm<float>(
            static_cast<const float*>(c), static_cast<const half*>(svh), static_cast<const half*>(bias), nullptr, 1.f,
            static_cast<uint16_t*>(resid), static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2),
            static_cast<uint16_t*>(normed), m, n, eps, st);
    return rc;
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_gated_rmsnorm_add_norm(
    const void* ao, const void* gate_x, const void* gate_w, int heads, int head_dim, const void* trellis,
    const void* suh, const void* svh, const void* bias, void* resid, const void* gamma1, const void* gamma2,
    void* normed, float eps, int m, int n, int k2, int codebook, void* scratch, size_t scratch_bytes, void* stream) {
    const int k = heads * head_dim;
    if (m < 1 || heads <= 0 || head_dim <= 0 || (head_dim & 127) || n <= 0 || n > kQuantMaxK || k % 128 ||
        !shape_ok_k2(k, n, k2, codebook) || !ao || !gate_x || !gate_w || !trellis || !suh || !svh || !resid ||
        !gamma1 || (gamma2 != nullptr && !normed) || !scratch || scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    rot_in_gated_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        static_cast<const uint16_t*>(ao), static_cast<const uint16_t*>(gate_x), static_cast<const uint16_t*>(gate_w),
        static_cast<const half*>(suh), xq, rs, k, n, head_dim);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rotate_out_rmsnorm_add_norm<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, rs, wscale / 448.f, static_cast<uint16_t*>(resid),
            static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2),
            static_cast<uint16_t*>(normed), m, n, eps, st);
    return rotate_out_rmsnorm_add_norm<float>(
        reinterpret_cast<const float*>(c), sv, bi, rs, wscale / 448.f, static_cast<uint16_t*>(resid),
        static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2), static_cast<uint16_t*>(normed), m,
        n, eps, st);
}

// --- fused SwiGLU FFN entry points (prefill wave 7) ---------------------------------------------------------------
//
// y [m, hidden] = w2(SwiGLU(w1(x), w3(x))), with w1: [inter, hidden], w3: [inter, hidden], w2: [hidden, inter] (the
// EXL3 k x n convention: hidden = w1.k = w3.k = w2.n, inter = w1.n = w3.n = w2.k). Self-contained scratch: c_gate,
// c_up and w2's input plane all live inside it, and the gate / up / act [m, inter] activations never touch DRAM (see
// the mega-epilogue comment above). Row invariant for the same reason the single-linear arms are; the output bits are
// w1's forward_prefill_pinned[_fp8] output followed by w3's and then w2's forward_prefill_pinned[_fp8]_swiglu, bit for
// bit (the tests prove it). Any k2 / codebook the single-linear arm takes, per weight.

// Scratch of gb_exl3_prefill_pinned_ffn: [xh: m*max(hidden, inter) fp16][W_q: hidden*inter fp16][c_gate: m*cmax fp32]
// [c_up: m*cmax fp32], each 256-aligned, cmax = max(hidden, inter). c_gate is reused for w2's [m, hidden] output and xh
// for w1/w3's [m, hidden] input and then w2's [m, inter] input.
static size_t ffn_scratch_bytes(int m, int hidden, int inter) {
    const size_t cmax = (size_t)(inter > hidden ? inter : hidden);
    return align256((size_t)m * cmax * 2) + align256((size_t)hidden * inter * 2) +
           2 * align256((size_t)m * cmax * 4);
}

// Scratch of gb_exl3_prefill_pinned_fp8_ffn: [xq: m_pad*cmax E4M3][xq3: m_pad*hidden E4M3]
// [W_q8: hidden*inter E4M3][c_gate: m_pad*cmax (bf16 or fp32)][c_up: m_pad*cmax (bf16 or fp32)][rs1: m fp32]
// [rs3: m fp32][rs2: m fp32], each 256-aligned, m_pad = fp8_m_pad(m). xq / xq3 hold x's E4M3 rotations for w1 and w3
// (rot_in_quant_e4m3_pair_kernel, one read of x for both), xq is then reused for w2's quantized SwiGLU input; c_gate
// is reused for w2's [m_pad, hidden] output.
static size_t ffn_fp8_scratch_bytes(int m, int hidden, int inter) {
    const size_t mp = (size_t)fp8_m_pad(m);
    const size_t cmax = (size_t)(inter > hidden ? inter : hidden);
    return align256(mp * cmax) + align256(mp * (size_t)hidden) + align256((size_t)hidden * inter) +
           2 * fp8_c_bytes((int)mp, (int)cmax) + 3 * align256((size_t)m * 4);
}

GB_EXPORT size_t gb_exl3_prefill_ffn_scratch_bytes(int m, int hidden, int inter) {
    if (m < 1 || hidden <= 0 || inter <= 0) return 0;
    return ffn_scratch_bytes(m, hidden, inter);
}

GB_EXPORT size_t gb_exl3_prefill_fp8_ffn_scratch_bytes(int m, int hidden, int inter) {
    if (m < 1 || hidden <= 0 || inter <= 0) return 0;
    return ffn_fp8_scratch_bytes(m, hidden, inter);
}

// Fused FP16 SwiGLU FFN: rot_in(w1) -> unpack(w1) -> pinned GEMM -> c_gate; the same for w3 -> c_up; the mega-epilogue
// (rot_out(w1) + rot_out(w3) + SwiGLU + rot_in(w2) in one launch, writing w2's rotated fp16 input); unpack(w2) ->
// pinned GEMM -> rotate_out. Bits: w1.forward_prefill_pinned(x) -> gate, w3.forward_prefill_pinned(x) -> up,
// w2.forward_prefill_pinned_swiglu(gate, up) -> y, bit for bit.
GB_EXPORT int gb_exl3_prefill_pinned_ffn(
    const void* x, int x_dtype, const void* t1, const void* suh1, const void* svh1, const void* b1, const void* t3,
    const void* suh3, const void* svh3, const void* b3, const void* t2, const void* suh2, const void* svh2,
    const void* b2, void* y, int y_dtype, int m, int hidden, int inter, int k2_1, int cb1, int k2_3, int cb3,
    int k2_2, int cb2, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > kQuantMaxK ||
        inter > kQuantMaxK || !shape_ok_k2(hidden, inter, k2_1, cb1) || !shape_ok_k2(hidden, inter, k2_3, cb3) ||
        !shape_ok_k2(inter, hidden, k2_2, cb2) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !t1 || !suh1 ||
        !svh1 || !t3 || !suh3 || !svh3 || !t2 || !suh2 || !svh2 || !y || !scratch ||
        scratch_bytes < ffn_scratch_bytes(m, hidden, inter))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const size_t cmax = (size_t)(inter > hidden ? inter : hidden);
    char* s = static_cast<char*>(scratch);
    half* xh = reinterpret_cast<half*>(s);
    char* w = s + align256((size_t)m * cmax * 2);
    char* ca = w + align256((size_t)hidden * inter * 2);
    char* cb = ca + align256((size_t)m * cmax * 4);
    int rc = rotate_in(x, x_dtype, suh1, xh, m, hidden, st);
    if (!rc) rc = dispatch_unpack_k2(k2_1, cb1, static_cast<const uint32_t*>(t1), reinterpret_cast<half*>(w), hidden, inter, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, ca, m, hidden, inter, stream);
    if (!rc) rc = rotate_in(x, x_dtype, suh3, xh, m, hidden, st);
    if (!rc) rc = dispatch_unpack_k2(k2_3, cb3, static_cast<const uint32_t*>(t3), reinterpret_cast<half*>(w), hidden, inter, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, cb, m, hidden, inter, stream);
    if (!rc) {
        const dim3 grid((unsigned)m, (unsigned)((inter / 128 + 3) / 4));
        rot_out_pair_swiglu_rot_in_kernel<<<grid, 128, 0, st>>>(
            reinterpret_cast<const float*>(ca), reinterpret_cast<const float*>(cb), static_cast<const half*>(svh1),
            static_cast<const half*>(b1), static_cast<const half*>(svh3), static_cast<const half*>(b3),
            static_cast<const half*>(suh2), xh, inter);
        rc = GB_CHECK_LAUNCH();
    }
    if (!rc) rc = dispatch_unpack_k2(k2_2, cb2, static_cast<const uint32_t*>(t2), reinterpret_cast<half*>(w), inter, hidden, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, ca, m, inter, hidden, stream);
    if (!rc)
        rc = rotate_out(reinterpret_cast<const float*>(ca), static_cast<const half*>(svh2), static_cast<const half*>(b2),
                        y, y_dtype, m, hidden, 1, st);
    return rc;
}

// Fused FP16 SwiGLU FFN + the layer's post-FFN residual/norm sandwich (`post_ffn_norm` -> resid, then the next
// layer's operator_norm / final embedding_norm -> normed): instead of `rotate_out` storing `mlp_out` bf16 and
// `lfm3_ops::rmsnorm_add_norm` reading it back, w2's epilogue runs `rotate_out_rmsnorm_add_norm` over its fp32 sum
// with the same bits (the fused FFN's exact stages, then the fused epilogue above). `resid` [m, hidden] is updated
// in place; `gamma2` / `normed` both null skips the second norm (the last layer's unused `embedding_norm`).
GB_EXPORT int gb_exl3_prefill_pinned_ffn_rmsnorm_add_norm(
    const void* x, int x_dtype, const void* t1, const void* suh1, const void* svh1, const void* b1, const void* t3,
    const void* suh3, const void* svh3, const void* b3, const void* t2, const void* suh2, const void* svh2,
    const void* b2, void* resid, const void* gamma1, const void* gamma2, void* normed, float eps, int m, int hidden,
    int inter, int k2_1, int cb1, int k2_3, int cb3, int k2_2, int cb2, void* scratch, size_t scratch_bytes,
    void* stream) {
    if (m < 1 || hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > kQuantMaxK ||
        inter > kQuantMaxK || !shape_ok_k2(hidden, inter, k2_1, cb1) || !shape_ok_k2(hidden, inter, k2_3, cb3) ||
        !shape_ok_k2(inter, hidden, k2_2, cb2) || !dtype_ok(x_dtype) || !x || !t1 || !suh1 || !svh1 || !t3 ||
        !suh3 || !svh3 || !t2 || !suh2 || !svh2 || !resid || !gamma1 || (gamma2 != nullptr && !normed) || !scratch ||
        scratch_bytes < ffn_scratch_bytes(m, hidden, inter))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const size_t cmax = (size_t)(inter > hidden ? inter : hidden);
    char* s = static_cast<char*>(scratch);
    half* xh = reinterpret_cast<half*>(s);
    char* w = s + align256((size_t)m * cmax * 2);
    char* ca = w + align256((size_t)hidden * inter * 2);
    char* cb = ca + align256((size_t)m * cmax * 4);
    int rc = rotate_in(x, x_dtype, suh1, xh, m, hidden, st);
    if (!rc) rc = dispatch_unpack_k2(k2_1, cb1, static_cast<const uint32_t*>(t1), reinterpret_cast<half*>(w), hidden, inter, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, ca, m, hidden, inter, stream);
    if (!rc) rc = rotate_in(x, x_dtype, suh3, xh, m, hidden, st);
    if (!rc) rc = dispatch_unpack_k2(k2_3, cb3, static_cast<const uint32_t*>(t3), reinterpret_cast<half*>(w), hidden, inter, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, cb, m, hidden, inter, stream);
    if (!rc) {
        const dim3 grid((unsigned)m, (unsigned)((inter / 128 + 3) / 4));
        rot_out_pair_swiglu_rot_in_kernel<<<grid, 128, 0, st>>>(
            reinterpret_cast<const float*>(ca), reinterpret_cast<const float*>(cb), static_cast<const half*>(svh1),
            static_cast<const half*>(b1), static_cast<const half*>(svh3), static_cast<const half*>(b3),
            static_cast<const half*>(suh2), xh, inter);
        rc = GB_CHECK_LAUNCH();
    }
    if (!rc) rc = dispatch_unpack_k2(k2_2, cb2, static_cast<const uint32_t*>(t2), reinterpret_cast<half*>(w), inter, hidden, st);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, ca, m, inter, hidden, stream);
    if (!rc)
        rc = rotate_out_rmsnorm_add_norm<float>(
            reinterpret_cast<const float*>(ca), static_cast<const half*>(svh2), static_cast<const half*>(b2), nullptr,
            1.f, static_cast<uint16_t*>(resid), static_cast<const uint16_t*>(gamma1),
            static_cast<const uint16_t*>(gamma2), static_cast<uint16_t*>(normed), m, hidden, eps, st);
    return rc;
}

// Fused FP8 (E4M3) SwiGLU FFN: the same four stages as gb_exl3_prefill_pinned_fp8 per projection (one pair
// rot_in_quant_e4m3 for w1 and w3 sharing x, E4M3 unpack, cublasLt FP8 GEMM into c_gate / c_up), then the
// mega-epilogue finishes both c planes with the per-row dequant scales, computes the BF16 SwiGLU, rotates w2's input
// and quantizes it per row to E4M3, then w2's unpack + GEMM + rotate_out. Bits: w1's forward_prefill_pinned_fp8 with
// BF16 output, w3's the same, and w2's forward_prefill_pinned_fp8_swiglu, bit for bit. Any k2 / codebook per weight.
// The shared body (through w2's GEMM) leaves its fp32/bf16 GEMM output in `out.ca` for the caller's epilogue.
struct FfnFp8Out {
    char* ca;
    const float* rs2;
    float wscale2;
    int c_bf16;
};

static int ffn_fp8_prepare(const void* x, int x_dtype, const void* t1, const void* suh1, const void* svh1,
                           const void* b1, const void* t3, const void* suh3, const void* svh3, const void* b3,
                           const void* t2, const void* suh2, int m, int hidden, int inter, int k2_1, int cb1,
                           int k2_3, int cb3, int k2_2, int cb2, void* scratch, cudaStream_t st, FfnFp8Out& out) {
    const int m_pad = fp8_m_pad(m);
    const size_t cmax = (size_t)(inter > hidden ? inter : hidden);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s);
    __nv_fp8_e4m3* xq3 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m_pad * cmax));
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m_pad * cmax) +
                                                          align256((size_t)m_pad * (size_t)hidden));
    char* ca = reinterpret_cast<char*>(wq8) + align256((size_t)hidden * inter);
    char* cb = ca + fp8_c_bytes(m_pad, (int)cmax);
    float* rs1 = reinterpret_cast<float*>(cb + fp8_c_bytes(m_pad, (int)cmax));
    float* rs3 = reinterpret_cast<float*>(reinterpret_cast<char*>(rs1) + align256((size_t)m * 4));
    float* rs2 = reinterpret_cast<float*>(reinterpret_cast<char*>(rs3) + align256((size_t)m * 4));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const float wscale1 = fp8_weight_scale(cb1), wscale3 = fp8_weight_scale(cb3), wscale2 = fp8_weight_scale(cb2);
    int rc = rot_in_quant_e4m3_pair(x, x_dtype, static_cast<const half*>(suh1), static_cast<const half*>(suh3), xq,
                                    rs1, xq3, rs3, m, m_pad, hidden, st);
    if (rc) return rc;
    rc = dispatch_unpack_e4m3_k2(k2_1, cb1, static_cast<const uint32_t*>(t1), wq8, hidden, inter, 1.f / wscale1, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, ca, m_pad, hidden, inter, c_bf16, st);
    if (rc) return rc;
    rc = dispatch_unpack_e4m3_k2(k2_3, cb3, static_cast<const uint32_t*>(t3), wq8, hidden, inter, 1.f / wscale3, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq3, cb, m_pad, hidden, inter, c_bf16, st);
    if (rc) return rc;
    const size_t epi_smem = (size_t)inter * 2;
    if (c_bf16)
        rot_out_pair_swiglu_rot_in_quant_e4m3_kernel<__nv_bfloat16><<<m, 256, epi_smem, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(ca), reinterpret_cast<const __nv_bfloat16*>(cb),
            static_cast<const half*>(svh1), static_cast<const half*>(b1), rs1, wscale1 / 448.f,
            static_cast<const half*>(svh3), static_cast<const half*>(b3), rs3, wscale3 / 448.f,
            static_cast<const half*>(suh2), xq, rs2, inter);
    else
        rot_out_pair_swiglu_rot_in_quant_e4m3_kernel<float><<<m, 256, epi_smem, st>>>(
            reinterpret_cast<const float*>(ca), reinterpret_cast<const float*>(cb), static_cast<const half*>(svh1),
            static_cast<const half*>(b1), rs1, wscale1 / 448.f, static_cast<const half*>(svh3),
            static_cast<const half*>(b3), rs3, wscale3 / 448.f, static_cast<const half*>(suh2), xq, rs2, inter);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    const size_t pad_bytes = (size_t)(m_pad - m);
    if (pad_bytes && cudaMemsetAsync(xq + (size_t)m * inter, 0, pad_bytes * inter, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    rc = dispatch_unpack_e4m3_k2(k2_2, cb2, static_cast<const uint32_t*>(t2), wq8, inter, hidden, 1.f / wscale2, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, ca, m_pad, inter, hidden, c_bf16, st);
    if (rc) return rc;
    out.ca = ca;
    out.rs2 = rs2;
    out.wscale2 = wscale2;
    out.c_bf16 = c_bf16;
    return 0;
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_ffn(
    const void* x, int x_dtype, const void* t1, const void* suh1, const void* svh1, const void* b1, const void* t3,
    const void* suh3, const void* svh3, const void* b3, const void* t2, const void* suh2, const void* svh2,
    const void* b2, void* y, int y_dtype, int m, int hidden, int inter, int k2_1, int cb1, int k2_3, int cb3,
    int k2_2, int cb2, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > kQuantMaxK ||
        inter > kQuantMaxK || !shape_ok_k2(hidden, inter, k2_1, cb1) || !shape_ok_k2(hidden, inter, k2_3, cb3) ||
        !shape_ok_k2(inter, hidden, k2_2, cb2) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !t1 || !suh1 ||
        !svh1 || !t3 || !suh3 || !svh3 || !t2 || !suh2 || !svh2 || !y || !scratch ||
        scratch_bytes < ffn_fp8_scratch_bytes(m, hidden, inter))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    FfnFp8Out o{};
    int rc = ffn_fp8_prepare(x, x_dtype, t1, suh1, svh1, b1, t3, suh3, svh3, b3, t2, suh2, m, hidden, inter, k2_1,
                             cb1, k2_3, cb3, k2_2, cb2, scratch, st, o);
    if (rc) return rc;
    if (o.c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(o.ca), static_cast<const half*>(svh2),
                               static_cast<const half*>(b2), y, y_dtype, m, hidden, 1, st, o.rs2, o.wscale2 / 448.f);
    return rotate_out(reinterpret_cast<const float*>(o.ca), static_cast<const half*>(svh2), static_cast<const half*>(b2),
                      y, y_dtype, m, hidden, 1, st, false, o.rs2, o.wscale2 / 448.f);
}

// Fused FP8 SwiGLU FFN + the layer's post-FFN residual/norm sandwich (see gb_exl3_prefill_pinned_ffn_rmsnorm_add_norm):
// w2's finished epilogue runs `rotate_out_rmsnorm_add_norm` over its bf16 / fp32 GEMM output with w2's dequant scales,
// bit-identical to `forward_prefill_pinned_fp8_ffn` storing BF16 `mlp_out` followed by `lfm3_ops::rmsnorm_add_norm`.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_ffn_rmsnorm_add_norm(
    const void* x, int x_dtype, const void* t1, const void* suh1, const void* svh1, const void* b1, const void* t3,
    const void* suh3, const void* svh3, const void* b3, const void* t2, const void* suh2, const void* svh2,
    const void* b2, void* resid, const void* gamma1, const void* gamma2, void* normed, float eps, int m, int hidden,
    int inter, int k2_1, int cb1, int k2_3, int cb3, int k2_2, int cb2, void* scratch, size_t scratch_bytes,
    void* stream) {
    if (m < 1 || hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > kQuantMaxK ||
        inter > kQuantMaxK || !shape_ok_k2(hidden, inter, k2_1, cb1) || !shape_ok_k2(hidden, inter, k2_3, cb3) ||
        !shape_ok_k2(inter, hidden, k2_2, cb2) || !dtype_ok(x_dtype) || !x || !t1 || !suh1 || !svh1 || !t3 ||
        !suh3 || !svh3 || !t2 || !suh2 || !svh2 || !resid || !gamma1 || (gamma2 != nullptr && !normed) || !scratch ||
        scratch_bytes < ffn_fp8_scratch_bytes(m, hidden, inter))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    FfnFp8Out o{};
    int rc = ffn_fp8_prepare(x, x_dtype, t1, suh1, svh1, b1, t3, suh3, svh3, b3, t2, suh2, m, hidden, inter, k2_1,
                             cb1, k2_3, cb3, k2_2, cb2, scratch, st, o);
    if (rc) return rc;
    if (o.c_bf16)
        return rotate_out_rmsnorm_add_norm<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(o.ca), static_cast<const half*>(svh2),
            static_cast<const half*>(b2), o.rs2, o.wscale2 / 448.f, static_cast<uint16_t*>(resid),
            static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2),
            static_cast<uint16_t*>(normed), m, hidden, eps, st);
    return rotate_out_rmsnorm_add_norm<float>(
        reinterpret_cast<const float*>(o.ca), static_cast<const half*>(svh2), static_cast<const half*>(b2), o.rs2,
        o.wscale2 / 448.f, static_cast<uint16_t*>(resid), static_cast<const uint16_t*>(gamma1),
        static_cast<const uint16_t*>(gamma2), static_cast<uint16_t*>(normed), m, hidden, eps, st);
}

// Fused single-linear + post-operator norm sandwich (o_proj / conv.out_proj): `gb_exl3_prefill_pinned`'s four steps
// with its final `rotate_out` replaced by `rotate_out_rmsnorm_add_norm` (bf16 GEMM output bits folded straight into
// the residual add + next norm). Bit-identical to `gb_exl3_prefill_pinned` writing BF16 `y` followed by
// `lfm3_ops::rmsnorm_add_norm(y, gamma1, resid, gamma2, normed)`. `gamma2` and `normed` both null skips the second
// norm; `resid` is updated in place and must not alias `normed`. Any `bits` / codebook the fp16 arm takes.
GB_EXPORT int gb_exl3_prefill_pinned_rmsnorm_add_norm(
    const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh, const void* bias, void* resid,
    const void* gamma1, const void* gamma2, void* normed, float eps, int m, int k, int n, int bits, int codebook,
    void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || !shape_ok(k, n, bits, codebook) || !dtype_ok(x_dtype) || n > kQuantMaxK || !x || !trellis || !suh ||
        !svh || !resid || !gamma1 || (gamma2 != nullptr && !normed) || !scratch ||
        scratch_bytes < gb_exl3_prefill_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    char* s = static_cast<char*>(scratch);
    void* xh = s;
    void* w = s + align256((size_t)m * k * 2);
    void* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n * 2);
    int rc = gb_exl3_rotate_in(x, x_dtype, suh, xh, m, k, stream);
    if (!rc) rc = gb_exl3_reconstruct(trellis, w, k, n, bits, codebook, stream);
    if (!rc) rc = gb_exl3_prefill_gemm_pinned(xh, w, c, m, k, n, stream);
    if (!rc)
        rc = rotate_out_rmsnorm_add_norm<float>(
            static_cast<const float*>(c), static_cast<const half*>(svh), static_cast<const half*>(bias), nullptr, 1.f,
            static_cast<uint16_t*>(resid), static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2),
            static_cast<uint16_t*>(normed), m, n, eps, gb_stream(stream));
    return rc;
}

// Fused single-linear + post-operator norm sandwich, E4M3 arm (see gb_exl3_prefill_pinned_rmsnorm_add_norm):
// `gb_exl3_prefill_pinned_fp8`'s steps with the final rotate_out folded into `rotate_out_rmsnorm_add_norm` over the
// bf16 / fp32 `c` plane and its per-row dequant scales. Bit-identical to `gb_exl3_prefill_pinned_fp8` with BF16
// output followed by `lfm3_ops::rmsnorm_add_norm`. Any k2 (including the half-integer rates) and codebook.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_rmsnorm_add_norm(
    const void* x, int x_dtype, const void* trellis, const void* suh, const void* svh, const void* bias, void* resid,
    const void* gamma1, const void* gamma2, void* normed, float eps, int m, int k, int n, int k2, int codebook,
    void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        k > kQuantMaxK || n > kQuantMaxK || !x || !trellis || !suh || !svh || !resid || !gamma1 ||
        (gamma2 != nullptr && !normed) || !scratch || scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        x, x_dtype, static_cast<const half*>(suh), xq, rs, k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rotate_out_rmsnorm_add_norm<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, rs, wscale / 448.f, static_cast<uint16_t*>(resid),
            static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2),
            static_cast<uint16_t*>(normed), m, n, eps, st);
    return rotate_out_rmsnorm_add_norm<float>(
        reinterpret_cast<const float*>(c), sv, bi, rs, wscale / 448.f, static_cast<uint16_t*>(resid),
        static_cast<const uint16_t*>(gamma1), static_cast<const uint16_t*>(gamma2), static_cast<uint16_t*>(normed), m,
        n, eps, st);
}

// Test/debug hook: gb_exl3_prefill_pinned_fp8 with the pre-fusion two-launch input stage (rotate_in_kernel into the
// scratch's xh, then quant_rows_e4m3_kernel). Its output must equal the fused path bit for bit; the parity test uses
// it as the reference.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_unfused(const void* x, int x_dtype, const void* trellis, const void* suh,
                                                 const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                                                 int n, int k2, int codebook, void* scratch, size_t scratch_bytes,
                                                 void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        !dtype_ok(y_dtype) || k > kQuantMaxK || !x || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    half* xh = reinterpret_cast<half*>(s);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    int rc = rotate_in(x, x_dtype, suh, xh, m, k, st);
    if (rc) return rc;
    quant_rows_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(xh, xq, rs, k);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, 1, st, rs, wscale / 448.f);
    return rotate_out(reinterpret_cast<const float*>(c), sv, bi, y, y_dtype, m, n, 1, st, false, rs, wscale / 448.f);
}

// --- the fused Q epilogue's entry points (wave-4 minion 1) ---------------------------------------------------------
//
// `gb_exl3_rotate_out_q`: `rot_out` + the query RoPE rotation over a caller's fp32 GEMM output in one launch. `q` is
// `[m, n]` fp16, `n` a multiple of 512 (a head), `table_stride` the rope table's lane count (32, the 64-wide rope's pair
// count). Its bits are `gb_exl3_rotate_out` followed by the query RoPE rotation (`do_rot` = the `q4_cache` flag).
static bool qrope_shape_ok(int m, int n, int table_stride) {
    return m >= 1 && n > 0 && n % 512 == 0 && table_stride == 32;
}

GB_EXPORT int gb_exl3_rotate_out_q(const void* c, const void* svh, const void* bias, void* q, int m, int n, int sk,
                                   const void* cos, const void* sin, int table_stride, int pos0, int pos_step,
                                   int do_rot, const void* row_pos, void* stream) {
    if (!qrope_shape_ok(m, n, table_stride) || sk < 1 || !c || !svh || !q || !cos || !sin)
        return (int)cudaErrorInvalidValue;
    return rotate_out_q(static_cast<const float*>(c), static_cast<const half*>(svh), static_cast<const half*>(bias),
                        static_cast<half*>(q), m, n, sk, nullptr, 1.f, static_cast<const float*>(cos),
                        static_cast<const float*>(sin), table_stride, pos0, pos_step, do_rot,
                        static_cast<const int*>(row_pos), gb_stream(stream));
}

// `gb_exl3_rotate_out` over a `c` of either dtype: `c_dtype` is the F16/BF16/F32 code (F32 is the fp16/decode arms'
// plane, BF16 the FP8 arm's). Same shapes, same arithmetic, so the two planes differ only by the store rounding they
// already carry. Test hook for the FP8 arm's bf16 intermediate.
GB_EXPORT int gb_exl3_rotate_out_c(const void* c, int c_dtype, const void* svh, const void* bias, void* y, int y_dtype,
                                   int m, int n, int sk, const void* rs, float wscale, void* stream) {
    if (m < 1 || n <= 0 || n % 128 || sk < 1 || !dtype_ok(c_dtype) || !dtype_ok(y_dtype) || !c || !svh || !y)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    const float* r = static_cast<const float*>(rs);
    if (c_dtype == BF16) return rotate_out_bf16(static_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, sk, st, r, wscale);
    if (c_dtype == F32) return rotate_out(static_cast<const float*>(c), sv, bi, y, y_dtype, m, n, sk, st, false, r, wscale);
    return (int)cudaErrorInvalidValue;
}

// `gb_exl3_rotate_out_q` over a `c` of either dtype (see gb_exl3_rotate_out_c).
GB_EXPORT int gb_exl3_rotate_out_q_c(const void* c, int c_dtype, const void* svh, const void* bias, void* q, int m, int n,
                                     int sk, const void* rs, float wscale, const void* cos, const void* sin,
                                     int table_stride, int pos0, int pos_step, int do_rot, const void* row_pos,
                                     void* stream) {
    if (!qrope_shape_ok(m, n, table_stride) || sk < 1 || !dtype_ok(c_dtype) || !c || !svh || !q || !cos || !sin)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    const float* r = static_cast<const float*>(rs);
    const float* ct = static_cast<const float*>(cos);
    const float* nt = static_cast<const float*>(sin);
    const int* rp = static_cast<const int*>(row_pos);
    if (c_dtype == BF16)
        return rotate_out_q_bf16(static_cast<const __nv_bfloat16*>(c), sv, bi, static_cast<half*>(q), m, n, sk, r, wscale,
                                 ct, nt, table_stride, pos0, pos_step, do_rot, rp, st);
    if (c_dtype == F32)
        return rotate_out_q(static_cast<const float*>(c), sv, bi, static_cast<half*>(q), m, n, sk, r, wscale, ct, nt,
                            table_stride, pos0, pos_step, do_rot, rp, st);
    return (int)cudaErrorInvalidValue;
}

// The FP8 prefill with the Q epilogue folded in: identical to `gb_exl3_prefill_pinned_fp8` (same four steps, same
// numerics) except that its last step is `rot_out_q_rope_f16_kernel`, so the fp16 query is written once instead of being
// written and read back. `cos` / `sin` are the rope tables (`[*, table_stride]`), `do_rot` the q4-cache flag, `row_pos`
// (when not null) one position a row.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_qrope(const void* x, int x_dtype, const void* trellis, const void* suh,
                                               const void* svh, const void* bias, void* y, int m, int k, int n,
                                               int k2, int codebook, void* scratch, size_t scratch_bytes,
                                               const void* cos, const void* sin, int table_stride, int pos0,
                                               int pos_step, int do_rot, const void* row_pos, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        k > kQuantMaxK || !x || !trellis || !suh || !svh || !y || !scratch || !cos || !sin ||
        !qrope_shape_ok(m, n, table_stride) || scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int m_pad = fp8_m_pad(m);
    char* s = static_cast<char*>(scratch);
    __nv_fp8_e4m3* wq8 = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2));
    __nv_fp8_e4m3* xq = reinterpret_cast<__nv_fp8_e4m3*>(s + align256((size_t)m * k * 2) + align256((size_t)k * n));
    char* c = s + align256((size_t)m * k * 2) + align256((size_t)k * n) + align256((size_t)m_pad * k);
    float* rs = reinterpret_cast<float*>(c + fp8_c_bytes(m_pad, n));
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        x, x_dtype, static_cast<const half*>(suh), xq, rs, k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), wq8, k, n, 1.f / wscale, st);
    if (rc) return rc;
    rc = run_fp8_gemm(wq8, xq, c, m_pad, k, n, c_bf16, st);  // A = W_q [n, k], B = xq [k, m_pad], C [n, m_pad]
    if (rc) return rc;
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    half* q = static_cast<half*>(y);
    const float* ct = static_cast<const float*>(cos);
    const float* snt = static_cast<const float*>(sin);
    const int* rp = static_cast<const int*>(row_pos);
    if (c_bf16)
        return rotate_out_q_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, q, m, n, 1, rs, wscale / 448.f, ct,
                                 snt, table_stride, pos0, pos_step, do_rot, rp, st);
    return rotate_out_q(reinterpret_cast<const float*>(c), sv, bi, q, m, n, 1, rs, wscale / 448.f, ct, snt,
                        table_stride, pos0, pos_step, do_rot, rp, st);
}

// Fused rot_out_wide + residual add + rmsnorm for a 4096-column row: `hidden[r] = bf16(bf16(hidden[r]) +
// bf16(rot_out(c)[r]))`, `norm_out[r] = bf16((hidden[r] * inv) * norm_w)` with `inv = 1 / sqrtf(ss / 4096 + eps)`.
// Bit-identical to `rot_out_wide` (bf16 store) followed by glue.cu's `ew_vec_k<OpAdd>` on `hidden` followed by
// `rmsnorm_k<false>` on `hidden`. `c` is bf16 (`BF16`) or fp32 (`F32`); `hidden`, `norm_w`, `norm_out` are bf16;
// `bias` and `rs` may be null. One launch, 75.6 MB read + 75.6 MB written at M = 4096 instead of 252 MB extra traffic.
GB_EXPORT int gb_exl3_rot_out_wide_add_rmsnorm(const void* c, int c_dtype, const void* svh, const void* bias,
                                               void* hidden, const void* norm_w, void* norm_out, const void* rs,
                                               float wscale, int m, int n, float eps, void* stream) {
    if (m < 1 || n != 4096 || (c_dtype != BF16 && c_dtype != F32) || !c || !svh || !hidden || !norm_w || !norm_out)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    const float* rsp = static_cast<const float*>(rs);
    if (c_dtype == BF16)
        return rot_out_wide_add_rmsnorm_launch<__nv_bfloat16>(
            static_cast<const __nv_bfloat16*>(c), sv, bi, static_cast<uint16_t*>(hidden),
            static_cast<const uint16_t*>(norm_w), static_cast<uint16_t*>(norm_out), rsp, wscale, m, n, eps, st);
    return rot_out_wide_add_rmsnorm_launch<float>(static_cast<const float*>(c), sv, bi,
                                                  static_cast<uint16_t*>(hidden),
                                                  static_cast<const uint16_t*>(norm_w),
                                                  static_cast<uint16_t*>(norm_out), rsp, wscale, m, n, eps, st);
}
