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
#include <cstring>
#include <mutex>
#include <vector>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include "common.cuh"
#include "cuda_caps.cuh"
#include "pdl.cuh"
#include "exl3_linear_decode.cuh"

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

// The finished outputs of one row's 128 columns from their fp32 sums (4 a lane): H / sqrt(128), * svh, + bias.
// Uses explicit rounding intrinsics so linear_kernel, linear_grouped_kernel, rot_out_kernel, and rot_out_n_kernel emit
// identical PTX regardless of whether svh/bias come from __restrict__ parameters or a descriptor struct (matching sm_120/121's
// 4-lane fma codegen bit-for-bit, and sm_86/89/90's single-kernel codegen bit-for-bit).
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
    if (bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        constexpr int first_fma = 0;             // sm_120 / sm_121: every lane contracts
#else
        constexpr int first_fma = 1;             // sm_86 / sm_89 / sm_90: lane 0 mul-mul-add, lanes 1..3 fma
        v[0] = __fadd_rn(__fmul_rn(__fmul_rn(v[0], HAD_SCALE), __half2float(__ldg(svh + col))),
                         __half2float(bias[col]));
#endif
#pragma unroll
        for (int j = first_fma; j < 4; ++j)
            v[j] = __fmaf_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)),
                             __half2float(bias[col + j]));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)));
    }
}

// A lane's words of one k step: at 1 / 1.5 / 2 / 2.5 / 3 / 3.5 / 5 bits (K2 = 2, 3, 4, 5, 6, 7, 10) the warp loads the
// step together (one coalesced 32-lane row at a time) and each lane takes its words by shuffle out of the step's JN * TW
// words (3 bits 16 -> 6 words, 5 bits 24 -> 10 words, cutting L1 traffic and register pressure on non-power-of-two rates).
// 4 and 6 bits (K2 = 8, 12) already align cleanly to 2 / 3 words per lane and are faster without shuffle extraction on GB10;
// 7 and 8 bits (K2 > 12) load per tile instead (PF is false).
template <int K2>
__host__ __device__ constexpr bool step_shuffled() {
    return K2 == 2 || K2 == 4 || K2 == 3 || K2 == 5 || K2 == 6 || K2 == 7 || K2 == 10;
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

// One j of a shuffled step (K2 = 3, 5, 6, 7, 8, 10, 12): the lane's words of tile j out of the step's JN * TW words,
// one shuffle a word when a tile stays inside one 32-lane row and two when it can spill into the next. `lane` fixes the
// lane's first word (`lane_start`), so the requested word is j * TW + (word + q) % TW — the words the per-lane form
// loads. TW is 12 / 20 / 24 / 28 / 32 / 40 / 48 and (j * TW) % 32 + TW <= 64 for every j, so a tile starts in one of
// the step's 32-lane rows (compile time from j) and spans at most the next one: the shuffle source lane is the
// runtime index.
template <int K2, int J, int SR, int LW>
__device__ __forceinline__ void step_lane_words_half(const uint32_t (&raw)[SR], int lane, uint32_t (&w)[LW]) {
    constexpr int TW = tile_words<K2>();
    constexpr int W0 = (J * TW) / 32;
    constexpr bool SPILL = ((J * TW) % 32) + TW > 32;   // a lane's last word can land in row W0 + 1
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int q = 0; q < LW; ++q) {
        const int idx = J * TW + (word + q) % TW;
        const uint32_t a = __shfl_sync(0xffffffffu, raw[W0], idx & 31);
        if constexpr (SPILL) {
            static_assert(W0 + 1 < SR, "a spilling tile's second 32-lane row must be loaded");
            const uint32_t b = __shfl_sync(0xffffffffu, raw[W0 + 1], idx & 31);
            w[q] = (idx < (W0 + 1) * 32) ? a : b;
        } else {
            w[q] = a;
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
    } else if constexpr (step_shuffled<K2>()) {
        (void)prev;
        constexpr int SR = step_regs<K2, JN>();
        // cases past JN (JN = 4 in a two-sweep launch) are not instantiated: their 32-lane rows are not loaded
        switch (j) {
            case 0: step_lane_words_half<K2, 0, SR, LW>(raw, lane, w); break;
            case 1: step_lane_words_half<K2, 1, SR, LW>(raw, lane, w); break;
            case 2: step_lane_words_half<K2, 2, SR, LW>(raw, lane, w); break;
            case 3: step_lane_words_half<K2, 3, SR, LW>(raw, lane, w); break;
            case 4:
                if constexpr (JN > 4) step_lane_words_half<K2, 4, SR, LW>(raw, lane, w);
                break;
            case 5:
                if constexpr (JN > 4) step_lane_words_half<K2, 5, SR, LW>(raw, lane, w);
                break;
            case 6:
                if constexpr (JN > 4) step_lane_words_half<K2, 6, SR, LW>(raw, lane, w);
                break;
            default:
                if constexpr (JN > 4) step_lane_words_half<K2, 7, SR, LW>(raw, lane, w);
                break;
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

// Same arithmetic as rot_out_kernel, a block's worth of rows and 8 warps of 128 columns at a time: the launch grid is
// (M / kRotRows, ceil(N / 1024)) instead of (M, ceil(N / 512)), so a wide prefill slice issues 8x fewer blocks and each
// warp reuses its svh / bias columns across kRotRows rows (the loads stay L1 hot, the stores coalesce the same way).
// The per-row body is rot_out_kernel's source unchanged (finish(), same load and add order, same store), so the bits are
// the narrow kernel's bit for bit. `rs` (when not null) multiplies the finish by rs[row] * wscale: the FP8 prefill's
// dequantization scale (per-row activation scale times the weight scale), which the narrow kernel never needs.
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

// Streaming store of one row's 4 finished values (see rot_out_wide_kernel): `y` is read once by the next layer, so its
// lines should leave L2 first instead of displacing the `c` plane the same launch is still reading.
__device__ __forceinline__ void store4_cs(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        __stcs(reinterpret_cast<float4*>(static_cast<float*>(p) + i), make_float4(v[0], v[1], v[2], v[3]));
    } else {
        uint2 u;
        if (dtype == BF16) {
            __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
            u.x = *reinterpret_cast<uint32_t*>(&a);
            u.y = *reinterpret_cast<uint32_t*>(&b);
            __stcs(reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i), u);
        } else {
            half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
            u.x = *reinterpret_cast<uint32_t*>(&a);
            u.y = *reinterpret_cast<uint32_t*>(&b);
            __stcs(reinterpret_cast<uint2*>(static_cast<half*>(p) + i), u);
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
__global__ void __launch_bounds__(256) rot_out_wide_kernel(const CT* __restrict__ c, const half* __restrict__ svh,
                                                           const half* __restrict__ bias, void* __restrict__ y,
                                                           int y_dtype, int M, int N, int SK,
                                                           const float* __restrict__ rs, float wscale) {
    pdl_wait();                                  // c is the predecessor's output; first, early exits included
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = ((int)blockIdx.y * 8 + warp) * 128 + 4 * lane;
    if (col >= N) return;
    const int r0 = (int)blockIdx.x * kRotRows;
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
        store4_cs(y, y_dtype, at, v);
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
template <int K2, int CB, int WK, int NT, int H, bool FUSE = false, bool FRAG_ARG = (NT >= 2)>
__device__ __forceinline__ void linear_block(
    const half* __restrict__ xh, const uint32_t* __restrict__ T, long long stride_k, long long stride_nb,
    const half* __restrict__ svh, const half* __restrict__ bias, void* __restrict__ y, int y_dtype,
    float* __restrict__ Z, int M, int K, int N, int SK, int ZM, int nb, int split,
    const void* __restrict__ x_raw = nullptr, int x_dtype = 0, const half* __restrict__ suh = nullptr) {
    // ZM (lane E, the TP splits): write every split's fp32 partials to Z and finish nothing, also when SK == 1 (a rank's share of a
    // parent's K splits can be one split). The partials are the same sums the finishing paths use: the warp-order sum per split.
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr bool FRAG = FRAG_ARG;                           // A fragments in rot_in_frag order; false: plain row-major (pre-rotated)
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
template <int K2, int CB, int WK, int NT, int H, bool FUSE = false, bool FRAG_ARG = (NT >= 2)>
__global__ void __launch_bounds__(WK * 32, (NT == 1 && H == 1 && WK == 4) ? 3 : 1) linear_kernel(
    const half* __restrict__ xh, const uint32_t* __restrict__ T, long long stride_k, long long stride_nb,
    const half* __restrict__ svh, const half* __restrict__ bias, void* __restrict__ y, int y_dtype,
    float* __restrict__ Z, int M, int K, int N, int SK, int ZM,
    const void* __restrict__ x_raw, int x_dtype, const half* __restrict__ suh) {
    linear_block<K2, CB, WK, NT, H, FUSE, FRAG_ARG>(xh, T, stride_k, stride_nb, svh, bias, y, y_dtype, Z, M, K, N, SK, ZM,
                                                     blockIdx.x, blockIdx.y, x_raw, x_dtype, suh);
}

struct LinDesc { const half* xh; const uint32_t* T; const half* svh; const half* bias; void* y; float* Z; int N; };
constexpr int kMaxGrouped = 8;
struct LinGroup { int n; int M; int K; int SK; int ZM; int y_dtype; LinDesc d[kMaxGrouped]; };

// n INDEPENDENT layers of one K, one plan (SK, WK), one width and one row count in one launch (Inkling-2-Mini's attention
// projections): block x is a (layer, 128-column tile) pair, layer by layer in order, block y the K split; each block runs the
// single kernel's block body on its layer's pointers, so the partials are the single launches' bit for bit. Five narrow layers
// launched one at a time each fill a fraction of the card (32 of 82 SMs for 2304 x 1024); together they fill it.
// The 4-warp one-pass block asks for the single kernel's 3 blocks an SM so both compile under the same register cap.
template <int K2, int CB, int WK, int NT, int H>
__global__ void __launch_bounds__(WK * 32, (NT == 1 && H == 1 && WK == 4) ? 3 : 1) linear_grouped_kernel(LinGroup g) {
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
template <int K2, int CB>
__global__ void __launch_bounds__(32) unpack_kernel(const uint32_t* __restrict__ T, half* __restrict__ W, int N,
                                                    int64_t stride_k, int64_t stride_nb) {
    const int kt = blockIdx.y, nt = blockIdx.x, lane = threadIdx.x;
    uint32_t w[lane_words<K2>()];
    ldg_lane_words<K2>(T + kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>(), lane, w);
    uint32_t b[2][2];
    decode_lane<K2, CB>(w, lane, b[0], b[1]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = b[j >> 2][(j >> 1) & 1];
        const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
        W[(size_t)(kt * 16 + value_row(lane, j)) * N + nt * 16 + value_col(lane, j)] = __ushort_as_half(h);
    }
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
    bool nt1 = false;                                        // force the one-pass (plain row-major input) kernel for m > 16 (forward_pre)
    bool plain_multi = false;                                // m > 16, plain row-major pre-rotated input: multi-pass kernel with FRAG=false
    const void* x_raw = nullptr;                             // non-null: fuse rot_in inline inside linear_kernel (NT == 1, H == 1)
    int x_dtype = 0;
    const half* suh = nullptr;
};

// Tri-state test/debug hook for inline rot_in fusion: 0 = auto (default), < 0 = force unfused (separate rot_in_kernel),
// > 0 = force fused for any mathematically legal 1..16-row launch whose split tile fits default 44 KiB shared memory.
static std::atomic<int> g_rot_in_fuse_mode{0};

// On auto, fuse only narrow low-row decode launches (`m <= 2 && n <= 4096`) where shared-memory rotation fits alongside
// 3 blocks/SM occupancy (`WK = 4`); wider `m` on `o_proj`/`q_proj` drops occupancy from 3 -> 1 block/SM if forced into
// 25-33 KiB smem. Explicit `mode > 0` still allows testing any legal 1..16-row launch up to 44 KiB.
inline bool should_fuse_rot_in(int m, int k, int n, int sk, int wk) {
    (void)wk;
    const int mode = g_rot_in_fuse_mode.load(std::memory_order_relaxed);
    if (mode < 0) return false;
    if (m < 1 || m > 16 || sk < 1 || k % sk != 0) return false;
    const int ks = k / sk;
    if (ks % 128 != 0) return false;
    const size_t rot_smem = (size_t)m * (size_t)(ks + 8) * sizeof(half);
    if (mode > 0) return rot_smem <= 44 * 1024;
    if (m > 2 || n > 4096) return false;
    return rot_smem <= 44 * 1024;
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
        const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 7) / 8));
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
    const dim3 grid((unsigned)((m + kRotRows - 1) / kRotRows), (unsigned)((n / 128 + 7) / 8));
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

template <int K2, int CB, int NT, int H, bool FRAG_ARG = (NT >= 2)>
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
        launch_k(a.pdl, linear_kernel<K2, CB, 4, NT, H, false, FRAG_ARG>, grid, dim3(128),
                 (size_t)4 * rh * RC * sizeof(float) + stage, st, a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.bias, a.y,
                 a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode, nullptr, 0, nullptr);
    } else {
        launch_k(a.pdl, linear_kernel<K2, CB, 8, NT, H, false, FRAG_ARG>, grid, dim3(256),
                 (size_t)8 * rh * RC * sizeof(float) + stage, st, a.xh, a.T, a.stride_k, a.stride_nb, a.svh, a.bias, a.y,
                 a.y_dtype, a.Z, a.M, a.K, a.N, a.plan.sk, a.zmode, nullptr, 0, nullptr);
    }
}

// Plain row-major multi-pass decode (m > 16 on a pre-rotated input, forward_pre): the same linear_kernel with FRAG=false, so
// a block reads its rows straight from `xh` with the multi-pass kernel's row order and bits (row invariance makes it the
// fragment-order path's bits). Instantiations are narrowed to the Muse-Glimmer widths (Mul1 4/5/6-bit, wk 4) and the
// sweep count `sweeps_of` actually selects per NT (NT=2: H=1; NT=3,4: H=2): 9 kernels, every one with 0 spill bytes (the
// H=1 NT=3/4 combinations `sweeps_of` never picks spill their doubled accumulators; instantiating them would fail the
// spill gate for dead code).
template <int K2, int CB, int NT>
void launch_plain_multi_nt(const LinArgs& a, const dim3& grid, int rh, cudaStream_t st) {
    launch_linear_nt<K2, CB, NT, sweeps_of<K2, CB>(NT), false>(a, grid, rh, st);
}

template <int K2, int CB>
void launch_plain_multi(const LinArgs& a, const dim3& grid, int rh, int nt, cudaStream_t st) {
    switch (nt) {
        case 4: launch_plain_multi_nt<K2, CB, 4>(a, grid, rh, st); break;
        case 3: launch_plain_multi_nt<K2, CB, 3>(a, grid, rh, st); break;
        case 2: launch_plain_multi_nt<K2, CB, 2>(a, grid, rh, st); break;
        default: break;
    }
}

template <int K2, int CB>
int launch_linear(const LinArgs& a, cudaStream_t st) {
    const int nt = a.nt1 ? 1 : group_tiles(a.M);
    if (a.x_raw != nullptr && (nt != 1 || sweeps_of<K2, CB>(1) != 1)) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)(a.N / 128), (unsigned)a.plan.sk);
    const int rh = a.M < 8 ? a.M : 8;
    if (a.plain_multi) {
        if constexpr (CB == 2 && (K2 == 8 || K2 == 10 || K2 == 12)) {
            launch_plain_multi<K2, CB>(a, grid, rh, nt, st);
        } else {
            return (int)cudaErrorInvalidValue;
        }
    } else {
        switch (nt) {
            case 4: launch_linear_nt<K2, CB, 4, sweeps_of<K2, CB>(4)>(a, grid, rh, st); break;
            case 3: launch_linear_nt<K2, CB, 3, sweeps_of<K2, CB>(3)>(a, grid, rh, st); break;
            case 2: launch_linear_nt<K2, CB, 2, sweeps_of<K2, CB>(2)>(a, grid, rh, st); break;
            default: launch_linear_nt<K2, CB, 1, sweeps_of<K2, CB>(1)>(a, grid, rh, st); break;
        }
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
        v[0] = __fadd_rn(__fmul_rn(__fmul_rn(v[0], HAD_SCALE), __half2float(__ldg(svh + col))), __half2float(bias[col]));
#endif
#pragma unroll
        for (int j = first_fma; j < 4; ++j)
            v[j] = __fmaf_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)), __half2float(bias[col + j]));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)));
    }
}

template <bool FRAG>
__global__ void __launch_bounds__(128) rot_in_n_kernel(RotInBatch b, int x_dtype, int M) {
    pdl_wait();
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if ((int)blockIdx.z >= b.n || blk * 128 >= b.k) return;
    const RotInDesc r = b.d[blockIdx.z];
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(r.suh, F16, k, s);
    load4(r.x, x_dtype, (size_t)(FRAG ? min(row, M - 1) : row) * b.k + k, v);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    if constexpr (FRAG) {
        // same fragment order as rot_in_frag_kernel (see there): whole 16-row tiles, rows past M repeat row M - 1
        const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = b.k >> 4;
        uint32_t* const xf = reinterpret_cast<uint32_t*>(r.xh);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
                *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    } else {
        store4(r.xh, F16, (size_t)row * b.k + k, v);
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

// n independent rot_in of one k in one launch: xh[i] [m, k] fp16 = (x[i] * suh[i]) H / sqrt(128); 1..=16 rows write the plain
// row-major form (bit for bit n calls of gb_exl3_rotate_in), 17..=64 rows write the decode kernel's fragment order for its
// multi-pass launches (bit for bit n calls of the frag rotation, see rot_in_frag_kernel).
GB_EXPORT int gb_exl3_rotate_in_n(const void* const* x, int x_dtype, const void* const* suh, void* const* xh, int n, int m, int k,
                                  void* stream) {
    if (n < 1 || n > kMaxBatch || m < 1 || m > 64 || k <= 0 || k % 128 || !dtype_ok(x_dtype)) return (int)cudaErrorInvalidValue;
    RotInBatch b;
    b.n = n;
    b.k = k;
    for (int i = 0; i < n; ++i) {
        if (!x[i] || !suh[i] || !xh[i]) return (int)cudaErrorInvalidValue;
        b.d[i] = RotInDesc{x[i], (const half*)suh[i], (half*)xh[i]};
    }
    if (m <= 16) {
        const dim3 grid((unsigned)m, (unsigned)((k / 128 + 3) / 4), (unsigned)n);
        return launch_k(pdl_exl3(), rot_in_n_kernel<false>, grid, dim3(128), 0, gb_stream(stream), b, x_dtype, m);
    }
    const dim3 grid((unsigned)((m + 15) / 16 * 16), (unsigned)((k / 128 + 3) / 4), (unsigned)n);
    return launch_k(pdl_exl3(), rot_in_n_kernel<true>, grid, dim3(128), 0, gb_stream(stream), b, x_dtype, m);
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
// already, the caller's gb_exl3_rotate_in_n). frag_in: whether a pre-rotated xh above 16 rows is in the decode kernel's
// fragment order (true) or plain row-major (false: the one-pass kernel loops over 16-row passes, bit for bit the
// multi-pass kernel's rows).
static int linear_ex_impl(const void* x, int x_dtype, const void* trellis, int stride_n, const void* suh, const void* svh,
                          const void* bias, void* y, int y_dtype, int m, int k, int n, int bits, int codebook, int sk, int wk,
                          void* z, void* workspace, size_t workspace_bytes, cudaStream_t st, bool rotate, bool frag_in) {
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
    }
    const int tw = 8 * bits;
    LinArgs a{xh, static_cast<const uint32_t*>(trellis), (long long)(stride_n / 16) * tw, 8LL * tw, (const half*)svh,
              (const half*)bias, y, y_dtype, Z, m, k, n, p};
    a.zmode = z != nullptr;
    a.pdl = pdl_exl3();
    if (!rotate && group_tiles(m) >= 2 && !frag_in) {
        // Plain row-major pre-rotated input above 16 rows: the multi-pass kernel with FRAG=false decodes each weight tile
        // once per 16-row pass (row-identical bits to the fragment-order path). Instantiated for the Muse-Glimmer widths at
        // wk 4; any other width keeps the one-pass 16-row loop (re-reading the weights per pass).
        if (codebook == 2 && (bits == 4 || bits == 5 || bits == 6) && p.wk == 4) a.plain_multi = true;
        else a.nt1 = true;
    }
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
                          workspace_bytes, gb_stream(stream), true, true);
}

// gb_exl3_linear_ex on an input the caller rotated already: xh sits in the workspace's first bytes. 1..=16 rows use the plain
// row-major form; above 16 rows `frag` says whether xh is in rot_in_frag's fragment order (1, the batch's
// gb_exl3_rotate_in_n) or plain row-major (0: the one-pass kernel loops over 16-row passes, the forward_pre path). The same
// kernel, plan and partials as gb_exl3_linear_ex on the same trellis and svh, so the same bits; the rest of the contract is
// gb_exl3_linear_ex's (z: the partials, nothing finished; null: finished into y).
GB_EXPORT int gb_exl3_linear_ex_pre(const void* trellis, int stride_n, const void* svh, const void* bias, void* y, int y_dtype,
                                    int m, int k, int n, int bits, int codebook, int sk, int wk, void* z, void* workspace,
                                    size_t workspace_bytes, int frag, void* stream) {
    if (frag < 0 || frag > 1) return (int)cudaErrorInvalidValue;
    return linear_ex_impl(nullptr, 0, trellis, stride_n, nullptr, svh, bias, y, y_dtype, m, k, n, bits, codebook, sk, wk, z,
                          workspace, workspace_bytes, gb_stream(stream), false, frag != 0);
}

// Multi-pass grouped decode (m above 16 rows): the single kernel's NT = 2..4 16-row passes and sweeps_of, instantiated for
// the Mul1 4/5/6-bit widths (the Muse-Glimmer and Inkling-2-Mini decode widths). The fragment-order input is the batch's
// gb_exl3_rotate_in_n; every pass reuses its decoded weight tile.
template <int K2, int CB, int NT, int H>
int launch_grouped_nt(const LinGroup& g, const dim3& grid, int m, int wk, cudaStream_t st) {
    const int rh = m < 8 ? m : 8;
    constexpr int RC = (8 / H) * 16;
    const size_t stage = (H > 1 && g.ZM == 0) ? (size_t)16 * NT * 128 * sizeof(float) : 0;
    const size_t smem = (size_t)wk * rh * RC * sizeof(float) + stage;
    if (wk == 4) return launch_k(pdl_exl3(), linear_grouped_kernel<K2, CB, 4, NT, H>, grid, dim3(128), smem, st, g);
    if (wk == 8) return launch_k(pdl_exl3(), linear_grouped_kernel<K2, CB, 8, NT, H>, grid, dim3(256), smem, st, g);
    return (int)cudaErrorInvalidValue;
}

template <int K2, int CB>
int launch_grouped_multi(const LinGroup& g, const dim3& grid, int m, int wk, cudaStream_t st) {
    switch (group_tiles(m)) {
        case 2: return launch_grouped_nt<K2, CB, 2, sweeps_of<K2, CB>(2)>(g, grid, m, wk, st);
        case 3: return launch_grouped_nt<K2, CB, 3, sweeps_of<K2, CB>(3)>(g, grid, m, wk, st);
        case 4: return launch_grouped_nt<K2, CB, 4, sweeps_of<K2, CB>(4)>(g, grid, m, wk, st);
        default: return (int)cudaErrorInvalidValue;
    }
}

// n independent layers of one K, one plan (sk, wk) and one width, 1 <= m <= 64, in ONE launch of the decode kernel's blocks
// (linear_grouped_kernel): xh[i] [m, K] fp16 rotated already (the batch's gb_exl3_rotate_in_n: plain for m <= 16, fragment
// order above), the partials to z[i] [sk][m][n_i], nothing finished (gb_exl3_rotate_out_sk_n finishes them). Every layer's
// plan must be (sk, wk) (its own, so the block body reduces as its single launch would); above 16 rows the width must be
// Mul1 4/5/6-bit (the instantiated multi-pass group kernels). Anything else is refused. Same bits as n calls of
// gb_exl3_linear_ex_pre.
GB_EXPORT int gb_exl3_linear_grouped_pre(const void* const* xh, const void* const* trellis, const int* ns, const void* const* svh,
                                         const void* const* bias, void* const* y, void* const* z, int n, int m, int k, int bits,
                                         int codebook, int sk, int wk, int y_dtype, void* stream) {
    const bool multi_width = codebook == 2 && (bits == 4 || bits == 5 || bits == 6);
    if (n < 1 || n > kMaxGrouped || m < 1 || m > 64 || (m > 16 && !multi_width) || !shape_ok(k, 128, bits, codebook) ||
        !dtype_ok(y_dtype) || !ns || !plan_ok(k, sk, wk))
        return (int)cudaErrorInvalidValue;
    LinGroup g;
    g.n = n;
    g.M = m;
    g.K = k;
    g.SK = sk;
    g.ZM = 1;
    g.y_dtype = y_dtype;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        if (!xh[i] || !trellis[i] || !svh[i] || !y[i] || !z[i] || ns[i] <= 0 || ns[i] % 128 || !shape_ok(k, ns[i], bits, codebook))
            return (int)cudaErrorInvalidValue;
        const Plan p = plan_for(k, ns[i]);
        if (p.sk != sk || p.wk != wk) return (int)cudaErrorInvalidValue;
        g.d[i] = LinDesc{(const half*)xh[i], (const uint32_t*)trellis[i], (const half*)svh[i], (const half*)bias[i], y[i], (float*)z[i],
                         ns[i]};
        tiles += ns[i] / 128;
    }
    const dim3 grid((unsigned)tiles, (unsigned)sk);
    cudaStream_t st = gb_stream(stream);
    if (m <= 16) {
        const int rh = m < 8 ? m : 8;
        const size_t smem = (size_t)wk * rh * 128 * sizeof(float);   // launch_linear_nt's red for NT = 1, H = 1 (no stage under ZM)
#define GB_G(K2_, CB_)                                                                                                    \
        if (2 * bits == K2_ && codebook == CB_) {                                                                         \
            if (wk == 4) return launch_k(pdl_exl3(), linear_grouped_kernel<K2_, CB_, 4, 1, 1>, grid, dim3(128), smem, st, g); \
            return launch_k(pdl_exl3(), linear_grouped_kernel<K2_, CB_, 8, 1, 1>, grid, dim3(256), smem, st, g);          \
        }
        GB_EXL3_FOR_ALL(GB_G)
#undef GB_G
    } else if (multi_width) {
        if (bits == 4) return launch_grouped_multi<8, 2>(g, grid, m, wk, st);
        if (bits == 5) return launch_grouped_multi<10, 2>(g, grid, m, wk, st);
        return launch_grouped_multi<12, 2>(g, grid, m, wk, st);
    }
    return (int)cudaErrorInvalidValue;
}

// gb_exl3_linear_grouped_pre with an explicit plan (sk, wk) instead of each layer's own plan_for(k, n): the layers share one
// K, width and codebook and each n is a valid shape; plan_ok(k, sk, wk) is the only plan condition. When sk == 1 the grouped
// kernel finishes every layer's output in-kernel (ZM = 0: the single split's warps reduce, Hadamard, scale, bias and store
// y[i], no Z partials and no gb_exl3_rotate_out_sk_n launch); z may be null then. When sk > 1 the partials go to z[i]
// [sk][m][n_i] exactly as gb_exl3_linear_grouped_pre. Same bits as n calls of gb_exl3_linear_ex_pre at the same plan.
GB_EXPORT int gb_exl3_linear_grouped_plan_pre(const void* const* xh, const void* const* trellis, const int* ns,
                                              const void* const* svh, const void* const* bias, void* const* y,
                                              void* const* z, int n, int m, int k, int bits, int codebook, int sk,
                                              int wk, int y_dtype, void* stream) {
    const bool multi_width = codebook == 2 && (bits == 4 || bits == 5 || bits == 6);
    if (n < 1 || n > kMaxGrouped || m < 1 || m > 64 || (m > 16 && !multi_width) || !shape_ok(k, 128, bits, codebook) ||
        !dtype_ok(y_dtype) || !ns || !plan_ok(k, sk, wk))
        return (int)cudaErrorInvalidValue;
    LinGroup g;
    g.n = n;
    g.M = m;
    g.K = k;
    g.SK = sk;
    g.ZM = sk > 1 ? 1 : 0;
    g.y_dtype = y_dtype;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        if (!xh[i] || !trellis[i] || !svh[i] || !y[i] || (sk > 1 && !z[i]) || ns[i] <= 0 || ns[i] % 128 ||
            !shape_ok(k, ns[i], bits, codebook))
            return (int)cudaErrorInvalidValue;
        g.d[i] = LinDesc{(const half*)xh[i], (const uint32_t*)trellis[i], (const half*)svh[i], (const half*)bias[i], y[i],
                         sk > 1 ? (float*)z[i] : nullptr, ns[i]};
        tiles += ns[i] / 128;
    }
    const dim3 grid((unsigned)tiles, (unsigned)sk);
    cudaStream_t st = gb_stream(stream);
    if (m <= 16) {
        const int rh = m < 8 ? m : 8;
        const size_t smem = (size_t)wk * rh * 128 * sizeof(float);
#define GB_GP(K2_, CB_)                                                                                                   \
        if (2 * bits == K2_ && codebook == CB_) {                                                                         \
            if (wk == 4) return launch_k(pdl_exl3(), linear_grouped_kernel<K2_, CB_, 4, 1, 1>, grid, dim3(128), smem, st, g); \
            return launch_k(pdl_exl3(), linear_grouped_kernel<K2_, CB_, 8, 1, 1>, grid, dim3(256), smem, st, g);          \
        }
        GB_EXL3_FOR_ALL(GB_GP)
#undef GB_GP
    } else if (multi_width) {
        if (bits == 4) return launch_grouped_multi<8, 2>(g, grid, m, wk, st);
        if (bits == 5) return launch_grouped_multi<10, 2>(g, grid, m, wk, st);
        return launch_grouped_multi<12, 2>(g, grid, m, wk, st);
    }
    return (int)cudaErrorInvalidValue;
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

// W_q [K, N] as E4M3: one warp a 16x16 tile (the trellis words decode exactly as unpack_kernel's), the tile staged in
// shared memory so its 16 rows leave as 16-byte stores instead of the 2-byte scattered ones. `inv` = 1 / s_w.
// TRANSPOSE writes the row-major [N, K] form W_q^T that Ada (sm_89) cublasLt's TN FP8 GEMM takes as its A operand:
// each lane < 16 writes one row nt * 16 + lane of the transposed tile (16 contiguous E4M3 columns, kt * 16 .. +15).
template <int K2, int CB, bool TRANSPOSE>
__global__ void __launch_bounds__(32) unpack_e4m3_kernel(const uint32_t* __restrict__ T, __nv_fp8_e4m3* __restrict__ W,
                                                         int K, int N, int64_t stride_k, int64_t stride_nb, float inv) {
    const int kt = blockIdx.y, nt = blockIdx.x, lane = threadIdx.x;
    uint32_t w[lane_words<K2>()];
    ldg_lane_words<K2>(T + kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>(), lane, w);
    uint32_t b[2][2];
    decode_lane<K2, CB>(w, lane, b[0], b[1]);
    __shared__ __align__(16) __nv_fp8_storage_t tile[16][16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = b[j >> 2][(j >> 1) & 1];
        const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
        tile[value_row(lane, j)][value_col(lane, j)] =
            __nv_cvt_float_to_fp8(__half2float(__ushort_as_half(h)) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    __syncwarp();
    if (lane < 16) {                                 // N and K are multiples of 128, so a tile row is a whole 16-byte store
        if constexpr (TRANSPOSE) {
            uint4 u;
            unsigned char* p = reinterpret_cast<unsigned char*>(&u);
#pragma unroll
            for (int r = 0; r < 16; ++r) p[r] = static_cast<unsigned char>(tile[r][lane]);
            *reinterpret_cast<uint4*>(W + (size_t)(nt * 16 + lane) * K + kt * 16) = u;
        } else {
            *reinterpret_cast<uint4*>(W + (size_t)(kt * 16 + lane) * N + nt * 16) =
                *reinterpret_cast<const uint4*>(tile[lane]);
        }
    }
}

// xh [M, K] fp16 -> E4M3 with the row's max-abs as its scale (rs [M]); the row is staged in shared memory (K * 2 bytes,
// refused above kQuantMaxK) so it is read once, reduced once and written once.
// kQuantMaxK is the largest k any E4M3 prefill entry point accepts (it mirrors the Rust `MAX_FP8_K`, 36,864 -> covers the
// Muse DFlash-2 draft's `fc` at K = 33,280). Only the fused smem-staged rotate/SwiGLU kernels are held to the default
// 48 KiB shared-memory budget (`kFusedQuantMaxK`); a wider k <= kQuantMaxK, or a fused launch whose shared-memory opt-in
// is refused, falls back to the unfused rotate_in + quant_rows pair, whose row-buffer launch opts the kernel into the
// device's larger dynamic shared-memory ceiling.
constexpr int kQuantMaxK = 36864;
// 24,320 * 2 B = 48,640 B of row buffer (< 48 KiB even before the 1 KiB static reduction buffer; k <= 24,064 needs no
// opt-in at all), still covering Muse's K = 19,968 with 8.8 KiB of headroom. The top of the range (k > 24,064) calls
// cudaFuncSetAttribute for the dynamic row buffer and falls back to the unfused path if that opt-in is refused.
constexpr int kFusedQuantMaxK = 24320;

// Whether a K is served by the fused row-staged input kernels: rowbuf K * 2 bytes, capped at kFusedQuantMaxK. Wider
// k <= kQuantMaxK uses the unfused fallback below.
bool fused_quant_k_ok(int k) { return k > 0 && k <= kFusedQuantMaxK; }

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
    const int mthreads = blockDim.x < 256 ? (int)blockDim.x : 256;
    if ((int)threadIdx.x < mthreads) {
        for (int i = threadIdx.x * 8; i < K; i += mthreads * 8)
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__half2float(rowbuf[i + j])));
        sh[threadIdx.x] = mx;
    } else {
        sh[threadIdx.x] = -INFINITY;
    }
    __syncthreads();
    for (int o = (int)(blockDim.x >> 1); o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + o]);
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

// Launch quant_rows_e4m3_kernel with the row staged in dynamic shared memory. Up to the 48 KiB default it launches as
// is; above that (the unfused fallback for 24,320 < K <= 36,864) it opts the kernel into the device's larger dynamic
// shared-memory ceiling once per call (K = 36,864 stages 73,728 B + the 1,024 B static reduction buffer, inside both
// sm_89's and sm_120 / sm_121's 99 KiB opt-in). Returns a CUDA error code.
int launch_quant_rows_e4m3(const half* x, __nv_fp8_e4m3* q, float* rs, int m, int k, cudaStream_t st) {
    const size_t smem = (size_t)k * 2;
    if (smem + 512 * sizeof(float) > 48 * 1024) {
        const cudaError_t e =
            cudaFuncSetAttribute(quant_rows_e4m3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    quant_rows_e4m3_kernel<<<m, 256, smem, st>>>(x, q, rs, k);
    return GB_CHECK_LAUNCH();
}

// The row-quantization half of quant_rows_e4m3_kernel, over a row already staged in shared memory: its arithmetic is
// quant_rows's verbatim (same thread mapping, same max tree, same scale, same E4M3 conversion and packing), so the fused
// rotate+quant kernels below write the exact xq and rs bits rotate_in + quant_rows_e4m3 would have written.
__device__ __forceinline__ void quant_row_from_smem(const half* __restrict__ rowbuf, __nv_fp8_e4m3* __restrict__ dst,
                                                    float* __restrict__ rs, int row, int K, float* sh) {
    float mx = 0.f;
    for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8)
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__half2float(rowbuf[i + j])));
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + o]);
        __syncthreads();
    }
    const float s = sh[0];
    if (threadIdx.x == 0) rs[row] = s;
    const float inv = 448.f / fmaxf(s, 1e-30f);      // an all-zero row scales to 0 (its outputs are 0 anyway)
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

// Fused rotate_in + E4M3 row quantization (the FP8 prefill input stage; see gb_exl3_linear_prefill_fp8_ex): one CTA per row, 8
// warps walk the row's 128-wide blocks, staging the rotated row as fp16 in shared memory, then quantize it from there.
// The global `xh` round-trip of rotate_in_kernel -> quant_rows_e4m3_kernel (27.3 GB per 2,048-token chunk at K = 19968)
// never happens. The rotated fp16 values, their abs-max and the E4M3 conversion are the unfused kernels' bit for bit;
// kFusedQuantMaxK keeps `rowbuf` (K * 2 bytes) inside the default 48 KiB shared-memory budget (wider k uses the unfused
// rotate_in + quant_rows_e4m3 pair).
__global__ void __launch_bounds__(256) rotate_in_quant_e4m3_kernel(const void* __restrict__ x, int x_dtype,
                                                                  const half* __restrict__ suh,
                                                                  __nv_fp8_e4m3* __restrict__ q,
                                                                  float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[256];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float v[4], s[4];
        load4(suh, F16, k, s);
        load4(x, x_dtype, (size_t)row * K + k, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(rowbuf, F16, (size_t)k, v);
    }
    __syncthreads();
    quant_row_from_smem(rowbuf, q + (size_t)row * K, rs, row, K, sh);
}

// The two arithmetic units of glue::swiglu + museglimmer's swiglu_rot_in, verbatim: fp32 silu with the accurate expf,
// rounded to bf16 precision (the bf16 boundary the activation buffer has in the unfused chain).
__device__ __forceinline__ float swiglu_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float swiglu_rbf(float f) {
    return __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f)) << 16);
}

// Fused SwiGLU + rotate_in + E4M3 row quantization (down_proj's FP8 prefill input stage): gate and up bf16 [m, K],
// suh fp16 [K]; `q` E4M3 [m, K], `rs` f32 [m]. Same geometry as rotate_in_quant_e4m3_kernel. Eliminates BOTH the
// [m, K] bf16 `mlp_act` buffer (glue::swiglu's output) and the [m, K] fp16 `xh` buffer from DRAM. The values are
// glue::swiglu + rotate_in + quant_rows_e4m3 bit for bit.
__global__ void __launch_bounds__(256) swiglu_rot_in_quant_e4m3_kernel(
    const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up,
    const half* __restrict__ suh, __nv_fp8_e4m3* __restrict__ q, float* __restrict__ rs, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[256];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        float v[4], s[4];
        load4(suh, F16, k, s);
        const size_t at = (size_t)row * K + k;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = __uint_as_float((uint32_t)gate[at + j] << 16);
            const float u = __uint_as_float((uint32_t)up[at + j] << 16);
            const float a = swiglu_rbf(swiglu_silu(g) * u);
            v[j] = __fmul_rn(a, s[j]);
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(rowbuf, F16, (size_t)k, v);
    }
    __syncthreads();
    quant_row_from_smem(rowbuf, q + (size_t)row * K, rs, row, K, sh);
}

template <typename F>
int prepare_fused_quant_smem(F kernel, int k);

// --- P-2(c): N rotations of one row in one pass (N = 2 or 4) -----------------------------------------------------
// `rotate_in_quant_e4m3_kernel` is called many times on the same bf16 `x` (q/gate/k/v share `normed`; mlp.gate/mlp.up
// share `normed`). Each output has its own `suh`, row scale and E4M3 destination; the read of `x` is shared. Arithmetic
// per output is rotate_in_quant_e4m3_kernel's thread map, scale, Hadamard and quant_row_from_smem verbatim, so every
// output is bit-identical to a separate launch. Row buffer is `[N][K]` fp16 in dynamic shared memory (`N*K*2` bytes,
// opt-in above 48 KiB: N=4 at K=6656 is 53,248 B + the 1 KiB static reduction buffer).
template <int N>
__global__ void __launch_bounds__(256) rotate_in_quant_e4m3_multi_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ su0, const half* __restrict__ su1,
    const half* __restrict__ su2, const half* __restrict__ su3, __nv_fp8_e4m3* __restrict__ q0,
    __nv_fp8_e4m3* __restrict__ q1, __nv_fp8_e4m3* __restrict__ q2, __nv_fp8_e4m3* __restrict__ q3,
    float* __restrict__ r0, float* __restrict__ r1, float* __restrict__ r2, float* __restrict__ r3, int K) {
    extern __shared__ __align__(16) half rb[];
    __shared__ float sh[512];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int nblk = K >> 7;
    const half* suh[4] = {su0, su1, su2, su3};
    __nv_fp8_e4m3* q[4] = {q0, q1, q2, q3};
    float* rs[4] = {r0, r1, r2, r3};
    for (int blk = warp; blk < nblk; blk += nw) {
        const int k = blk * 128 + 4 * lane;
        float xv[4];
        load4(x, x_dtype, (size_t)row * K + k, xv);
#pragma unroll
        for (int o = 0; o < N; ++o) {
            float v[4], s[4];
            load4(suh[o], F16, k, s);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = xv[j] * s[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4(rb + (size_t)o * K, F16, (size_t)k, v);
        }
    }
    __syncthreads();
#pragma unroll
    for (int o = 0; o < N; ++o) {
        quant_row_from_smem(rb + (size_t)o * K, q[o] + (size_t)row * K, rs[o], row, K, sh);
        if (o + 1 < N) __syncthreads();
    }
}

template <int N>
int prepare_multi_quant_smem(int k) {
    const size_t smem = (size_t)N * k * 2;
    if (smem > (size_t)kQuantMaxK * 2 * 4) return (int)cudaErrorInvalidValue;
    if (smem + 256 * sizeof(float) > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(rotate_in_quant_e4m3_multi_kernel<N>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

int launch_rotate_in_quant_e4m3_multi(const void* x, int x_dtype, const void* su0, const void* su1, const void* su2,
                                      const void* su3, void* q0, void* q1, void* q2, void* q3, void* r0, void* r1,
                                      void* r2, void* r3, int m, int k, int n, cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || n < 1 || n > 4 || !dtype_ok(x_dtype) || !x) return (int)cudaErrorInvalidValue;
    const half* s0 = static_cast<const half*>(su0);
    const half* s1 = static_cast<const half*>(su1);
    const half* s2 = static_cast<const half*>(su2);
    const half* s3 = static_cast<const half*>(su3);
    __nv_fp8_e4m3* o0 = static_cast<__nv_fp8_e4m3*>(q0);
    __nv_fp8_e4m3* o1 = static_cast<__nv_fp8_e4m3*>(q1);
    __nv_fp8_e4m3* o2 = static_cast<__nv_fp8_e4m3*>(q2);
    __nv_fp8_e4m3* o3 = static_cast<__nv_fp8_e4m3*>(q3);
    float* f0 = static_cast<float*>(r0);
    float* f1 = static_cast<float*>(r1);
    float* f2 = static_cast<float*>(r2);
    float* f3 = static_cast<float*>(r3);
    if (!s0 || !o0 || !f0) return (int)cudaErrorInvalidValue;
    if (n >= 2 && (!s1 || !o1 || !f1)) return (int)cudaErrorInvalidValue;
    if (n >= 3 && (!s2 || !o2 || !f2)) return (int)cudaErrorInvalidValue;
    if (n == 4 && (!s3 || !o3 || !f3)) return (int)cudaErrorInvalidValue;
    if (n == 4) {
        int rc = prepare_multi_quant_smem<4>(k);
        if (rc) return rc;
        rotate_in_quant_e4m3_multi_kernel<4><<<m, 256, (size_t)4 * k * 2, st>>>(x, x_dtype, s0, s1, s2, s3, o0, o1, o2,
                                                                                o3, f0, f1, f2, f3, k);
    } else if (n == 3) {
        int rc = prepare_multi_quant_smem<3>(k);
        if (rc) return rc;
        rotate_in_quant_e4m3_multi_kernel<3><<<m, 256, (size_t)3 * k * 2, st>>>(x, x_dtype, s0, s1, s2, s3, o0, o1, o2,
                                                                                o3, f0, f1, f2, f3, k);
    } else if (n == 2) {
        int rc = prepare_multi_quant_smem<2>(k);
        if (rc) return rc;
        rotate_in_quant_e4m3_multi_kernel<2><<<m, 256, (size_t)2 * k * 2, st>>>(x, x_dtype, s0, s1, s2, s3, o0, o1, o2,
                                                                                o3, f0, f1, f2, f3, k);
    } else {
        int rc = prepare_multi_quant_smem<1>(k);
        if (rc) return rc;
        rotate_in_quant_e4m3_multi_kernel<1><<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, s0, s1, s2, s3, o0, o1, o2,
                                                                            o3, f0, f1, f2, f3, k);
    }
    return GB_CHECK_LAUNCH();
}

// --- P-2(a): fused mlp.gate/mlp.up rotate-out + SwiGLU + down_proj rotate-in + E4M3 quant -------------------------
// One CTA per row, 256 threads, dynamic smem K*2 bytes (K = 19,968 -> 39,936 B, same budget as
// swiglu_rot_in_quant_e4m3_kernel). `cg`, `cu` are the two bf16 FP8 GEMM outputs ([m, K], row-major like c); `rsg`,
// `rsu` their input row scales; `wsg`, `wsu` the folded dequantization factors (`fp8_weight_scale / 448`); `suhd` is
// down_proj's rotate-in. Arithmetic equals `rot_out_wide_kernel<bf16>` for both outputs (finish_scaled with the same
// factor order), the bf16 boundary `swiglu_rbf`, then `swiglu_rot_in_quant_e4m3_kernel`'s silu/mul/rotate/quant chain.
__global__ void __launch_bounds__(256) rot_out_swiglu_rot_in_quant_e4m3_kernel(
    const __nv_bfloat16* __restrict__ cg, const __nv_bfloat16* __restrict__ cu,
    const half* __restrict__ svhg, const half* __restrict__ svhu, const half* __restrict__ biasg,
    const half* __restrict__ biasu, const half* __restrict__ suhd, const float* __restrict__ rsg,
    const float* __restrict__ rsu, float wsg, float wsu, const float* __restrict__ gx_in_dev,
    __nv_fp8_e4m3* __restrict__ xq, float* __restrict__ rs_d, int K) {
    extern __shared__ __align__(16) half rowbuf[];
    __shared__ float sh[256];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const float dg_inv = gx_in_dev ? (1.f / gx_in_dev[0]) : 1.f;
    const float du_inv = gx_in_dev ? (1.f / gx_in_dev[1]) : 1.f;
    const float sg = (rsg ? rsg[row] * wsg : 1.f) * dg_inv, su = (rsu ? rsu[row] * wsu : 1.f) * du_inv;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const size_t at = (size_t)row * K + k;
        const float4 g4 = ldcg4<__nv_bfloat16>(cg, at);
        const float4 u4 = ldcg4<__nv_bfloat16>(cu, at);
        float vg[4] = {g4.x, g4.y, g4.z, g4.w};
        float vu[4] = {u4.x, u4.y, u4.z, u4.w};
        fwht128(vg, lane);
        fwht128(vu, lane);
        float s[4];
        load4(suhd, F16, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sgl = __half2float(__ldg(svhg + k + j));
            const float sul = __half2float(__ldg(svhu + k + j));
            float g = biasg ? __fmaf_rn(__fmul_rn(vg[j], HAD_SCALE * sg), sgl, __half2float(__ldg(biasg + k + j)))
                            : __fmul_rn(__fmul_rn(vg[j], HAD_SCALE * sg), sgl);
            float u = biasu ? __fmaf_rn(__fmul_rn(vu[j], HAD_SCALE * su), sul, __half2float(__ldg(biasu + k + j)))
                            : __fmul_rn(__fmul_rn(vu[j], HAD_SCALE * su), sul);
            g = swiglu_rbf(g);
            u = swiglu_rbf(u);
            const float a = swiglu_rbf(swiglu_silu(g) * u);
            vg[j] = __fmul_rn(a, s[j]);
        }
        fwht128(vg, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) vg[j] *= HAD_SCALE;
        store4(rowbuf, F16, (size_t)k, vg);
    }
    __syncthreads();
    quant_row_from_smem(rowbuf, xq + (size_t)row * K, rs_d, row, K, sh);
}

int launch_rot_out_swiglu_rot_in_quant_e4m3(const void* cg, const void* cu, const void* svhg, const void* svhu,
                                            const void* biasg, const void* biasu, const void* suhd, const void* rsg,
                                            const void* rsu, float wsg, float wsu, void* xq, void* rs_d, int m, int k,
                                            cudaStream_t st, const float* gx_in_dev = nullptr) {
    // rsg / rsu may be null: the inputs are already the true (unscaled) gate/up products (the NVFP4 hybrid MLP arm).
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !cg || !cu || !svhg || !svhu || !suhd || !xq || !rs_d)
        return (int)cudaErrorInvalidValue;
    int rc = prepare_fused_quant_smem(rot_out_swiglu_rot_in_quant_e4m3_kernel, k);
    if (rc) return rc;
    rot_out_swiglu_rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
        static_cast<const __nv_bfloat16*>(cg), static_cast<const __nv_bfloat16*>(cu), static_cast<const half*>(svhg),
        static_cast<const half*>(svhu), static_cast<const half*>(biasg), static_cast<const half*>(biasu),
        static_cast<const half*>(suhd), static_cast<const float*>(rsg), static_cast<const float*>(rsu), wsg, wsu,
        gx_in_dev, static_cast<__nv_fp8_e4m3*>(xq), static_cast<float*>(rs_d), k);
    return GB_CHECK_LAUNCH();
}

// Opt a fused row-staged kernel into the device's dynamic shared-memory ceiling when the row buffer plus the 1 KiB
// static reduction buffer (`sh[256]`) is past the default 48 KiB per-block limit (only for k > 24,064, the top of the
// kFusedQuantMaxK range; the 1 KiB overhang is inside sm_89's and sm_120 / sm_121's 99 KiB opt-in). Below that no
// attribute call is made. A refused opt-in returns its non-zero CUDA error so the caller can fall back to the unfused
// rotate_in + quant_rows_e4m3 pair.
template <typename F>
int prepare_fused_quant_smem(F kernel, int k) {
    const size_t smem = (size_t)k * 2;
    if (smem + 256 * sizeof(float) > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

int dispatch_unpack_e4m3_k2(int k2, int cb, const uint32_t* T, __nv_fp8_e4m3* W, int k, int n, float inv,
                            int transpose, cudaStream_t st) {
    const dim3 grid((unsigned)(n / 16), (unsigned)(k / 16));
    const int tw = 4 * k2;                          // words a 16 x 16 tile (exl3_linear_decode.cuh)
#define GB_U8(K2_, CB_)                                                                                         \
    if (k2 == K2_ && cb == CB_) {                                                                               \
        if (transpose)                                                                                          \
            unpack_e4m3_kernel<K2_, CB_, true><<<grid, 32, 0, st>>>(T, W, k, n, (int64_t)(n / 16) * tw, 8LL * tw, inv);  \
        else                                                                                                    \
            unpack_e4m3_kernel<K2_, CB_, false><<<grid, 32, 0, st>>>(T, W, k, n, (int64_t)(n / 16) * tw, 8LL * tw, inv); \
        return GB_CHECK_LAUNCH();                                                                               \
    }
    GB_EXL3_FOR_ALL(GB_U8)
#undef GB_U8
    return (int)cudaErrorInvalidValue;
}

// One FP8 GEMM problem: c [n, m] = W_q [n, k] E4M3 @ xq [k, m] E4M3, stored as CUDA_R_32F or CUDA_R_16BF (the FP8 arm's
// `c` is bf16: cublasLt still accumulates in fp32 and rounds the stored element once, and bf16 has fp32's exponent range,
// so the epilogue reads the same values out of half the bytes). The algorithm is the fastest measured heuristic candidate
// of the device's winning layout, cached per (device, padded m, k, n, c_dtype) in a 16-entry ring.
// Operand layouts: NN = the weight buffer as unpacked row-major [K, N] (column-major [N, K]); TN = the weight buffer
// transposed to [N, K] at unpack time (column-major [K, N], TRANSA = T, Ada's layout). Each layout is probed with and
// without FAST_ACCUM on the dominant trunk GEMM shape; the fastest measured combination is cached per device. Every
// shape then benchmarks the heuristic's candidate algorithms (256 MiB workspace) once on its first non-capturing call and
// caches the fastest measured one (the old minimum-workspace pick and NN-first probe are gone).
enum { FP8_MODE_NONE = 0, FP8_MODE_NN = 1, FP8_MODE_TN = 2, FP8_MODE_TN_SLOW = 3, FP8_MODE_NN_FAST = 4 };
constexpr size_t kFp8MaxWs = 256u << 20;

bool fp8_mode_is_tn(int mode) { return mode == FP8_MODE_TN || mode == FP8_MODE_TN_SLOW; }
bool fp8_mode_fast(int mode) { return mode == FP8_MODE_TN || mode == FP8_MODE_NN_FAST; }

bool fp8_desc(int mode, int m, int k, int n, int c_bf16, cublasLtMatmulDesc_t* desc, cublasLtMatrixLayout_t* a,
              cublasLtMatrixLayout_t* b, cublasLtMatrixLayout_t* c) {
    *desc = nullptr;
    *a = nullptr;
    *b = nullptr;
    *c = nullptr;
    if (!mode) return false;
    const cublasOperation_t transa = fp8_mode_is_tn(mode) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t transb = CUBLAS_OP_N;
    const int8_t fast = 1;
    bool ok = cublasLtMatmulDescCreate(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == CUBLAS_STATUS_SUCCESS;
    if (ok && fp8_mode_fast(mode))
        ok = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)) == CUBLAS_STATUS_SUCCESS;
    if (ok)
        ok = (fp8_mode_is_tn(mode) ? cublasLtMatrixLayoutCreate(a, CUDA_R_8F_E4M3, k, n, k)
                                   : cublasLtMatrixLayoutCreate(a, CUDA_R_8F_E4M3, n, k, n)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(b, CUDA_R_8F_E4M3, k, m, k) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(c, c_bf16 ? CUDA_R_16BF : CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS;
    if (!ok) {
        if (*a) cublasLtMatrixLayoutDestroy(*a);
        if (*b) cublasLtMatrixLayoutDestroy(*b);
        if (*c) cublasLtMatrixLayoutDestroy(*c);
        if (*desc) cublasLtMatmulDescDestroy(*desc);
        *desc = nullptr;
        *a = nullptr;
        *b = nullptr;
        *c = nullptr;
        return false;
    }
    return true;
}

void fp8_desc_destroy(cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c) {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (desc) cublasLtMatmulDescDestroy(desc);
}

int fp8_heuristic(cublasLtHandle_t lt, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                  cublasLtMatrixLayout_t c, cublasLtMatmulHeuristicResult_t* res, int want, size_t ws_cap) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
    int nret = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, want, res, &nret);
    cublasLtMatmulPreferenceDestroy(pref);
    return hs == CUBLAS_STATUS_SUCCESS ? nret : 0;
}

// Mean ms of one candidate algorithm over `reps` launches on `st` after one warm-up (negative on failure).
double fp8_time_algo(cublasLtHandle_t lt, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                     cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t* algo, const void* w, const void* xq, void* cc,
                     void* wsp, size_t ws, cudaStream_t st, int reps) {
    const float one = 1.f, zero = 0.f;
    if (cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, cc, c, cc, c, algo, wsp, ws, st) != CUBLAS_STATUS_SUCCESS) return -1.0;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess) return -1.0;
    if (cudaEventCreate(&e1) != cudaSuccess) {
        cudaEventDestroy(e0);
        return -1.0;
    }
    cudaEventRecord(e0, st);
    bool ok = true;
    for (int i = 0; i < reps && ok; ++i)
        ok = cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, cc, c, cc, c, algo, wsp, ws, st) == CUBLAS_STATUS_SUCCESS;
    cudaEventRecord(e1, st);
    float ms = -1.f;
    if (cudaEventSynchronize(e1) != cudaSuccess || cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) ms = -1.f;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ok && ms >= 0.f ? (double)ms / (double)reps : -1.0;
}

struct Fp8DeviceState {
    int mode = 0;
    int c_bf16 = 0;
};

// Test/A-B hooks: `REXL3_FP8_MODE` forces a layout/accumulator combination (`old` = the pre-Wave-4B1 NN + minimum-workspace
// selection, `nn` / `nn_fast` / `tn` / `tn_fast`) instead of benchmarking; unset keeps the measured fastest.
int fp8_mode_override() {
    static std::atomic<int> once = 0;
    static int mode = -2;
    if (once.load(std::memory_order_acquire) == 0) {
        int m = -1;
        const char* e = std::getenv("REXL3_FP8_MODE");
        if (e) {
            if (!strcmp(e, "old")) m = -3;
            else if (!strcmp(e, "nn")) m = FP8_MODE_NN;
            else if (!strcmp(e, "nn_fast")) m = FP8_MODE_NN_FAST;
            else if (!strcmp(e, "tn")) m = FP8_MODE_TN_SLOW;
            else if (!strcmp(e, "tn_fast")) m = FP8_MODE_TN;
        }
        mode = m;
        once.store(1, std::memory_order_release);
    }
    return mode;
}

// `old`: the previous generation's algorithm choice — heuristic ranked list (4 results, 32 MiB workspace), the entry with
// the smallest workspace (which ranked NN first, workspace-free). Used only by the parity A/B hook.
bool fp8_old_algo() {
    static std::atomic<int> once = 0;
    static bool old = false;
    if (once.load(std::memory_order_acquire) == 0) {
        const char* e = std::getenv("REXL3_FP8_MODE");
        old = e && !strcmp(e, "old");
        once.store(1, std::memory_order_release);
    }
    return old;
}

// Benchmark every accepted layout/accumulator combination on the dominant trunk GEMM shape (2048 x 6656 x 19968) and keep
// the fastest measured. Returns {mode, c_bf16}; mode 0 when the device refuses every combination.
Fp8DeviceState fp8_probe_state() {
    static std::atomic<int> ready[64] = {};
    static Fp8DeviceState states[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return Fp8DeviceState{};
    if (ready[dev].load(std::memory_order_acquire) == 0) {
        Fp8DeviceState st;
        const int ov = fp8_mode_override();
        cublasLtHandle_t lt = lt_handle();
        const int m = 2048, k = 6656, n = 19968;
        if (ov == -3) {
            // old: NN workspace-free heuristic acceptance on the 128 x 256 probe shape
            cublasLtMatmulDesc_t desc;
            cublasLtMatrixLayout_t a, b, c;
            if (lt && fp8_desc(FP8_MODE_NN, 128, 128, 256, 1, &desc, &a, &b, &c)) {
                cublasLtMatmulHeuristicResult_t res[2];
                const int nret = fp8_heuristic(lt, desc, a, b, c, res, 2, 32u << 20);
                fp8_desc_destroy(desc, a, b, c);
                if (nret > 0) {
                    st.mode = FP8_MODE_NN;
                    st.c_bf16 = 1;
                }
            }
        } else if (ov > 0) {
            cublasLtMatmulDesc_t desc;
            cublasLtMatrixLayout_t a, b, c;
            if (lt && fp8_desc(ov, 128, 128, 256, 1, &desc, &a, &b, &c)) {
                cublasLtMatmulHeuristicResult_t res[2];
                const int nret = fp8_heuristic(lt, desc, a, b, c, res, 2, kFp8MaxWs);
                fp8_desc_destroy(desc, a, b, c);
                if (nret > 0) {
                    st.mode = ov;
                    st.c_bf16 = 1;
                }
            }
        } else if (lt) {
            void *w = nullptr, *xq = nullptr, *cc = nullptr, *wsp = nullptr;
            cudaStream_t ps = nullptr;
            bool alloc_ok = cudaMalloc(&w, (size_t)k * n) == cudaSuccess && cudaMalloc(&xq, (size_t)m * k) == cudaSuccess &&
                            cudaMalloc(&cc, (size_t)m * n * 4) == cudaSuccess && cudaMalloc(&wsp, kFp8MaxWs) == cudaSuccess &&
                            cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess;
            if (alloc_ok) {
                cudaMemsetAsync(w, 0, (size_t)k * n, ps);
                cudaMemsetAsync(xq, 0, (size_t)m * k, ps);
                cudaMemsetAsync(cc, 0, (size_t)m * n * 4, ps);
                cudaStreamSynchronize(ps);
                double best_ms = -1.0, best_score = -1.0;
                // NN layout only by default: the transposed TN unpack kernel is ~2x slower (686 vs 345 ms on 8K prefill)
                // and its GEMM saving does not pay for it end to end; REXL3_FP8_MODE=tn / tn_fast forces TN for A/B.
                const int modes[2] = {FP8_MODE_NN, FP8_MODE_NN_FAST};
                for (int mi = 0; mi < 2; ++mi) {
                    const int mode = modes[mi];
                    for (int cb = 1; cb >= 0; --cb) {
                        cublasLtMatmulDesc_t desc;
                        cublasLtMatrixLayout_t a, b, c;
                        if (!fp8_desc(mode, m, k, n, cb, &desc, &a, &b, &c)) continue;
                        cublasLtMatmulHeuristicResult_t res[8];
                        const int nret = fp8_heuristic(lt, desc, a, b, c, res, 8, kFp8MaxWs);
                        double mode_ms = -1.0;
                        for (int i = 0; i < nret && i < 4; ++i) {
                            if (res[i].workspaceSize > kFp8MaxWs) continue;
                            cublasLtMatmulHeuristicResult_t chk;
                            if (cublasLtMatmulAlgoCheck(lt, desc, a, b, c, c, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS) continue;
                            const double ms = fp8_time_algo(lt, desc, a, b, c, &res[i].algo, w, xq, cc, wsp,
                                                            res[i].workspaceSize, ps, 2);
                            if (ms > 0.0 && (mode_ms < 0.0 || ms < mode_ms)) mode_ms = ms;
                        }
                        fp8_desc_destroy(desc, a, b, c);
                        // prefer the non-FAST_ACCUM form unless the fast one is clearly faster (>= 3%): the bit-closer
                        // accumulation is the default when the speed is the same within measurement noise
                        const double score = mode_ms > 0.0 ? mode_ms * (fp8_mode_fast(mode) ? 1.03 : 1.0) : -1.0;
                        if (score > 0.0 && (best_score < 0.0 || score < best_score)) {
                            best_score = score;
                            best_ms = mode_ms;
                            st.mode = mode;
                            st.c_bf16 = cb;
                        }
                        // one c_bf16 form per device (the scratch layout is priced for it): stop after the first that works
                        if (mode_ms > 0.0) break;
                    }
                }
                if (best_ms > 0.0)
                    fprintf(stderr,
                            "rexl3 event=exl3_fp8_algo mode=%d fast=%d c_bf16=%d m=%d k=%d n=%d ms=%.3f tflops=%.1f\n",
                            st.mode, fp8_mode_fast(st.mode) ? 1 : 0, st.c_bf16, m, k, n, best_ms,
                            2.0 * (double)m * k * n / (best_ms * 1e9));
            }
            if (ps) cudaStreamDestroy(ps);
            if (w) cudaFree(w);
            if (xq) cudaFree(xq);
            if (cc) cudaFree(cc);
            if (wsp) cudaFree(wsp);
        }
        states[dev] = st;
        ready[dev].store(1, std::memory_order_release);
    }
    return states[dev];
}

int fp8_probe_mode() { return fp8_probe_state().mode; }

// The cuBLASLt FP8 shape cache: one entry per (device, m, k, n, c_bf16, mode), the first encounter benchmarking the
// heuristic's candidate algorithms (one shared 256 MiB workspace, 1 warm-up + 2 timed reps) and caching the fastest.
//
// One shared workspace serves every entry and is never freed while the cache lives: a captured prefill graph bakes the
// workspace pointer into its cuBLASLt node, so evicting a per-entry buffer with cudaFree would leave a replayed graph
// writing to freed memory. It also makes the cache capture-safe: on a capture stream `get` only looks up (no
// allocation, free, benchmark or sync), and a shape that is not cached yet returns nullptr with `capture_miss` set so
// the caller refuses the capture and the pass runs eagerly, where the entry is created.
struct LtFp8 {
    struct Entry {
        int dev = -1, m = 0, k = 0, n = 0, c_bf16 = 0;
        int mode = 0;
        cublasLtMatmulAlgo_t algo;
        size_t ws = 0;
    };
    static constexpr int kCap = 64;
    Entry e[kCap];
    int used = 0;
    int next_evict = 0;
    void* ws_mem = nullptr;
    bool capture_miss = false;
    ~LtFp8() {
        if (!cuda_runtime_alive()) return;
        if (ws_mem) cudaFree(ws_mem);
    }
    void* ws_ptr(const Entry& en) const { return en.ws ? ws_mem : nullptr; }
    // One shared workspace malloc'd only once some accepted algorithm needs one.
    bool ensure_ws() {
        if (!ws_mem && cudaMalloc(&ws_mem, kFp8MaxWs) != cudaSuccess) ws_mem = nullptr;
        return ws_mem != nullptr;
    }
    const Entry* get(cublasLtHandle_t lt, int m, int k, int n, int c_bf16, const void* w, const void* xq, void* cc,
                     cudaStream_t st, bool bench = false) {
        capture_miss = false;
        int dev = 0;
        cudaGetDevice(&dev);
        const int mode = fp8_probe_mode();
        for (int i = 0; i < used; ++i)
            if (e[i].dev == dev && e[i].m == m && e[i].k == k && e[i].n == n && e[i].c_bf16 == c_bf16 && e[i].mode == mode)
                return &e[i];
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
        if (capturing) {
            // A capture cannot allocate the workspace, benchmark a candidate or synchronise: refuse the capture (the
            // pass runs eagerly and populates the entry) rather than failing the whole launch.
            capture_miss = true;
            return nullptr;
        }
        Entry out;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        do {
            if (!mode) break;
            if (!fp8_desc(mode, m, k, n, c_bf16, &desc, &a, &b, &c)) break;
            if (fp8_old_algo()) {
                // the previous generation's selection: 4 heuristic results, 32 MiB cap, smallest workspace
                cublasLtMatmulHeuristicResult_t res[4];
                const int nret = fp8_heuristic(lt, desc, a, b, c, res, 4, 32u << 20);
                int best = -1;
                for (int i = 0; i < nret && i < 4; ++i) {
                    if (res[i].workspaceSize > (32u << 20)) continue;
                    if (res[i].workspaceSize && !ensure_ws()) continue;
                    if (best < 0 || res[i].workspaceSize < res[best].workspaceSize) best = i;
                }
                if (best >= 0) {
                    out.algo = res[best].algo;
                    out.ws = res[best].workspaceSize;
                    out.dev = dev;
                    out.m = m;
                    out.k = k;
                    out.n = n;
                    out.c_bf16 = c_bf16;
                    out.mode = mode;
                }
                fp8_desc_destroy(desc, a, b, c);
                break;
            }
            cublasLtMatmulHeuristicResult_t res[8];
            const int nret = fp8_heuristic(lt, desc, a, b, c, res, 8, kFp8MaxWs);
            int best = -1;
            double best_ms = -1.0;
            const char* sweep_env = std::getenv("REXL3_FP8_ALGO_SWEEP");
            const bool sweep =
                bench || (sweep_env && (!strcmp(sweep_env, "1") || !strcmp(sweep_env, "on")));
            bool pinned = false;
            if (!sweep) {
                // P-4b: a new chunk remainder (m not in the boot pre-warmed ladder) takes cublasLt's own top heuristic
                // candidate (zero benchmark launches and zero device sync on the request path); the canonical ladder
                // shapes were benchmarked at boot (bench = true), so only remainders skip the sweep.
                if (!pinned) {
                    for (int i = 0; i < nret && i < 8; ++i) {
                        if (res[i].workspaceSize > kFp8MaxWs) continue;
                        if (res[i].workspaceSize && !ensure_ws()) continue;
                        cublasLtMatmulHeuristicResult_t chk;
                        if (cublasLtMatmulAlgoCheck(lt, desc, a, b, c, c, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS)
                            continue;
                        out.algo = res[i].algo;
                        out.ws = res[i].workspaceSize;
                        out.dev = dev;
                        out.m = m;
                        out.k = k;
                        out.n = n;
                        out.c_bf16 = c_bf16;
                        out.mode = mode;
                        pinned = true;
                        break;
                    }
                }
            } else {
                for (int i = 0; i < nret && i < 8; ++i) {
                    if (res[i].workspaceSize > kFp8MaxWs) continue;
                    if (res[i].workspaceSize && !ensure_ws()) continue;   // no workspace: only a ws-free algorithm can host
                    cublasLtMatmulHeuristicResult_t chk;
                    if (cublasLtMatmulAlgoCheck(lt, desc, a, b, c, c, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS) continue;
                    if (best < 0) best = i;  // heuristic's first valid result (its own estimate's fastest)
                    if (w && xq && cc) {
                        const double ms = fp8_time_algo(lt, desc, a, b, c, &res[i].algo, w, xq, cc, ws_mem,
                                                        res[i].workspaceSize, st, 2);
                        if (ms > 0.0 && (best_ms < 0.0 || ms < best_ms)) {
                            best_ms = ms;
                            best = i;
                        }
                    }
                }
                if (best >= 0) {
                    out.algo = res[best].algo;
                    out.ws = res[best].workspaceSize;
                    out.dev = dev;
                    out.m = m;
                    out.k = k;
                    out.n = n;
                    out.c_bf16 = c_bf16;
                    out.mode = mode;
                    if (best_ms > 0.0)
                        fprintf(stderr,
                                "rexl3 event=exl3_fp8_shape mode=%d c_bf16=%d m=%d k=%d n=%d ws=%zu ms=%.3f tflops=%.1f\n",
                                mode, c_bf16, m, k, n, out.ws, best_ms, 2.0 * (double)m * k * n / (best_ms * 1e9));
                }
            }
            (void)pinned;
            fp8_desc_destroy(desc, a, b, c);
        } while (false);
        if (out.m != m) return nullptr;
        if (used < kCap) {
            int slot = used++;
            e[slot] = out;
            return &e[slot];
        }
        int slot = next_evict;
        next_evict = (next_evict + 1) & (kCap - 1);
        e[slot] = out;
        return &e[slot];
    }
};

std::mutex g_ltfp8_mu;
LtFp8& shared_ltfp8_cache() {
    static LtFp8 cache;
    return cache;
}

// The FP8 shape cache is process-wide (guarded by a mutex) so a boot-time pre-warm on one thread is visible to the
// engine's inference thread without re-benchmarking; the per-entry workspace lives in the cache's shared allocation and
// is never freed while the process runs (captured graphs bake its pointer in).
int run_fp8_gemm(const void* w, const void* xq, void* c, int m, int k, int n, int c_bf16, cudaStream_t st) {
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    LtFp8::Entry e;
    void* wsm = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ltfp8_mu);
        LtFp8& cache = shared_ltfp8_cache();
        const LtFp8::Entry* ep = cache.get(lt, m, k, n, c_bf16, w, xq, c, st);
        if (!ep) return cache.capture_miss ? (int)cudaErrorNotReady : (int)cudaErrorNotSupported;
        e = *ep;
        wsm = cache.ws_ptr(*ep);
    }
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
    int rc = 0;
    if (!fp8_desc(e.mode, m, k, n, c_bf16, &desc, &a, &b, &cl)) return (int)cudaErrorUnknown;
    const float one = 1.f, zero = 0.f;
    if (cublasLtMatmul(lt, desc, &one, w, a, xq, b, &zero, c, cl, c, cl, &e.algo, wsm, e.ws, st) !=
        CUBLAS_STATUS_SUCCESS)
        rc = (int)cudaErrorNotSupported;
    fp8_desc_destroy(desc, a, b, cl);
    return rc;
}

bool fp8_c_bf16();
int fp8_m_pad(int m);
size_t fp8_c_bytes(int m, int n);

int fp8_prewarm_impl(const int* kn, int n_shapes, cudaStream_t st) {
    if (!kn || n_shapes <= 0) return (int)cudaErrorInvalidValue;
    const int mode = fp8_probe_mode();
    if (!mode) return 0;
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const int ms[5] = {512, 1024, 2048, 2304, 4608};
    for (int si = 0; si < n_shapes; ++si) {
        const int k = kn[2 * si], n = kn[2 * si + 1];
        if (k <= 0 || n <= 0 || k % 128 || n % 128) return (int)cudaErrorInvalidValue;
        const int mp_max = fp8_m_pad(4608);
        const size_t szW = (size_t)k * (size_t)n, szX = (size_t)mp_max * (size_t)k, szC = fp8_c_bytes(mp_max, n);
        void *w = nullptr, *xq = nullptr, *cc = nullptr;
        bool ok = cudaMalloc(&w, szW) == cudaSuccess && cudaMalloc(&xq, szX) == cudaSuccess &&
                  cudaMalloc(&cc, szC) == cudaSuccess;
        if (ok) {
            cudaMemsetAsync(w, 0, szW, st);
            cudaMemsetAsync(xq, 0, szX, st);
            cudaMemsetAsync(cc, 0, szC, st);
            cudaStreamSynchronize(st);
            std::lock_guard<std::mutex> lk(g_ltfp8_mu);
            LtFp8& cache = shared_ltfp8_cache();
            for (int mi = 0; mi < 5; ++mi) {
                const int mp = fp8_m_pad(ms[mi]);
                cache.get(lt_handle(), mp, k, n, c_bf16, w, xq, cc, st, true);
            }
        }
        if (w) cudaFree(w);
        if (xq) cudaFree(xq);
        if (cc) cudaFree(cc);
    }
    return 0;
}

// P-6: resident unpacked FP8 weight shadow registry (keyed by the immutable trellis pointer).
struct ShadowPlane {
    const void* trellis;
    __nv_fp8_e4m3* w;
};
std::mutex g_shadow_mu;
std::vector<ShadowPlane> g_shadow_planes;

const __nv_fp8_e4m3* fp8_shadow_lookup(const void* trellis) {
    if (!trellis) return nullptr;
    std::lock_guard<std::mutex> lk(g_shadow_mu);
    for (const auto& e : g_shadow_planes)
        if (e.trellis == trellis) return e.w;
    return nullptr;
}

// Whether cublasLt here takes an E4M3 x E4M3 -> bf16 GEMM (CUBLAS_COMPUTE_32F, so the accumulation stays fp32 and only the
// stored element is rounded): the device probe's chosen c form (see `fp8_probe_state`). A device that refuses keeps the fp32
// `c` and the larger scratch.
bool fp8_c_bf16() { return fp8_probe_state().c_bf16 != 0; }

// Overflow-checked extent helpers for the FP8 scratch pricing: each term is a product of caller extents and the sum is
// the one place a large shape could wrap size_t. Any overflow saturates at SIZE_MAX, so the `scratch_bytes < ...`
// validation refuses the call instead of under-allocating.
bool fp8_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

bool fp8_add_aligned(size_t* total, size_t bytes) {
    if (bytes > SIZE_MAX - 255) return false;
    const size_t a = (bytes + 255) & ~size_t(255);
    if (a > SIZE_MAX - *total) return false;
    *total += a;
    return true;
}

// The FP8 arm's `c` is CUDA_R_16BF when this device's cublasLt takes the E4M3 x E4M3 -> bf16 form (probed once per
// device, see `fp8_c_bf16`): 2 bytes an element instead of 4. Every other arm keeps fp32.
size_t fp8_c_bytes(int m, int n) {
    size_t bytes = 0;
    if (!fp8_mul((size_t)m, (size_t)n, &bytes) || !fp8_mul(bytes, fp8_c_bf16() ? (size_t)2 : (size_t)4, &bytes) ||
        bytes > SIZE_MAX - 255)
        return SIZE_MAX;
    return (bytes + 255) & ~size_t(255);
}

// cuBLASLt's E4M3 heuristics pick a different kernel below ~128 rows, so a row's bits would depend on the call's row
// count (row invariance is what lets Tiled prefill chunk a prompt arbitrarily). Padding every problem to at least 256
// rows — rounded up to a multiple of 16 — keeps every call in one kernel family: rows below `m` are zero in `xq` and
// the epilogue writes only rows below `m`.
int fp8_m_pad(int m) {
    int p = (m + 15) & ~15;
    return p < 256 ? 256 : p;
}

// The NVFP4 problem is padded to a multiple of 128 rows (the scale layout's row tile) and at least 128.
int fp4_m_pad(int m) {
    int p = (m + 127) & ~127;
    return p < 128 ? 128 : p;
}
// Prefill shadow mode: 0 = FP8 (zero-loss), 1 = NVFP4 (lossy), 2 = hybrid (FP8 self_attn + NVFP4 MLP).
static std::atomic<int> g_prefill_mode{0};
int prefill_mode() { return g_prefill_mode.load(std::memory_order_acquire); }
bool prefill_fp4_on() { return prefill_mode() == 1; }
int prefill_m_pad_mode(int m, int mode) {
    if (mode == 1) return fp4_m_pad(m);
    if (mode == 2) {
        const int a = fp8_m_pad(m), b = fp4_m_pad(m);
        return a > b ? a : b;
    }
    return fp8_m_pad(m);
}
int prefill_m_pad(int m) { return prefill_m_pad_mode(m, prefill_mode()); }
// [xh: m*k fp16][W_q8: k*n E4M3][xq: m_pad*k E4M3][c: m_pad*n bf16 (fp32 if the device refuses)][rs: m fp32], each 256-aligned.
// Prices every scratch plane the E4M3 prefill arm reads/writes at K = 33,280 (and up to kQuantMaxK = 36,864) with
// overflow-checked multiplies/adds; the cuBLASLt algorithm workspace is a separate allocation cached per (device, shape)
// in LtFp8::get, not part of this scratch. Returns SIZE_MAX if any term overflows.
size_t fp8_scratch_bytes_planes(int m, int k, int n, int nplanes) {
    const size_t mp = (size_t)prefill_m_pad(m);
    size_t total = 0, t = 0;
    if (!fp8_mul((size_t)m, (size_t)k, &t) || !fp8_mul(t, (size_t)2, &t) || !fp8_add_aligned(&total, t)) return SIZE_MAX;  // xh
    for (int p = 0; p < nplanes; ++p)
        if (!fp8_mul((size_t)k, (size_t)n, &t) || !fp8_add_aligned(&total, t)) return SIZE_MAX;  // W_q8 plane p
    if (!fp8_mul(mp, (size_t)k, &t) || !fp8_add_aligned(&total, t)) return SIZE_MAX;                                      // xq
    if (!fp8_mul(mp, (size_t)n, &t) || !fp8_mul(t, fp8_c_bf16() ? (size_t)2 : (size_t)4, &t) ||
        !fp8_add_aligned(&total, t))
        return SIZE_MAX;                                                                                                  // c
    if (!fp8_mul((size_t)m, (size_t)4, &t) || !fp8_add_aligned(&total, t)) return SIZE_MAX;                               // rs
    return total;
}

size_t fp8_scratch_bytes(int m, int k, int n) { return fp8_scratch_bytes_planes(m, k, n, 1); }

// The FP8 arm's scratch planes for `nplanes` E4M3 weight buffers (1: the single-linear entry points; 2: the pipelined pair,
// where plane 1's unpack overlaps plane 0's GEMM).
struct Fp8Planes {
    half* xh;
    __nv_fp8_e4m3* wq[2];
    __nv_fp8_e4m3* xq;
    char* c;
    float* rs;
};

Fp8Planes fp8_planes(void* scratch, int m, int k, int n, int nplanes) {
    const size_t mp = (size_t)prefill_m_pad(m);
    char* s = static_cast<char*>(scratch);
    Fp8Planes p;
    p.wq[0] = nullptr;
    p.wq[1] = nullptr;
    size_t off = 0;
    p.xh = reinterpret_cast<half*>(s + off);
    off += align256((size_t)m * k * 2);
    for (int i = 0; i < nplanes; ++i) {
        p.wq[i] = reinterpret_cast<__nv_fp8_e4m3*>(s + off);
        off += align256((size_t)k * n);
    }
    p.xq = reinterpret_cast<__nv_fp8_e4m3*>(s + off);
    off += align256(mp * k);
    p.c = s + off;
    off += fp8_c_bytes((int)mp, n);
    p.rs = reinterpret_cast<float*>(s + off);
    return p;
}

// ====================================================================================================================
// Wave 5B — resident EXL3 -> NVFP4 (E2M1 + swizzled per-16 UE4M3 block scales) prefill path.
//
// The GEMM is cublasLt CUDA_R_4F_E2M1 x CUDA_R_4F_E2M1 with CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, layout
// A[K, N] col-major (memory row-major [N, K] packed along K, TRANSA=T), B[K, M] col-major (memory row-major [M, K]),
// C[N, M] col-major bf16 (memory row-major [M, N]). Verified on GB10 sm_121 by probe_nvfp4_layout.cu: low nibble = even
// k; scale byte for row r, 16-block kb lives at 128x4-swizzled offset tile*512 + (r%32)*16 + ((r%128)/32)*4 + (kb%4),
// tile = (r/128)*(K/64) + (kb/4); rel-L2 vs an fp32 matmul of the dequantized operands 0.0017 (bf16 store).
// Weights: unpack_nvfp4_kernel decodes the trellis 16x16 tile and emits the transposed [N, K] packed E2M1 + swizzled
// scales straight into the resident shadow. Activations: the fused rotate/SwiGLU kernels stage the rotated row in smem
// (identical arithmetic to the E4M3 path) and quantize each 16-block to E2M1 + UE4M3. The GEMM output is already the
// true dequantized product, so the epilogue applies no row/weight scale (rs = nullptr, wscale = 1).
// ====================================================================================================================
constexpr int kFp4MaxWs = 64 << 20;
// NVFP4 global scaling (the per-tensor alpha that keeps the per-16 UE4M3 block scales in the normal range):
//   weights  : q = round_e2m1(w * kW / s_w), s_w = e4m3(amax(w) * kW / 6),  dequant = q * s_w / kW
//   activations: q = round_e2m1(x * kX / s_x), s_x = e4m3(amax(x) * kX / 6), dequant = q * s_x / kX
// With kW = kX = 1 the weight block scales (amax ~ 0.01-0.1) sit in the E4M3 subnormal range (2-3 significant bits);
// scaling both operands up puts every scale in the normal range (full 3-bit mantissa) and the 1/(kW*kX) factor folds
// exactly (a power of two) into the cublasLt GEMM alpha, so no extra epilogue math is needed. Shapes with amax up to
// 84 * kW stay far below the E4M3 max (448).
constexpr float kFp4WScale = 32.f;   // fixed fallback (REXL3_FP4_DYNAMIC=0)
constexpr float kFp4XScale = 4.f;
constexpr float kFp4GemmAlpha = 1.f / (kFp4WScale * kFp4XScale);
// Wave 5D exact per-tensor dynamic global scaling: a tensor's exact amax maps to a largest per-16 UE4M3 block scale of
// 224 = 6 * 448 * 0.5 / amax (s = (6 * 448 * 0.5) / max|v|), keeping every block scale in the E4M3 normal range with
// half the exponent headroom unused. Set REXL3_FP4_DYNAMIC=0 to fall back to the fixed x32 / x4 / alpha=1/128 scheme.
constexpr float kFp4MaxBlockScale = 6.f * 448.f * 0.5f;
bool fp4_dynamic_scale() {
    static const bool d = [] {
        const char* v = std::getenv("REXL3_FP4_DYNAMIC");
        return !(v != nullptr && std::strcmp(v, "0") == 0);
    }();
    return d;
}

// Scales of an [R, K] matrix with R a multiple of 128 and K a multiple of 64: (R/128) * (K/64) tiles of 512 B = R*K/16.
size_t fp4_scale_bytes(int R, int K) { return (size_t)(R >> 7) * (size_t)(K >> 6) * 512; }
// One weight shadow plane: packed E2M1 [N, K/2] at offset 0, swizzled scales at a 256-aligned offset after it.
size_t fp4_weight_bytes(int k, int n) {
    return align256((size_t)k * (size_t)n / 2) + align256((n >> 7) * (size_t)(k >> 6) * 512);
}
unsigned char* fp4_weight_scales(unsigned char* w, int k, int n) { return w + align256((size_t)k * (size_t)n / 2); }

__device__ __forceinline__ unsigned char fp4_e4m3_code(float s) {
    return (unsigned char)__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float fp4_e4m3_val(unsigned char c) {
    return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3));
}
// 128x4-swizzled UE4M3 block-scale offset for row r, 16-block kb, of a matrix with K columns.
__device__ __forceinline__ size_t fp4_scale_off(int r, int kb, int K) {
    const int kb4 = K >> 6;
    const int tile = (r >> 7) * kb4 + (kb >> 2);
    return (size_t)tile * 512 + (size_t)(r & 31) * 16 + (size_t)((r & 127) >> 5) * 4 + (size_t)(kb & 3);
}

// Fast E2M1 round-to-nearest-even quantization of one fp32 value. On a family-specific target (sm_121a) this is the
// native Blackwell instruction `cvt.rn.satfinite.e2m1x2.f32`; under a plain sm_121 target the CUDA header's
// __nv_cvt_float2_to_fp4x2 falls back to a double-precision software path (FP64 is heavily throttled on GB10), so this
// branchless FP32 form is used instead. It is bit-identical to both the header fallback and the hardware instruction
// (validated over 2M random + exact-midpoint values, including ties-to-even at 0.25/0.75/1.25/1.75/2.5/3.5/5.0, the
// sign bit, saturation above 6 and signed zero, against an sm_121a cubin).
__device__ __forceinline__ unsigned char fp4_e2m1_code(float q) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    unsigned short s;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n mov.b16 %0, {t, 0}; }"
        : "=h"(s)
        : "f"(q), "f"(0.0f));
    return (unsigned char)s;
#else
    const unsigned int bits = __float_as_uint(q);
    const float a = fabsf(q);
    unsigned int c = 0;
    c += (a > 0.25f);
    c += (a >= 0.75f);
    c += (a > 1.25f);
    c += (a >= 1.75f);
    c += (a > 2.5f);
    c += (a >= 3.5f);
    c += (a > 5.0f);
    return (unsigned char)(c | ((bits >> 28) & 8u));
#endif
}
// Two values -> one packed E2M1x2 byte (low nibble = x, high nibble = y).
__device__ __forceinline__ unsigned char fp4_e2m1_pair(float x, float y) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    unsigned short s;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n mov.b16 %0, {t, 0}; }"
        : "=h"(s)
        : "f"(x), "f"(y));
    return (unsigned char)s;
#else
    return (unsigned char)(fp4_e2m1_code(x) | (fp4_e2m1_code(y) << 4));
#endif
}

// Dynamic global scale from a device-resident exact tensor amax (read inside the quantizer: capture-safe).
__device__ __forceinline__ float nvfp4_gx_from_amax(float amax, float fallback) {
    return (amax > 1e-12f && amax < 3.0e38f) ? (kFp4MaxBlockScale / amax) : fallback;
}

// Device block-level max reduction into a global float (atomicMax over non-negative IEEE float bits). One block =
// 256 threads = 8 warps; `NP` planes are reduced in parallel.
template <int NP>
__device__ __forceinline__ void block_amax_atomic(const float (&lm)[NP], float* __restrict__ amax_out) {
    __shared__ float wm[NP][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        float v = lm[p];
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
        if (lane == 0) wm[p][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        const int p = threadIdx.x;
        float b = wm[p][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) b = fmaxf(b, wm[p][w]);
        atomicMax(reinterpret_cast<int*>(amax_out + p), __float_as_int(b));
    }
}

// Quantize one row staged as fp16 in shared memory into packed E2M1 (K/2 bytes) + directly 128x4-swizzled UE4M3
// scales (no separate linear buffer / swizzle pass). Rows at `row >= m_real` (the m_pad padding) are written as zeros
// in both planes. No cross-thread reduction is needed. `gx` is the per-tensor global activation scale (the exact
// dynamic amax scale when REXL3_FP4_DYNAMIC is on, kFp4XScale otherwise).
__device__ __forceinline__ void quant_row_nvfp4_from_smem(const half* __restrict__ rowbuf, unsigned char* __restrict__ packed,
                                                          unsigned char* __restrict__ scales, int row, int K, int m_real,
                                                          float gx) {
    const int kb_n = K >> 4;
    if (row >= m_real) {
        for (int kb = threadIdx.x; kb < kb_n; kb += blockDim.x) {
            *reinterpret_cast<uint2*>(packed + (size_t)kb * 8) = make_uint2(0u, 0u);
            scales[fp4_scale_off(row, kb, K)] = 0;
        }
        return;
    }
    for (int kb = threadIdx.x; kb < kb_n; kb += blockDim.x) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(rowbuf + (size_t)kb * 16);
        const uint4 u1 = *reinterpret_cast<const uint4*>(rowbuf + (size_t)kb * 16 + 8);
        const half2* h0 = reinterpret_cast<const half2*>(&u0);
        const half2* h1 = reinterpret_cast<const half2*>(&u1);
        float2 f[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            f[j] = __half22float2(h0[j]);
            f[4 + j] = __half22float2(h1[j]);
        }
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(f[j].x));
            amax = fmaxf(amax, fabsf(f[j].y));
        }
        const unsigned char sc = fp4_e4m3_code(amax > 0.f ? amax * (gx / 6.f) : 0.f);
        const float sv = fp4_e4m3_val(sc);
        const float inv = sv > 0.f ? gx / sv : 0.f;
        uint2 pk;
        unsigned char* bpk = reinterpret_cast<unsigned char*>(&pk);
#pragma unroll
        for (int j = 0; j < 8; ++j) bpk[j] = fp4_e2m1_pair(f[j].x * inv, f[j].y * inv);
        *reinterpret_cast<uint2*>(packed + (size_t)kb * 8) = pk;
        scales[fp4_scale_off(row, kb, K)] = sc;
    }
}

__global__ void __launch_bounds__(256) rotate_in_quant_nvfp4_kernel(const void* __restrict__ x, int x_dtype,
                                                                    const half* __restrict__ suh,
                                                                    unsigned char* __restrict__ packed,
                                                                    unsigned char* __restrict__ scales, int K, int m_real,
                                                                    float gx) {
    extern __shared__ __align__(16) half rowbuf[];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            float v[4], s[4];
            load4(suh, F16, k, s);
            load4(x, x_dtype, (size_t)row * K + k, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= s[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4(rowbuf, F16, (size_t)k, v);
        }
    }
    __syncthreads();
    quant_row_nvfp4_from_smem(rowbuf, packed + (size_t)row * (K / 2), scales, row, K, m_real, gx);
}

// Amax twin of rotate_in_quant_nvfp4_kernel: identical rotation arithmetic, no stores, reduces max|fp16(xh)| into
// `amax_out[0]`. Used for the exact per-tensor global activation scale.
__global__ void __launch_bounds__(256) rotate_in_amax_nvfp4_kernel(const void* __restrict__ x, int x_dtype,
                                                                   const half* __restrict__ suh,
                                                                   float* __restrict__ amax_out, int K, int m_real) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    float lm = 0.f;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            float v[4], s[4];
            load4(suh, F16, k, s);
            load4(x, x_dtype, (size_t)row * K + k, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= s[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= HAD_SCALE;
                lm = fmaxf(lm, fabsf(__half2float(__float2half_rn(v[j]))));
            }
        }
    }
    float lma[1] = {lm};
    block_amax_atomic<1>(lma, amax_out);
}

template <int N>
__global__ void __launch_bounds__(256) rotate_in_quant_nvfp4_multi_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ su0, const half* __restrict__ su1,
    const half* __restrict__ su2, const half* __restrict__ su3, unsigned char* __restrict__ p0,
    unsigned char* __restrict__ p1, unsigned char* __restrict__ p2, unsigned char* __restrict__ p3,
    unsigned char* __restrict__ s0, unsigned char* __restrict__ s1, unsigned char* __restrict__ s2,
    unsigned char* __restrict__ s3, int K, int m_real, float gx0, float gx1, float gx2, float gx3,
    const float* __restrict__ amax_in, float* __restrict__ gx_dev, float* __restrict__ rs_dev) {
    extern __shared__ __align__(16) half rb[];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int nblk = K >> 7;
    const half* suh[4] = {su0, su1, su2, su3};
    unsigned char* pk[4] = {p0, p1, p2, p3};
    unsigned char* sc[4] = {s0, s1, s2, s3};  // linear scale rows (swizzled by the launcher)
    float gxs[N];
#pragma unroll
    for (int o = 0; o < N; ++o) {
        const float fb = (o == 0 ? gx0 : (o == 1 ? gx1 : (o == 2 ? gx2 : gx3)));
        gxs[o] = amax_in ? nvfp4_gx_from_amax(amax_in[o], fb) : fb;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && gx_dev) {
#pragma unroll
        for (int o = 0; o < N; ++o) gx_dev[o] = gxs[o];
    }
    if (rs_dev && row < m_real && threadIdx.x == 0) rs_dev[row] = 1.f / gxs[0];
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += nw) {
            const int k = blk * 128 + 4 * lane;
            float xv[4];
            load4(x, x_dtype, (size_t)row * K + k, xv);
#pragma unroll
            for (int o = 0; o < N; ++o) {
                float v[4], s[4];
                load4(suh[o], F16, k, s);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xv[j] * s[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                store4(rb + (size_t)o * K, F16, (size_t)k, v);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int o = 0; o < N; ++o)
        quant_row_nvfp4_from_smem(rb + (size_t)o * K, pk[o] + (size_t)row * (K / 2), sc[o], row, K, m_real, gxs[o]);
}

// Amax twin of rotate_in_quant_nvfp4_multi_kernel: reduces each plane's max|fp16(xh)| into amax_out[0..N).
template <int N>
__global__ void __launch_bounds__(256) rotate_in_amax_nvfp4_multi_kernel(
    const void* __restrict__ x, int x_dtype, const half* __restrict__ su0, const half* __restrict__ su1,
    const half* __restrict__ su2, const half* __restrict__ su3, float* __restrict__ amax_out, int K, int m_real) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int nblk = K >> 7;
    const half* suh[4] = {su0, su1, su2, su3};
    float lm[N];
#pragma unroll
    for (int o = 0; o < N; ++o) lm[o] = 0.f;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += nw) {
            const int k = blk * 128 + 4 * lane;
            float xv[4];
            load4(x, x_dtype, (size_t)row * K + k, xv);
#pragma unroll
            for (int o = 0; o < N; ++o) {
                float v[4], s[4];
                load4(suh[o], F16, k, s);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xv[j] * s[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= HAD_SCALE;
                    lm[o] = fmaxf(lm[o], fabsf(__half2float(__float2half_rn(v[j]))));
                }
            }
        }
    }
    block_amax_atomic<N>(lm, amax_out);
}

__global__ void __launch_bounds__(256) swiglu_rot_in_quant_nvfp4_kernel(
    const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up, const half* __restrict__ suh,
    unsigned char* __restrict__ packed, unsigned char* __restrict__ scales, int K, int m_real, float gx) {
    extern __shared__ __align__(16) half rowbuf[];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            float v[4], s[4];
            load4(suh, F16, k, s);
            const size_t at = (size_t)row * K + k;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = __uint_as_float((uint32_t)gate[at + j] << 16);
                const float u = __uint_as_float((uint32_t)up[at + j] << 16);
                v[j] = swiglu_rbf(swiglu_silu(g) * u) * s[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4(rowbuf, F16, (size_t)k, v);
        }
    }
    __syncthreads();
    quant_row_nvfp4_from_smem(rowbuf, packed + (size_t)row * (K / 2), scales, row, K, m_real, gx);
}

__global__ void __launch_bounds__(256) swiglu_rot_in_amax_nvfp4_kernel(
    const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up, const half* __restrict__ suh,
    float* __restrict__ amax_out, int K, int m_real) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    float lm = 0.f;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            float v[4], s[4];
            load4(suh, F16, k, s);
            const size_t at = (size_t)row * K + k;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = __uint_as_float((uint32_t)gate[at + j] << 16);
                const float u = __uint_as_float((uint32_t)up[at + j] << 16);
                v[j] = swiglu_rbf(swiglu_silu(g) * u) * s[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= HAD_SCALE;
                lm = fmaxf(lm, fabsf(__half2float(__float2half_rn(v[j]))));
            }
        }
    }
    float lma[1] = {lm};
    block_amax_atomic<1>(lma, amax_out);
}

__global__ void __launch_bounds__(256) rot_out_swiglu_rot_in_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ cg, const __nv_bfloat16* __restrict__ cu, const half* __restrict__ svhg,
    const half* __restrict__ svhu, const half* __restrict__ biasg, const half* __restrict__ biasu,
    const half* __restrict__ suhd, unsigned char* __restrict__ packed, unsigned char* __restrict__ scales, int K,
    int m_real, float gx_fb, const float* __restrict__ amax_in, const float* __restrict__ gx_in_dev,
    float* __restrict__ rs_dev) {
    extern __shared__ __align__(16) half rowbuf[];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const float gx = amax_in ? nvfp4_gx_from_amax(amax_in[0], gx_fb) : gx_fb;
    const float sg_inv = gx_in_dev ? (1.f / gx_in_dev[0]) : 1.f;
    const float su_inv = gx_in_dev ? (1.f / gx_in_dev[1]) : 1.f;
    if (rs_dev && row < m_real && threadIdx.x == 0) rs_dev[row] = 1.f / gx;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            const size_t at = (size_t)row * K + k;
            const float4 g4 = ldcg4<__nv_bfloat16>(cg, at);
            const float4 u4 = ldcg4<__nv_bfloat16>(cu, at);
            float vg[4] = {__fmul_rn(g4.x, sg_inv), __fmul_rn(g4.y, sg_inv), __fmul_rn(g4.z, sg_inv),
                           __fmul_rn(g4.w, sg_inv)};
            float vu[4] = {__fmul_rn(u4.x, su_inv), __fmul_rn(u4.y, su_inv), __fmul_rn(u4.z, su_inv),
                           __fmul_rn(u4.w, su_inv)};
            fwht128(vg, lane);
            fwht128(vu, lane);
            float s[4];
            load4(suhd, F16, k, s);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sgl = __half2float(__ldg(svhg + k + j));
                const float sul = __half2float(__ldg(svhu + k + j));
                float g = biasg ? __fmaf_rn(__fmul_rn(vg[j], HAD_SCALE), sgl, __half2float(__ldg(biasg + k + j)))
                                : __fmul_rn(__fmul_rn(vg[j], HAD_SCALE), sgl);
                float u = biasu ? __fmaf_rn(__fmul_rn(vu[j], HAD_SCALE), sul, __half2float(__ldg(biasu + k + j)))
                                : __fmul_rn(__fmul_rn(vu[j], HAD_SCALE), sul);
                g = swiglu_rbf(g);
                u = swiglu_rbf(u);
                const float a = swiglu_rbf(swiglu_silu(g) * u);
                vg[j] = __fmul_rn(a, s[j]);
            }
            fwht128(vg, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) vg[j] *= HAD_SCALE;
            store4(rowbuf, F16, (size_t)k, vg);
        }
    }
    __syncthreads();
    quant_row_nvfp4_from_smem(rowbuf, packed + (size_t)row * (K / 2), scales, row, K, m_real, gx);
}

__global__ void __launch_bounds__(256) rot_out_swiglu_rot_in_amax_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ cg, const __nv_bfloat16* __restrict__ cu, const half* __restrict__ svhg,
    const half* __restrict__ svhu, const half* __restrict__ biasg, const half* __restrict__ biasu,
    const half* __restrict__ suhd, const float* __restrict__ gx_in_dev, float* __restrict__ amax_out, int K,
    int m_real) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const float sg_inv = gx_in_dev ? (1.f / gx_in_dev[0]) : 1.f;
    const float su_inv = gx_in_dev ? (1.f / gx_in_dev[1]) : 1.f;
    float lm = 0.f;
    if (row < m_real) {
        for (int blk = warp; blk < nblk; blk += 8) {
            const int k = blk * 128 + 4 * lane;
            const size_t at = (size_t)row * K + k;
            const float4 g4 = ldcg4<__nv_bfloat16>(cg, at);
            const float4 u4 = ldcg4<__nv_bfloat16>(cu, at);
            float vg[4] = {__fmul_rn(g4.x, sg_inv), __fmul_rn(g4.y, sg_inv), __fmul_rn(g4.z, sg_inv),
                           __fmul_rn(g4.w, sg_inv)};
            float vu[4] = {__fmul_rn(u4.x, su_inv), __fmul_rn(u4.y, su_inv), __fmul_rn(u4.z, su_inv),
                           __fmul_rn(u4.w, su_inv)};
            fwht128(vg, lane);
            fwht128(vu, lane);
            float s[4];
            load4(suhd, F16, k, s);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sgl = __half2float(__ldg(svhg + k + j));
                const float sul = __half2float(__ldg(svhu + k + j));
                float g = biasg ? __fmaf_rn(__fmul_rn(vg[j], HAD_SCALE), sgl, __half2float(__ldg(biasg + k + j)))
                                : __fmul_rn(__fmul_rn(vg[j], HAD_SCALE), sgl);
                float u = biasu ? __fmaf_rn(__fmul_rn(vu[j], HAD_SCALE), sul, __half2float(__ldg(biasu + k + j)))
                                : __fmul_rn(__fmul_rn(vu[j], HAD_SCALE), sul);
                g = swiglu_rbf(g);
                u = swiglu_rbf(u);
                const float a = swiglu_rbf(swiglu_silu(g) * u);
                vg[j] = __fmul_rn(a, s[j]);
            }
            fwht128(vg, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                vg[j] *= HAD_SCALE;
                lm = fmaxf(lm, fabsf(__half2float(__float2half_rn(vg[j]))));
            }
        }
    }
    float lma[1] = {lm};
    block_amax_atomic<1>(lma, amax_out);
}

// Per-16-block amax over the decoded trellis values (the same tile decode unpack_nvfp4_kernel quantizes), reduced
// into amax_out[0] so the exact per-weight-matrix global scale s_W = (6 * 448 * 0.5) / max|W_rot| is known at build.
template <int K2, int CB>
__global__ void __launch_bounds__(32) trellis_amax_nvfp4_kernel(const uint32_t* __restrict__ T,
                                                                float* __restrict__ amax_out, int K, int N,
                                                                int64_t stride_k, int64_t stride_nb) {
    const int kt = blockIdx.y, nt = blockIdx.x, lane = threadIdx.x;
    uint32_t w[lane_words<K2>()];
    ldg_lane_words<K2>(T + kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tile_words<K2>(), lane, w);
    uint32_t b[2][2];
    decode_lane<K2, CB>(w, lane, b[0], b[1]);
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = b[j >> 2][(j >> 1) & 1];
        const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
        am = fmaxf(am, fabsf(__half2float(__ushort_as_half(h))));
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
    if (lane == 0) atomicMax(reinterpret_cast<int*>(amax_out), __float_as_int(am));
}

template <int K2, int CB>
__global__ void __launch_bounds__(32) unpack_nvfp4_kernel(const uint32_t* __restrict__ T, unsigned char* __restrict__ W,
                                                          unsigned char* __restrict__ S, int K, int N, int64_t stride_k,
                                                          int64_t stride_nb, float wscale) {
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
    if (lane < 16) {
        const int n = nt * 16 + lane;
        float f[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = __half2float(tile[i][lane]);
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
        const unsigned char sc = fp4_e4m3_code(amax > 0.f ? amax * (wscale / 6.f) : 0.f);
        const float sv = fp4_e4m3_val(sc);
        const float inv = sv > 0.f ? wscale / sv : 0.f;
        uint2 pk;
        unsigned char* bpk = reinterpret_cast<unsigned char*>(&pk);
#pragma unroll
        for (int i = 0; i < 8; ++i) bpk[i] = fp4_e2m1_pair(f[2 * i] * inv, f[2 * i + 1] * inv);
        *reinterpret_cast<uint2*>(W + (size_t)n * (K / 2) + (size_t)kt * 8) = pk;
        S[fp4_scale_off(n, kt, K)] = sc;
    }
}

// Per-device 16-float amax scratch + host readback for the exact dynamic global scales.
static float* fp4_amax_dev() {
    static float* buf[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
    if (!buf[dev]) {
        if (cudaMalloc(&buf[dev], 16 * sizeof(float)) != cudaSuccess) buf[dev] = nullptr;
    }
    return buf[dev];
}
static int fp4_amax_zero(cudaStream_t st, float** d) {
    *d = fp4_amax_dev();
    if (!*d) return (int)cudaErrorMemoryAllocation;
    return cudaMemsetAsync(*d, 0, 16 * sizeof(float), st) == cudaSuccess ? 0 : (int)cudaErrorUnknown;
}
static int fp4_amax_read(float* d, int n, float* out, cudaStream_t st) {
    float h[16];
    if (cudaMemcpyAsync(h, d, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    if (cudaStreamSynchronize(st) != cudaSuccess) return (int)cudaErrorUnknown;
    for (int i = 0; i < n; ++i) out[i] = h[i];
    return 0;
}
static inline float fp4_global_scale(float amax, float fallback) {
    return (fp4_dynamic_scale() && amax > 1e-12f && isfinite(amax)) ? kFp4MaxBlockScale / amax : fallback;
}
static float* fp4_gx_dev() {
    static float* buf[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
    if (!buf[dev]) {
        if (cudaMalloc(&buf[dev], 16 * sizeof(float)) != cudaSuccess) buf[dev] = nullptr;
    }
    return buf[dev];
}
static bool fp4_stream_capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}

// Exact per-weight-matrix global scale s_W = (6 * 448 * 0.5) / max|W_rot| over the decoded trellis.
int fp4_trellis_wscale(int k2, int cb, const uint32_t* T, int k, int n, float* out, cudaStream_t st) {
    if (!fp4_dynamic_scale() || fp4_stream_capturing(st)) {
        *out = kFp4WScale;
        return 0;
    }
    float* d = nullptr;
    int rc = fp4_amax_zero(st, &d);
    if (rc) return rc;
    const dim3 grid((unsigned)(n / 16), (unsigned)(k / 16));
    const int tw = 4 * k2;
    bool launched = false;
#define GB_A4(K2_, CB_)                                                                                             \
    if (k2 == K2_ && cb == CB_) {                                                                                   \
        trellis_amax_nvfp4_kernel<K2_, CB_><<<grid, 32, 0, st>>>(T, d, k, n, (int64_t)(n / 16) * tw, 8LL * tw);      \
        launched = true;                                                                                            \
        rc = GB_CHECK_LAUNCH();                                                                                     \
    }
    GB_EXL3_FOR_ALL(GB_A4)
#undef GB_A4
    if (!launched) return (int)cudaErrorInvalidValue;
    if (rc) return rc;
    float am = 0.f;
    rc = fp4_amax_read(d, 1, &am, st);
    if (rc) return rc;
    *out = fp4_global_scale(am, kFp4WScale);
    return 0;
}

int dispatch_unpack_nvfp4_k2(int k2, int cb, const uint32_t* T, unsigned char* W, unsigned char* S, int k, int n,
                             float wscale, cudaStream_t st) {
    const dim3 grid((unsigned)(n / 16), (unsigned)(k / 16));
    const int tw = 4 * k2;
#define GB_F4(K2_, CB_)                                                                                             \
    if (k2 == K2_ && cb == CB_) {                                                                                   \
        unpack_nvfp4_kernel<K2_, CB_><<<grid, 32, 0, st>>>(T, W, S, k, n, (int64_t)(n / 16) * tw, 8LL * tw, wscale); \
        return GB_CHECK_LAUNCH();                                                                                   \
    }
    GB_EXL3_FOR_ALL(GB_F4)
#undef GB_F4
    return (int)cudaErrorInvalidValue;
}

int launch_rotate_in_quant_nvfp4(const void* x, int x_dtype, const void* suh, void* packed, void* scales, void* lin,
                                 int m, int k, int m_pad, float* gx_out, cudaStream_t st) {
    (void)lin;  // scales are written directly in the 128x4 swizzled layout; no linear plane / swizzle pass
    int rc = prepare_fused_quant_smem(rotate_in_quant_nvfp4_kernel, k);
    if (rc) return rc;
    float gx = kFp4XScale;
    if (fp4_dynamic_scale() && !fp4_stream_capturing(st)) {
        float* d = nullptr;
        rc = fp4_amax_zero(st, &d);
        if (rc) return rc;
        rotate_in_amax_nvfp4_kernel<<<m_pad, 256, 0, st>>>(x, x_dtype, static_cast<const half*>(suh), d, k, m);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        float am = 0.f;
        rc = fp4_amax_read(d, 1, &am, st);
        if (rc) return rc;
        gx = fp4_global_scale(am, kFp4XScale);
    }
    rotate_in_quant_nvfp4_kernel<<<m_pad, 256, (size_t)k * 2, st>>>(
        x, x_dtype, static_cast<const half*>(suh), static_cast<unsigned char*>(packed),
        static_cast<unsigned char*>(scales), k, m, gx);
    rc = GB_CHECK_LAUNCH();
    if (!rc && gx_out) *gx_out = gx;
    return rc;
}

int launch_rotate_in_quant_nvfp4_multi(const void* x, int x_dtype, const void* const* su, void* const* pk,
                                       void* const* sc, void* const* lin, int m, int k, int n, int m_pad,
                                       float* gx_out, cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || n < 1 || n > 4 || !dtype_ok(x_dtype) || !x) return (int)cudaErrorInvalidValue;
    const half* s0 = static_cast<const half*>(su[0]);
    const half* s1 = static_cast<const half*>(su[1]);
    const half* s2 = static_cast<const half*>(su[2]);
    const half* s3 = static_cast<const half*>(su[3]);
    unsigned char* p0 = static_cast<unsigned char*>(pk[0]);
    unsigned char* p1 = static_cast<unsigned char*>(pk[1]);
    unsigned char* p2 = static_cast<unsigned char*>(pk[2]);
    unsigned char* p3 = static_cast<unsigned char*>(pk[3]);
    unsigned char* q0 = static_cast<unsigned char*>(sc[0]);
    unsigned char* q1 = static_cast<unsigned char*>(sc[1]);
    unsigned char* q2 = static_cast<unsigned char*>(sc[2]);
    unsigned char* q3 = static_cast<unsigned char*>(sc[3]);
    unsigned char* l0 = static_cast<unsigned char*>(lin[0]);
    unsigned char* l1 = static_cast<unsigned char*>(lin[1]);
    unsigned char* l2 = static_cast<unsigned char*>(lin[2]);
    unsigned char* l3 = static_cast<unsigned char*>(lin[3]);
    float gx[4] = {kFp4XScale, kFp4XScale, kFp4XScale, kFp4XScale};
    if (fp4_dynamic_scale() && !fp4_stream_capturing(st)) {
        float* d = nullptr;
        int rc = fp4_amax_zero(st, &d);
        if (rc) return rc;
        if (n == 4) {
            rotate_in_amax_nvfp4_multi_kernel<4><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
        } else if (n == 3) {
            rotate_in_amax_nvfp4_multi_kernel<3><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
        } else if (n == 2) {
            rotate_in_amax_nvfp4_multi_kernel<2><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
        } else {
            rotate_in_amax_nvfp4_multi_kernel<1><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
        }
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        float am[4] = {0.f, 0.f, 0.f, 0.f};
        rc = fp4_amax_read(d, n, am, st);
        if (rc) return rc;
        for (int i = 0; i < n; ++i) gx[i] = fp4_global_scale(am[i], kFp4XScale);
    }
    auto prep = [&](void (*kern)(const void*, int, const half*, const half*, const half*, const half*, unsigned char*,
                                 unsigned char*, unsigned char*, unsigned char*, unsigned char*, unsigned char*,
                                 unsigned char*, unsigned char*, int, int, float, float, float, float, const float*,
                                 float*, float*)) -> int {
        const size_t smem = (size_t)n * k * 2;
        if (smem > (size_t)kQuantMaxK * 2 * 4) return (int)cudaErrorInvalidValue;
        if (smem + 256 * sizeof(float) > 48 * 1024) {
            const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess) return (int)e;
        }
        return 0;
    };
    int rc = 0;
    if (n == 4) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<4>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<4><<<m_pad, 256, (size_t)4 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, gx[0], gx[1], gx[2], gx[3],
            nullptr, nullptr, nullptr);
    } else if (n == 3) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<3>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<3><<<m_pad, 256, (size_t)3 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, gx[0], gx[1], gx[2], gx[3],
            nullptr, nullptr, nullptr);
    } else if (n == 2) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<2>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<2><<<m_pad, 256, (size_t)2 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, gx[0], gx[1], gx[2], gx[3],
            nullptr, nullptr, nullptr);
    } else {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<1>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<1><<<m_pad, 256, (size_t)k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, gx[0], gx[1], gx[2], gx[3],
            nullptr, nullptr, nullptr);
    }
    (void)l0; (void)l1; (void)l2; (void)l3;
    rc = GB_CHECK_LAUNCH();
    if (!rc && gx_out) {
        for (int i = 0; i < n; ++i) gx_out[i] = gx[i];
    }
    return rc;
}

int launch_swiglu_rot_in_quant_nvfp4(const void* gate, const void* up, const void* suh, void* packed, void* scales,
                                     void* lin, int m, int k, int m_pad, float* gx_out, cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !gate || !up || !suh || !packed || !scales || !lin)
        return (int)cudaErrorInvalidValue;
    (void)lin;
    int rc = prepare_fused_quant_smem(swiglu_rot_in_quant_nvfp4_kernel, k);
    if (rc) return rc;
    float gx = kFp4XScale;
    if (fp4_dynamic_scale() && !fp4_stream_capturing(st)) {
        float* d = nullptr;
        rc = fp4_amax_zero(st, &d);
        if (rc) return rc;
        swiglu_rot_in_amax_nvfp4_kernel<<<m_pad, 256, 0, st>>>(
            static_cast<const unsigned short*>(gate), static_cast<const unsigned short*>(up),
            static_cast<const half*>(suh), d, k, m);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        float am = 0.f;
        rc = fp4_amax_read(d, 1, &am, st);
        if (rc) return rc;
        gx = fp4_global_scale(am, kFp4XScale);
    }
    swiglu_rot_in_quant_nvfp4_kernel<<<m_pad, 256, (size_t)k * 2, st>>>(
        static_cast<const unsigned short*>(gate), static_cast<const unsigned short*>(up),
        static_cast<const half*>(suh), static_cast<unsigned char*>(packed), static_cast<unsigned char*>(scales), k, m,
        gx);
    rc = GB_CHECK_LAUNCH();
    if (!rc && gx_out) *gx_out = gx;
    return rc;
}

int launch_rot_out_swiglu_rot_in_quant_nvfp4(const void* cg, const void* cu, const void* svhg, const void* svhu,
                                             const void* biasg, const void* biasu, const void* suhd, void* packed,
                                             void* scales, void* lin, int m, int k, int m_pad, float* gx_out,
                                             cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !cg || !cu || !svhg || !svhu || !suhd || !packed ||
        !scales || !lin)
        return (int)cudaErrorInvalidValue;
    (void)lin;
    int rc = prepare_fused_quant_smem(rot_out_swiglu_rot_in_quant_nvfp4_kernel, k);
    if (rc) return rc;
    float gx = kFp4XScale;
    if (fp4_dynamic_scale() && !fp4_stream_capturing(st)) {
        float* d = nullptr;
        rc = fp4_amax_zero(st, &d);
        if (rc) return rc;
        rot_out_swiglu_rot_in_amax_nvfp4_kernel<<<m_pad, 256, 0, st>>>(
            static_cast<const __nv_bfloat16*>(cg), static_cast<const __nv_bfloat16*>(cu),
            static_cast<const half*>(svhg), static_cast<const half*>(svhu), static_cast<const half*>(biasg),
            static_cast<const half*>(biasu), static_cast<const half*>(suhd), nullptr, d, k, m);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        float am = 0.f;
        rc = fp4_amax_read(d, 1, &am, st);
        if (rc) return rc;
        gx = fp4_global_scale(am, kFp4XScale);
    }
    rot_out_swiglu_rot_in_quant_nvfp4_kernel<<<m_pad, 256, (size_t)k * 2, st>>>(
        static_cast<const __nv_bfloat16*>(cg), static_cast<const __nv_bfloat16*>(cu),
        static_cast<const half*>(svhg), static_cast<const half*>(svhu), static_cast<const half*>(biasg),
        static_cast<const half*>(biasu), static_cast<const half*>(suhd), static_cast<unsigned char*>(packed),
        static_cast<unsigned char*>(scales), k, m, gx, nullptr, nullptr, nullptr);
    rc = GB_CHECK_LAUNCH();
    if (!rc && gx_out) *gx_out = gx;
    return rc;
}

// Capture-safe dynamic path (the exact tensor amax stays on device; the quantizer derives the per-tensor global
// activation scale from it and writes the fused consumers' scales): no host readback, so it is legal inside a CUDA
// graph capture.
int launch_rotate_in_quant_nvfp4_multi_dev(const void* x, int x_dtype, const void* const* su, void* const* pk,
                                           void* const* sc, void* const* lin, int m, int k, int n, int m_pad,
                                           cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || n < 1 || n > 4 || !dtype_ok(x_dtype) || !x) return (int)cudaErrorInvalidValue;
    const half* s0 = static_cast<const half*>(su[0]);
    const half* s1 = static_cast<const half*>(su[1]);
    const half* s2 = static_cast<const half*>(su[2]);
    const half* s3 = static_cast<const half*>(su[3]);
    unsigned char* p0 = static_cast<unsigned char*>(pk[0]);
    unsigned char* p1 = static_cast<unsigned char*>(pk[1]);
    unsigned char* p2 = static_cast<unsigned char*>(pk[2]);
    unsigned char* p3 = static_cast<unsigned char*>(pk[3]);
    unsigned char* q0 = static_cast<unsigned char*>(sc[0]);
    unsigned char* q1 = static_cast<unsigned char*>(sc[1]);
    unsigned char* q2 = static_cast<unsigned char*>(sc[2]);
    unsigned char* q3 = static_cast<unsigned char*>(sc[3]);
    unsigned char* l0 = static_cast<unsigned char*>(lin[0]);
    unsigned char* l1 = static_cast<unsigned char*>(lin[1]);
    unsigned char* l2 = static_cast<unsigned char*>(lin[2]);
    unsigned char* l3 = static_cast<unsigned char*>(lin[3]);
    float* d = nullptr;
    int rc = fp4_amax_zero(st, &d);
    if (rc) return rc;
    if (n == 4) {
        rotate_in_amax_nvfp4_multi_kernel<4><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
    } else if (n == 3) {
        rotate_in_amax_nvfp4_multi_kernel<3><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
    } else if (n == 2) {
        rotate_in_amax_nvfp4_multi_kernel<2><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
    } else {
        rotate_in_amax_nvfp4_multi_kernel<1><<<m_pad, 256, 0, st>>>(x, x_dtype, s0, s1, s2, s3, d, k, m);
    }
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    float* gxd = fp4_gx_dev();
    if (!gxd) return (int)cudaErrorMemoryAllocation;
    auto prep = [&](void (*kern)(const void*, int, const half*, const half*, const half*, const half*, unsigned char*,
                                 unsigned char*, unsigned char*, unsigned char*, unsigned char*, unsigned char*,
                                 unsigned char*, unsigned char*, int, int, float, float, float, float, const float*,
                                 float*, float*)) -> int {
        const size_t smem = (size_t)n * k * 2;
        if (smem > (size_t)kQuantMaxK * 2 * 4) return (int)cudaErrorInvalidValue;
        if (smem + 256 * sizeof(float) > 48 * 1024) {
            const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess) return (int)e;
        }
        return 0;
    };
    if (n == 4) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<4>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<4><<<m_pad, 256, (size_t)4 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, kFp4XScale, kFp4XScale, kFp4XScale,
            kFp4XScale, d, gxd, nullptr);
    } else if (n == 3) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<3>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<3><<<m_pad, 256, (size_t)3 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, kFp4XScale, kFp4XScale, kFp4XScale,
            kFp4XScale, d, gxd, nullptr);
    } else if (n == 2) {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<2>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<2><<<m_pad, 256, (size_t)2 * k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, kFp4XScale, kFp4XScale, kFp4XScale,
            kFp4XScale, d, gxd, nullptr);
    } else {
        rc = prep(rotate_in_quant_nvfp4_multi_kernel<1>);
        if (rc) return rc;
        rotate_in_quant_nvfp4_multi_kernel<1><<<m_pad, 256, (size_t)k * 2, st>>>(
            x, x_dtype, s0, s1, s2, s3, p0, p1, p2, p3, q0, q1, q2, q3, k, m, kFp4XScale, kFp4XScale, kFp4XScale,
            kFp4XScale, d, gxd, nullptr);
    }
    (void)l0; (void)l1; (void)l2; (void)l3;
    return GB_CHECK_LAUNCH();
}

int launch_rot_out_swiglu_rot_in_quant_nvfp4_dev(const void* cg, const void* cu, const void* svhg, const void* svhu,
                                                 const void* biasg, const void* biasu, const void* suhd, void* packed,
                                                 void* scales, void* lin, int m, int k, int m_pad, float* rs_dev,
                                                 cudaStream_t st) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !cg || !cu || !svhg || !svhu || !suhd || !packed ||
        !scales || !lin)
        return (int)cudaErrorInvalidValue;
    (void)lin;
    int rc = prepare_fused_quant_smem(rot_out_swiglu_rot_in_quant_nvfp4_kernel, k);
    if (rc) return rc;
    float* d = nullptr;
    rc = fp4_amax_zero(st, &d);
    if (rc) return rc;
    float* gxd = fp4_gx_dev();
    if (!gxd) return (int)cudaErrorMemoryAllocation;
    rot_out_swiglu_rot_in_amax_nvfp4_kernel<<<m_pad, 256, 0, st>>>(
        static_cast<const __nv_bfloat16*>(cg), static_cast<const __nv_bfloat16*>(cu),
        static_cast<const half*>(svhg), static_cast<const half*>(svhu), static_cast<const half*>(biasg),
        static_cast<const half*>(biasu), static_cast<const half*>(suhd), gxd, d, k, m);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    rot_out_swiglu_rot_in_quant_nvfp4_kernel<<<m_pad, 256, (size_t)k * 2, st>>>(
        static_cast<const __nv_bfloat16*>(cg), static_cast<const __nv_bfloat16*>(cu),
        static_cast<const half*>(svhg), static_cast<const half*>(svhu), static_cast<const half*>(biasg),
        static_cast<const half*>(biasu), static_cast<const half*>(suhd), static_cast<unsigned char*>(packed),
        static_cast<unsigned char*>(scales), k, m, kFp4XScale, d, gxd, rs_dev);
    return GB_CHECK_LAUNCH();
}

// --- cublasLt NVFP4 GEMM cache --------------------------------------------------------------------------------------
bool fp4_desc(int m, int k, int n, const void* sa, const void* sb, cublasLtMatmulDesc_t* desc, cublasLtMatrixLayout_t* a,
              cublasLtMatrixLayout_t* b, cublasLtMatrixLayout_t* c) {
    *desc = nullptr;
    *a = nullptr;
    *b = nullptr;
    *c = nullptr;
    bool ok = cublasLtMatmulDescCreate(desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
    if (ok) {
        const int mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        ok = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS;
    }
    if (ok && sa && sb) {
        const void* pa = sa;
        const void* pb = sb;
        ok = cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa)) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(*desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb)) == CUBLAS_STATUS_SUCCESS;
    }
    if (ok)
        ok = cublasLtMatrixLayoutCreate(a, CUDA_R_4F_E2M1, k, n, k) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(b, CUDA_R_4F_E2M1, k, m, k) == CUBLAS_STATUS_SUCCESS &&
             cublasLtMatrixLayoutCreate(c, CUDA_R_16BF, n, m, n) == CUBLAS_STATUS_SUCCESS;
    if (!ok) {
        if (*a) cublasLtMatrixLayoutDestroy(*a);
        if (*b) cublasLtMatrixLayoutDestroy(*b);
        if (*c) cublasLtMatrixLayoutDestroy(*c);
        if (*desc) cublasLtMatmulDescDestroy(*desc);
        *desc = nullptr;
        *a = nullptr;
        *b = nullptr;
        *c = nullptr;
        return false;
    }
    return true;
}

double fp4_time_algo(cublasLtHandle_t lt, cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                     cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t* algo, const void* w, const void* x, void* cc,
                     void* wsp, size_t ws, cudaStream_t st, int reps, void* flush, size_t flush_bytes) {
    const float one = 1.f, zero = 0.f;
    if (cublasLtMatmul(lt, desc, &one, w, a, x, b, &zero, cc, c, cc, c, algo, wsp, ws, st) != CUBLAS_STATUS_SUCCESS) return -1.0;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess) return -1.0;
    if (cudaEventCreate(&e1) != cudaSuccess) {
        cudaEventDestroy(e0);
        return -1.0;
    }
    bool ok = true;
    double sum_ms = 0.0;
    int timed = 0;
    for (int i = 0; i < reps && ok; ++i) {
        // evict the operands from L2 before each timed launch: a stream-K style candidate that re-reads the weights
        // looks artificially fast on a warm cache and much slower on the cold weights a real prefill streams.
        if (flush) cudaMemsetAsync(flush, 0x5a, flush_bytes, st);
        cudaEventRecord(e0, st);
        ok = cublasLtMatmul(lt, desc, &one, w, a, x, b, &zero, cc, c, cc, c, algo, wsp, ws, st) == CUBLAS_STATUS_SUCCESS;
        cudaEventRecord(e1, st);
        float ms = -1.f;
        if (cudaEventSynchronize(e1) != cudaSuccess || cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) ok = false;
        if (ok) {
            sum_ms += ms;
            timed++;
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ok && timed > 0 ? sum_ms / (double)timed : -1.0;
}

// `REXL3_FP4_ALGO=heuristic`: skip the cold timing sweep and take the first valid cuBLASLt heuristic candidate. Makes
// the per-shape algorithm choice deterministic across boots/requests (timing noise otherwise flips near-tied kernels).
// cuBLASLt candidate selection for the NVFP4 GEMM. Default: the heuristic's first valid candidate (deterministic across
// boots and prompt lengths, no cold timing sweep; measured equal-or-faster than the sweep on the trunk shapes).
// `REXL3_FP4_ALGO=bench` restores the cold-cache sweep over the top-8 heuristic candidates.
bool fp4_algo_heuristic() {
    static const bool h = [] {
        const char* v = std::getenv("REXL3_FP4_ALGO");
        return !(v != nullptr && std::strcmp(v, "bench") == 0);
    }();
    return h;
}

struct LtFp4 {
    struct Entry {
        int dev = -1, m = 0, k = 0, n = 0;
        cublasLtMatmulAlgo_t algo;
        size_t ws = 0;
    };
    static constexpr int kCap = 64;
    Entry e[kCap];
    int used = 0;
    int next_evict = 0;
    void* ws_mem = nullptr;
    void* dummy_s = nullptr;
    void* flush_buf = nullptr;
    static constexpr size_t kFlushBytes = 256u << 20;
    bool capture_miss = false;
    ~LtFp4() {
        if (!cuda_runtime_alive()) return;
        if (ws_mem) cudaFree(ws_mem);
        if (dummy_s) cudaFree(dummy_s);
        if (flush_buf) cudaFree(flush_buf);
    }
    void* ensure_flush() {
        if (!flush_buf && cudaMalloc(&flush_buf, kFlushBytes) != cudaSuccess) flush_buf = nullptr;
        return flush_buf;
    }
    void* ws_ptr(const Entry& en) const { return en.ws ? ws_mem : nullptr; }
    bool ensure_ws() {
        if (!ws_mem && cudaMalloc(&ws_mem, kFp4MaxWs) != cudaSuccess) ws_mem = nullptr;
        return ws_mem != nullptr;
    }
    bool ensure_dummy() {
        if (!dummy_s && cudaMalloc(&dummy_s, 16u << 20) != cudaSuccess) dummy_s = nullptr;
        if (dummy_s) cudaMemset(dummy_s, 0x38, 16u << 20);
        return dummy_s != nullptr;
    }
    const Entry* get(cublasLtHandle_t lt, int m, int k, int n, const void* w, const void* wsc, const void* x,
                     const void* xsc, void* cc, cudaStream_t st, bool bench = false) {
        capture_miss = false;
        int dev = 0;
        cudaGetDevice(&dev);
        for (int i = 0; i < used; ++i)
            if (e[i].dev == dev && e[i].m == m && e[i].k == k && e[i].n == n) return &e[i];
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
        if (capturing) {
            capture_miss = true;
            return nullptr;
        }
        if (!ensure_dummy()) return nullptr;
        ensure_flush();
        Entry out;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        do {
            if (!fp4_desc(m, k, n, dummy_s, dummy_s, &desc, &a, &b, &c)) break;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
            size_t capws = kFp4MaxWs;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &capws, sizeof(capws));
            cublasLtMatmulHeuristicResult_t res[16];
            int nret = 0;
            const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 16, res, &nret);
            if (hs != CUBLAS_STATUS_SUCCESS || nret <= 0) break;
            int best = -1;
            double best_ms = -1.0;
            if (w && x && cc && wsc && xsc && !fp4_algo_heuristic()) {
                // benchmark with the real scale pointers on a descriptor carrying them, cold-cache
                cublasLtMatmulDesc_t d2 = nullptr;
                cublasLtMatrixLayout_t a2 = nullptr, b2 = nullptr, c2 = nullptr;
                if (fp4_desc(m, k, n, wsc, xsc, &d2, &a2, &b2, &c2)) {
                    int benched = 0;
                    for (int i = 0; i < nret && benched < 8; ++i) {
                        if (res[i].workspaceSize > kFp4MaxWs) continue;
                        if (res[i].workspaceSize && !ensure_ws()) continue;
                        cublasLtMatmulHeuristicResult_t chk;
                        if (cublasLtMatmulAlgoCheck(lt, d2, a2, b2, c2, c2, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS)
                            continue;
                        if (best < 0) best = i;
                        benched++;
                        const double ms = fp4_time_algo(lt, d2, a2, b2, c2, &res[i].algo, w, x, cc, ws_mem,
                                                        res[i].workspaceSize, st, 2, flush_buf, kFlushBytes);
                        if (ms > 0.0 && (best_ms < 0.0 || ms < best_ms)) {
                            best_ms = ms;
                            best = i;
                        }
                    }
                    if (a2) cublasLtMatrixLayoutDestroy(a2);
                    if (b2) cublasLtMatrixLayoutDestroy(b2);
                    if (c2) cublasLtMatrixLayoutDestroy(c2);
                    if (d2) cublasLtMatmulDescDestroy(d2);
                }
                if (best >= 0 && best_ms > 0.0)
                    fprintf(stderr, "rexl3 event=exl3_fp4_shape m=%d k=%d n=%d ws=%zu ms=%.3f tflops=%.1f\n", m, k, n,
                            res[best].workspaceSize, best_ms, 2.0 * (double)m * k * n / (best_ms * 1e9));
            } else {
                for (int i = 0; i < nret && i < 16; ++i) {
                    if (res[i].workspaceSize > kFp4MaxWs) continue;
                    if (res[i].workspaceSize && !ensure_ws()) continue;
                    cublasLtMatmulHeuristicResult_t chk;
                    if (cublasLtMatmulAlgoCheck(lt, desc, a, b, c, c, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS) continue;
                    best = i;
                    break;
                }
            }
            if (best >= 0) {
                out.algo = res[best].algo;
                out.ws = res[best].workspaceSize;
                out.dev = dev;
                out.m = m;
                out.k = k;
                out.n = n;
            }
        } while (false);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (desc) fp8_desc_destroy(desc, a, b, c);
        if (out.m != m) return nullptr;
        if (used < kCap) {
            int slot = used++;
            e[slot] = out;
            return &e[slot];
        }
        int slot = next_evict;
        next_evict = (next_evict + 1) & (kCap - 1);
        e[slot] = out;
        return &e[slot];
    }
};

std::mutex g_ltfp4_mu;
LtFp4& shared_ltfp4_cache() {
    static LtFp4 cache;
    return cache;
}

int run_nvfp4_gemm(const void* w, const void* wsc, const void* x, const void* xsc, void* c, int m, int k, int n,
                   float alpha, cudaStream_t st) {
    cublasLtHandle_t lt = lt_handle();
    if (!lt) return (int)cudaErrorUnknown;
    LtFp4::Entry e;
    void* wsm = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ltfp4_mu);
        LtFp4& cache = shared_ltfp4_cache();
        const LtFp4::Entry* ep = cache.get(lt, m, k, n, w, wsc, x, xsc, c, st);
        if (!ep) return cache.capture_miss ? (int)cudaErrorNotReady : (int)cudaErrorNotSupported;
        e = *ep;
        wsm = cache.ws_ptr(*ep);
    }
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, cl = nullptr;
    if (!fp4_desc(m, k, n, wsc, xsc, &desc, &a, &b, &cl)) return (int)cudaErrorUnknown;
    const float one = alpha, zero = 0.f;
    int rc = 0;
    if (cublasLtMatmul(lt, desc, &one, w, a, x, b, &zero, c, cl, c, cl, &e.algo, wsm, e.ws, st) !=
        CUBLAS_STATUS_SUCCESS)
        rc = (int)cudaErrorNotSupported;
    fp8_desc_destroy(desc, a, b, cl);
    return rc;
}

// Resident NVFP4 shadow registry, keyed by trellis pointer: `w` = packed [N, K/2] base, scales at +align256(K*N/2).
struct Fp4ShadowPlane {
    const void* trellis;
    unsigned char* w;
    float wscale;
};
std::mutex g_shadow4_mu;
std::vector<Fp4ShadowPlane> g_shadow4_planes;

const unsigned char* nvfp4_shadow_lookup(const void* trellis) {
    if (!trellis) return nullptr;
    std::lock_guard<std::mutex> lk(g_shadow4_mu);
    for (const auto& e : g_shadow4_planes)
        if (e.trellis == trellis) return e.w;
    return nullptr;
}

// Per-weight-matrix global network scale of a resident shadow plane, matched by shadow base pointer or trellis.
bool nvfp4_wscale_lookup(const void* key, float* out) {
    if (!key || !out) return false;
    std::lock_guard<std::mutex> lk(g_shadow4_mu);
    for (const auto& e : g_shadow4_planes)
        if (e.w == key || e.trellis == key) {
            *out = e.wscale;
            return true;
        }
    return false;
}

int nvfp4_probe_ok() {
    static std::atomic<int> ready[64] = {};
    static int okv[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (ready[dev].load(std::memory_order_acquire) == 0) {
        int ok = 0;
        cublasLtHandle_t lt = lt_handle();
        void* d = nullptr;
        if (lt && cudaMalloc(&d, 1u << 20) == cudaSuccess) {
            cudaMemset(d, 0x38, 1u << 20);
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
            if (fp4_desc(2304, 6656, 19968, d, d, &desc, &a, &b, &c)) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    size_t capws = kFp4MaxWs;
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &capws, sizeof(capws));
                    cublasLtMatmulHeuristicResult_t res[8];
                    int nret = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 8, res, &nret) == CUBLAS_STATUS_SUCCESS &&
                        nret > 0)
                        ok = 1;
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                fp8_desc_destroy(desc, a, b, c);
            }
            cudaFree(d);
        }
        okv[dev] = ok;
        ready[dev].store(1, std::memory_order_release);
    }
    return okv[dev];
}

int fp4_prewarm_impl(const int* kn, int n_shapes, cudaStream_t st) {
    if (!kn || n_shapes <= 0) return (int)cudaErrorInvalidValue;
    if (!nvfp4_probe_ok()) return 0;
    const int ms[5] = {512, 1024, 2048, 2304, 4608};
    for (int si = 0; si < n_shapes; ++si) {
        const int k = kn[2 * si], n = kn[2 * si + 1];
        if (k <= 0 || n <= 0 || k % 128 || n % 128) return (int)cudaErrorInvalidValue;
        const int mp_max = fp4_m_pad(4608);
        const size_t szW = align256((size_t)k * n / 2);
        const size_t szS = align256(fp4_scale_bytes(n, k));
        const size_t szX = align256((size_t)mp_max * k / 2);
        const size_t szXS = align256(fp4_scale_bytes(mp_max, k));
        const size_t szC = (size_t)mp_max * n * 2;
        void *w = nullptr, *ws = nullptr, *x = nullptr, *xs = nullptr, *cc = nullptr;
        bool ok = cudaMalloc(&w, szW) == cudaSuccess && cudaMalloc(&ws, szS) == cudaSuccess &&
                  cudaMalloc(&x, szX) == cudaSuccess && cudaMalloc(&xs, szXS) == cudaSuccess &&
                  cudaMalloc(&cc, szC) == cudaSuccess;
        if (ok) {
            cudaMemsetAsync(w, 0, szW, st);
            cudaMemsetAsync(ws, 0x38, szS, st);
            cudaMemsetAsync(x, 0, szX, st);
            cudaMemsetAsync(xs, 0x38, szXS, st);
            cudaMemsetAsync(cc, 0, szC, st);
            cudaStreamSynchronize(st);
            std::lock_guard<std::mutex> lk(g_ltfp4_mu);
            LtFp4& cache = shared_ltfp4_cache();
            for (int mi = 0; mi < 5; ++mi) {
                const int mp = fp4_m_pad(ms[mi]);
                cache.get(lt_handle(), mp, k, n, w, ws, x, xs, cc, st, true);
            }
        }
        if (w) cudaFree(w);
        if (ws) cudaFree(ws);
        if (x) cudaFree(x);
        if (xs) cudaFree(xs);
        if (cc) cudaFree(cc);
    }
    return 0;
}

// Activation plane pointers inside the pipe scratch: packed at `base`, scales at +align256(mp*k/2).
struct Fp4Act {
    unsigned char* data;
    unsigned char* scales;  // swizzled
    unsigned char* lin;     // linear scratch (same size, swizzled into `scales` after the quant kernel)
};
Fp4Act fp4_act_plane(unsigned char* base, int mp, int k) {
    Fp4Act p;
    p.data = base;
    p.lin = base + align256((size_t)mp * (size_t)(k / 2));
    p.scales = p.lin + align256(fp4_scale_bytes(mp, k));
    return p;
}
size_t fp4_act_plane_bytes(int mp, int k) {
    return align256((size_t)mp * (size_t)(k / 2)) + 2 * align256(fp4_scale_bytes(mp, k));
}
// Scratch planes for the single-linear NVFP4 entry (same region order as the FP8 arm, sized with fp4_m_pad).
struct Fp4SinglePlanes {
    half* xh;
    unsigned char* wq;
    unsigned char* xq;
    char* c;
    float* rs;
};
Fp4SinglePlanes fp4_single_planes(void* scratch, int m, int k, int n) {
    const size_t mp = (size_t)fp4_m_pad(m);
    char* s = static_cast<char*>(scratch);
    Fp4SinglePlanes p;
    size_t off = 0;
    p.xh = reinterpret_cast<half*>(s + off);
    off += align256((size_t)m * k * 2);
    p.wq = reinterpret_cast<unsigned char*>(s + off);
    off += align256((size_t)k * n);
    p.xq = reinterpret_cast<unsigned char*>(s + off);
    off += align256(mp * k);
    p.c = s + off;
    off += align256(mp * n * 2);
    p.rs = reinterpret_cast<float*>(s + off);
    return p;
}
size_t fp4_single_scratch_bytes(int m, int k, int n) {
    const size_t mp = (size_t)fp4_m_pad(m);
    size_t total = 0;
    total += align256((size_t)m * k * 2);
    total += align256((size_t)k * n);
    total += align256(mp * k);
    total += align256(mp * n * 2);
    total += align256((size_t)m * 4);
    return total;
}

}  // namespace

// Test hooks for the unfused reference chain (rotate_in -> quant_rows) and the two fused E4M3 input kernels.
GB_EXPORT int gb_exl3_rotate_in_quant_e4m3(const void* x, int x_dtype, const void* suh, void* xq, void* rs, int m, int k,
                                           void* stream) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !dtype_ok(x_dtype) || !x || !suh || !xq || !rs)
        return (int)cudaErrorInvalidValue;
    int rc = prepare_fused_quant_smem(rotate_in_quant_e4m3_kernel, k);
    if (rc) return rc;
    rotate_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, gb_stream(stream)>>>(
        x, x_dtype, static_cast<const half*>(suh), static_cast<__nv_fp8_e4m3*>(xq), static_cast<float*>(rs), k);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_exl3_swiglu_rot_in_quant_e4m3(const void* gate, const void* up, const void* suh, void* xq, void* rs,
                                               int m, int k, void* stream) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !gate || !up || !suh || !xq || !rs)
        return (int)cudaErrorInvalidValue;
    int rc = prepare_fused_quant_smem(swiglu_rot_in_quant_e4m3_kernel, k);
    if (rc) return rc;
    swiglu_rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, gb_stream(stream)>>>(
        static_cast<const unsigned short*>(gate), static_cast<const unsigned short*>(up),
        static_cast<const half*>(suh), static_cast<__nv_fp8_e4m3*>(xq), static_cast<float*>(rs), k);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_exl3_quant_rows_e4m3(const void* x, void* xq, void* rs, int m, int k, void* stream) {
    if (m < 1 || k <= 0 || k % 128 || k > kQuantMaxK || !x || !xq || !rs) return (int)cudaErrorInvalidValue;
    return launch_quant_rows_e4m3(static_cast<const half*>(x), static_cast<__nv_fp8_e4m3*>(xq), static_cast<float*>(rs), m,
                                  k, gb_stream(stream));
}

// 1 when this device's cublasLt takes an E4M3 x E4M3 -> fp32 GEMM (NN workspace-free on sm_120 / sm_121 and later, or Ada
// sm_89's TN form with FAST_ACCUM and a 32 MiB workspace preference; see fp8_probe_mode). Probed once per device; a device
// that refuses keeps the fp16 pinned path.
GB_EXPORT int gb_exl3_prefill_fp8_ok() { return fp8_probe_mode() != 0 ? 1 : 0; }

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
// The shared body of the FP8 prefill entry points (`gb_exl3_prefill_pinned_fp8`, `_qrope`, `_swiglu`; the internal
// `gb_exl3_linear_prefill_fp8_ex`): the fused input stage (rotate_in + E4M3 quant when `gate == nullptr`, or SwiGLU +
// rotate_in + E4M3 quant when gate/up are given) -> W_q E4M3 unpack -> FP8 GEMM -> epilogue. With k <= kFusedQuantMaxK
// (24,320; one fp16 row inside the default 48 KiB shared memory, with the top of the range opting in if needed) the
// input stage runs the smem-staged fused kernel (the global xh / mlp_act round-trip is gone); a wider
// k <= kQuantMaxK (36,864), or a refused shared-memory opt-in, falls back to the old rotate_in + quant_rows_e4m3 pair
// (the caller's validation already refuses k > kQuantMaxK on every entry point; the SwiGLU form has no unfused staging
// buffer here and reports the opt-in error instead).
// The FP8 input stage: fused rotate_in/SwiGLU + E4M3 row quantization (or the unfused fallback) into xq/rs, plus the
// padding-row zero fill. Same arithmetic as before, factored so the pipelined pair entry point can interleave two layers.
static int fp8_input_stage(const void* x, int x_dtype, const void* gate, const void* up, const void* suh, half* xh,
                           __nv_fp8_e4m3* xq, float* rs, int m, int k, cudaStream_t st) {
    const int m_pad = fp8_m_pad(m);
    int rc = 0;
    bool fused_ran = false;
    if (fused_quant_k_ok(k)) {
        const int prep = gate != nullptr ? prepare_fused_quant_smem(swiglu_rot_in_quant_e4m3_kernel, k)
                                         : prepare_fused_quant_smem(rotate_in_quant_e4m3_kernel, k);
        if (prep == 0) {
            if (gate != nullptr) {
                swiglu_rot_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(
                    static_cast<const unsigned short*>(gate), static_cast<const unsigned short*>(up),
                    static_cast<const half*>(suh), xq, rs, k);
            } else {
                rotate_in_quant_e4m3_kernel<<<m, 256, (size_t)k * 2, st>>>(x, x_dtype, static_cast<const half*>(suh), xq, rs, k);
            }
            rc = GB_CHECK_LAUNCH();
            fused_ran = true;
        } else if (gate != nullptr) {
            return prep;  // no unfused SwiGLU staging buffer here; a refused opt-in cannot fall back
        }
    }
    if (!fused_ran) {
        if (gate != nullptr) return (int)cudaErrorInvalidValue;  // unfused SwiGLU staging is unavailable here
        rc = rotate_in(x, x_dtype, suh, xh, m, k, st);
        if (rc) return rc;
        rc = launch_quant_rows_e4m3(xh, xq, rs, m, k, st);
    }
    if (rc) return rc;
    if (m_pad > m && cudaMemsetAsync(xq + (size_t)m * k, 0, (size_t)(m_pad - m) * k, st) != cudaSuccess)
        return (int)cudaErrorUnknown;
    return 0;
}

static int fp8_epilogue(char* c, const float* rs, float wscale, const void* svh, const void* bias, void* y, int y_dtype,
                        int m, int n, int c_bf16, bool qrope, const void* cos, const void* sin, int table_stride,
                        int pos0, int pos_step, int do_rot, const void* row_pos, cudaStream_t st) {
    // dequantization: xq holds q = x * 448 / s, W_q8 holds w * 448 / s_w (= w / s_w), so the epilogue's factor is
    // (s / 448) * s_w
    const half* sv = static_cast<const half*>(svh);
    const half* bi = static_cast<const half*>(bias);
    if (qrope) {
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
    if (c_bf16)
        return rotate_out_bf16(reinterpret_cast<const __nv_bfloat16*>(c), sv, bi, y, y_dtype, m, n, 1, st, rs, wscale / 448.f);
    return rotate_out(reinterpret_cast<const float*>(c), sv, bi, y, y_dtype, m, n, 1, st, false, rs, wscale / 448.f);
}

static int gb_exl3_linear_prefill_fp8_ex(const void* x, int x_dtype, const void* gate, const void* up, const void* trellis,
                                 const void* suh, const void* svh, const void* bias, void* y, int y_dtype, int m,
                                 int k, int n, int k2, int codebook, void* scratch, size_t scratch_bytes,
                                 cudaStream_t st, bool qrope, const void* cos, const void* sin, int table_stride,
                                 int pos0, int pos_step, int do_rot, const void* row_pos) {
    const int m_pad = fp8_m_pad(m);
    const Fp8Planes p = fp8_planes(scratch, m, k, n, 1);
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const int fp8_transpose = fp8_mode_is_tn(fp8_probe_mode()) ? 1 : 0;   // Ada TN: W_q unpacked as [N, K]
    int rc = fp8_input_stage(x, x_dtype, gate, up, suh, p.xh, p.xq, p.rs, m, k, st);
    if (rc) return rc;
    const float wscale = fp8_weight_scale(codebook);
    rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), p.wq[0], k, n, 1.f / wscale, fp8_transpose, st);
    if (rc) return rc;
    rc = run_fp8_gemm(p.wq[0], p.xq, p.c, m_pad, k, n, c_bf16, st);  // A = W_q [n, k], B = xq [k, m_pad], C [n, m_pad]
    if (rc) return rc;
    return fp8_epilogue(p.c, p.rs, wscale, svh, bias, y, y_dtype, m, n, c_bf16, qrope, cos, sin, table_stride, pos0,
                        pos_step, do_rot, row_pos, st);
}

// Pipelined pair: two linears of one shape (k, n) on one input `x` (q|gate, k|v, mlp.gate|mlp.up prefill), each with its
// own weights and `suh` rotation. The aux stream unpacks weight 0 while the main stream quantizes x; weight 1's unpack is
// then queued on the aux stream behind weight 0's and overlaps the main stream's GEMM + epilogue of layer 0 (and the
// quantization of layer 1), hiding the second unpack behind the first GEMM. Both W_q8 planes live in one scratch (see
// fp8_scratch_bytes_planes(..., 2)); the main stream forks the aux stream through an event pair, so a CUDA-graph capture
// of the pair records the cross-stream dependency. Bits are the single-linear entry points' (same kernels, same order).
GB_EXPORT size_t gb_exl3_prefill_fp8_pair_scratch_bytes(int m, int k, int n) {
    if (m < 1 || k <= 0 || n <= 0 || k > kQuantMaxK) return 0;
    return fp8_scratch_bytes_planes(m, k, n, 2);
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_pair(const void* x, int x_dtype, const void* trellis0, const void* suh0,
                                              const void* svh0, const void* bias0, void* y0, const void* trellis1,
                                              const void* suh1, const void* svh1, const void* bias1, void* y1,
                                              int y_dtype, int m, int k, int n, int k2_0, int codebook0, int k2_1,
                                              int codebook1, void* scratch, size_t scratch_bytes, void* main_stream,
                                              void* aux_stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2_0, codebook0) ||
        !shape_ok_k2(k, n, k2_1, codebook1) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || k > kQuantMaxK ||
        !fused_quant_k_ok(k) || !x || !trellis0 || !suh0 || !svh0 || !y0 || !trellis1 || !suh1 || !svh1 || !y1 ||
        !scratch || !aux_stream || scratch_bytes < fp8_scratch_bytes_planes(m, k, n, 2))
        return (int)cudaErrorInvalidValue;
    const int m_pad = fp8_m_pad(m);
    const cudaStream_t st = gb_stream(main_stream);
    const cudaStream_t aux = gb_stream(aux_stream);
    const Fp8Planes p = fp8_planes(scratch, m, k, n, 2);
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const int fp8_transpose = fp8_mode_is_tn(fp8_probe_mode()) ? 1 : 0;
    static thread_local cudaEvent_t ev_fork[64] = {}, ev0[64] = {}, ev1[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int)cudaErrorInvalidDevice;
    if (!ev_fork[dev]) {
        if (cudaEventCreateWithFlags(&ev_fork[dev], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev0[dev], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev1[dev], cudaEventDisableTiming) != cudaSuccess)
            return (int)cudaErrorUnknown;
    }
    const float wscale0 = fp8_weight_scale(codebook0);
    const float wscale1 = fp8_weight_scale(codebook1);
    // fork the aux stream off the main stream's current position (a legal CUDA-graph capture fork)
    if (cudaEventRecord(ev_fork[dev], st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, ev_fork[dev], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    int rc = dispatch_unpack_e4m3_k2(k2_0, codebook0, static_cast<const uint32_t*>(trellis0), p.wq[0], k, n,
                                     1.f / wscale0, fp8_transpose, aux);
    if (rc) return rc;
    if (cudaEventRecord(ev0[dev], aux) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = dispatch_unpack_e4m3_k2(k2_1, codebook1, static_cast<const uint32_t*>(trellis1), p.wq[1], k, n,
                                 1.f / wscale1, fp8_transpose, aux);
    if (rc) return rc;
    if (cudaEventRecord(ev1[dev], aux) != cudaSuccess) return (int)cudaErrorUnknown;
    // main: layer 0 input stage (overlaps fork/unpack 0), wait unpack 0, GEMM 0, epilogue 0
    rc = fp8_input_stage(x, x_dtype, nullptr, nullptr, suh0, p.xh, p.xq, p.rs, m, k, st);
    if (rc) return rc;
    if (cudaStreamWaitEvent(st, ev0[dev], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_fp8_gemm(p.wq[0], p.xq, p.c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    rc = fp8_epilogue(p.c, p.rs, wscale0, svh0, bias0, y0, y_dtype, m, n, c_bf16, false, nullptr, nullptr, 0, 0, 0, 0,
                      nullptr, st);
    if (rc) return rc;
    // main: layer 1 input stage (overlaps unpack 1), wait unpack 1, GEMM 1, epilogue 1
    rc = fp8_input_stage(x, x_dtype, nullptr, nullptr, suh1, p.xh, p.xq, p.rs, m, k, st);
    if (rc) return rc;
    if (cudaStreamWaitEvent(st, ev1[dev], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_fp8_gemm(p.wq[1], p.xq, p.c, m_pad, k, n, c_bf16, st);
    if (rc) return rc;
    return fp8_epilogue(p.c, p.rs, wscale1, svh1, bias1, y1, y_dtype, m, n, c_bf16, false, nullptr, nullptr, 0, 0, 0, 0,
                        nullptr, st);
}

// Cross-projection FP8 weight pipeline: one scratch holds two W_q8 planes (`plane_bytes` each, the largest k*n of the
// model's projections) plus the shared activation planes; every call unpacks the NEXT projection's trellis into the free
// plane on the aux stream while the CURRENT projection's input quant + GEMM + epilogue run on the main stream. Every
// unpack (except the first projection of a pass) is therefore hidden behind the previous projection's FP8 GEMM. Same
// kernels and order as the single/pair entry points, so the bits are identical.
static int fp8_pipe_layout(size_t* total, int m, int k_max, int n_max, size_t plane_bytes, int k_multi, int mode,
                           size_t* off_xh, size_t* off_w0, size_t* off_w1, size_t* off_xq, size_t* off_c0, size_t* off_c1,
                           size_t* off_xqm, size_t* off_rs, size_t* off_rsm) {
    if (m < 1 || k_max <= 0 || n_max <= 0 || plane_bytes == 0 || k_multi < 0 || !total) return 0;
    const size_t mp = (size_t)prefill_m_pad_mode(m, mode);
    size_t t = 0, acc = 0;
    *off_xh = 0;
    if (k_max > kFusedQuantMaxK) {
        if (!fp8_mul((size_t)m, (size_t)k_max, &t) || !fp8_mul(t, (size_t)2, &t) || !fp8_add_aligned(&acc, t)) return 0;
    }
    *off_w0 = acc;
    if (!fp8_add_aligned(&acc, plane_bytes)) return 0;
    *off_w1 = acc;
    if (!fp8_add_aligned(&acc, plane_bytes)) return 0;
    *off_xq = acc;
    if (!fp8_mul(mp, (size_t)k_max, &t) || !fp8_add_aligned(&acc, t)) return 0;
    *off_c0 = acc;
    if (!fp8_mul(mp, (size_t)n_max, &t) || !fp8_mul(t, fp8_c_bf16() ? (size_t)2 : (size_t)4, &t) || !fp8_add_aligned(&acc, t))
        return 0;
    *off_c1 = acc;
    if (!fp8_mul(mp, (size_t)n_max, &t) || !fp8_mul(t, fp8_c_bf16() ? (size_t)2 : (size_t)4, &t) || !fp8_add_aligned(&acc, t))
        return 0;
    *off_xqm = acc;
    if (k_multi > 0) {
        if (!fp8_mul(mp, (size_t)k_multi, &t) || !fp8_mul(t, (size_t)4, &t) || !fp8_add_aligned(&acc, t)) return 0;
    }
    *off_rs = acc;
    if (!fp8_mul((size_t)m, (size_t)4, &t) || !fp8_add_aligned(&acc, t)) return 0;
    *off_rsm = acc;
    if (!fp8_mul((size_t)m, (size_t)16, &t) || !fp8_add_aligned(&acc, t)) return 0;
    *total = acc;
    return 1;
}

GB_EXPORT size_t gb_exl3_prefill_fp8_pipe_scratch_bytes(int m, int k_max, int n_max, size_t plane_bytes, int k_multi) {
    size_t total = 0, xh = 0, w0 = 0, w1 = 0, xq = 0, c0 = 0, c1 = 0, xqm = 0, rs = 0, rsm = 0;
    if (!fp8_pipe_layout(&total, m, k_max, n_max, plane_bytes, k_multi, prefill_mode(), &xh, &w0, &w1, &xq, &c0, &c1, &xqm, &rs, &rsm))
        return 0;
    return total;
}

struct Fp8PipeState {
    bool active = false;
    int mode = 0;   // 0 fp8, 1 nvfp4, 2 hybrid
    void* scratch = nullptr;
    int m = 0, m_pad = 0, k_max = 0, n_max = 0, k_multi = 0;
    size_t plane_bytes = 0;
    half* xh = nullptr;
    __nv_fp8_e4m3* wq[2] = {nullptr, nullptr};
    __nv_fp8_e4m3* xq = nullptr;
    char* c0 = nullptr;
    char* c1 = nullptr;
    __nv_fp8_e4m3* xqm = nullptr;
    float* rs = nullptr;
    float* rsm = nullptr;
    bool pending = false;
    bool pending_shadow = false;
    int pending_plane = 0;
    int pending_mode = 0;   // which arm owns pending_w (0 fp8, 1 nvfp4; hybrid crosses arms)
    const void* pending_trellis = nullptr;
    const __nv_fp8_e4m3* pending_w = nullptr;
    float pending_wscale = 0.f;       // streaming NVFP4 plane's per-matrix weight scale when pending_w is a wq plane
    float wq_wscale[2] = {0.f, 0.f};  // per-matrix weight scale of each unpacked wq plane
    float pre_gx[4] = {1.f, 1.f, 1.f, 1.f};  // per-tensor activation scales of the pre-quantized xqm planes
    int pending_k = 0, pending_n = 0, pending_k2 = 0, pending_codebook = 0;
    const void* last_c = nullptr;
    const void* last_rs = nullptr;
    float last_wscale = 1.f;
    cudaEvent_t ev_fork = nullptr, ev_tmp[4] = {nullptr, nullptr, nullptr, nullptr},
                ev_pend[2] = {nullptr, nullptr};
    int dev = -1;
};
static thread_local Fp8PipeState g_pipe;
static int fp4_pipe_ex_impl(const void* x, int x_dtype, const void* gate, const void* up, const void* trellis,
                            const void* suh, const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                            int n, int k2, int codebook, const void* next_trellis, int next_k, int next_n,
                            int next_k2, int next_codebook, void* scratch, size_t scratch_bytes, void* main_stream,
                            void* aux_stream, int pre_idx, int epi);
static int fp4_pipe_mlp_impl(const void* x, int x_dtype, int m, int k, int n_mid, int n_out, const void* t_gate,
                             const void* suh_g, const void* svh_g, const void* bias_g, int k2_g, int cb_g,
                             const void* t_up, const void* suh_u, const void* svh_u, const void* bias_u, int k2_u,
                             int cb_u, const void* t_down, const void* suh_d, const void* svh_d, const void* bias_d,
                             int k2_d, int cb_d, void* y_down, int y_dtype, const void* next_trellis, int next_k,
                             int next_n, int next_k2, int next_cb, void* scratch, size_t scratch_bytes,
                             void* main_stream, void* aux_stream, int skip_down_epi);
static int fp4_pipe_rotate_multi(const void* x, int x_dtype, const void* su0, const void* su1, const void* su2,
                                 const void* su3, int n_out, cudaStream_t st);
static int fp4_pipe_overlap_begin(const void* x, int x_dtype, const void* su_main, const void* su_a0,
                                  const void* su_a1, const void* su_a2, int first_main, int first_aux, int n_aux,
                                  int m, int k, cudaStream_t st, cudaStream_t aux);

GB_EXPORT int gb_exl3_prefill_fp8_pipe_reset(void* scratch, size_t scratch_bytes, int m, int k_max, int n_max,
                                             size_t plane_bytes, int k_multi) {
    size_t total = 0, xh = 0, w0 = 0, w1 = 0, xq = 0, c0 = 0, c1 = 0, xqm = 0, rs = 0, rsm = 0;
    const int mode = prefill_mode();
    if (!scratch || !fp8_pipe_layout(&total, m, k_max, n_max, plane_bytes, k_multi, mode, &xh, &w0, &w1, &xq, &c0, &c1, &xqm,
                                     &rs, &rsm) ||
        scratch_bytes < total || scratch_bytes < (w1 + align256(plane_bytes)))
        return (int)cudaErrorInvalidValue;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int)cudaErrorInvalidDevice;
    if (!g_pipe.ev_fork) {
        if (cudaEventCreateWithFlags(&g_pipe.ev_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_pipe.ev_pend[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_pipe.ev_pend[1], cudaEventDisableTiming) != cudaSuccess)
            return (int)cudaErrorUnknown;
        for (int i = 0; i < 4; ++i)
            if (cudaEventCreateWithFlags(&g_pipe.ev_tmp[i], cudaEventDisableTiming) != cudaSuccess)
                return (int)cudaErrorUnknown;
    }
    char* s = static_cast<char*>(scratch);
    Fp8PipeState st;
    st.active = true;
    st.scratch = scratch;
    st.m = m;
    st.m_pad = prefill_m_pad_mode(m, mode);
    st.mode = mode;
    st.k_max = k_max;
    st.n_max = n_max;
    st.k_multi = k_multi;
    st.plane_bytes = plane_bytes;
    st.xh = (k_max > kFusedQuantMaxK) ? reinterpret_cast<half*>(s + xh) : nullptr;
    st.wq[0] = reinterpret_cast<__nv_fp8_e4m3*>(s + w0);
    st.wq[1] = reinterpret_cast<__nv_fp8_e4m3*>(s + w1);
    st.xq = reinterpret_cast<__nv_fp8_e4m3*>(s + xq);
    st.c0 = s + c0;
    st.c1 = s + c1;
    st.xqm = k_multi > 0 ? reinterpret_cast<__nv_fp8_e4m3*>(s + xqm) : nullptr;
    st.rs = reinterpret_cast<float*>(s + rs);
    st.rsm = reinterpret_cast<float*>(s + rsm);
    st.dev = dev;
    st.ev_fork = g_pipe.ev_fork;
    st.ev_pend[0] = g_pipe.ev_pend[0];
    st.ev_pend[1] = g_pipe.ev_pend[1];
    for (int i = 0; i < 4; ++i) st.ev_tmp[i] = g_pipe.ev_tmp[i];
    st.pending = false;
    st.pending_mode = 0;
    g_pipe = st;
    return 0;
}

static int fp8_pipe_ex_impl(const void* x, int x_dtype, const void* gate, const void* up, const void* trellis,
                             const void* suh, const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                             int n, int k2, int codebook, const void* next_trellis, int next_k, int next_n,
                             int next_k2, int next_codebook, void* scratch, size_t scratch_bytes, void* main_stream,
                             void* aux_stream, int pre_idx, int epi) {
    if (!g_pipe.active || g_pipe.scratch != scratch || g_pipe.m != m || !main_stream || !aux_stream) return (int)cudaErrorInvalidValue;
    const bool swiglu = gate != nullptr || up != nullptr;
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || k > g_pipe.k_max || n > g_pipe.n_max || k > kQuantMaxK ||
        (size_t)k * (size_t)n > g_pipe.plane_bytes || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(y_dtype) ||
        (swiglu ? (!gate || !up || !fused_quant_k_ok(k) || x_dtype != BF16) : (!x || !dtype_ok(x_dtype))) ||
        !trellis || !suh || !svh || !y || pre_idx < -1 || pre_idx > 3 || (epi != 0 && epi != 1) ||
        (pre_idx >= 0 && (!g_pipe.xqm || g_pipe.k_multi <= 0 || k != g_pipe.k_multi || swiglu)) ||
        scratch_bytes < gb_exl3_prefill_fp8_pipe_scratch_bytes(m, g_pipe.k_max, g_pipe.n_max, g_pipe.plane_bytes, g_pipe.k_multi))
        return (int)cudaErrorInvalidValue;
    const bool has_next = next_trellis != nullptr;
    if (has_next && (next_k <= 0 || next_n <= 0 || next_k % 128 || next_n % 128 || next_k > g_pipe.k_max ||
                     next_n > g_pipe.n_max || next_k > kQuantMaxK || (size_t)next_k * (size_t)next_n > g_pipe.plane_bytes ||
                     !shape_ok_k2(next_k, next_n, next_k2, next_codebook)))
        return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(main_stream);
    const cudaStream_t aux = gb_stream(aux_stream);
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const int fp8_transpose = fp8_mode_is_tn(fp8_probe_mode()) ? 1 : 0;
    const bool cur_preloaded = g_pipe.pending && g_pipe.pending_mode == 0 && g_pipe.pending_trellis == trellis && g_pipe.pending_k == k &&
                               g_pipe.pending_n == n && g_pipe.pending_k2 == k2 && g_pipe.pending_codebook == codebook;
    if (!cur_preloaded && g_pipe.pending) {
        // a mismatched preload cannot be used: drain it so its plane is safe to rewrite
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[g_pipe.pending_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_pipe.pending = false;
    }
    const int cur_plane = cur_preloaded ? g_pipe.pending_plane : 0;
    const int next_plane = 1 - cur_plane;
    // fork the aux stream at main's current position (legal in a CUDA-graph capture): the next weight unpacks there while
    // the current projection's input stage, GEMM and epilogue run on main.
    if (cudaEventRecord(g_pipe.ev_fork, st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_pipe.ev_fork, 0) != cudaSuccess) return (int)cudaErrorUnknown;
    const __nv_fp8_e4m3* wnext_shadow = has_next ? fp8_shadow_lookup(next_trellis) : nullptr;
    // hybrid: the next projection may belong to the NVFP4 MLP arm; its shadow is resident, so no unpack is needed.
    const __nv_fp8_e4m3* wnext_fp4 = (has_next && g_pipe.mode == 2) ? reinterpret_cast<const __nv_fp8_e4m3*>(nvfp4_shadow_lookup(next_trellis)) : nullptr;
    if (has_next && !wnext_shadow && !wnext_fp4) {
        const float wnext = fp8_weight_scale(next_codebook);
        int rc = dispatch_unpack_e4m3_k2(next_k2, next_codebook, static_cast<const uint32_t*>(next_trellis),
                                         g_pipe.wq[next_plane], next_k, next_n, 1.f / wnext, fp8_transpose, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_pend[next_plane], aux) != cudaSuccess) return (int)cudaErrorUnknown;
    }
    __nv_fp8_e4m3* xq_use = g_pipe.xq;
    float* rs_use = g_pipe.rs;
    if (pre_idx >= 0) {
        const size_t stride = (size_t)g_pipe.m_pad * (size_t)g_pipe.k_multi;
        xq_use = g_pipe.xqm + (size_t)pre_idx * stride;
        rs_use = g_pipe.rsm + (size_t)pre_idx * (size_t)g_pipe.m;
    } else {
        int rc = fp8_input_stage(swiglu ? nullptr : x, swiglu ? BF16 : x_dtype, gate, up, suh, g_pipe.xh, g_pipe.xq,
                                 g_pipe.rs, m, k, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
    }
    const float wscale = fp8_weight_scale(codebook);
    const __nv_fp8_e4m3* wcur = nullptr;
    if (cur_preloaded) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[cur_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        wcur = g_pipe.pending_w ? g_pipe.pending_w : g_pipe.wq[cur_plane];
        g_pipe.pending = false;
    } else if ((wcur = fp8_shadow_lookup(trellis)) == nullptr) {
        int rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis), g_pipe.wq[cur_plane], k, n,
                                         1.f / wscale, fp8_transpose, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        wcur = g_pipe.wq[cur_plane];
    }
    int rc = run_fp8_gemm(wcur, xq_use, g_pipe.c0, g_pipe.m_pad, k, n, c_bf16, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (epi == 1) {
        // leave the raw bf16 GEMM plane for the caller's fused post-norm kernel
        g_pipe.last_c = g_pipe.c0;
        g_pipe.last_rs = rs_use;
        g_pipe.last_wscale = wscale / 448.f;
    } else {
        rc = fp8_epilogue(g_pipe.c0, rs_use, wscale, svh, bias, y, y_dtype, m, n, c_bf16, false, nullptr, nullptr, 0, 0,
                          0, 0, nullptr, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        g_pipe.last_c = g_pipe.c0;
        g_pipe.last_rs = rs_use;
        g_pipe.last_wscale = wscale / 448.f;
    }
    if (has_next) {
        g_pipe.pending = true;
        g_pipe.pending_shadow = wnext_shadow != nullptr || wnext_fp4 != nullptr;
        g_pipe.pending_plane = next_plane;
        g_pipe.pending_trellis = next_trellis;
        g_pipe.pending_w = wnext_shadow ? wnext_shadow : (wnext_fp4 ? wnext_fp4 : g_pipe.wq[next_plane]);
        g_pipe.pending_mode = (wnext_shadow || !wnext_fp4) ? 0 : 1;
        g_pipe.pending_k = next_k;
        g_pipe.pending_n = next_n;
        g_pipe.pending_k2 = next_k2;
        g_pipe.pending_codebook = next_codebook;
    } else {
        g_pipe.pending = false;
    }
    return 0;
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_pipe(const void* x, int x_dtype, const void* gate, const void* up,
                                              const void* trellis, const void* suh, const void* svh, const void* bias,
                                              void* y, int y_dtype, int m, int k, int n, int k2, int codebook,
                                              const void* next_trellis, int next_k, int next_n, int next_k2,
                                              int next_codebook, void* scratch, size_t scratch_bytes, void* main_stream,
                                              void* aux_stream) {
    if (g_pipe.mode == 1 || (g_pipe.mode == 2 && nvfp4_shadow_lookup(trellis) != nullptr))
        return fp4_pipe_ex_impl(x, x_dtype, gate, up, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2, codebook,
                                next_trellis, next_k, next_n, next_k2, next_codebook, scratch, scratch_bytes,
                                main_stream, aux_stream, -1, 0);
    return fp8_pipe_ex_impl(x, x_dtype, gate, up, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2, codebook,
                            next_trellis, next_k, next_n, next_k2, next_codebook, scratch, scratch_bytes, main_stream,
                            aux_stream, -1, 0);
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8_pipe_ex(const void* x, int x_dtype, const void* gate, const void* up,
                                                 const void* trellis, const void* suh, const void* svh, const void* bias,
                                                 void* y, int y_dtype, int m, int k, int n, int k2, int codebook,
                                                 const void* next_trellis, int next_k, int next_n, int next_k2,
                                                 int next_codebook, void* scratch, size_t scratch_bytes,
                                                 void* main_stream, void* aux_stream, int pre_idx, int epi) {
    if (g_pipe.mode == 1 || (g_pipe.mode == 2 && nvfp4_shadow_lookup(trellis) != nullptr))
        return fp4_pipe_ex_impl(x, x_dtype, gate, up, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2, codebook,
                                next_trellis, next_k, next_n, next_k2, next_codebook, scratch, scratch_bytes,
                                main_stream, aux_stream, pre_idx, epi);
    return fp8_pipe_ex_impl(x, x_dtype, gate, up, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2, codebook,
                            next_trellis, next_k, next_n, next_k2, next_codebook, scratch, scratch_bytes, main_stream,
                            aux_stream, pre_idx, epi);
}

GB_EXPORT const void* gb_exl3_prefill_fp8_pipe_last_c() { return g_pipe.last_c; }
GB_EXPORT const void* gb_exl3_prefill_fp8_pipe_last_rs() { return g_pipe.last_rs; }
GB_EXPORT float gb_exl3_prefill_fp8_pipe_last_wscale() { return g_pipe.last_wscale; }

// P-2(c) inside the pipe: rotate+quantize up to 4 outputs of the pipe's shared input `x` into the pipe's multi xq/rs
// planes (`xqm[o]`, `rsm[o]`); the following pipe_ex calls use `pre_idx = o` to skip their own input stage.
GB_EXPORT int gb_exl3_prefill_fp8_pipe_rotate_in_multi(const void* x, int x_dtype, const void* su0, const void* su1,
                                                      const void* su2, const void* su3, int n_out, void* stream) {
    if (g_pipe.mode == 1) return fp4_pipe_rotate_multi(x, x_dtype, su0, su1, su2, su3, n_out, gb_stream(stream));
    if (!g_pipe.active || !g_pipe.xqm || g_pipe.k_multi <= 0 || g_pipe.k_multi % 128 || (n_out != 2 && n_out != 4) ||
        !dtype_ok(x_dtype) || !x)
        return (int)cudaErrorInvalidValue;
    const size_t stride = (size_t)g_pipe.m_pad * (size_t)g_pipe.k_multi;
    void* q[4] = {g_pipe.xqm, g_pipe.xqm + stride, g_pipe.xqm + 2 * stride, g_pipe.xqm + 3 * stride};
    float* r[4] = {g_pipe.rsm, g_pipe.rsm + g_pipe.m, g_pipe.rsm + 2 * g_pipe.m, g_pipe.rsm + 3 * g_pipe.m};
    return launch_rotate_in_quant_e4m3_multi(x, x_dtype, su0, su1, su2, su3, q[0], q[1], q[2], q[3], r[0], r[1], r[2],
                                             r[3], g_pipe.m, g_pipe.k_multi, n_out, gb_stream(stream));
}

// P-2(a)+P-2(c)+P-2(b) folded MLP pipeline: gate -> up (fused rotate-out + SwiGLU + down rotate-in + E4M3 quant) ->
// down, with the aux-stream unpack pipeline preserved across the three weights and into `next_trellis`.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_pipe_mlp(
    const void* x, int x_dtype, int m, int k, int n_mid, int n_out, const void* t_gate, const void* suh_g,
    const void* svh_g, const void* bias_g, int k2_g, int cb_g, const void* t_up, const void* suh_u, const void* svh_u,
    const void* bias_u, int k2_u, int cb_u, const void* t_down, const void* suh_d, const void* svh_d, const void* bias_d,
    int k2_d, int cb_d, void* y_down, int y_dtype, const void* next_trellis, int next_k, int next_n, int next_k2,
    int next_cb, void* scratch, size_t scratch_bytes, void* main_stream, void* aux_stream, int skip_down_epi) {
    if (g_pipe.mode == 1 || (g_pipe.mode == 2 && nvfp4_shadow_lookup(t_gate) != nullptr))
        return fp4_pipe_mlp_impl(x, x_dtype, m, k, n_mid, n_out, t_gate, suh_g, svh_g, bias_g, k2_g, cb_g, t_up, suh_u,
                                 svh_u, bias_u, k2_u, cb_u, t_down, suh_d, svh_d, bias_d, k2_d, cb_d, y_down, y_dtype,
                                 next_trellis, next_k, next_n, next_k2, next_cb, scratch, scratch_bytes, main_stream,
                                 aux_stream, skip_down_epi);
    if (!g_pipe.active || g_pipe.scratch != scratch || g_pipe.m != m || !main_stream || !aux_stream || !g_pipe.xqm ||
        g_pipe.k_multi <= 0 || m < 1 || k <= 0 || k % 128 || n_mid <= 0 || n_mid % 128 || n_out <= 0 || n_out % 128 ||
        k != g_pipe.k_multi || k > g_pipe.k_max || n_mid > g_pipe.n_max || n_out > g_pipe.n_max || k > kQuantMaxK ||
        (size_t)k * (size_t)n_mid > g_pipe.plane_bytes || (size_t)n_mid * (size_t)n_out > g_pipe.plane_bytes ||
        !shape_ok_k2(k, n_mid, k2_g, cb_g) || !shape_ok_k2(k, n_mid, k2_u, cb_u) ||
        !shape_ok_k2(n_mid, n_out, k2_d, cb_d) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !t_gate ||
        !suh_g || !svh_g || !t_up || !suh_u || !svh_u || !t_down || !suh_d || !svh_d || !y_down ||
        (skip_down_epi != 0 && skip_down_epi != 1) ||
        scratch_bytes < gb_exl3_prefill_fp8_pipe_scratch_bytes(m, g_pipe.k_max, g_pipe.n_max, g_pipe.plane_bytes, g_pipe.k_multi))
        return (int)cudaErrorInvalidValue;
    const bool has_next = next_trellis != nullptr;
    if (has_next && (next_k <= 0 || next_n <= 0 || next_k % 128 || next_n % 128 || next_k > g_pipe.k_max ||
                     next_n > g_pipe.n_max || next_k > kQuantMaxK || (size_t)next_k * (size_t)next_n > g_pipe.plane_bytes ||
                     !shape_ok_k2(next_k, next_n, next_k2, next_cb)))
        return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(main_stream);
    const cudaStream_t aux = gb_stream(aux_stream);
    const int c_bf16 = fp8_c_bf16() ? 1 : 0;
    const int fp8_transpose = fp8_mode_is_tn(fp8_probe_mode()) ? 1 : 0;
    const bool gate_pre = g_pipe.pending && g_pipe.pending_mode == 0 && g_pipe.pending_trellis == t_gate && g_pipe.pending_k == k &&
                          g_pipe.pending_n == n_mid && g_pipe.pending_k2 == k2_g && g_pipe.pending_codebook == cb_g;
    if (!gate_pre && g_pipe.pending) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[g_pipe.pending_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_pipe.pending = false;
    }
    const int plane_g = gate_pre ? g_pipe.pending_plane : 0;
    const int plane_u = 1 - plane_g;
    const size_t stride = (size_t)g_pipe.m_pad * (size_t)g_pipe.k_multi;
    bool gate_aux = false, up_aux = false, down_aux = false;
    const __nv_fp8_e4m3* w_gate = nullptr;
    if (gate_pre) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_g], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        w_gate = g_pipe.pending_w ? g_pipe.pending_w : g_pipe.wq[plane_g];
        g_pipe.pending = false;
    } else {
        w_gate = fp8_shadow_lookup(t_gate);
    }
    const __nv_fp8_e4m3* w_up = fp8_shadow_lookup(t_up);
    const __nv_fp8_e4m3* w_down = fp8_shadow_lookup(t_down);
    if (cudaEventRecord(g_pipe.ev_tmp[0], st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[0], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    if (!w_gate) {
        const float wg0 = fp8_weight_scale(cb_g);
        int rc = dispatch_unpack_e4m3_k2(k2_g, cb_g, static_cast<const uint32_t*>(t_gate), g_pipe.wq[plane_g], k, n_mid,
                                         1.f / wg0, fp8_transpose, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_tmp[1], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_gate = g_pipe.wq[plane_g];
        gate_aux = true;
    }
    if (!w_up) {
        const float wu = fp8_weight_scale(cb_u);
        int rc = dispatch_unpack_e4m3_k2(k2_u, cb_u, static_cast<const uint32_t*>(t_up), g_pipe.wq[plane_u], k, n_mid,
                                         1.f / wu, fp8_transpose, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_pend[plane_u], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_up = g_pipe.wq[plane_u];
        up_aux = true;
    }
    int rc = launch_rotate_in_quant_e4m3_multi(x, x_dtype, suh_g, suh_u, nullptr, nullptr, g_pipe.xqm,
                                               g_pipe.xqm + stride, nullptr, nullptr, g_pipe.rsm,
                                               g_pipe.rsm + g_pipe.m, nullptr, nullptr, m, k, 2, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (gate_aux) {
        if (cudaStreamWaitEvent(st, g_pipe.ev_tmp[1], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    }
    rc = run_fp8_gemm(w_gate, g_pipe.xqm, g_pipe.c0, g_pipe.m_pad, k, n_mid, c_bf16, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    // unpack down into plane_g behind the gate GEMM
    if (!w_down) {
        if (cudaEventRecord(g_pipe.ev_tmp[2], st) != cudaSuccess) return (int)cudaErrorUnknown;
        if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[2], 0) != cudaSuccess) return (int)cudaErrorUnknown;
        const float wd = fp8_weight_scale(cb_d);
        rc = dispatch_unpack_e4m3_k2(k2_d, cb_d, static_cast<const uint32_t*>(t_down), g_pipe.wq[plane_g], n_mid, n_out,
                                     1.f / wd, fp8_transpose, aux);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (cudaEventRecord(g_pipe.ev_pend[plane_g], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_down = g_pipe.wq[plane_g];
        down_aux = true;
    }
    if (up_aux && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_u], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_fp8_gemm(w_up, g_pipe.xqm + stride, g_pipe.c1, g_pipe.m_pad, k, n_mid, c_bf16, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (cudaEventRecord(g_pipe.ev_tmp[3], st) != cudaSuccess) return (int)cudaErrorUnknown;
    {
        const float wsg = fp8_weight_scale(cb_g) / 448.f;
        const float wsu = fp8_weight_scale(cb_u) / 448.f;
        rc = launch_rot_out_swiglu_rot_in_quant_e4m3(g_pipe.c0, g_pipe.c1, svh_g, svh_u, bias_g, bias_u, suh_d,
                                                     g_pipe.rsm, g_pipe.rsm + g_pipe.m, wsg, wsu, g_pipe.xq,
                                                     g_pipe.rs, m, n_mid, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
    }
    if (down_aux && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_g], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_fp8_gemm(w_down, g_pipe.xq, g_pipe.c0, g_pipe.m_pad, n_mid, n_out, c_bf16, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    const float wscale_d = fp8_weight_scale(cb_d);
    if (!skip_down_epi) {
        rc = fp8_epilogue(g_pipe.c0, g_pipe.rs, wscale_d, svh_d, bias_d, y_down, y_dtype, m, n_out, c_bf16, false,
                          nullptr, nullptr, 0, 0, 0, 0, nullptr, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
    }
    g_pipe.last_c = g_pipe.c0;
    g_pipe.last_rs = g_pipe.rs;
    g_pipe.last_wscale = wscale_d / 448.f;
    if (has_next) {
        const __nv_fp8_e4m3* wnext_shadow = fp8_shadow_lookup(next_trellis);
        if (!wnext_shadow) {
            if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[3], 0) != cudaSuccess) return (int)cudaErrorUnknown;
            const float wn = fp8_weight_scale(next_cb);
            rc = dispatch_unpack_e4m3_k2(next_k2, next_cb, static_cast<const uint32_t*>(next_trellis),
                                         g_pipe.wq[plane_u], next_k, next_n, 1.f / wn, fp8_transpose, aux);
            if (rc) {
                g_pipe.pending = false;
                return rc;
            }
            if (cudaEventRecord(g_pipe.ev_pend[plane_u], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        }
        g_pipe.pending = true;
        g_pipe.pending_shadow = wnext_shadow != nullptr;
        g_pipe.pending_plane = plane_u;
        g_pipe.pending_trellis = next_trellis;
        g_pipe.pending_w = wnext_shadow ? wnext_shadow : g_pipe.wq[plane_u];
        g_pipe.pending_mode = 0;
        g_pipe.pending_k = next_k;
        g_pipe.pending_n = next_n;
        g_pipe.pending_k2 = next_k2;
        g_pipe.pending_codebook = next_cb;
    } else {
        g_pipe.pending = false;
    }
    return 0;
}

GB_EXPORT int gb_exl3_prefill_pinned_fp8(const void* x, int x_dtype, const void* trellis, const void* suh,
                                         const void* svh, const void* bias, void* y, int y_dtype, int m, int k, int n,
                                         int k2, int codebook, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        !dtype_ok(y_dtype) || k > kQuantMaxK || !x || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    return gb_exl3_linear_prefill_fp8_ex(x, x_dtype, nullptr, nullptr, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2,
                                 codebook, scratch, scratch_bytes, gb_stream(stream), false, nullptr, nullptr, 0, 0, 0, 0,
                                 nullptr);
}

// The FP8 prefill with SwiGLU folded into its input stage: `y [m, n]` = the layer applied to bf16(silu(gate) * up)
// (gate, up bf16 [m, k]), the down_proj prefill's whole activation path in one launch. Same geometry, scratch and
// numeric contract as gb_exl3_prefill_pinned_fp8, and bit-identical to it on a bf16 `mlp_act` produced by glue::swiglu
// followed by forward_prefill_pinned_fp8.
GB_EXPORT int gb_exl3_prefill_pinned_fp8_swiglu(const void* gate, const void* up, const void* trellis,
                                                const void* suh, const void* svh, const void* bias, void* y,
                                                int y_dtype, int m, int k, int n, int k2, int codebook, void* scratch,
                                                size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(y_dtype) ||
        k > kQuantMaxK || !gate || !up || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp8_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    return gb_exl3_linear_prefill_fp8_ex(nullptr, BF16, gate, up, trellis, suh, svh, bias, y, y_dtype, m, k, n, k2, codebook,
                                 scratch, scratch_bytes, gb_stream(stream), false, nullptr, nullptr, 0, 0, 0, 0, nullptr);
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
    return gb_exl3_linear_prefill_fp8_ex(x, x_dtype, nullptr, nullptr, trellis, suh, svh, bias, y, 0, m, k, n, k2, codebook,
                                 scratch, scratch_bytes, gb_stream(stream), true, cos, sin, table_stride, pos0,
                                 pos_step, do_rot, row_pos);
}

// P-2(c) test hook: N rotations + E4M3 quantizations of one row in one pass (N = 2 or 4). Every output is bit-identical
// to a separate gb_exl3_rotate_in_quant_e4m3 launch on the same x and suh.
GB_EXPORT int gb_exl3_rotate_in_quant_e4m3_multi(const void* x, int x_dtype, const void* su0, const void* su1,
                                                 const void* su2, const void* su3, void* q0, void* q1, void* q2,
                                                 void* q3, void* r0, void* r1, void* r2, void* r3, int m, int k,
                                                 int n_out, void* stream) {
    return launch_rotate_in_quant_e4m3_multi(x, x_dtype, su0, su1, su2, su3, q0, q1, q2, q3, r0, r1, r2, r3, m, k,
                                             n_out, gb_stream(stream));
}

// P-2(a) test hook: fused gate/up rotate-out + SwiGLU + down rotate-in + E4M3 quant. Bit-identical to two
// gb_exl3_rotate_out_c(BF16 -> BF16, sk=1) calls followed by gb_exl3_swiglu_rot_in_quant_e4m3.
GB_EXPORT int gb_exl3_rot_out_swiglu_rot_in_quant_e4m3(const void* cg, const void* cu, const void* svhg,
                                                       const void* svhu, const void* biasg, const void* biasu,
                                                       const void* suhd, const void* rsg, const void* rsu, float wsg,
                                                       float wsu, void* xq, void* rs_d, int m, int k, void* stream) {
    return launch_rot_out_swiglu_rot_in_quant_e4m3(cg, cu, svhg, svhu, biasg, biasu, suhd, rsg, rsu, wsg, wsu, xq,
                                                   rs_d, m, k, gb_stream(stream));
}

// --- P-2(c) pipeline overlap: rotate+quantize `su` outputs into pipe planes for the pipe's shared input `x`, all in one
// multi<N> launch, encoded in C++ so the model can target arbitrary planes across two streams.
static void fp8_pipe_plane_ptrs(int plane, __nv_fp8_e4m3** q, float** rs) {
    const size_t stride = (size_t)g_pipe.m_pad * (size_t)g_pipe.k_multi;
    *q = g_pipe.xqm + (size_t)plane * stride;
    *rs = g_pipe.rsm + (size_t)plane * g_pipe.m;
}

static cudaEvent_t g_ov_ready = nullptr, g_ov_aux = nullptr;
static int g_ov_init = 0;

// Main stream: N=1 rotate+quant of `su_main` into plane first_main. Aux stream: N=n_aux rotate+quant of su_a0.. into
// planes first_aux.., ordered after `x` is ready on main. Returns immediately after enqueuing; the q GEMM then overlaps
// the aux rotation. Call gb_exl3_prefill_fp8_pipe_rotate_overlap_wait before consuming an aux plane.
static int fp8_pipe_overlap_begin(const void* x, int x_dtype, const void* su_main, const void* su_a0, const void* su_a1,
                                  const void* su_a2, int first_main, int first_aux, int n_aux, int m, int k,
                                  cudaStream_t st, cudaStream_t aux) {
    if (!g_ov_init) {
        if (cudaEventCreateWithFlags(&g_ov_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_ov_aux, cudaEventDisableTiming) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_ov_init = 1;
    }
    __nv_fp8_e4m3* qa0;
    __nv_fp8_e4m3* qa1;
    __nv_fp8_e4m3* qa2;
    __nv_fp8_e4m3* qa3;
    __nv_fp8_e4m3* qm;
    float* ra0;
    float* ra1;
    float* ra2;
    float* ra3;
    float* rm;
    fp8_pipe_plane_ptrs(first_main, &qm, &rm);
    fp8_pipe_plane_ptrs(first_aux + 0, &qa0, &ra0);
    fp8_pipe_plane_ptrs(first_aux + 1, &qa1, &ra1);
    fp8_pipe_plane_ptrs(first_aux + 2, &qa2, &ra2);
    fp8_pipe_plane_ptrs(first_aux + 3, &qa3, &ra3);
    if (cudaEventRecord(g_ov_ready, st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_ov_ready, 0) != cudaSuccess) return (int)cudaErrorUnknown;
    int rc = launch_rotate_in_quant_e4m3_multi(x, x_dtype, su_a0, su_a1, su_a2, nullptr, qa0, qa1, qa2, qa3, ra0, ra1,
                                               ra2, ra3, m, k, n_aux, aux);
    if (rc) return rc;
    if (cudaEventRecord(g_ov_aux, aux) != cudaSuccess) return (int)cudaErrorUnknown;
    return launch_rotate_in_quant_e4m3_multi(x, x_dtype, su_main, nullptr, nullptr, nullptr, qm, nullptr, nullptr,
                                             nullptr, rm, nullptr, nullptr, nullptr, m, k, 1, st);
}

GB_EXPORT int gb_exl3_prefill_fp8_pipe_rotate_overlap(const void* x, int x_dtype, const void* su_main,
                                                      const void* su_a0, const void* su_a1, const void* su_a2,
                                                      int first_main, int first_aux, int n_aux, int m, int k,
                                                      void* main_stream, void* aux_stream) {
    if (!x || !su_main || !su_a0 || !su_a1 || (n_aux == 3 && !su_a2) || m < 1 || k <= 0 || k % 128 || !g_pipe.xqm ||
        (n_aux != 2 && n_aux != 3) || first_main + 1 > g_pipe.k_multi || first_aux + n_aux > g_pipe.k_multi)
        return (int)cudaErrorInvalidValue;
    if (g_pipe.mode == 1)
        return fp4_pipe_overlap_begin(x, x_dtype, su_main, su_a0, su_a1, su_a2, first_main, first_aux, n_aux, m, k,
                                      gb_stream(main_stream), gb_stream(aux_stream));
    return fp8_pipe_overlap_begin(x, x_dtype, su_main, su_a0, su_a1, su_a2, first_main, first_aux, n_aux, m, k,
                                  gb_stream(main_stream), gb_stream(aux_stream));
}

GB_EXPORT int gb_exl3_prefill_fp8_pipe_rotate_overlap_wait(void* main_stream) {
    if (!g_ov_init) return 0;
    return cudaStreamWaitEvent(gb_stream(main_stream), g_ov_aux, 0) == cudaSuccess ? 0 : (int)cudaErrorUnknown;
}

// --- Wave 5B: NVFP4 twins of the FP8 pipe kernels (the FP8 code above/below is untouched) ---------------------------
static int fp4_pipe_ex_impl(const void* x, int x_dtype, const void* gate, const void* up, const void* trellis,
                            const void* suh, const void* svh, const void* bias, void* y, int y_dtype, int m, int k,
                            int n, int k2, int codebook, const void* next_trellis, int next_k, int next_n,
                            int next_k2, int next_codebook, void* scratch, size_t scratch_bytes, void* main_stream,
                            void* aux_stream, int pre_idx, int epi) {
    if (!g_pipe.active || g_pipe.scratch != scratch || g_pipe.m != m || !main_stream || !aux_stream)
        return (int)cudaErrorInvalidValue;
    const bool swiglu = gate != nullptr || up != nullptr;
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || k > g_pipe.k_max || n > g_pipe.n_max || k > kQuantMaxK ||
        (size_t)k * (size_t)n > g_pipe.plane_bytes || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(y_dtype) ||
        (swiglu ? (!gate || !up || !fused_quant_k_ok(k) || x_dtype != BF16) : (!x || !dtype_ok(x_dtype))) ||
        !trellis || !suh || !svh || !y || pre_idx < -1 || pre_idx > 3 || (epi != 0 && epi != 1) ||
        (pre_idx >= 0 && (!g_pipe.xqm || g_pipe.k_multi <= 0 || k != g_pipe.k_multi || swiglu)) ||
        scratch_bytes < gb_exl3_prefill_fp8_pipe_scratch_bytes(m, g_pipe.k_max, g_pipe.n_max, g_pipe.plane_bytes, g_pipe.k_multi))
        return (int)cudaErrorInvalidValue;
    const bool has_next = next_trellis != nullptr;
    if (has_next && (next_k <= 0 || next_n <= 0 || next_k % 128 || next_n % 128 || next_k > g_pipe.k_max ||
                     next_n > g_pipe.n_max || next_k > kQuantMaxK || (size_t)next_k * (size_t)next_n > g_pipe.plane_bytes ||
                     !shape_ok_k2(next_k, next_n, next_k2, next_codebook)))
        return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(main_stream);
    const cudaStream_t aux = gb_stream(aux_stream);
    const int mp = g_pipe.m_pad;
    const bool cur_preloaded = g_pipe.pending && g_pipe.pending_mode == 1 && g_pipe.pending_trellis == trellis && g_pipe.pending_k == k &&
                               g_pipe.pending_n == n && g_pipe.pending_k2 == k2 && g_pipe.pending_codebook == codebook;
    if (!cur_preloaded && g_pipe.pending) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[g_pipe.pending_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_pipe.pending = false;
    }
    const int cur_plane = cur_preloaded ? g_pipe.pending_plane : 0;
    const int next_plane = 1 - cur_plane;
    if (cudaEventRecord(g_pipe.ev_fork, st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_pipe.ev_fork, 0) != cudaSuccess) return (int)cudaErrorUnknown;
    const unsigned char* wnext_shadow = has_next ? nvfp4_shadow_lookup(next_trellis) : nullptr;
    // hybrid: the next projection may belong to the FP8 attention arm; its shadow is resident, so no unpack is needed.
    const unsigned char* wnext_fp8 = (has_next && g_pipe.mode == 2) ? reinterpret_cast<const unsigned char*>(fp8_shadow_lookup(next_trellis)) : nullptr;
    const void* wnext = wnext_shadow ? static_cast<const void*>(wnext_shadow) : static_cast<const void*>(wnext_fp8);
    float ws_next = kFp4WScale;
    if (has_next && !wnext_shadow && !wnext_fp8) {
        unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[next_plane]);
        int rc = fp4_trellis_wscale(next_k2, next_codebook, static_cast<const uint32_t*>(next_trellis), next_k, next_n,
                                    &ws_next, aux);
        if (rc) return rc;
        g_pipe.wq_wscale[next_plane] = ws_next;
        rc = dispatch_unpack_nvfp4_k2(next_k2, next_codebook, static_cast<const uint32_t*>(next_trellis), base,
                                      fp4_weight_scales(base, next_k, next_n), next_k, next_n, ws_next, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_pend[next_plane], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        wnext = base;
    }
    unsigned char* xdata = nullptr;
    unsigned char* xsc = nullptr;
    float gx = kFp4XScale;
    if (pre_idx >= 0) {
        const int km = g_pipe.k_multi;
        const size_t stride = fp4_act_plane_bytes(mp, km);
        Fp4Act ap = fp4_act_plane(reinterpret_cast<unsigned char*>(g_pipe.xqm) + (size_t)pre_idx * stride, mp, km);
        xdata = ap.data;
        xsc = ap.scales;
        gx = g_pipe.pre_gx[pre_idx];
    } else {
        Fp4Act ap = fp4_act_plane(reinterpret_cast<unsigned char*>(g_pipe.xq), mp, k);
        xdata = ap.data;
        xsc = ap.scales;
        float gxo = kFp4XScale;
        int rc = swiglu ? launch_swiglu_rot_in_quant_nvfp4(gate, up, suh, ap.data, ap.scales, ap.lin, m, k, mp, &gxo, st)
                        : launch_rotate_in_quant_nvfp4(x, x_dtype, suh, ap.data, ap.scales, ap.lin, m, k, mp, &gxo, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        gx = gxo;
    }
    const unsigned char* wcur = nullptr;
    float ws_cur = kFp4WScale;
    if (cur_preloaded) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[cur_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        wcur = g_pipe.pending_w ? reinterpret_cast<const unsigned char*>(g_pipe.pending_w)
                                : reinterpret_cast<const unsigned char*>(g_pipe.wq[cur_plane]);
        if (g_pipe.pending_shadow) {
            if (!nvfp4_wscale_lookup(wcur, &ws_cur)) ws_cur = kFp4WScale;
        } else {
            ws_cur = g_pipe.pending_wscale;
        }
        g_pipe.pending = false;
    } else if ((wcur = nvfp4_shadow_lookup(trellis)) == nullptr) {
        unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[cur_plane]);
        int rc = fp4_trellis_wscale(k2, codebook, static_cast<const uint32_t*>(trellis), k, n, &ws_cur, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        g_pipe.wq_wscale[cur_plane] = ws_cur;
        rc = dispatch_unpack_nvfp4_k2(k2, codebook, static_cast<const uint32_t*>(trellis), base,
                                      fp4_weight_scales(base, k, n), k, n, ws_cur, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        wcur = base;
    } else {
        if (!nvfp4_wscale_lookup(wcur, &ws_cur)) ws_cur = kFp4WScale;
    }
    int rc = run_nvfp4_gemm(wcur, fp4_weight_scales(const_cast<unsigned char*>(wcur), k, n), xdata, xsc, g_pipe.c0, mp,
                            k, n, 1.f / (ws_cur * gx), st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    g_pipe.last_c = g_pipe.c0;
    g_pipe.last_rs = nullptr;
    g_pipe.last_wscale = 1.f;
    if (epi == 0) {
        rc = fp8_epilogue(g_pipe.c0, nullptr, 1.f, svh, bias, y, y_dtype, m, n, 1, false, nullptr, nullptr, 0, 0, 0, 0,
                          nullptr, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
    }
    if (has_next) {
        g_pipe.pending = true;
        g_pipe.pending_shadow = wnext_shadow != nullptr || wnext_fp8 != nullptr;
        g_pipe.pending_plane = next_plane;
        g_pipe.pending_trellis = next_trellis;
        g_pipe.pending_w = reinterpret_cast<const __nv_fp8_e4m3*>(wnext);
        g_pipe.pending_wscale = ws_next;
        g_pipe.pending_mode = (wnext_shadow || !wnext_fp8) ? 1 : 0;
        g_pipe.pending_k = next_k;
        g_pipe.pending_n = next_n;
        g_pipe.pending_k2 = next_k2;
        g_pipe.pending_codebook = next_codebook;
    } else {
        g_pipe.pending = false;
    }
    return 0;
}

static int fp4_pipe_mlp_impl(const void* x, int x_dtype, int m, int k, int n_mid, int n_out, const void* t_gate,
                             const void* suh_g, const void* svh_g, const void* bias_g, int k2_g, int cb_g,
                             const void* t_up, const void* suh_u, const void* svh_u, const void* bias_u, int k2_u,
                             int cb_u, const void* t_down, const void* suh_d, const void* svh_d, const void* bias_d,
                             int k2_d, int cb_d, void* y_down, int y_dtype, const void* next_trellis, int next_k,
                             int next_n, int next_k2, int next_cb, void* scratch, size_t scratch_bytes,
                             void* main_stream, void* aux_stream, int skip_down_epi) {
    if (!g_pipe.active || g_pipe.scratch != scratch || g_pipe.m != m || !main_stream || !aux_stream || !g_pipe.xqm ||
        g_pipe.k_multi <= 0 || m < 1 || k <= 0 || k % 128 || n_mid <= 0 || n_mid % 128 || n_out <= 0 || n_out % 128 ||
        k != g_pipe.k_multi || k > g_pipe.k_max || n_mid > g_pipe.n_max || n_out > g_pipe.n_max || k > kQuantMaxK ||
        (size_t)k * (size_t)n_mid > g_pipe.plane_bytes || (size_t)n_mid * (size_t)n_out > g_pipe.plane_bytes ||
        !shape_ok_k2(k, n_mid, k2_g, cb_g) || !shape_ok_k2(k, n_mid, k2_u, cb_u) ||
        !shape_ok_k2(n_mid, n_out, k2_d, cb_d) || !dtype_ok(x_dtype) || !dtype_ok(y_dtype) || !x || !t_gate ||
        !suh_g || !svh_g || !t_up || !suh_u || !svh_u || !t_down || !suh_d || !svh_d || !y_down ||
        (skip_down_epi != 0 && skip_down_epi != 1) ||
        scratch_bytes < gb_exl3_prefill_fp8_pipe_scratch_bytes(m, g_pipe.k_max, g_pipe.n_max, g_pipe.plane_bytes, g_pipe.k_multi))
        return (int)cudaErrorInvalidValue;
    const bool has_next = next_trellis != nullptr;
    if (has_next && (next_k <= 0 || next_n <= 0 || next_k % 128 || next_n % 128 || next_k > g_pipe.k_max ||
                     next_n > g_pipe.n_max || next_k > kQuantMaxK || (size_t)next_k * (size_t)next_n > g_pipe.plane_bytes ||
                     !shape_ok_k2(next_k, next_n, next_k2, next_cb)))
        return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(main_stream);
    const cudaStream_t aux = gb_stream(aux_stream);
    const int mp = g_pipe.m_pad;
    const bool dyn = fp4_dynamic_scale();
    const bool gate_pre = g_pipe.pending && g_pipe.pending_mode == 1 && g_pipe.pending_trellis == t_gate && g_pipe.pending_k == k &&
                          g_pipe.pending_n == n_mid && g_pipe.pending_k2 == k2_g && g_pipe.pending_codebook == cb_g;
    if (!gate_pre && g_pipe.pending) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[g_pipe.pending_plane], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_pipe.pending = false;
    }
    const int plane_g = gate_pre ? g_pipe.pending_plane : 0;
    const int plane_u = 1 - plane_g;
    bool gate_aux = false, up_aux = false, down_aux = false;
    const unsigned char* w_gate = nullptr;
    float ws_gate = kFp4WScale, ws_up = kFp4WScale, ws_down = kFp4WScale;
    if (gate_pre) {
        if (!g_pipe.pending_shadow && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_g], 0) != cudaSuccess)
            return (int)cudaErrorUnknown;
        w_gate = g_pipe.pending_w ? reinterpret_cast<const unsigned char*>(g_pipe.pending_w)
                                  : reinterpret_cast<const unsigned char*>(g_pipe.wq[plane_g]);
        if (g_pipe.pending_shadow) {
            if (!nvfp4_wscale_lookup(w_gate, &ws_gate)) ws_gate = kFp4WScale;
        } else {
            ws_gate = g_pipe.pending_wscale;
        }
        g_pipe.pending = false;
    } else {
        w_gate = nvfp4_shadow_lookup(t_gate);
        if (w_gate && !nvfp4_wscale_lookup(w_gate, &ws_gate)) ws_gate = kFp4WScale;
    }
    const unsigned char* w_up = nvfp4_shadow_lookup(t_up);
    if (w_up && !nvfp4_wscale_lookup(w_up, &ws_up)) ws_up = kFp4WScale;
    const unsigned char* w_down = nvfp4_shadow_lookup(t_down);
    if (w_down && !nvfp4_wscale_lookup(w_down, &ws_down)) ws_down = kFp4WScale;
    // Hybrid (FP8 self_attn + NVFP4 MLP): when down_proj is kept in the FP8 shadow (the quality-safe hybrid default),
    // gate/up run the NVFP4 GEMMs and down runs the fused rotate-out + SwiGLU + E4M3 rotate-in + FP8 GEMM.
    const __nv_fp8_e4m3* w_down8 = w_down ? nullptr : fp8_shadow_lookup(t_down);
    const bool down_fp8 = w_down8 != nullptr;
    if (cudaEventRecord(g_pipe.ev_tmp[0], st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[0], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    if (!w_gate) {
        unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[plane_g]);
        int rc = fp4_trellis_wscale(k2_g, cb_g, static_cast<const uint32_t*>(t_gate), k, n_mid, &ws_gate, aux);
        if (rc) return rc;
        g_pipe.wq_wscale[plane_g] = ws_gate;
        rc = dispatch_unpack_nvfp4_k2(k2_g, cb_g, static_cast<const uint32_t*>(t_gate), base,
                                      fp4_weight_scales(base, k, n_mid), k, n_mid, ws_gate, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_tmp[1], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_gate = base;
        gate_aux = true;
    }
    if (!w_up) {
        unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[plane_u]);
        int rc = fp4_trellis_wscale(k2_u, cb_u, static_cast<const uint32_t*>(t_up), k, n_mid, &ws_up, aux);
        if (rc) return rc;
        g_pipe.wq_wscale[plane_u] = ws_up;
        rc = dispatch_unpack_nvfp4_k2(k2_u, cb_u, static_cast<const uint32_t*>(t_up), base,
                                      fp4_weight_scales(base, k, n_mid), k, n_mid, ws_up, aux);
        if (rc) return rc;
        if (cudaEventRecord(g_pipe.ev_pend[plane_u], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_up = base;
        up_aux = true;
    }
    const size_t stride = fp4_act_plane_bytes(mp, k);
    unsigned char* base0 = reinterpret_cast<unsigned char*>(g_pipe.xqm);
    unsigned char* base1 = base0 + stride;
    Fp4Act a0 = fp4_act_plane(base0, mp, k);
    Fp4Act a1 = fp4_act_plane(base1, mp, k);
    const void* su[4] = {suh_g, suh_u, nullptr, nullptr};
    void* pk[4] = {a0.data, a1.data, nullptr, nullptr};
    void* sc[4] = {a0.scales, a1.scales, nullptr, nullptr};
    void* ln[4] = {a0.lin, a1.lin, nullptr, nullptr};
    float gx2[2] = {kFp4XScale, kFp4XScale};
    int rc = dyn ? launch_rotate_in_quant_nvfp4_multi_dev(x, x_dtype, su, pk, sc, ln, m, k, 2, mp, st)
                 : launch_rotate_in_quant_nvfp4_multi(x, x_dtype, su, pk, sc, ln, m, k, 2, mp, gx2, st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (gate_aux && cudaStreamWaitEvent(st, g_pipe.ev_tmp[1], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_nvfp4_gemm(w_gate, fp4_weight_scales(const_cast<unsigned char*>(w_gate), k, n_mid), a0.data, a0.scales,
                        g_pipe.c0, mp, k, n_mid, dyn ? (1.f / ws_gate) : (1.f / (ws_gate * gx2[0])), st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (!w_down && !down_fp8) {
        if (cudaEventRecord(g_pipe.ev_tmp[2], st) != cudaSuccess) return (int)cudaErrorUnknown;
        if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[2], 0) != cudaSuccess) return (int)cudaErrorUnknown;
        unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[plane_g]);
        rc = fp4_trellis_wscale(k2_d, cb_d, static_cast<const uint32_t*>(t_down), n_mid, n_out, &ws_down, aux);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        g_pipe.wq_wscale[plane_g] = ws_down;
        rc = dispatch_unpack_nvfp4_k2(k2_d, cb_d, static_cast<const uint32_t*>(t_down), base,
                                      fp4_weight_scales(base, n_mid, n_out), n_mid, n_out, ws_down, aux);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (cudaEventRecord(g_pipe.ev_pend[plane_g], aux) != cudaSuccess) return (int)cudaErrorUnknown;
        w_down = base;
        down_aux = true;
    }
    if (up_aux && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_u], 0) != cudaSuccess) return (int)cudaErrorUnknown;
    rc = run_nvfp4_gemm(w_up, fp4_weight_scales(const_cast<unsigned char*>(w_up), k, n_mid), a1.data, a1.scales,
                        g_pipe.c1, mp, k, n_mid, dyn ? (1.f / ws_up) : (1.f / (ws_up * gx2[1])), st);
    if (rc) {
        g_pipe.pending = false;
        return rc;
    }
    if (cudaEventRecord(g_pipe.ev_tmp[3], st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (down_fp8) {
        const int c_bf16_d = fp8_c_bf16() ? 1 : 0;
        const float wscale_d = fp8_weight_scale(cb_d);
        __nv_fp8_e4m3* xq_d = reinterpret_cast<__nv_fp8_e4m3*>(g_pipe.xq);
        float* rs_d = g_pipe.rs;
        rc = launch_rot_out_swiglu_rot_in_quant_e4m3(g_pipe.c0, g_pipe.c1, svh_g, svh_u, bias_g, bias_u, suh_d, nullptr,
                                                     nullptr, 1.f, 1.f, xq_d, rs_d, m, n_mid, st,
                                                     dyn ? fp4_gx_dev() : nullptr);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (down_aux && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_g], 0) != cudaSuccess) return (int)cudaErrorUnknown;
        rc = run_fp8_gemm(w_down8, xq_d, g_pipe.c0, mp, n_mid, n_out, c_bf16_d, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (!skip_down_epi) {
            rc = fp8_epilogue(g_pipe.c0, rs_d, wscale_d, svh_d, bias_d, y_down, y_dtype, m, n_out, c_bf16_d, false,
                              nullptr, nullptr, 0, 0, 0, 0, nullptr, st);
            if (rc) {
                g_pipe.pending = false;
                return rc;
            }
        }
        g_pipe.last_c = g_pipe.c0;
        g_pipe.last_rs = rs_d;
        g_pipe.last_wscale = wscale_d / 448.f;
    } else {
        Fp4Act dap = fp4_act_plane(reinterpret_cast<unsigned char*>(g_pipe.xq), mp, n_mid);
        float gxd = kFp4XScale;
        rc = dyn ? launch_rot_out_swiglu_rot_in_quant_nvfp4_dev(g_pipe.c0, g_pipe.c1, svh_g, svh_u, bias_g, bias_u,
                                                               suh_d, dap.data, dap.scales, dap.lin, m, n_mid, mp,
                                                               g_pipe.rs, st)
                 : launch_rot_out_swiglu_rot_in_quant_nvfp4(g_pipe.c0, g_pipe.c1, svh_g, svh_u, bias_g, bias_u,
                                                            suh_d, dap.data, dap.scales, dap.lin, m, n_mid, mp,
                                                            &gxd, st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (down_aux && cudaStreamWaitEvent(st, g_pipe.ev_pend[plane_g], 0) != cudaSuccess) return (int)cudaErrorUnknown;
        rc = run_nvfp4_gemm(w_down, fp4_weight_scales(const_cast<unsigned char*>(w_down), n_mid, n_out), dap.data,
                            dap.scales, g_pipe.c0, mp, n_mid, n_out,
                            dyn ? (1.f / ws_down) : (1.f / (ws_down * gxd)), st);
        if (rc) {
            g_pipe.pending = false;
            return rc;
        }
        if (!skip_down_epi) {
            rc = dyn ? fp8_epilogue(g_pipe.c0, g_pipe.rs, 448.f, svh_d, bias_d, y_down, y_dtype, m, n_out, 1,
                                    false, nullptr, nullptr, 0, 0, 0, 0, nullptr, st)
                     : fp8_epilogue(g_pipe.c0, nullptr, 1.f, svh_d, bias_d, y_down, y_dtype, m, n_out, 1, false,
                                    nullptr, nullptr, 0, 0, 0, 0, nullptr, st);
            if (rc) {
                g_pipe.pending = false;
                return rc;
            }
        }
        g_pipe.last_c = g_pipe.c0;
        g_pipe.last_rs = dyn ? g_pipe.rs : nullptr;
        g_pipe.last_wscale = 1.f;
    }
    if (has_next) {
        const unsigned char* wnext_shadow = nvfp4_shadow_lookup(next_trellis);
        const unsigned char* wnext_fp8 = (g_pipe.mode == 2) ? reinterpret_cast<const unsigned char*>(fp8_shadow_lookup(next_trellis)) : nullptr;
        const void* wnext = wnext_shadow ? static_cast<const void*>(wnext_shadow) : static_cast<const void*>(wnext_fp8);
        float ws_next = kFp4WScale;
        if (!wnext_shadow && !wnext_fp8) {
            if (cudaStreamWaitEvent(aux, g_pipe.ev_tmp[3], 0) != cudaSuccess) return (int)cudaErrorUnknown;
            unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.wq[plane_u]);
            rc = fp4_trellis_wscale(next_k2, next_cb, static_cast<const uint32_t*>(next_trellis), next_k, next_n,
                                    &ws_next, aux);
            if (rc) {
                g_pipe.pending = false;
                return rc;
            }
            g_pipe.wq_wscale[plane_u] = ws_next;
            rc = dispatch_unpack_nvfp4_k2(next_k2, next_cb, static_cast<const uint32_t*>(next_trellis), base,
                                          fp4_weight_scales(base, next_k, next_n), next_k, next_n, ws_next, aux);
            if (rc) {
                g_pipe.pending = false;
                return rc;
            }
            if (cudaEventRecord(g_pipe.ev_pend[plane_u], aux) != cudaSuccess) return (int)cudaErrorUnknown;
            wnext = base;
        }
        g_pipe.pending = true;
        g_pipe.pending_shadow = wnext_shadow != nullptr || wnext_fp8 != nullptr;
        g_pipe.pending_plane = plane_u;
        g_pipe.pending_trellis = next_trellis;
        g_pipe.pending_w = reinterpret_cast<const __nv_fp8_e4m3*>(wnext);
        g_pipe.pending_wscale = ws_next;
        g_pipe.pending_mode = (wnext_shadow || !wnext_fp8) ? 1 : 0;
        g_pipe.pending_k = next_k;
        g_pipe.pending_n = next_n;
        g_pipe.pending_k2 = next_k2;
        g_pipe.pending_codebook = next_cb;
    } else {
        g_pipe.pending = false;
    }
    return 0;
}

static int fp4_pipe_rotate_multi(const void* x, int x_dtype, const void* su0, const void* su1, const void* su2,
                                 const void* su3, int n_out, cudaStream_t st) {
    if (!g_pipe.active || !g_pipe.xqm || g_pipe.k_multi <= 0 || g_pipe.k_multi % 128 || (n_out != 2 && n_out != 4) ||
        !dtype_ok(x_dtype) || !x)
        return (int)cudaErrorInvalidValue;
    const int mp = g_pipe.m_pad, km = g_pipe.k_multi;
    const size_t stride = fp4_act_plane_bytes(mp, km);
    unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.xqm);
    const void* su[4] = {su0, su1, su2, su3};
    void* pk[4] = {nullptr, nullptr, nullptr, nullptr};
    void* sc[4] = {nullptr, nullptr, nullptr, nullptr};
    void* ln[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int o = 0; o < n_out; ++o) {
        unsigned char* b = base + (size_t)o * stride;
        Fp4Act ap = fp4_act_plane(b, mp, km);
        pk[o] = ap.data;
        sc[o] = ap.scales;
        ln[o] = ap.lin;
    }
    float gx[4] = {1.f, 1.f, 1.f, 1.f};
    int rc = launch_rotate_in_quant_nvfp4_multi(x, x_dtype, su, pk, sc, ln, g_pipe.m, km, n_out, mp, gx, st);
    if (!rc) {
        for (int o = 0; o < n_out; ++o) g_pipe.pre_gx[o] = gx[o];
    }
    return rc;
}

static int fp4_pipe_overlap_begin(const void* x, int x_dtype, const void* su_main, const void* su_a0,
                                  const void* su_a1, const void* su_a2, int first_main, int first_aux, int n_aux,
                                  int m, int k, cudaStream_t st, cudaStream_t aux) {
    if (!g_pipe.active || !g_pipe.xqm || g_pipe.k_multi <= 0 || g_pipe.k_multi % 128 || (n_aux != 2 && n_aux != 3) ||
        first_main + 1 > g_pipe.k_multi || first_aux + n_aux > g_pipe.k_multi)
        return (int)cudaErrorInvalidValue;
    if (!g_ov_init) {
        if (cudaEventCreateWithFlags(&g_ov_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_ov_aux, cudaEventDisableTiming) != cudaSuccess)
            return (int)cudaErrorUnknown;
        g_ov_init = 1;
    }
    const int mp = g_pipe.m_pad, km = g_pipe.k_multi;
    const size_t stride = fp4_act_plane_bytes(mp, km);
    unsigned char* base = reinterpret_cast<unsigned char*>(g_pipe.xqm);
    const void* sua[4] = {su_a0, su_a1, su_a2, nullptr};
    void* pka[4] = {nullptr, nullptr, nullptr, nullptr};
    void* sca[4] = {nullptr, nullptr, nullptr, nullptr};
    void* lna[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < n_aux; ++i) {
        Fp4Act ap = fp4_act_plane(base + (size_t)(first_aux + i) * stride, mp, km);
        pka[i] = ap.data;
        sca[i] = ap.scales;
        lna[i] = ap.lin;
    }
    Fp4Act mainp = fp4_act_plane(base + (size_t)first_main * stride, mp, km);
    if (cudaEventRecord(g_ov_ready, st) != cudaSuccess) return (int)cudaErrorUnknown;
    if (cudaStreamWaitEvent(aux, g_ov_ready, 0) != cudaSuccess) return (int)cudaErrorUnknown;
    float gxa[4] = {1.f, 1.f, 1.f, 1.f};
    int rc = launch_rotate_in_quant_nvfp4_multi(x, x_dtype, sua, pka, sca, lna, m, k, n_aux, mp, gxa, aux);
    if (rc) return rc;
    for (int i = 0; i < n_aux; ++i) g_pipe.pre_gx[first_aux + i] = gxa[i];
    if (cudaEventRecord(g_ov_aux, aux) != cudaSuccess) return (int)cudaErrorUnknown;
    const void* summ[4] = {su_main, nullptr, nullptr, nullptr};
    void* pkm[4] = {mainp.data, nullptr, nullptr, nullptr};
    void* scm[4] = {mainp.scales, nullptr, nullptr, nullptr};
    void* lnm[4] = {mainp.lin, nullptr, nullptr, nullptr};
    float gxm = 1.f;
    int rm = launch_rotate_in_quant_nvfp4_multi(x, x_dtype, summ, pkm, scm, lnm, m, k, 1, mp, &gxm, st);
    if (!rm) g_pipe.pre_gx[first_main] = gxm;
    return rm;
}

// P-4: boot-time pre-warm of the FP8 shape cache for canonical prefill shapes (`kn` = n_shapes (k, n) pairs; the
// m_pad ladder is 512, 1024, 2048, 2304, 4608). Runs outside any capture; populates the process-wide cache.
GB_EXPORT int gb_exl3_prefill_fp8_prewarm(const int* kn, int n_shapes, void* stream) {
    return fp8_prewarm_impl(kn, n_shapes, gb_stream(stream));
}

// P-6: unpack one trunk projection's trellis straight into its resident FP8 shadow plane (same kernel, layout and
// weight scale the streaming pipe uses) and register it by trellis pointer.
GB_EXPORT int gb_exl3_prefill_fp8_shadow_build(const void* trellis, int k, int n, int k2, int codebook, void* dst,
                                               void* stream) {
    if (!trellis || !dst || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) ||
        k > kQuantMaxK)
        return (int)cudaErrorInvalidValue;
    if (!fp8_probe_mode()) return (int)cudaErrorNotSupported;
    const int transpose = fp8_mode_is_tn(fp8_probe_mode()) ? 1 : 0;
    const float wscale = fp8_weight_scale(codebook);
    int rc = dispatch_unpack_e4m3_k2(k2, codebook, static_cast<const uint32_t*>(trellis),
                                     static_cast<__nv_fp8_e4m3*>(dst), k, n, 1.f / wscale, transpose, gb_stream(stream));
    if (rc) return rc;
    std::lock_guard<std::mutex> lk(g_shadow_mu);
    for (auto& e : g_shadow_planes)
        if (e.trellis == trellis) {
            e.w = static_cast<__nv_fp8_e4m3*>(dst);
            return 0;
        }
    g_shadow_planes.push_back({trellis, static_cast<__nv_fp8_e4m3*>(dst)});
    return 0;
}

GB_EXPORT int gb_exl3_prefill_fp8_shadow_clear() {
    std::lock_guard<std::mutex> lk(g_shadow_mu);
    g_shadow_planes.clear();
    return 0;
}

// ====================================================================================================================
// Wave 5B — NVFP4 exports (resident shadow, probe/prewarm, single-linear test entry, quantizer hooks)
// ====================================================================================================================
GB_EXPORT int gb_exl3_prefill_set_nvfp4(int on) {
    g_prefill_mode.store(on ? 1 : 0, std::memory_order_release);
    return 0;
}

GB_EXPORT int gb_exl3_prefill_set_mode(int mode) {
    if (mode < 0 || mode > 2) return (int)cudaErrorInvalidValue;
    g_prefill_mode.store(mode, std::memory_order_release);
    return 0;
}

GB_EXPORT int gb_exl3_prefill_nvfp4_ok() { return nvfp4_probe_ok() ? 1 : 0; }

GB_EXPORT int gb_exl3_prefill_nvfp4_prewarm(const int* kn, int n_shapes, void* stream) {
    return fp4_prewarm_impl(kn, n_shapes, gb_stream(stream));
}

GB_EXPORT int gb_exl3_prefill_nvfp4_shadow_build(const void* trellis, int k, int n, int k2, int codebook, void* dst,
                                                 void* stream) {
    if (!trellis || !dst || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) ||
        k > kQuantMaxK)
        return (int)cudaErrorInvalidValue;
    unsigned char* w = static_cast<unsigned char*>(dst);
    unsigned char* s = fp4_weight_scales(w, k, n);
    float wscale = kFp4WScale;
    const cudaStream_t st = gb_stream(stream);
    int rc = fp4_trellis_wscale(k2, codebook, static_cast<const uint32_t*>(trellis), k, n, &wscale, st);
    if (rc) return rc;
    rc = dispatch_unpack_nvfp4_k2(k2, codebook, static_cast<const uint32_t*>(trellis), w, s, k, n, wscale, st);
    if (rc) return rc;
    std::lock_guard<std::mutex> lk(g_shadow4_mu);
    for (auto& e : g_shadow4_planes)
        if (e.trellis == trellis) {
            e.w = w;
            e.wscale = wscale;
            return 0;
        }
    g_shadow4_planes.push_back({trellis, w, wscale});
    return 0;
}

GB_EXPORT int gb_exl3_prefill_nvfp4_shadow_clear() {
    std::lock_guard<std::mutex> lk(g_shadow4_mu);
    g_shadow4_planes.clear();
    return 0;
}

GB_EXPORT size_t gb_exl3_prefill_nvfp4_scratch_bytes(int m, int k, int n) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128) return 0;
    return fp4_single_scratch_bytes(m, k, n);
}

// Single-linear NVFP4 prefill (test / non-pipe path): rotate_in -> E2M1+UE4M3 quant -> unpack (or shadow) ->
// cublasLt NVFP4 GEMM -> rotate_out with no dequant scale. Same arithmetic the pipe uses.
GB_EXPORT int gb_exl3_prefill_pinned_nvfp4(const void* x, int x_dtype, const void* trellis, const void* suh,
                                           const void* svh, const void* bias, void* y, int y_dtype, int m, int k, int n,
                                           int k2, int codebook, void* scratch, size_t scratch_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || k % 128 || n % 128 || !shape_ok_k2(k, n, k2, codebook) || !dtype_ok(x_dtype) ||
        !dtype_ok(y_dtype) || k > kQuantMaxK || !x || !trellis || !suh || !svh || !y || !scratch ||
        scratch_bytes < fp4_single_scratch_bytes(m, k, n))
        return (int)cudaErrorInvalidValue;
    if (!nvfp4_probe_ok()) return (int)cudaErrorNotSupported;
    const int mp = fp4_m_pad(m);
    const cudaStream_t st = gb_stream(stream);
    const Fp4SinglePlanes p = fp4_single_planes(scratch, m, k, n);
    Fp4Act ap = fp4_act_plane(p.xq, mp, k);
    float gx = kFp4XScale;
    int rc = launch_rotate_in_quant_nvfp4(x, x_dtype, suh, ap.data, ap.scales, ap.lin, m, k, mp, &gx, st);
    if (rc) return rc;
    const unsigned char* w = nvfp4_shadow_lookup(trellis);
    float ws = kFp4WScale;
    if (w) {
        if (!nvfp4_wscale_lookup(w, &ws)) ws = kFp4WScale;
    } else {
        rc = fp4_trellis_wscale(k2, codebook, static_cast<const uint32_t*>(trellis), k, n, &ws, st);
        if (rc) return rc;
        rc = dispatch_unpack_nvfp4_k2(k2, codebook, static_cast<const uint32_t*>(trellis), p.wq,
                                      fp4_weight_scales(p.wq, k, n), k, n, ws, st);
        if (rc) return rc;
        w = p.wq;
    }
    rc = run_nvfp4_gemm(w, fp4_weight_scales(const_cast<unsigned char*>(w), k, n), ap.data, ap.scales, p.c, mp, k, n,
                        1.f / (ws * gx), st);
    if (rc) return rc;
    return fp8_epilogue(p.c, nullptr, 1.f, svh, bias, y, y_dtype, m, n, 1, false, nullptr, nullptr, 0, 0, 0, 0, nullptr,
                        st);
}

// Test hooks for the fused NVFP4 input quantizers (packed row stride K/2, swizzled scales for an R-row matrix).
GB_EXPORT int gb_exl3_rotate_in_quant_nvfp4(const void* x, int x_dtype, const void* suh, void* packed, void* scales,
                                            void* lin, int m, int k, void* stream) {
    if (m < 1 || k <= 0 || k % 128 || !fused_quant_k_ok(k) || !dtype_ok(x_dtype) || !x || !suh || !packed || !scales || !lin)
        return (int)cudaErrorInvalidValue;
    float gx = kFp4XScale;
    return launch_rotate_in_quant_nvfp4(x, x_dtype, suh, packed, scales, lin, m, k, fp4_m_pad(m), &gx, gb_stream(stream));
}

GB_EXPORT int gb_exl3_rotate_in_quant_nvfp4_multi(const void* x, int x_dtype, const void* su0, const void* su1,
                                                  const void* su2, const void* su3, void* p0, void* p1, void* p2,
                                                  void* p3, void* s0, void* s1, void* s2, void* s3, void* l0, void* l1,
                                                  void* l2, void* l3, int m, int k, int n_out, void* stream) {
    const void* su[4] = {su0, su1, su2, su3};
    void* pk[4] = {p0, p1, p2, p3};
    void* sc[4] = {s0, s1, s2, s3};
    void* lin[4] = {l0, l1, l2, l3};
    float gx[4] = {1.f, 1.f, 1.f, 1.f};
    return launch_rotate_in_quant_nvfp4_multi(x, x_dtype, su, pk, sc, lin, m, k, n_out, fp4_m_pad(m), gx, gb_stream(stream));
}

GB_EXPORT int gb_exl3_swiglu_rot_in_quant_nvfp4(const void* gate, const void* up, const void* suh, void* packed,
                                                void* scales, void* lin, int m, int k, void* stream) {
    float gx = kFp4XScale;
    return launch_swiglu_rot_in_quant_nvfp4(gate, up, suh, packed, scales, lin, m, k, fp4_m_pad(m), &gx, gb_stream(stream));
}

GB_EXPORT int gb_exl3_rot_out_swiglu_rot_in_quant_nvfp4(const void* cg, const void* cu, const void* svhg,
                                                        const void* svhu, const void* biasg, const void* biasu,
                                                        const void* suhd, void* packed, void* scales, void* lin, int m,
                                                        int k, void* stream) {
    float gx = kFp4XScale;
    return launch_rot_out_swiglu_rot_in_quant_nvfp4(cg, cu, svhg, svhu, biasg, biasu, suhd, packed, scales, lin, m, k,
                                                    fp4_m_pad(m), &gx, gb_stream(stream));
}
