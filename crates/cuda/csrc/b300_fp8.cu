// Blackwell (sm_10x / B300) native FP8 E4M3 dense & routed-MoE engine (V2).
//
// Single-copy row-major W_f8 [N, K] (E4M3) + per-row FP32 scale s_w [N] repacked on GPU at model load from EXL3
// trellises (exact W_eff = svh * H * unpack(T) * H * suh). One weight copy serves every regime:
//   - Dense Decode M=1..16:  V2 Holy Grail W_FP8 x X_FP16 mma.sync.m16n8k16 (ZERO quant_x, exact FP16 X, 0-ULP row-invariant).
//   - Dense Decode M=17..64: K128 cp.async.cg -> SMEM -> mma.sync.m16n8k32 FP8xFP8 (0-ULP row-invariant).
//   - Dense Prefill M>64:    cublasLt FP8 SCALAR_32F tcgen05 (CUDA_R_16BF out, ws=0, ~4,130 TFLOPS) + fused epilogues.
//   - MoE Decode rows=1..8:  V2 2-kernel fused W_FP8 x X_FP16 (gu+SwiGLU + down+weighted-combine; ZERO group/quant/z/combine,
//                            3.9-5.8 TB/s, 100% 0-ULP row-invariant across rows=1..8, exact FP16 activations).
//   - MoE Decode rows=9..64: K128 cp.async.cg -> SMEM -> mma.sync.m16n8k32 FP8xFP8 (4.9 TB/s with 4x expert reuse) + zero-spill epilogue.
//   - MoE Prefill rows>64:   V2 Zero-Copy In-Place cublasLt FP8 strided-batched (CH=64 directly over contiguous W[E,N,K]
//                            with automatic skew-outlier splitting + zero-spill SwiGLU/quant epilogue -> ~0.8 ms/layer!).
// Guarded strictly to discrete sm_10x (B200/B300); GB10 (sm_121) never activates this path.

#include "common.cuh"
#include "cuda_caps.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

extern "C" {
int gb_exl3_reconstruct(const void* trellis, void* w, int k, int n, int bits, int codebook, void* stream);
int gb_exl3_rotate_in(const void* x, int x_dtype, const void* suh, void* xh, int m, int k, void* stream);
int gb_exl3_rotate_out(const void* c, const void* svh, const void* bias, void* y, int y_dtype, int m, int n, void* stream);
int gb_moe_group(const void* pick, void* uids, void* ucount, void* mcount, void* members, int rows, int topk, int E, void* stream);
}

namespace b300_fp8 {

constexpr float kFp8Max = 448.0f;
constexpr float kMinScale = 1e-12f;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t v) {
    __half2 h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void fp8x4_to_f32(uint32_t v, float& f0, float& f1, float& f2, float& f3) {
    __half2 h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
    __half2 h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3);
    float2 a = __half22float2(h0), b = __half22float2(h1);
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ float load_x_elem(const void* x, int x_dtype, size_t idx) {
    if (x_dtype == 0) return __half2float(static_cast<const half*>(x)[idx]);
    if (x_dtype == 1) return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[idx]);
    return static_cast<const float*>(x)[idx];
}

__device__ __forceinline__ void store_y_elem(void* y, int y_dtype, size_t idx, float v) {
    if (y_dtype == 0) static_cast<half*>(y)[idx] = __float2half_rn(v);
    else if (y_dtype == 1) static_cast<__nv_bfloat16*>(y)[idx] = __float2bfloat16_rn(v);
    else static_cast<float*>(y)[idx] = v;
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float best = 0.0f;
        for (int w = 0; w < nwarps; ++w) best = fmaxf(best, smem[w]);
        smem[0] = best;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================================================
// 1. Repack helpers: EXL3 -> W_eff [N, K] FP8 E4M3 + per-row FP32 scale s_w [N]
// ============================================================================================================

__global__ void f16_to_f32_k(const half* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

__global__ void fill_ones_f16_k(half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(1.0f);
}

__global__ void transpose_f16_tiled_k(const half* __restrict__ in, half* __restrict__ out, int R, int C) {
    __shared__ half tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < C && (y + j) < R) tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * C + x];
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (ox < R && (oy + j) < C) out[(size_t)(oy + j) * R + ox] = tile[threadIdx.x][threadIdx.y + j];
    }
}

__global__ void quant_weff_row_fp8_k(const half* __restrict__ w_h, const half* __restrict__ suh,
                                     uint8_t* __restrict__ w_fp8, float* __restrict__ s_w, int K, int N) {
    const int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float s_max[8];
    const half* row = w_h + (size_t)n * K;
    float amax = 0.0f;
    for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
        uint2 wv = *reinterpret_cast<const uint2*>(row + k);
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + k));
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        amax = fmaxf(amax, fmaxf(fabsf(w0.x * s0.x), fabsf(w0.y * s0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(w1.x * s1.x), fabsf(w1.y * s1.y)));
    }
    float rmax = block_reduce_max(amax, s_max);
    float sc = fmaxf(rmax / kFp8Max, kMinScale);
    float inv = 1.0f / sc;
    if (threadIdx.x == 0) s_w[n] = sc;
    uint32_t* dst = reinterpret_cast<uint32_t*>(w_fp8 + (size_t)n * K);
    for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
        uint2 wv = *reinterpret_cast<const uint2*>(row + k);
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh + k));
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        uint8_t b0 = __nv_cvt_float_to_fp8(w0.x * s0.x * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b1 = __nv_cvt_float_to_fp8(w0.y * s0.y * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b2 = __nv_cvt_float_to_fp8(w1.x * s1.x * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b3 = __nv_cvt_float_to_fp8(w1.y * s1.y * inv, __NV_SATFINITE, __NV_E4M3);
        dst[k >> 2] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }
}

__global__ void quant_weff_row_fp8_slice_k(const half* __restrict__ w_eff, const half* __restrict__ suh,
                                           uint8_t* __restrict__ w_fp8, float* __restrict__ s_w,
                                           int K_full, int n0, int n_local, int k0, int k_local) {
    const int n_loc = blockIdx.x;
    if (n_loc >= n_local) return;
    __shared__ float s_max[8];
    const half* row = w_eff + (size_t)(n0 + n_loc) * K_full + k0;
    const half* suh_s = suh + k0;
    float amax = 0.0f;
    for (int k = threadIdx.x * 4; k < k_local; k += blockDim.x * 4) {
        uint2 wv = *reinterpret_cast<const uint2*>(row + k);
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_s + k));
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        amax = fmaxf(amax, fmaxf(fabsf(w0.x * s0.x), fabsf(w0.y * s0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(w1.x * s1.x), fabsf(w1.y * s1.y)));
    }
    float rmax = block_reduce_max(amax, s_max);
    float sc = fmaxf(rmax / kFp8Max, kMinScale);
    float inv = 1.0f / sc;
    if (threadIdx.x == 0) s_w[n_loc] = sc;
    uint32_t* dst = reinterpret_cast<uint32_t*>(w_fp8 + (size_t)n_loc * k_local);
    for (int k = threadIdx.x * 4; k < k_local; k += blockDim.x * 4) {
        uint2 wv = *reinterpret_cast<const uint2*>(row + k);
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_s + k));
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        uint8_t b0 = __nv_cvt_float_to_fp8(w0.x * s0.x * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b1 = __nv_cvt_float_to_fp8(w0.y * s0.y * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b2 = __nv_cvt_float_to_fp8(w1.x * s1.x * inv, __NV_SATFINITE, __NV_E4M3);
        uint8_t b3 = __nv_cvt_float_to_fp8(w1.y * s1.y * inv, __NV_SATFINITE, __NV_E4M3);
        dst[k >> 2] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }
}

// ============================================================================================================
// 2. Dynamic per-row activation FP8 quantization (used for M > 16 decode and M > 64 cublasLt prefill)
// ============================================================================================================

__global__ void quant_x_row_fp8_k(const void* __restrict__ x, int x_dtype,
                                  uint8_t* __restrict__ x_f8, float* __restrict__ s_x, int M, int K) {
    const int r = blockIdx.x;
    if (r >= M) return;
    __shared__ float s_max[8];
    float amax = 0.0f;
    if (x_dtype == 0) {
        const half* row = static_cast<const half*>(x) + (size_t)r * K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            uint2 v = *reinterpret_cast<const uint2*>(row + k);
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        }
    } else if (x_dtype == 1) {
        const __nv_bfloat16* row = static_cast<const __nv_bfloat16*>(x) + (size_t)r * K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            uint2 v = *reinterpret_cast<const uint2*>(row + k);
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        }
    } else {
        const float* row = static_cast<const float*>(x) + (size_t)r * K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            float4 v = *reinterpret_cast<const float4*>(row + k);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    float rmax = block_reduce_max(amax, s_max);
    float sc = fmaxf(rmax / kFp8Max, kMinScale);
    float inv = 1.0f / sc;
    if (threadIdx.x == 0) s_x[r] = sc;
    uint32_t* dst = reinterpret_cast<uint32_t*>(x_f8 + (size_t)r * K);
    if (x_dtype == 0) {
        const half* row = static_cast<const half*>(x) + (size_t)r * K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            uint2 v = *reinterpret_cast<const uint2*>(row + k);
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            uint8_t b0 = __nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b1 = __nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b2 = __nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b3 = __nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3);
            dst[k >> 2] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    } else if (x_dtype == 1) {
        const __nv_bfloat16* row = static_cast<const __nv_bfloat16*>(x) + (size_t)r * K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            uint2 v = *reinterpret_cast<const uint2*>(row + k);
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            uint8_t b0 = __nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b1 = __nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b2 = __nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b3 = __nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3);
            dst[k >> 2] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    } else {
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            uint8_t b0 = __nv_cvt_float_to_fp8(load_x_elem(x, x_dtype, (size_t)r * K + k + 0) * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b1 = __nv_cvt_float_to_fp8(load_x_elem(x, x_dtype, (size_t)r * K + k + 1) * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b2 = __nv_cvt_float_to_fp8(load_x_elem(x, x_dtype, (size_t)r * K + k + 2) * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b3 = __nv_cvt_float_to_fp8(load_x_elem(x, x_dtype, (size_t)r * K + k + 3) * inv, __NV_SATFINITE, __NV_E4M3);
            dst[k >> 2] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }
}

// ============================================================================================================
// 3A. V2 Dense Decode (M = 1..16, x_dtype = F16): Holy Grail W_FP8 x X_FP16 mma.sync.m16n8k16
//     ZERO quant_x! Exact FP16 activations! Shape-only SK -> 100% 0-ULP row-invariant across M=1..16!
// ============================================================================================================

static int dense_f16x_sk_for(int K, int N) {
    const int nb = N / 64;
    const int kb = K / 128;
    // Large N (q_b_64h, gate_64h, lm_head): SK=1 -> 1 SINGLE kernel launch (ZERO reduce)!
    if (nb >= 256) return 1;
    // Target ~384 CTAs (~2.6 waves on 148 B300 SMs), cap SK <= 8 for low reduce overhead
    int best = 1;
    for (int sk = 1; sk <= 8 && sk <= kb; ++sk) {
        if (kb % sk != 0) continue;
        best = sk;
        if (nb * sk >= 384) break;
    }
    return best;
}

template <int MATS, bool WRITE_Y>
__global__ void __launch_bounds__(128, 5) v2_fp8w_f16x_mma_k128(
    const half* __restrict__ x_f16,
    const uint8_t* __restrict__ w0, const float* __restrict__ sw0,
    const uint8_t* __restrict__ w1, const float* __restrict__ sw1,
    const half* __restrict__ bias, void* __restrict__ y_out, int y_dtype,
    float* __restrict__ z_out, int M, int K, int N, int SK) {
    const int nb = blockIdx.x, sk = blockIdx.y;
    const int mat = (MATS == 2) ? (int)blockIdx.z : 0;
    const uint8_t* W = (mat == 0) ? w0 : w1;
    const float* SW = (mat == 0) ? sw0 : sw1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    const int kb_tot = K / 128, kb_per = kb_tot / SK, kb0 = sk * kb_per;
    const int col0 = nb * 64 + warp * 16;

    __shared__ __align__(16) uint32_t s_w[2][4][16][36];
    __shared__ __align__(16) uint32_t s_x[2][16][68];

    const uint4* w_base = reinterpret_cast<const uint4*>(W) + (size_t)(col0 + lr) * (K / 16) + kb0 * 8 + lc;
    const size_t w_row_u4 = (size_t)4 * (K / 16);

    auto issue = [&](int stg, int step) {
#pragma unroll
        for (int r4 = 0; r4 < 4; ++r4) {
            uint32_t sm = __cvta_generic_to_shared(&s_w[stg][warp][r4 * 4 + lr][lc * 4]);
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sm), "l"(w_base + r4 * w_row_u4 + step * 8));
        }
        int xr = warp * 4 + lr;
        if (xr < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + (size_t)xr * K) + (kb0 + step) * 16 + lc;
            uint32_t smx0 = __cvta_generic_to_shared(&s_x[stg][xr][lc * 4]);
            uint32_t smx1 = __cvta_generic_to_shared(&s_x[stg][xr][32 + lc * 4]);
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smx0), "l"(xp));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smx1), "l"(xp + 8));
        } else {
            *reinterpret_cast<uint4*>(&s_x[stg][xr][lc * 4]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_x[stg][xr][32 + lc * 4]) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float d0[4] = {}, d1[4] = {};
    if (kb_per > 0) issue(0, 0);
    int cur = 0;
    for (int i = 0; i < kb_per; ++i) {
        if (i + 1 < kb_per) {
            issue(cur ^ 1, i + 1);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(1));
        } else {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(0));
        }
        __syncthreads();
        const uint16_t* sw0_16 = reinterpret_cast<const uint16_t*>(&s_w[cur][warp][g][0]);
        const uint16_t* sw1_16 = reinterpret_cast<const uint16_t*>(&s_w[cur][warp][g + 8][0]);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a0 = s_x[cur][g][s * 8 + t];
            uint32_t a1 = s_x[cur][g + 8][s * 8 + t];
            uint32_t a2 = s_x[cur][g][s * 8 + t + 4];
            uint32_t a3 = s_x[cur][g + 8][s * 8 + t + 4];
            uint32_t b0_0 = fp8x2_to_f16x2_u32(sw0_16[s * 8 + t]);
            uint32_t b0_1 = fp8x2_to_f16x2_u32(sw0_16[s * 8 + t + 4]);
            uint32_t b1_0 = fp8x2_to_f16x2_u32(sw1_16[s * 8 + t]);
            uint32_t b1_1 = fp8x2_to_f16x2_u32(sw1_16[s * 8 + t + 4]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1));
        }
        cur ^= 1;
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;\n");

    if constexpr (WRITE_Y) {
        const float sw0a = __ldg(SW + col0 + t * 2);
        const float sw0b = __ldg(SW + col0 + t * 2 + 1);
        const float sw1a = __ldg(SW + col0 + 8 + t * 2);
        const float sw1b = __ldg(SW + col0 + 8 + t * 2 + 1);
        const float b0a = bias ? __half2float(__ldg(bias + col0 + t * 2)) : 0.0f;
        const float b0b = bias ? __half2float(__ldg(bias + col0 + t * 2 + 1)) : 0.0f;
        const float b1a = bias ? __half2float(__ldg(bias + col0 + 8 + t * 2)) : 0.0f;
        const float b1b = bias ? __half2float(__ldg(bias + col0 + 8 + t * 2 + 1)) : 0.0f;
        if (g < M) {
            const size_t base = (size_t)g * N + col0;
            store_y_elem(y_out, y_dtype, base + t * 2,         fmaf(d0[0], sw0a, b0a));
            store_y_elem(y_out, y_dtype, base + t * 2 + 1,     fmaf(d0[1], sw0b, b0b));
            store_y_elem(y_out, y_dtype, base + 8 + t * 2,     fmaf(d1[0], sw1a, b1a));
            store_y_elem(y_out, y_dtype, base + 8 + t * 2 + 1, fmaf(d1[1], sw1b, b1b));
        }
        if (g + 8 < M) {
            const size_t base = (size_t)(g + 8) * N + col0;
            store_y_elem(y_out, y_dtype, base + t * 2,         fmaf(d0[2], sw0a, b0a));
            store_y_elem(y_out, y_dtype, base + t * 2 + 1,     fmaf(d0[3], sw0b, b0b));
            store_y_elem(y_out, y_dtype, base + 8 + t * 2,     fmaf(d1[2], sw1a, b1a));
            store_y_elem(y_out, y_dtype, base + 8 + t * 2 + 1, fmaf(d1[3], sw1b, b1b));
        }
    } else {
        const size_t mat_off = (size_t)mat * SK * M * N;
        if (g < M) {
            float* dst = z_out + mat_off + ((size_t)sk * M + g) * N + col0;
            dst[t * 2] = d0[0]; dst[t * 2 + 1] = d0[1];
            dst[8 + t * 2] = d1[0]; dst[8 + t * 2 + 1] = d1[1];
        }
        if (g + 8 < M) {
            float* dst = z_out + mat_off + ((size_t)sk * M + g + 8) * N + col0;
            dst[t * 2] = d0[2]; dst[t * 2 + 1] = d0[3];
            dst[8 + t * 2] = d1[2]; dst[8 + t * 2 + 1] = d1[3];
        }
    }
}

__global__ void v2_reduce_scale_f16x_k(const float* __restrict__ z, const float* __restrict__ s_w,
                                       const half* __restrict__ bias, void* __restrict__ y, int y_dtype,
                                       int M, int N, int SK) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= M) return;
    float acc = 0.0f;
    const size_t stride = (size_t)M * N;
    const float* zp = z + (size_t)r * N + c;
    for (int s = 0; s < SK; ++s) acc += zp[(size_t)s * stride];
    float v = acc * __ldg(s_w + c);
    if (bias) v += __half2float(__ldg(bias + c));
    store_y_elem(y, y_dtype, (size_t)r * N + c, v);
}

__global__ void v2_reduce_swiglu_f16x_k(const float* __restrict__ z, const float* __restrict__ s_g,
                                        const float* __restrict__ s_u, half* __restrict__ y,
                                        int M, int N, int SK, float limit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= M) return;
    const size_t stride = (size_t)M * N;
    const float* zg = z + (size_t)r * N + c;
    const float* zu = z + (size_t)SK * stride + (size_t)r * N + c;
    float ag = 0.0f, au = 0.0f;
    for (int s = 0; s < SK; ++s) { ag += zg[(size_t)s * stride]; au += zu[(size_t)s * stride]; }
    const float gg = ag * __ldg(s_g + c);
    float uu = au * __ldg(s_u + c);
    float xx = silu_f(gg);
    if (limit > 0.0f) { xx = fminf(xx, limit); uu = fminf(fmaxf(uu, -limit), limit); }
    y[(size_t)r * N + c] = __float2half_rn(xx * uu);
}

// ============================================================================================================
// 3A-2. Single-Kernel 0-Split-K W-Reusing FP8xFP16 Dense GEMV + Gate+Up+SwiGLU (M = 1..8, x_dtype = F16)
//       Eliminates split-K workspace writes + 2nd reduce kernel launch (~280 launches/tok saved!).
//       Each W uint4 is loaded & unpacked to 16 FP32 values ONCE and reused across all M rows.
//       100% 0-ULP bit-exact M-invariant across M = 1..8 (identical K-walk and 8-warp reduction order).
// ============================================================================================================

template <int M_VAL, int ROWS_PER_CTA>
__global__ void __launch_bounds__(256) v3_fp8_dense_gemv_f16x_k(
    const half* __restrict__ x_f16, const uint8_t* __restrict__ W, const float* __restrict__ SW,
    const half* __restrict__ bias, void* __restrict__ y_out, int y_dtype, int K, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * ROWS_PER_CTA;
    if (n0 >= N) return;
    const int ku4 = K >> 4;
    float acc[M_VAL][ROWS_PER_CTA];
#pragma unroll
    for (int r = 0; r < M_VAL; ++r)
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) acc[r][j] = 0.0f;

    const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)n0 * K);
    for (int i = threadIdx.x; i < ku4; i += 256) {
        float2 fx[M_VAL][8];
#pragma unroll
        for (int r = 0; r < M_VAL; ++r) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + (size_t)r * K);
            const uint4 x0 = __ldg(xp + i * 2);
            const uint4 x1 = __ldg(xp + i * 2 + 1);
            fx[r][0] = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            fx[r][1] = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            fx[r][2] = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            fx[r][3] = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            fx[r][4] = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            fx[r][5] = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            fx[r][6] = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            fx[r][7] = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
        }
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) {
            const uint4 wv = __ldg(wb + (size_t)j * ku4 + i);
            float q0,q1,q2,q3, q4,q5,q6,q7, q8,q9,q10,q11, q12,q13,q14,q15;
            fp8x4_to_f32(wv.x, q0, q1, q2, q3);
            fp8x4_to_f32(wv.y, q4, q5, q6, q7);
            fp8x4_to_f32(wv.z, q8, q9, q10, q11);
            fp8x4_to_f32(wv.w, q12, q13, q14, q15);
#pragma unroll
            for (int r = 0; r < M_VAL; ++r) {
                float s = acc[r][j];
                s = fmaf(q0, fx[r][0].x, s);  s = fmaf(q1, fx[r][0].y, s);
                s = fmaf(q2, fx[r][1].x, s);  s = fmaf(q3, fx[r][1].y, s);
                s = fmaf(q4, fx[r][2].x, s);  s = fmaf(q5, fx[r][2].y, s);
                s = fmaf(q6, fx[r][3].x, s);  s = fmaf(q7, fx[r][3].y, s);
                s = fmaf(q8, fx[r][4].x, s);  s = fmaf(q9, fx[r][4].y, s);
                s = fmaf(q10, fx[r][5].x, s); s = fmaf(q11, fx[r][5].y, s);
                s = fmaf(q12, fx[r][6].x, s); s = fmaf(q13, fx[r][6].y, s);
                s = fmaf(q14, fx[r][7].x, s); s = fmaf(q15, fx[r][7].y, s);
                acc[r][j] = s;
            }
        }
    }
    __shared__ float sm[8][M_VAL][ROWS_PER_CTA];
#pragma unroll
    for (int r = 0; r < M_VAL; ++r)
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) {
            float s = acc[r][j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) sm[warp][r][j] = s;
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M_VAL * ROWS_PER_CTA; idx += 256) {
        const int r = idx / ROWS_PER_CTA, j = idx % ROWS_PER_CTA;
        const float tot = sm[0][r][j] + sm[1][r][j] + sm[2][r][j] + sm[3][r][j]
                        + sm[4][r][j] + sm[5][r][j] + sm[6][r][j] + sm[7][r][j];
        const float b = bias ? __half2float(__ldg(bias + n0 + j)) : 0.0f;
        store_y_elem(y_out, y_dtype, (size_t)r * N + n0 + j, fmaf(tot, __ldg(SW + n0 + j), b));
    }
}

template <int M_VAL, int ROWS_PER_CTA>
__global__ void __launch_bounds__(256) v3_fp8_dense_gu_swiglu_f16x_k(
    const half* __restrict__ x_f16,
    const uint8_t* __restrict__ WG, const float* __restrict__ SG,
    const uint8_t* __restrict__ WU, const float* __restrict__ SU,
    half* __restrict__ y_out, int K, int N, float limit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * ROWS_PER_CTA;
    if (n0 >= N) return;
    const int ku4 = K >> 4;
    float ag[M_VAL][ROWS_PER_CTA], au[M_VAL][ROWS_PER_CTA];
#pragma unroll
    for (int r = 0; r < M_VAL; ++r)
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) { ag[r][j] = 0.0f; au[r][j] = 0.0f; }

    const uint4* wgb = reinterpret_cast<const uint4*>(WG + (size_t)n0 * K);
    const uint4* wub = reinterpret_cast<const uint4*>(WU + (size_t)n0 * K);
    for (int i = threadIdx.x; i < ku4; i += 256) {
        float2 fx[M_VAL][8];
#pragma unroll
        for (int r = 0; r < M_VAL; ++r) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + (size_t)r * K);
            const uint4 x0 = __ldg(xp + i * 2);
            const uint4 x1 = __ldg(xp + i * 2 + 1);
            fx[r][0] = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            fx[r][1] = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            fx[r][2] = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            fx[r][3] = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            fx[r][4] = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            fx[r][5] = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            fx[r][6] = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            fx[r][7] = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
        }
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) {
            auto accum = [&](uint4 wv, float dst[M_VAL][ROWS_PER_CTA]) {
                float q0,q1,q2,q3, q4,q5,q6,q7, q8,q9,q10,q11, q12,q13,q14,q15;
                fp8x4_to_f32(wv.x, q0, q1, q2, q3);
                fp8x4_to_f32(wv.y, q4, q5, q6, q7);
                fp8x4_to_f32(wv.z, q8, q9, q10, q11);
                fp8x4_to_f32(wv.w, q12, q13, q14, q15);
#pragma unroll
                for (int r = 0; r < M_VAL; ++r) {
                    float s = dst[r][j];
                    s = fmaf(q0, fx[r][0].x, s);  s = fmaf(q1, fx[r][0].y, s);
                    s = fmaf(q2, fx[r][1].x, s);  s = fmaf(q3, fx[r][1].y, s);
                    s = fmaf(q4, fx[r][2].x, s);  s = fmaf(q5, fx[r][2].y, s);
                    s = fmaf(q6, fx[r][3].x, s);  s = fmaf(q7, fx[r][3].y, s);
                    s = fmaf(q8, fx[r][4].x, s);  s = fmaf(q9, fx[r][4].y, s);
                    s = fmaf(q10, fx[r][5].x, s); s = fmaf(q11, fx[r][5].y, s);
                    s = fmaf(q12, fx[r][6].x, s); s = fmaf(q13, fx[r][6].y, s);
                    s = fmaf(q14, fx[r][7].x, s); s = fmaf(q15, fx[r][7].y, s);
                    dst[r][j] = s;
                }
            };
            accum(__ldg(wgb + (size_t)j * ku4 + i), ag);
            accum(__ldg(wub + (size_t)j * ku4 + i), au);
        }
    }
    __shared__ float smg[8][M_VAL][ROWS_PER_CTA];
    __shared__ float smu[8][M_VAL][ROWS_PER_CTA];
#pragma unroll
    for (int r = 0; r < M_VAL; ++r)
#pragma unroll
        for (int j = 0; j < ROWS_PER_CTA; ++j) {
            float sg = ag[r][j], su = au[r][j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sg += __shfl_down_sync(0xffffffffu, sg, off);
                su += __shfl_down_sync(0xffffffffu, su, off);
            }
            if (lane == 0) { smg[warp][r][j] = sg; smu[warp][r][j] = su; }
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M_VAL * ROWS_PER_CTA; idx += 256) {
        const int r = idx / ROWS_PER_CTA, j = idx % ROWS_PER_CTA;
        const float g = (smg[0][r][j] + smg[1][r][j] + smg[2][r][j] + smg[3][r][j]
                       + smg[4][r][j] + smg[5][r][j] + smg[6][r][j] + smg[7][r][j]) * __ldg(SG + n0 + j);
        float u = (smu[0][r][j] + smu[1][r][j] + smu[2][r][j] + smu[3][r][j]
                 + smu[4][r][j] + smu[5][r][j] + smu[6][r][j] + smu[7][r][j]) * __ldg(SU + n0 + j);
        float xx = silu_f(g);
        if (limit > 0.0f) { xx = fminf(xx, limit); u = fminf(fmaxf(u, -limit), limit); }
        y_out[(size_t)r * N + n0 + j] = __float2half_rn(xx * u);
    }
}

// ============================================================================================================
// 3B. Dense FP8 Decode (M = 17..64, or non-F16 X): K128 mma.sync.m16n8k32.f32.e4m3.e4m3.f32
// ============================================================================================================

static int dense_sk_for(int K, int N) {
    const int nb = N / 64;
    const int kb = K / 128;
    if (nb >= 1024) return 1;
    const int target = 448;
    int best = 1;
    for (int sk = 1; sk <= 16 && sk <= kb; ++sk) {
        if (kb % sk != 0) continue;
        best = sk;
        if (nb * sk >= target) break;
    }
    return best;
}

template <int MATS, bool WRITE_Y>
__global__ void __launch_bounds__(128, 5) fp8_dense_k128_kernel(
    const uint8_t* __restrict__ x_f8, const float* __restrict__ s_x,
    const uint8_t* __restrict__ w0, const float* __restrict__ sw0,
    const uint8_t* __restrict__ w1, const float* __restrict__ sw1,
    const half* __restrict__ bias, void* __restrict__ y_out, int y_dtype,
    float* __restrict__ z_out, int M, int K, int N, int SK) {
    const int nb = blockIdx.x, sk = blockIdx.y;
    const int mat = (MATS == 2) ? (int)blockIdx.z : 0;
    const uint8_t* W = (mat == 0) ? w0 : w1;
    const float* SW = (mat == 0) ? sw0 : sw1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    const int kb_tot = K / 128, kb_per = kb_tot / SK, kb0 = sk * kb_per;
    const int col0 = nb * 64 + warp * 16;

    __shared__ __align__(16) uint32_t s_w[2][4][16][36];
    __shared__ __align__(16) uint32_t s_xbuf[2][16][36];

    const uint4* w_base = reinterpret_cast<const uint4*>(W) + (size_t)(col0 + lr) * (K / 16) + kb0 * 8 + lc;
    const size_t row_u4_stride = (size_t)4 * (K / 16);

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int rm = min(16, M - m0);
        auto issue = [&](int stg, int step) {
#pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                uint32_t sm = __cvta_generic_to_shared(&s_w[stg][warp][r4 * 4 + lr][lc * 4]);
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sm), "l"(w_base + r4 * row_u4_stride + step * 8));
            }
            int xr = warp * 4 + lr;
            if (xr < rm) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f8 + (size_t)(m0 + xr) * K) + (kb0 + step) * 8 + lc;
                uint32_t smx = __cvta_generic_to_shared(&s_xbuf[stg][xr][lc * 4]);
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smx), "l"(xp));
            } else {
                *reinterpret_cast<uint4*>(&s_xbuf[stg][xr][lc * 4]) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float d0[4] = {}, d1[4] = {};
        if (kb_per > 0) issue(0, 0);
        int cur = 0;
        for (int i = 0; i < kb_per; ++i) {
            if (i + 1 < kb_per) {
                issue(cur ^ 1, i + 1);
                asm volatile("cp.async.wait_group %0;\n" :: "n"(1));
            } else {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(0));
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0 = s_xbuf[cur][g][s * 8 + t];
                uint32_t a1 = s_xbuf[cur][g + 8][s * 8 + t];
                uint32_t a2 = s_xbuf[cur][g][s * 8 + t + 4];
                uint32_t a3 = s_xbuf[cur][g + 8][s * 8 + t + 4];
                uint32_t b0_0 = s_w[cur][warp][g][s * 8 + t];
                uint32_t b0_1 = s_w[cur][warp][g][s * 8 + t + 4];
                uint32_t b1_0 = s_w[cur][warp][g + 8][s * 8 + t];
                uint32_t b1_1 = s_w[cur][warp][g + 8][s * 8 + t + 4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1));
            }
            cur ^= 1;
            __syncthreads();
        }
        asm volatile("cp.async.wait_all;\n");

        if constexpr (WRITE_Y) {
            const float sw0a = __ldg(SW + col0 + t * 2);
            const float sw0b = __ldg(SW + col0 + t * 2 + 1);
            const float sw1a = __ldg(SW + col0 + 8 + t * 2);
            const float sw1b = __ldg(SW + col0 + 8 + t * 2 + 1);
            const float b0a = bias ? __half2float(__ldg(bias + col0 + t * 2)) : 0.0f;
            const float b0b = bias ? __half2float(__ldg(bias + col0 + t * 2 + 1)) : 0.0f;
            const float b1a = bias ? __half2float(__ldg(bias + col0 + 8 + t * 2)) : 0.0f;
            const float b1b = bias ? __half2float(__ldg(bias + col0 + 8 + t * 2 + 1)) : 0.0f;
            if (g < rm) {
                const float sx = __ldg(s_x + m0 + g);
                const size_t base = (size_t)(m0 + g) * N + col0;
                store_y_elem(y_out, y_dtype, base + t * 2,         fmaf(d0[0], sx * sw0a, b0a));
                store_y_elem(y_out, y_dtype, base + t * 2 + 1,     fmaf(d0[1], sx * sw0b, b0b));
                store_y_elem(y_out, y_dtype, base + 8 + t * 2,     fmaf(d1[0], sx * sw1a, b1a));
                store_y_elem(y_out, y_dtype, base + 8 + t * 2 + 1, fmaf(d1[1], sx * sw1b, b1b));
            }
            if (g + 8 < rm) {
                const float sx = __ldg(s_x + m0 + g + 8);
                const size_t base = (size_t)(m0 + g + 8) * N + col0;
                store_y_elem(y_out, y_dtype, base + t * 2,         fmaf(d0[2], sx * sw0a, b0a));
                store_y_elem(y_out, y_dtype, base + t * 2 + 1,     fmaf(d0[3], sx * sw0b, b0b));
                store_y_elem(y_out, y_dtype, base + 8 + t * 2,     fmaf(d1[2], sx * sw1a, b1a));
                store_y_elem(y_out, y_dtype, base + 8 + t * 2 + 1, fmaf(d1[3], sx * sw1b, b1b));
            }
        } else {
            const size_t mat_off = (size_t)mat * SK * M * N;
            if (g < rm) {
                float* dst = z_out + mat_off + ((size_t)sk * M + m0 + g) * N + col0;
                dst[t * 2] = d0[0]; dst[t * 2 + 1] = d0[1];
                dst[8 + t * 2] = d1[0]; dst[8 + t * 2 + 1] = d1[1];
            }
            if (g + 8 < rm) {
                float* dst = z_out + mat_off + ((size_t)sk * M + m0 + g + 8) * N + col0;
                dst[t * 2] = d0[2]; dst[t * 2 + 1] = d0[3];
                dst[8 + t * 2] = d1[2]; dst[8 + t * 2 + 1] = d1[3];
            }
        }
    }
}

__global__ void fp8_reduce_scale_k(const float* __restrict__ z, const float* __restrict__ s_x,
                                   const float* __restrict__ s_w, const half* __restrict__ bias,
                                   void* __restrict__ y, int y_dtype, int M, int N, int SK) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= M) return;
    float acc = 0.0f;
    const size_t stride = (size_t)M * N;
    const float* zp = z + (size_t)r * N + c;
    for (int s = 0; s < SK; ++s) acc += zp[(size_t)s * stride];
    float v = acc * (__ldg(s_x + r) * __ldg(s_w + c));
    if (bias) v += __half2float(__ldg(bias + c));
    store_y_elem(y, y_dtype, (size_t)r * N + c, v);
}

__global__ void fp8_reduce_swiglu_k(const float* __restrict__ z, const float* __restrict__ s_x,
                                    const float* __restrict__ s_g, const float* __restrict__ s_u,
                                    half* __restrict__ y, int M, int N, int SK, float limit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= M) return;
    const size_t stride = (size_t)M * N;
    const float* zg = z + (size_t)r * N + c;
    const float* zu = z + (size_t)SK * stride + (size_t)r * N + c;
    float ag = 0.0f, au = 0.0f;
    for (int s = 0; s < SK; ++s) { ag += zg[(size_t)s * stride]; au += zu[(size_t)s * stride]; }
    const float sx = __ldg(s_x + r);
    const float gg = ag * (sx * __ldg(s_g + c));
    float uu = au * (sx * __ldg(s_u + c));
    float xx = silu_f(gg);
    if (limit > 0.0f) { xx = fminf(xx, limit); uu = fminf(fmaxf(uu, -limit), limit); }
    y[(size_t)r * N + c] = __float2half_rn(xx * uu);
}

// ============================================================================================================
// 4. Dense FP8 Prefill (M > 64): cublasLt FP8 SCALAR_32F (BF16 out, ws=0) + scale/SwiGLU epilogues
// ============================================================================================================

struct DenseLtPlan {
    int K = 0, N = 0;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    bool ready = false;
};

struct DenseLtThread {
    cublasLtHandle_t lt = nullptr;
    float* d_one = nullptr;
    DenseLtPlan plans[16];
};

DenseLtThread& dense_lt_thread() {
    static thread_local DenseLtThread t;
    return t;
}

DenseLtPlan* get_dense_lt_plan(int K, int N) {
    DenseLtThread& th = dense_lt_thread();
    if (!th.lt && cublasLtCreate(&th.lt) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (!th.d_one) {
        if (cudaMalloc(&th.d_one, 16) != cudaSuccess) return nullptr;
        float one = 1.0f;
        if (cudaMemcpy(th.d_one, &one, 4, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    }
    DenseLtPlan* slot = nullptr;
    for (auto& p : th.plans) {
        if (p.ready && p.K == K && p.N == N) return &p;
        if (!p.ready && !slot) slot = &p;
    }
    if (!slot) slot = &th.plans[0];
    if (slot->desc) { cublasLtMatmulDescDestroy(slot->desc); slot->desc = nullptr; }
    if (slot->la) { cublasLtMatrixLayoutDestroy(slot->la); slot->la = nullptr; }
    if (slot->lb) { cublasLtMatrixLayoutDestroy(slot->lb); slot->lb = nullptr; }
    if (slot->lc) { cublasLtMatrixLayoutDestroy(slot->lc); slot->lc = nullptr; }
    slot->ready = false;

    const int ref_m = 512;
    if (cublasLtMatmulDescCreate(&slot->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &th.d_one, sizeof(th.d_one));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &th.d_one, sizeof(th.d_one));
    if (cublasLtMatrixLayoutCreate(&slot->la, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&slot->lb, CUDA_R_8F_E4M3, K, ref_m, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&slot->lc, CUDA_R_16BF,    N, ref_m, N) != CUBLAS_STATUS_SUCCESS) return nullptr;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return nullptr;
    size_t zero_ws = 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws));
    cublasLtMatmulHeuristicResult_t hr = {};
    int found = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(th.lt, slot->desc, slot->la, slot->lb, slot->lc, slot->lc, pref, 1, &hr, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || found == 0) return nullptr;
    slot->algo = hr.algo;
    slot->K = K;
    slot->N = N;
    slot->ready = true;
    return slot;
}

bool run_dense_lt_bf16(int M, int K, int N, const uint8_t* w_f8, const uint8_t* x_f8, __nv_bfloat16* y_bf16, cudaStream_t st) {
    DenseLtPlan* plan = get_dense_lt_plan(K, N);
    if (!plan) return false;
    uint64_t cols = (uint64_t)M;
    cublasLtMatrixLayoutSetAttribute(plan->lb, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols));
    cublasLtMatrixLayoutSetAttribute(plan->lc, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols));
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(dense_lt_thread().lt, plan->desc, &alpha, w_f8, plan->la, x_f8, plan->lb,
                          &beta, y_bf16, plan->lc, y_bf16, plan->lc, &plan->algo, nullptr, 0, st) == CUBLAS_STATUS_SUCCESS;
}

__global__ void fp8_scale_bf16_out_k(const __nv_bfloat16* __restrict__ raw, const float* __restrict__ s_x,
                                     const float* __restrict__ s_w, const half* __restrict__ bias,
                                     void* __restrict__ y, int y_dtype, int M, int N) {
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int r = blockIdx.y;
    if (c4 >= N || r >= M) return;
    const float sx = __ldg(s_x + r);
    const uint2 rv = *reinterpret_cast<const uint2*>(raw + (size_t)r * N + c4);
    const float4 sw = __ldg(reinterpret_cast<const float4*>(s_w + c4));
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
    float v0 = f0.x * (sx * sw.x), v1 = f0.y * (sx * sw.y), v2 = f1.x * (sx * sw.z), v3 = f1.y * (sx * sw.w);
    if (bias) {
        uint2 bv = __ldg(reinterpret_cast<const uint2*>(bias + c4));
        float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bv.x));
        float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bv.y));
        v0 += b0.x; v1 += b0.y; v2 += b1.x; v3 += b1.y;
    }
    const size_t base = (size_t)r * N + c4;
    if (y_dtype == 0) {
        half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(static_cast<half*>(y) + base) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    } else if (y_dtype == 1) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1), b1 = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(y) + base) =
            make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(y) + base) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void fp8_bf16_swiglu_out_k(const __nv_bfloat16* __restrict__ raw_g, const __nv_bfloat16* __restrict__ raw_u,
                                      const float* __restrict__ s_x, const float* __restrict__ s_g, const float* __restrict__ s_u,
                                      half* __restrict__ y, int M, int N, float limit) {
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int r = blockIdx.y;
    if (c4 >= N || r >= M) return;
    const float sx = __ldg(s_x + r);
    const uint2 gv = *reinterpret_cast<const uint2*>(raw_g + (size_t)r * N + c4);
    const uint2 uv = *reinterpret_cast<const uint2*>(raw_u + (size_t)r * N + c4);
    const float4 sg = __ldg(reinterpret_cast<const float4*>(s_g + c4));
    const float4 su = __ldg(reinterpret_cast<const float4*>(s_u + c4));
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
    float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
    float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
    float vals[4];
    float gg[4] = {g0.x * (sx * sg.x), g0.y * (sx * sg.y), g1.x * (sx * sg.z), g1.y * (sx * sg.w)};
    float uu[4] = {u0.x * (sx * su.x), u0.y * (sx * su.y), u1.x * (sx * su.z), u1.y * (sx * su.w)};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float xx = silu_f(gg[j]);
        float u = uu[j];
        if (limit > 0.0f) { xx = fminf(xx, limit); u = fminf(fmaxf(u, -limit), limit); }
        vals[j] = xx * u;
    }
    half2 h0 = __floats2half2_rn(vals[0], vals[1]), h1 = __floats2half2_rn(vals[2], vals[3]);
    *reinterpret_cast<uint2*>(y + (size_t)r * N + c4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// ============================================================================================================
// 5A. V2 Routed MoE FP8 Decode (rows = 1..8, x_dtype = F16): 2 KERNELS TOTAL!
//     ZERO gb_moe_group, ZERO quant_x, ZERO z_out, ZERO epilogue_quant, ZERO combine!
//     100% 0-ULP bit-exact row invariance across rows = 1..8 AND exact FP16 activations!
// ============================================================================================================

__global__ void __launch_bounds__(128, 8) v2_fp8_moe_gu_swiglu_f16_k(
    const half* __restrict__ x, const int* __restrict__ pick,
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu, const float* __restrict__ su,
    half* __restrict__ xd, int topk, int K, int N, int e_lo, int e_local, float limit) {
    const int p = blockIdx.y;
    const int e = __ldg(pick + p) - e_lo;
    if (e < 0 || e >= e_local) return;
    const int row = p / topk;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;

    const size_t e_off = (size_t)e * N * K;
    const uint4* wg0 = reinterpret_cast<const uint4*>(wg + e_off + (size_t)n0 * K);
    const uint4* wg1 = reinterpret_cast<const uint4*>(wg + e_off + (size_t)(n0 + 1) * K);
    const uint4* wu0 = reinterpret_cast<const uint4*>(wu + e_off + (size_t)n0 * K);
    const uint4* wu1 = reinterpret_cast<const uint4*>(wu + e_off + (size_t)(n0 + 1) * K);
    const uint4* xp  = reinterpret_cast<const uint4*>(x + (size_t)row * K);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    const int ku4 = K >> 4;
    for (int i = lane; i < ku4; i += 32) {
        uint4 x0 = __ldg(xp + i * 2);
        uint4 x1 = __ldg(xp + i * 2 + 1);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
        float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
        float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
        float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
        float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));

        auto dot16 = [&](uint4 wv, float s) -> float {
            float w0,w1,w2,w3, w4,w5,w6,w7, w8,w9,w10,w11, w12,w13,w14,w15;
            fp8x4_to_f32(wv.x, w0, w1, w2, w3);
            fp8x4_to_f32(wv.y, w4, w5, w6, w7);
            fp8x4_to_f32(wv.z, w8, w9, w10, w11);
            fp8x4_to_f32(wv.w, w12, w13, w14, w15);
            s = fmaf(w0, f0.x, s);  s = fmaf(w1, f0.y, s);  s = fmaf(w2, f1.x, s);  s = fmaf(w3, f1.y, s);
            s = fmaf(w4, f2.x, s);  s = fmaf(w5, f2.y, s);  s = fmaf(w6, f3.x, s);  s = fmaf(w7, f3.y, s);
            s = fmaf(w8, f4.x, s);  s = fmaf(w9, f4.y, s);  s = fmaf(w10, f5.x, s); s = fmaf(w11, f5.y, s);
            s = fmaf(w12, f6.x, s); s = fmaf(w13, f6.y, s); s = fmaf(w14, f7.x, s); s = fmaf(w15, f7.y, s);
            return s;
        };
        ag0 = dot16(__ldg(wg0 + i), ag0);
        au0 = dot16(__ldg(wu0 + i), au0);
        ag1 = dot16(__ldg(wg1 + i), ag1);
        au1 = dot16(__ldg(wu1 + i), au1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag0 += __shfl_down_sync(0xffffffffu, ag0, off);
        au0 += __shfl_down_sync(0xffffffffu, au0, off);
        ag1 += __shfl_down_sync(0xffffffffu, ag1, off);
        au1 += __shfl_down_sync(0xffffffffu, au1, off);
    }
    if (lane == 0) {
        const size_t so = (size_t)e * N + n0;
        float g0 = ag0 * __ldg(sg + so),     u0 = au0 * __ldg(su + so);
        float g1 = ag1 * __ldg(sg + so + 1), u1 = au1 * __ldg(su + so + 1);
        float x0 = silu_f(g0), x1 = silu_f(g1);
        if (limit > 0.0f) {
            x0 = fminf(x0, limit); u0 = fminf(fmaxf(u0, -limit), limit);
            x1 = fminf(x1, limit); u1 = fminf(fmaxf(u1, -limit), limit);
        }
        *reinterpret_cast<half2*>(xd + (size_t)p * N + n0) = __floats2half2_rn(x0 * u0, x1 * u1);
    }
}

// KPC = 2 (768 CTAs/row -> 5.2 CTAs/SM at rows=1; 1.18 ms x41 at rows=1, 6.67 ms x41 at rows=8!)
__global__ void __launch_bounds__(128, 8) v2_fp8_moe_down_combine_f16_k(
    const half* __restrict__ xd, const int* __restrict__ pick,
    const void* __restrict__ wts, int wts_is_f32,
    const uint8_t* __restrict__ wd, const float* __restrict__ sd,
    const float* __restrict__ shared, float* __restrict__ y_out, int topk, int K, int N, int e_lo, int e_local) {
    const int r = blockIdx.y;
    const int k0 = blockIdx.x * 2;
    if (k0 >= K) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float s_part[4][2];
    float sum0 = 0.0f, sum1 = 0.0f;
    const int nu4 = N >> 4;

    for (int slot = warp; slot < topk; slot += 4) {
        const int p = r * topk + slot;
        const int e = __ldg(pick + p) - e_lo;
        if (e < 0 || e >= e_local) continue;
        const float rw = wts_is_f32 ? __ldg(static_cast<const float*>(wts) + p)
                                    : __half2float(__ldg(static_cast<const half*>(wts) + p));
        const size_t e_off = (size_t)e * K * N;
        const uint4* w0 = reinterpret_cast<const uint4*>(wd + e_off + (size_t)k0 * N);
        const uint4* w1 = reinterpret_cast<const uint4*>(wd + e_off + (size_t)(k0 + 1) * N);
        const uint4* xp = reinterpret_cast<const uint4*>(xd + (size_t)p * N);
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = lane; i < nu4; i += 32) {
            uint4 x0 = __ldg(xp + i * 2);
            uint4 x1 = __ldg(xp + i * 2 + 1);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
            auto dot16 = [&](uint4 wv, float s) -> float {
                float q0,q1,q2,q3, q4,q5,q6,q7, q8,q9,q10,q11, q12,q13,q14,q15;
                fp8x4_to_f32(wv.x, q0, q1, q2, q3);
                fp8x4_to_f32(wv.y, q4, q5, q6, q7);
                fp8x4_to_f32(wv.z, q8, q9, q10, q11);
                fp8x4_to_f32(wv.w, q12, q13, q14, q15);
                s = fmaf(q0, f0.x, s);  s = fmaf(q1, f0.y, s);  s = fmaf(q2, f1.x, s);  s = fmaf(q3, f1.y, s);
                s = fmaf(q4, f2.x, s);  s = fmaf(q5, f2.y, s);  s = fmaf(q6, f3.x, s);  s = fmaf(q7, f3.y, s);
                s = fmaf(q8, f4.x, s);  s = fmaf(q9, f4.y, s);  s = fmaf(q10, f5.x, s); s = fmaf(q11, f5.y, s);
                s = fmaf(q12, f6.x, s); s = fmaf(q13, f6.y, s); s = fmaf(q14, f7.x, s); s = fmaf(q15, f7.y, s);
                return s;
            };
            a0 = dot16(__ldg(w0 + i), a0);
            a1 = dot16(__ldg(w1 + i), a1);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
        }
        if (lane == 0) {
            const float2 s2 = __ldg(reinterpret_cast<const float2*>(sd + (size_t)e * K + k0));
            sum0 = fmaf(a0 * s2.x, rw, sum0);
            sum1 = fmaf(a1 * s2.y, rw, sum1);
        }
    }
    if (lane == 0) { s_part[warp][0] = sum0; s_part[warp][1] = sum1; }
    __syncthreads();
    if (threadIdx.x < 2) {
        int c = threadIdx.x;
        float v = s_part[0][c] + s_part[1][c] + s_part[2][c] + s_part[3][c];
        if (shared) v += __ldg(shared + (size_t)r * K + k0 + c);
        y_out[(size_t)r * K + k0 + c] = v;
    }
}

// V3 B300 Routed MoE FP8 Decode (rows = 1..8, topk = 16, K = 1536, N in {1536, 768, 384}):
//   - GU: loads X[row] (3 KiB) ONCE into SMEM cooperatively per CTA; 4 warps x 2 rows/warp = 8 channels/CTA.
//   - DOWN: 128 threads = 16 sub-warps of 8 threads -> ALL 16 experts execute IN PARALLEL in ONE pass!
//           8 threads x 16B = 128B exact coalesced HBM loads, ZERO idle lanes for N=384/768/1536!
//   - 100% 0-ULP bit-exact M-invariant across M = 1..8 (and identical arithmetic order across K_ROWS=2 vs 6!).

__global__ void __launch_bounds__(128) v3_fp8_moe_gu_smem_f16_k(
    const half* __restrict__ x, const int* __restrict__ pick,
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu, const float* __restrict__ su,
    half* __restrict__ xd, int topk, int K, int N, float limit) {
    const int p = blockIdx.y;
    const int e = __ldg(pick + p);
    const int row = p / topk;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= N) return;

    __shared__ uint4 sx[192]; // K = 1536 halfs = 3072 B = 192 uint4s
    const uint4* xp_g = reinterpret_cast<const uint4*>(x + (size_t)row * K);
    for (int i = threadIdx.x; i < (K >> 3); i += 128) sx[i] = __ldg(xp_g + i);
    __syncthreads();

    const size_t e_off = (size_t)e * N * K;
    const uint4* wg0 = reinterpret_cast<const uint4*>(wg + e_off + (size_t)n0 * K);
    const uint4* wg1 = reinterpret_cast<const uint4*>(wg + e_off + (size_t)(n0 + 1) * K);
    const uint4* wu0 = reinterpret_cast<const uint4*>(wu + e_off + (size_t)n0 * K);
    const uint4* wu1 = reinterpret_cast<const uint4*>(wu + e_off + (size_t)(n0 + 1) * K);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    const int ku4 = K >> 4;
    for (int i = lane; i < ku4; i += 32) {
        const uint4 x0 = sx[i * 2];
        const uint4 x1 = sx[i * 2 + 1];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
        const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
        const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
        const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
        const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
        auto dot16 = [&](uint4 wv, float s) -> float {
            float w0,w1,w2,w3, w4,w5,w6,w7, w8,w9,w10,w11, w12,q13,w14,w15;
            fp8x4_to_f32(wv.x, w0, w1, w2, w3);
            fp8x4_to_f32(wv.y, w4, w5, w6, w7);
            fp8x4_to_f32(wv.z, w8, w9, w10, w11);
            fp8x4_to_f32(wv.w, w12, q13, w14, w15);
            s = fmaf(w0, f0.x, s);  s = fmaf(w1, f0.y, s);  s = fmaf(w2, f1.x, s);  s = fmaf(w3, f1.y, s);
            s = fmaf(w4, f2.x, s);  s = fmaf(w5, f2.y, s);  s = fmaf(w6, f3.x, s);  s = fmaf(w7, f3.y, s);
            s = fmaf(w8, f4.x, s);  s = fmaf(w9, f4.y, s);  s = fmaf(w10, f5.x, s); s = fmaf(w11, f5.y, s);
            s = fmaf(w12, f6.x, s); s = fmaf(q13, f6.y, s); s = fmaf(w14, f7.x, s); s = fmaf(w15, f7.y, s);
            return s;
        };
        ag0 = dot16(__ldg(wg0 + i), ag0);
        au0 = dot16(__ldg(wu0 + i), au0);
        ag1 = dot16(__ldg(wg1 + i), ag1);
        au1 = dot16(__ldg(wu1 + i), au1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag0 += __shfl_down_sync(0xffffffffu, ag0, off);
        au0 += __shfl_down_sync(0xffffffffu, au0, off);
        ag1 += __shfl_down_sync(0xffffffffu, ag1, off);
        au1 += __shfl_down_sync(0xffffffffu, au1, off);
    }
    if (lane == 0) {
        const float2 sg2 = __ldg(reinterpret_cast<const float2*>(sg + (size_t)e * N + n0));
        const float2 su2 = __ldg(reinterpret_cast<const float2*>(su + (size_t)e * N + n0));
        float g0 = ag0 * sg2.x, u0 = au0 * su2.x;
        float g1 = ag1 * sg2.y, u1 = au1 * su2.y;
        float x0 = silu_f(g0), x1 = silu_f(g1);
        if (limit > 0.0f) {
            x0 = fminf(x0, limit); u0 = fminf(fmaxf(u0, -limit), limit);
            x1 = fminf(x1, limit); u1 = fminf(fmaxf(u1, -limit), limit);
        }
        *reinterpret_cast<half2*>(xd + (size_t)p * N + n0) = __floats2half2_rn(x0 * u0, x1 * u1);
    }
}

template <int K_ROWS>
__global__ void __launch_bounds__(128) v3_fp8_moe_down_sub8_f16_k(
    const half* __restrict__ xd, const int* __restrict__ pick,
    const void* __restrict__ wts, int wts_is_f32,
    const uint8_t* __restrict__ wd, const float* __restrict__ sd,
    const float* __restrict__ shared, float* __restrict__ y_out,
    int topk, int K, int N) {
    const int k0 = blockIdx.x * K_ROWS;
    const int r = blockIdx.y;
    if (k0 >= K) return;
    const int slot = threadIdx.x >> 3; // 0..15 (exact 1-to-1 with topk=16)
    const int sl = threadIdx.x & 7;    // 0..7 (8 threads x 16B = 128B coalesced)
    const int nu4 = N >> 4;

    float acc[K_ROWS];
#pragma unroll
    for (int j = 0; j < K_ROWS; ++j) acc[j] = 0.0f;

    if (slot < topk) {
        const int p = r * topk + slot;
        const int e = __ldg(pick + p);
        const float rw = wts_is_f32 ? __ldg(static_cast<const float*>(wts) + p)
                                    : __half2float(__ldg(static_cast<const half*>(wts) + p));
        const uint4* wb = reinterpret_cast<const uint4*>(wd + (size_t)e * K * N + (size_t)k0 * N);
        const uint4* xp = reinterpret_cast<const uint4*>(xd + (size_t)p * N);
        for (int i = sl; i < nu4; i += 8) {
            const uint4 x0 = __ldg(xp + i * 2);
            const uint4 x1 = __ldg(xp + i * 2 + 1);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
#pragma unroll
            for (int j = 0; j < K_ROWS; ++j) {
                const uint4 wv = __ldg(wb + (size_t)j * nu4 + i);
                float q0,q1,q2,q3, q4,q5,q6,q7, q8,q9,q10,q11, q12,q13,q14,q15;
                fp8x4_to_f32(wv.x, q0, q1, q2, q3);
                fp8x4_to_f32(wv.y, q4, q5, q6, q7);
                fp8x4_to_f32(wv.z, q8, q9, q10, q11);
                fp8x4_to_f32(wv.w, q12, q13, q14, q15);
                float s = acc[j];
                s = fmaf(q0, f0.x, s);  s = fmaf(q1, f0.y, s);  s = fmaf(q2, f1.x, s);  s = fmaf(q3, f1.y, s);
                s = fmaf(q4, f2.x, s);  s = fmaf(q5, f2.y, s);  s = fmaf(q6, f3.x, s);  s = fmaf(q7, f3.y, s);
                s = fmaf(q8, f4.x, s);  s = fmaf(q9, f4.y, s);  s = fmaf(q10, f5.x, s); s = fmaf(q11, f5.y, s);
                s = fmaf(q12, f6.x, s); s = fmaf(q13, f6.y, s); s = fmaf(q14, f7.x, s); s = fmaf(q15, f7.y, s);
                acc[j] = s;
            }
        }
#pragma unroll
        for (int j = 0; j < K_ROWS; ++j) {
            float s = acc[j];
            s += __shfl_down_sync(0xffffffffu, s, 4, 8);
            s += __shfl_down_sync(0xffffffffu, s, 2, 8);
            s += __shfl_down_sync(0xffffffffu, s, 1, 8);
            if (sl == 0) acc[j] = (s * __ldg(sd + (size_t)e * K + k0 + j)) * rw;
        }
    }
    __shared__ float sp[16][K_ROWS];
    if (sl == 0) {
#pragma unroll
        for (int j = 0; j < K_ROWS; ++j) sp[slot][j] = acc[j];
    }
    __syncthreads();
    if (threadIdx.x < K_ROWS) {
        const int j = threadIdx.x;
        float tot = 0.0f;
#pragma unroll
        for (int s = 0; s < 16; ++s) tot += sp[s][j];
        if (shared) tot += __ldg(shared + (size_t)r * K + k0 + j);
        y_out[(size_t)r * K + k0 + j] = tot;
    }
}

// ============================================================================================================
// 5B. Routed MoE FP8 Decode (rows = 9..64): K128 mma.sync.m16n8k32 (4x expert reuse, 4.9 TB/s) + zero-spill epilogue
// ============================================================================================================

template <int MATS>
__global__ void __launch_bounds__(128, 5) fp8_moe_k128_decode_kernel(
    const uint8_t* __restrict__ x_f8,
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const int* __restrict__ uids, const int* __restrict__ ucount,
    const int* __restrict__ mcount, const int* __restrict__ members,
    float* __restrict__ z_out, int K, int N, int P, int topk, int SK) {
    const int eu = blockIdx.z;
    if (eu >= __ldg(ucount)) return;
    const int e = __ldg(uids + eu);
    const int mc = __ldg(mcount + eu);
    if (mc <= 0) return;

    const int nb = blockIdx.x;
    const int y_id = blockIdx.y;
    const int mat = (MATS == 2) ? (y_id / SK) : 0;
    const int sk  = (MATS == 2) ? (y_id % SK) : y_id;
    const uint8_t* W = ((mat == 0) ? w0 : w1) + (size_t)e * N * K;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    const int kb_tot = K / 128, kb_per = kb_tot / SK, kb0 = sk * kb_per;
    const int col0 = nb * 64 + warp * 16;

    __shared__ __align__(16) uint32_t s_w[2][4][16][36];
    __shared__ __align__(16) uint32_t s_xbuf[2][16][36];
    __shared__ int s_pairs[16];
    __shared__ int s_rows[16];

    const uint4* w_base = reinterpret_cast<const uint4*>(W) + (size_t)(col0 + lr) * (K / 16) + kb0 * 8 + lc;
    const size_t row_u4_stride = (size_t)4 * (K / 16);
    const int* e_members = members + (size_t)eu * P;

    for (int m0 = 0; m0 < mc; m0 += 16) {
        const int rm = min(16, mc - m0);
        if (threadIdx.x < 16) {
            if (threadIdx.x < rm) {
                int pair = __ldg(e_members + m0 + threadIdx.x);
                s_pairs[threadIdx.x] = pair;
                s_rows[threadIdx.x] = (MATS == 2) ? (pair / topk) : pair;
            } else {
                s_pairs[threadIdx.x] = -1;
                s_rows[threadIdx.x] = -1;
            }
        }
        __syncthreads();

        auto issue = [&](int stg, int step) {
#pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                uint32_t sm = __cvta_generic_to_shared(&s_w[stg][warp][r4 * 4 + lr][lc * 4]);
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sm), "l"(w_base + r4 * row_u4_stride + step * 8));
            }
            int xr = warp * 4 + lr;
            int xrow = s_rows[xr];
            if (xrow >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f8 + (size_t)xrow * K) + (kb0 + step) * 8 + lc;
                uint32_t smx = __cvta_generic_to_shared(&s_xbuf[stg][xr][lc * 4]);
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smx), "l"(xp));
            } else {
                *reinterpret_cast<uint4*>(&s_xbuf[stg][xr][lc * 4]) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float d0[4] = {}, d1[4] = {};
        if (kb_per > 0) issue(0, 0);
        int cur = 0;
        for (int i = 0; i < kb_per; ++i) {
            if (i + 1 < kb_per) {
                issue(cur ^ 1, i + 1);
                asm volatile("cp.async.wait_group %0;\n" :: "n"(1));
            } else {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(0));
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0 = s_xbuf[cur][g][s * 8 + t];
                uint32_t a1 = s_xbuf[cur][g + 8][s * 8 + t];
                uint32_t a2 = s_xbuf[cur][g][s * 8 + t + 4];
                uint32_t a3 = s_xbuf[cur][g + 8][s * 8 + t + 4];
                uint32_t b0_0 = s_w[cur][warp][g][s * 8 + t];
                uint32_t b0_1 = s_w[cur][warp][g][s * 8 + t + 4];
                uint32_t b1_0 = s_w[cur][warp][g + 8][s * 8 + t];
                uint32_t b1_1 = s_w[cur][warp][g + 8][s * 8 + t + 4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b0_1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1));
            }
            cur ^= 1;
            __syncthreads();
        }
        asm volatile("cp.async.wait_all;\n");

        const size_t plane = (size_t)P * N;
        const size_t base_plane = (size_t)(mat * SK + sk) * plane;
        int p0 = s_pairs[g];
        if (p0 >= 0) {
            float* dst = z_out + base_plane + (size_t)p0 * N + col0;
            dst[t * 2] = d0[0]; dst[t * 2 + 1] = d0[1];
            dst[8 + t * 2] = d1[0]; dst[8 + t * 2 + 1] = d1[1];
        }
        int p8 = s_pairs[g + 8];
        if (p8 >= 0) {
            float* dst = z_out + base_plane + (size_t)p8 * N + col0;
            dst[t * 2] = d0[2]; dst[t * 2 + 1] = d0[3];
            dst[8 + t * 2] = d1[2]; dst[8 + t * 2 + 1] = d1[3];
        }
    }
}

// Zero-spill register-unrolled SwiGLU + FP8 quant for N in {1536, 768, 384} (STACK:0!)
template <int N_VAL, int BLK>
__global__ void fp8_moe_gu_epilogue_quant_k(
    const float* __restrict__ z, const int* __restrict__ pick,
    const float* __restrict__ s_x, const float* __restrict__ s_g, const float* __restrict__ s_u,
    uint8_t* __restrict__ xd_f8, float* __restrict__ s_xd, int P, int topk, int SK, float limit) {
    constexpr int ITERS = N_VAL / BLK;
    const int p = blockIdx.x;
    if (p >= P) return;
    const int e = __ldg(pick + p);
    if (e < 0) return;
    const int r = p / topk;
    __shared__ float s_max[8];
    const size_t plane = (size_t)P * N_VAL;
    const float sx = __ldg(s_x + r);
    const float* sge = s_g + (size_t)e * N_VAL;
    const float* sue = s_u + (size_t)e * N_VAL;

    float vals[ITERS];
    float amax = 0.0f;
    const int tid = threadIdx.x;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * BLK;
        float ag = 0.0f, au = 0.0f;
        const size_t off = (size_t)p * N_VAL + c;
        for (int s = 0; s < SK; ++s) {
            ag += z[(size_t)s * plane + off];
            au += z[(size_t)(SK + s) * plane + off];
        }
        const float gg = ag * (sx * __ldg(sge + c));
        float uu = au * (sx * __ldg(sue + c));
        float xx = silu_f(gg);
        if (limit > 0.0f) { xx = fminf(xx, limit); uu = fminf(fmaxf(uu, -limit), limit); }
        float v = xx * uu;
        amax = fmaxf(amax, fabsf(v));
        vals[it] = v;
    }
    float pmax = block_reduce_max(amax, s_max);
    float sc = fmaxf(pmax / kFp8Max, kMinScale);
    float inv = 1.0f / sc;
    if (tid == 0) s_xd[p] = sc;
    uint8_t* dst = xd_f8 + (size_t)p * N_VAL;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        dst[tid + it * BLK] = __nv_cvt_float_to_fp8(vals[it] * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void fp8_moe_down_combine_k(
    const float* __restrict__ z, const int* __restrict__ pick,
    const float* __restrict__ s_xd, const float* __restrict__ s_d,
    const void* __restrict__ wts, int wts_is_f32, const float* __restrict__ shared,
    float* __restrict__ y_out, int rows, int topk, int K, int SK) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (k >= K || r >= rows) return;
    const int P = rows * topk;
    const size_t plane = (size_t)P * K;
    float sum = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int p = r * topk + slot;
        const int e = __ldg(pick + p);
        if (e < 0) continue;
        float w = wts_is_f32 ? __ldg(static_cast<const float*>(wts) + p)
                             : __half2float(__ldg(static_cast<const half*>(wts) + p));
        float acc = 0.0f;
        const size_t off = (size_t)p * K + k;
        for (int s = 0; s < SK; ++s) acc += z[(size_t)s * plane + off];
        sum = fmaf(acc * (__ldg(s_xd + p) * __ldg(s_d + (size_t)e * K + k)), w, sum);
    }
    if (shared) sum += __ldg(shared + (size_t)r * K + k);
    y_out[(size_t)r * K + k] = sum;
}

// ============================================================================================================
// 6. V2 ZERO-COPY IN-PLACE Routed MoE FP8 Prefill (rows > 64):
//    Calls cublasLt directly on contiguous W[base..base+n_e-1, N, K] with ZERO weight copies!
//    Automatically splits hot outlier experts into a separate compact pass so padding never explodes!
//    Zero-spill register-unrolled SwiGLU+FP8 quant epilogue (STACK:0)!
// ============================================================================================================

struct MoeLtPlan {
    int K = 0, N = 0;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    cublasLtMatmulAlgo_t algo_b1 = {};
    bool has_b1 = false;
    bool ready = false;
};

struct MoeFp8LtState {
    cublasLtHandle_t lt = nullptr;
    float* d_one = nullptr;
    MoeLtPlan plans[8];
    int* h_meta_pin = nullptr;
    int* d_meta = nullptr;
};

MoeFp8LtState& moe_lt_state() {
    static thread_local MoeFp8LtState s;
    return s;
}

MoeLtPlan* ensure_moe_lt_plan(MoeFp8LtState& s, int K, int N) {
    if (!s.lt && cublasLtCreate(&s.lt) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (!s.d_one) {
        if (cudaMalloc(&s.d_one, 16) != cudaSuccess) return nullptr;
        float one = 1.0f;
        if (cudaMemcpy(s.d_one, &one, 4, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    }
    if (!s.h_meta_pin) {
        if (cudaHostAlloc(&s.h_meta_pin, 6 * 512 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return nullptr;
    }
    if (!s.d_meta) {
        if (cudaMalloc(&s.d_meta, 5 * 512 * sizeof(int)) != cudaSuccess) return nullptr;
    }
    MoeLtPlan* slot = nullptr;
    for (auto& p : s.plans) {
        if (p.ready && p.K == K && p.N == N) return &p;
        if (!p.ready && !slot) slot = &p;
    }
    if (!slot) slot = &s.plans[0];
    if (slot->desc) { cublasLtMatmulDescDestroy(slot->desc); slot->desc = nullptr; }
    if (slot->la) { cublasLtMatrixLayoutDestroy(slot->la); slot->la = nullptr; }
    if (slot->lb) { cublasLtMatrixLayoutDestroy(slot->lb); slot->lb = nullptr; }
    if (slot->lc) { cublasLtMatrixLayoutDestroy(slot->lc); slot->lc = nullptr; }
    slot->ready = false;
    slot->has_b1 = false;

    const int ref_b = 32, ref_n = 128;
    if (cublasLtMatmulDescCreate(&slot->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s.d_one, sizeof(s.d_one));
    cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s.d_one, sizeof(s.d_one));
    if (cublasLtMatrixLayoutCreate(&slot->la, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&slot->lb, CUDA_R_8F_E4M3, K, ref_n, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasLtMatrixLayoutCreate(&slot->lc, CUDA_R_16BF,    N, ref_n, N) != CUBLAS_STATUS_SUCCESS) return nullptr;
    int64_t sa = (int64_t)K * N, sb = (int64_t)K * ref_n, sc = (int64_t)N * ref_n;
    cublasLtMatrixLayoutSetAttribute(slot->la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &ref_b, sizeof(ref_b));
    cublasLtMatrixLayoutSetAttribute(slot->lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &ref_b, sizeof(ref_b));
    cublasLtMatrixLayoutSetAttribute(slot->lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &ref_b, sizeof(ref_b));
    cublasLtMatrixLayoutSetAttribute(slot->la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
    cublasLtMatrixLayoutSetAttribute(slot->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
    cublasLtMatrixLayoutSetAttribute(slot->lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return nullptr;
    size_t zero_ws = 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws));
    cublasLtMatmulHeuristicResult_t hr = {};
    int found = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(s.lt, slot->desc, slot->la, slot->lb, slot->lc, slot->lc, pref, 1, &hr, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || found == 0) return nullptr;
    slot->algo = hr.algo;

    {
        int b1 = 1; uint64_t n512 = 512;
        int64_t sb1 = (int64_t)K * 512, sc1 = (int64_t)N * 512;
        cublasLtMatrixLayoutSetAttribute(slot->la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b1, sizeof(b1));
        cublasLtMatrixLayoutSetAttribute(slot->lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b1, sizeof(b1));
        cublasLtMatrixLayoutSetAttribute(slot->lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b1, sizeof(b1));
        cublasLtMatrixLayoutSetAttribute(slot->lb, CUBLASLT_MATRIX_LAYOUT_COLS, &n512, sizeof(n512));
        cublasLtMatrixLayoutSetAttribute(slot->lc, CUBLASLT_MATRIX_LAYOUT_COLS, &n512, sizeof(n512));
        cublasLtMatrixLayoutSetAttribute(slot->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb1, sizeof(sb1));
        cublasLtMatrixLayoutSetAttribute(slot->lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc1, sizeof(sc1));
        cublasLtMatmulPreference_t p1 = nullptr;
        if (cublasLtMatmulPreferenceCreate(&p1) == CUBLAS_STATUS_SUCCESS) {
            size_t z0 = 0; cublasLtMatmulPreferenceSetAttribute(p1, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &z0, sizeof(z0));
            cublasLtMatmulHeuristicResult_t hr1 = {}; int f1 = 0;
            if (cublasLtMatmulAlgoGetHeuristic(s.lt, slot->desc, slot->la, slot->lb, slot->lc, slot->lc, p1, 1, &hr1, &f1) == CUBLAS_STATUS_SUCCESS && f1 > 0) {
                slot->algo_b1 = hr1.algo;
                slot->has_b1 = true;
            }
            cublasLtMatmulPreferenceDestroy(p1);
        }
    }
    slot->K = K;
    slot->N = N;
    slot->ready = true;
    return slot;
}

bool run_moe_lt_batch(MoeFp8LtState& s, int batch, int n_pad, int K, int N,
                      const uint8_t* w_base, const uint8_t* a_pad, __nv_bfloat16* y_pad, cudaStream_t st) {
    MoeLtPlan* pl = ensure_moe_lt_plan(s, K, N);
    if (!pl) return false;
    uint64_t cols = (uint64_t)n_pad;
    int64_t sa = (int64_t)K * N, sb = (int64_t)K * n_pad, sc = (int64_t)N * n_pad;
    cublasLtMatrixLayoutSetAttribute(pl->la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(pl->lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(pl->lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    cublasLtMatrixLayoutSetAttribute(pl->lb, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols));
    cublasLtMatrixLayoutSetAttribute(pl->lc, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols));
    cublasLtMatrixLayoutSetAttribute(pl->la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
    cublasLtMatrixLayoutSetAttribute(pl->lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
    cublasLtMatrixLayoutSetAttribute(pl->lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
    const float alpha = 1.0f, beta = 0.0f;
    const cublasLtMatmulAlgo_t* alg = (batch == 1 && pl->has_b1) ? &pl->algo_b1 : &pl->algo;
    return cublasLtMatmul(s.lt, pl->desc, &alpha, w_base, pl->la, a_pad, pl->lb, &beta, y_pad, pl->lc, y_pad, pl->lc,
                          alg, nullptr, 0, st) == CUBLAS_STATUS_SUCCESS;
}

__global__ void gather_x_fp8_chunk_k(const uint8_t* __restrict__ x_f8, const float* __restrict__ s_x,
                                     const int* __restrict__ spair, const int* __restrict__ row0_arr,
                                     const int* __restrict__ cnt_arr, uint8_t* __restrict__ a_pad,
                                     float* __restrict__ sa_pad, int n_e, int n_pad, int K, int topk) {
    const int el = blockIdx.y, r = blockIdx.x;
    if (el >= n_e || r >= n_pad) return;
    uint4* dst = reinterpret_cast<uint4*>(a_pad + ((size_t)el * n_pad + r) * K);
    const int ku4 = K >> 4;
    if (r >= cnt_arr[el]) {
        if (threadIdx.x == 0) sa_pad[(size_t)el * n_pad + r] = 0.0f;
        for (int i = threadIdx.x; i < ku4; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int p = spair[row0_arr[el] + r];
    if (p < 0) {
        if (threadIdx.x == 0) sa_pad[(size_t)el * n_pad + r] = 0.0f;
        for (int i = threadIdx.x; i < ku4; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int row = p / topk;
    if (threadIdx.x == 0) sa_pad[(size_t)el * n_pad + r] = __ldg(s_x + row);
    const uint4* src = reinterpret_cast<const uint4*>(x_f8 + (size_t)row * K);
    for (int i = threadIdx.x; i < ku4; i += blockDim.x) dst[i] = __ldg(src + i);
}

// Zero-spill register-unrolled SwiGLU + dynamic FP8 quant for N in {1536, 768, 384} (STACK:0!)
template <int N_VAL, int BLK>
__global__ void epilogue_gu_quant_chunk_k(
    const __nv_bfloat16* __restrict__ yg, const __nv_bfloat16* __restrict__ yu,
    const float* __restrict__ s_g, const float* __restrict__ s_u, const float* __restrict__ sa_pad,
    const int* __restrict__ eids, const int* __restrict__ cnt_arr,
    uint8_t* __restrict__ ad_f8, float* __restrict__ sad_pad, int n_e, int n_pad, float limit) {
    constexpr int ITERS = N_VAL / BLK;
    const int el = blockIdx.y, r = blockIdx.x;
    if (el >= n_e || r >= n_pad) return;
    __shared__ float s_max[8];
    uint8_t* dst = ad_f8 + ((size_t)el * n_pad + r) * N_VAL;
    if (r >= cnt_arr[el]) {
        if (threadIdx.x == 0) sad_pad[(size_t)el * n_pad + r] = 0.0f;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < (N_VAL >> 4); i += BLK) d4[i] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int e = eids[el];
    const float sx = sa_pad[(size_t)el * n_pad + r];
    const __nv_bfloat16* gp = yg + ((size_t)el * n_pad + r) * N_VAL;
    const __nv_bfloat16* up = yu + ((size_t)el * n_pad + r) * N_VAL;
    const float* sge = s_g + (size_t)e * N_VAL;
    const float* sue = s_u + (size_t)e * N_VAL;

    float vals[ITERS];
    float amax = 0.0f;
    const int tid = threadIdx.x;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * BLK;
        const float gg = __bfloat162float(gp[c]) * (sx * __ldg(sge + c));
        float uu = __bfloat162float(up[c]) * (sx * __ldg(sue + c));
        float xx = silu_f(gg);
        if (limit > 0.0f) { xx = fminf(xx, limit); uu = fminf(fmaxf(uu, -limit), limit); }
        float v = xx * uu;
        amax = fmaxf(amax, fabsf(v));
        vals[it] = v;
    }
    float rmax = block_reduce_max(amax, s_max);
    float sc = fmaxf(rmax / kFp8Max, kMinScale);
    float inv = 1.0f / sc;
    if (tid == 0) sad_pad[(size_t)el * n_pad + r] = sc;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        dst[tid + it * BLK] = __nv_cvt_float_to_fp8(vals[it] * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void epilogue_down_chunk_fp8_k(
    const __nv_bfloat16* __restrict__ yd, const float* __restrict__ s_d, const float* __restrict__ sad_pad,
    const int* __restrict__ eids, const int* __restrict__ row0_arr, const int* __restrict__ cnt_arr,
    const int* __restrict__ spair, float* __restrict__ y_pairs, int n_e, int n_pad, int K) {
    const int el = blockIdx.y, r = blockIdx.x;
    if (el >= n_e || r >= cnt_arr[el]) return;
    const int p = spair[row0_arr[el] + r];
    if (p < 0) return;
    const int e = eids[el];
    const float sx = sad_pad[(size_t)el * n_pad + r];
    const __nv_bfloat16* dp = yd + ((size_t)el * n_pad + r) * K;
    const float* sde = s_d + (size_t)e * K;
    float* dst = y_pairs + (size_t)p * K;
    for (int c4 = threadIdx.x * 4; c4 < K; c4 += blockDim.x * 4) {
        uint2 dv = *reinterpret_cast<const uint2*>(dp + c4);
        float4 sd = __ldg(reinterpret_cast<const float4*>(sde + c4));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
        *reinterpret_cast<float4*>(dst + c4) = make_float4(
            f0.x * (sx * sd.x), f0.y * (sx * sd.y), f1.x * (sx * sd.z), f1.y * (sx * sd.w));
    }
}

__global__ void mask_pick_range_k(const int* __restrict__ pick, int* __restrict__ pick_local,
                                  int P, int e_lo, int e_local) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P) {
        const int e = __ldg(pick + i) - e_lo;
        pick_local[i] = (e >= 0 && e < e_local) ? e : -1;
    }
}

__global__ void fp8_moe_prefill_combine_range_k(
    const float* __restrict__ y_pairs, const int* __restrict__ pick,
    const float* __restrict__ wts_f32, const float* __restrict__ shared,
    float* __restrict__ y_out, int rows, int topk, int K, int e_lo, int e_local) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (k >= K || r >= rows) return;
    float sum = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int p = r * topk + slot;
        const int e = __ldg(pick + p) - e_lo;
        if (e < 0 || e >= e_local) continue;
        sum = fmaf(__ldg(y_pairs + (size_t)p * K + k), __ldg(wts_f32 + p), sum);
    }
    if (shared) sum += __ldg(shared + (size_t)r * K + k);
    y_out[(size_t)r * K + k] = sum;
}

}  // namespace b300_fp8

// ============================================================================================================
// C FFI EXPORTS
// ============================================================================================================

GB_EXPORT size_t gb_b300_fp8_repack_ws_bytes(int K, int N) {
    const size_t elems = (size_t)K * N;
    const size_t a = (elems * 4 + 255) & ~size_t(255);
    const size_t b = (elems * 2 + 255) & ~size_t(255);
    const size_t c = (elems * 2 + 255) & ~size_t(255);
    const size_t d = ((size_t)K * 2 + 255) & ~size_t(255);
    return a + b + c + d;
}

GB_EXPORT int gb_b300_fp8_repack_exl3(
    const void* trellis, const void* suh, const void* svh,
    void* w_fp8_out, void* s_w_out,
    int K, int N, int bits, int codebook,
    void* ws, size_t ws_bytes, void* stream) {
    if (!trellis || !suh || !svh || !w_fp8_out || !s_w_out || !ws || K <= 0 || N <= 0 || (K % 128) || (N % 64))
        return (int)cudaErrorInvalidValue;
    const size_t need = gb_b300_fp8_repack_ws_bytes(K, N);
    if (ws_bytes < need) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const size_t elems = (size_t)K * N;
    unsigned char* p = static_cast<unsigned char*>(ws);
    float* w_f32 = reinterpret_cast<float*>(p); p += (elems * 4 + 255) & ~size_t(255);
    half* w_a = reinterpret_cast<half*>(p);     p += (elems * 2 + 255) & ~size_t(255);
    half* w_b = reinterpret_cast<half*>(p);     p += (elems * 2 + 255) & ~size_t(255);
    half* ones = reinterpret_cast<half*>(p);

    int rc = gb_exl3_reconstruct(trellis, w_a, K, N, bits, codebook, stream);
    if (rc) return rc;
    b300_fp8::f16_to_f32_k<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(w_a, w_f32, elems);
    rc = gb_exl3_rotate_out(w_f32, svh, nullptr, w_a, 0, K, N, stream);
    if (rc) return rc;
    b300_fp8::transpose_f16_tiled_k<<<dim3((N + 31) / 32, (K + 31) / 32), dim3(32, 8), 0, st>>>(w_a, w_b, K, N);
    b300_fp8::fill_ones_f16_k<<<(K + 255) / 256, 256, 0, st>>>(ones, K);
    rc = gb_exl3_rotate_in(w_b, 0, ones, w_a, N, K, stream);
    if (rc) return rc;
    b300_fp8::quant_weff_row_fp8_k<<<N, 256, 0, st>>>(
        w_a, static_cast<const half*>(suh), static_cast<uint8_t*>(w_fp8_out), static_cast<float*>(s_w_out), K, N);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_repack_exl3_slice(
    const void* trellis, const void* suh, const void* svh,
    void* w_fp8_out, void* s_w_out,
    int K_full, int N_full, int n0, int n_local, int k0, int k_local,
    int bits, int codebook,
    void* ws, size_t ws_bytes, void* stream) {
    if (!trellis || !suh || !svh || !w_fp8_out || !s_w_out || !ws)
        return (int)cudaErrorInvalidValue;
    if (K_full <= 0 || N_full <= 0 || (K_full % 128) || (N_full % 64))
        return (int)cudaErrorInvalidValue;
    if (n0 < 0 || n_local <= 0 || n0 + n_local > N_full || (n_local % 64))
        return (int)cudaErrorInvalidValue;
    if (k0 < 0 || k_local <= 0 || k0 + k_local > K_full || (k_local % 128))
        return (int)cudaErrorInvalidValue;
    const size_t need = gb_b300_fp8_repack_ws_bytes(K_full, N_full);
    if (ws_bytes < need) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const size_t elems = (size_t)K_full * N_full;
    unsigned char* p = static_cast<unsigned char*>(ws);
    float* w_f32 = reinterpret_cast<float*>(p); p += (elems * 4 + 255) & ~size_t(255);
    half* w_a = reinterpret_cast<half*>(p);     p += (elems * 2 + 255) & ~size_t(255);
    half* w_b = reinterpret_cast<half*>(p);     p += (elems * 2 + 255) & ~size_t(255);
    half* ones = reinterpret_cast<half*>(p);

    int rc = gb_exl3_reconstruct(trellis, w_a, K_full, N_full, bits, codebook, stream);
    if (rc) return rc;
    b300_fp8::f16_to_f32_k<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(w_a, w_f32, elems);
    rc = gb_exl3_rotate_out(w_f32, svh, nullptr, w_a, 0, K_full, N_full, stream);
    if (rc) return rc;
    b300_fp8::transpose_f16_tiled_k<<<dim3((N_full + 31) / 32, (K_full + 31) / 32), dim3(32, 8), 0, st>>>(w_a, w_b, K_full, N_full);
    b300_fp8::fill_ones_f16_k<<<(K_full + 255) / 256, 256, 0, st>>>(ones, K_full);
    rc = gb_exl3_rotate_in(w_b, 0, ones, w_a, N_full, K_full, stream);
    if (rc) return rc;
    b300_fp8::quant_weff_row_fp8_slice_k<<<n_local, 256, 0, st>>>(
        w_a, static_cast<const half*>(suh), static_cast<uint8_t*>(w_fp8_out), static_cast<float*>(s_w_out),
        K_full, n0, n_local, k0, k_local);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_linear(
    const void* x, int x_dtype, const void* w_fp8, const void* s_w, const void* bias,
    void* y, int y_dtype, int M, int K, int N,
    void* ws, size_t ws_bytes, void* stream) {
    if (M <= 0 || K <= 0 || N <= 0 || (K % 128) || (N % 64) || !x || !w_fp8 || !s_w || !y || !ws)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);

    // V3 1-kernel 0-split-K W-reusing GEMV for M <= 8 with FP16 X on every shape that would otherwise split-K!
    // Eliminates ~280 split-K reduce kernel launches/tok, 1.4-2.2x faster at M=1, 100% 0-ULP M-invariant!
    if (M <= 8 && x_dtype == 0 && (N % 4) == 0 && (K % 16) == 0 && b300_fp8::dense_f16x_sk_for(K, N) > 1) {
        const half* xh = static_cast<const half*>(x);
        const uint8_t* wf = static_cast<const uint8_t*>(w_fp8);
        const float* swf = static_cast<const float*>(s_w);
        const half* bh = static_cast<const half*>(bias);
        switch (M) {
            case 1: b300_fp8::v3_fp8_dense_gemv_f16x_k<1, 4><<<N / 4, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 2: b300_fp8::v3_fp8_dense_gemv_f16x_k<2, 4><<<N / 4, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 3: b300_fp8::v3_fp8_dense_gemv_f16x_k<3, 4><<<N / 4, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 4: b300_fp8::v3_fp8_dense_gemv_f16x_k<4, 4><<<N / 4, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 5: b300_fp8::v3_fp8_dense_gemv_f16x_k<5, 2><<<N / 2, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 6: b300_fp8::v3_fp8_dense_gemv_f16x_k<6, 2><<<N / 2, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 7: b300_fp8::v3_fp8_dense_gemv_f16x_k<7, 2><<<N / 2, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
            case 8: b300_fp8::v3_fp8_dense_gemv_f16x_k<8, 2><<<N / 2, 256, 0, st>>>(xh, wf, swf, bh, y, y_dtype, K, N); break;
        }
        return GB_CHECK_LAUNCH();
    }

    // V2 Holy Grail path for M <= 16 with FP16 X (large N where sk == 1 like lm_head, or M = 9..16)
    if (M <= 16 && x_dtype == 0) {
        const int sk = b300_fp8::dense_f16x_sk_for(K, N);
        if (sk == 1) {
            b300_fp8::v2_fp8w_f16x_mma_k128<1, true><<<dim3(N / 64, 1, 1), 128, 0, st>>>(
                static_cast<const half*>(x), static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(s_w),
                nullptr, nullptr, static_cast<const half*>(bias), y, y_dtype, nullptr, M, K, N, 1);
            return GB_CHECK_LAUNCH();
        }
        const size_t z_need = (size_t)sk * M * N * sizeof(float);
        if (ws_bytes < z_need) return (int)cudaErrorInvalidValue;
        float* z = static_cast<float*>(ws);
        b300_fp8::v2_fp8w_f16x_mma_k128<1, false><<<dim3(N / 64, sk, 1), 128, 0, st>>>(
            static_cast<const half*>(x), static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(s_w),
            nullptr, nullptr, nullptr, nullptr, y_dtype, z, M, K, N, sk);
        b300_fp8::v2_reduce_scale_f16x_k<<<dim3((N + 255) / 256, M), 256, 0, st>>>(
            z, static_cast<const float*>(s_w), static_cast<const half*>(bias), y, y_dtype, M, N, sk);
        return GB_CHECK_LAUNCH();
    }

    unsigned char* p = static_cast<unsigned char*>(ws);
    const size_t xf8_sz = ((size_t)M * K + 255) & ~size_t(255);
    const size_t sx_sz  = ((size_t)M * sizeof(float) + 255) & ~size_t(255);
    if (ws_bytes < xf8_sz + sx_sz) return (int)cudaErrorInvalidValue;
    uint8_t* x_f8 = p;
    float* s_x = reinterpret_cast<float*>(p + xf8_sz);
    unsigned char* rem = p + xf8_sz + sx_sz;
    const size_t rem_bytes = ws_bytes - (xf8_sz + sx_sz);

    b300_fp8::quant_x_row_fp8_k<<<M, 256, 0, st>>>(x, x_dtype, x_f8, s_x, M, K);

    if (M <= 64) {
        const int sk = b300_fp8::dense_sk_for(K, N);
        if (sk == 1) {
            b300_fp8::fp8_dense_k128_kernel<1, true><<<dim3(N / 64, 1, 1), 128, 0, st>>>(
                x_f8, s_x, static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(s_w),
                nullptr, nullptr, static_cast<const half*>(bias), y, y_dtype, nullptr, M, K, N, 1);
            return GB_CHECK_LAUNCH();
        }
        const size_t z_need = (size_t)sk * M * N * sizeof(float);
        if (rem_bytes < z_need) return (int)cudaErrorInvalidValue;
        float* z = reinterpret_cast<float*>(rem);
        b300_fp8::fp8_dense_k128_kernel<1, false><<<dim3(N / 64, sk, 1), 128, 0, st>>>(
            x_f8, s_x, static_cast<const uint8_t*>(w_fp8), static_cast<const float*>(s_w),
            nullptr, nullptr, nullptr, nullptr, y_dtype, z, M, K, N, sk);
        b300_fp8::fp8_reduce_scale_k<<<dim3((N + 255) / 256, M), 256, 0, st>>>(
            z, s_x, static_cast<const float*>(s_w), static_cast<const half*>(bias), y, y_dtype, M, N, sk);
        return GB_CHECK_LAUNCH();
    }

    const size_t row_bytes = (size_t)N * sizeof(__nv_bfloat16);
    int max_mc = (int)(rem_bytes / row_bytes);
    max_mc = (max_mc / 16) * 16;
    if (max_mc < 16) return (int)cudaErrorInvalidValue;
    __nv_bfloat16* raw = reinterpret_cast<__nv_bfloat16*>(rem);
    const size_t y_elem = (y_dtype == 2) ? 4 : 2;
    for (int m0 = 0; m0 < M; m0 += max_mc) {
        const int mc = (M - m0 < max_mc) ? (M - m0) : max_mc;
        if (!b300_fp8::run_dense_lt_bf16(mc, K, N, static_cast<const uint8_t*>(w_fp8), x_f8 + (size_t)m0 * K, raw, st))
            return -1;
        b300_fp8::fp8_scale_bf16_out_k<<<dim3((N / 4 + 255) / 256, mc), 256, 0, st>>>(
            raw, s_x + m0, static_cast<const float*>(s_w), static_cast<const half*>(bias),
            static_cast<unsigned char*>(y) + (size_t)m0 * N * y_elem, y_dtype, mc, N);
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_gate_up_swiglu(
    const void* x, int x_dtype,
    const void* wg, const void* sg, const void* wu, const void* su,
    void* y_f16, int M, int K, int N, float limit,
    void* ws, size_t ws_bytes, void* stream) {
    if (M <= 0 || K <= 0 || N <= 0 || (K % 128) || (N % 64) || !x || !wg || !sg || !wu || !su || !y_f16 || !ws)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);

    if (M <= 8 && x_dtype == 0 && (N % 4) == 0 && (K % 16) == 0 && N <= 16384) {
        const half* xh = static_cast<const half*>(x);
        const uint8_t* wgf = static_cast<const uint8_t*>(wg);
        const float* sgf = static_cast<const float*>(sg);
        const uint8_t* wuf = static_cast<const uint8_t*>(wu);
        const float* suf = static_cast<const float*>(su);
        half* yh = static_cast<half*>(y_f16);
        switch (M) {
            case 1: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<1, 4><<<N / 4, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 2: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<2, 4><<<N / 4, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 3: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<3, 4><<<N / 4, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 4: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<4, 2><<<N / 2, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 5: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<5, 2><<<N / 2, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 6: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<6, 2><<<N / 2, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 7: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<7, 2><<<N / 2, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
            case 8: b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<8, 2><<<N / 2, 256, 0, st>>>(xh, wgf, sgf, wuf, suf, yh, K, N, limit); break;
        }
        return GB_CHECK_LAUNCH();
    }

    if (M <= 16 && x_dtype == 0) {
        const int sk = b300_fp8::dense_f16x_sk_for(K, N);
        const size_t z_need = (size_t)2 * sk * M * N * sizeof(float);
        if (ws_bytes < z_need) return (int)cudaErrorInvalidValue;
        float* z = static_cast<float*>(ws);
        b300_fp8::v2_fp8w_f16x_mma_k128<2, false><<<dim3(N / 64, sk, 2), 128, 0, st>>>(
            static_cast<const half*>(x), static_cast<const uint8_t*>(wg), static_cast<const float*>(sg),
            static_cast<const uint8_t*>(wu), static_cast<const float*>(su),
            nullptr, nullptr, 0, z, M, K, N, sk);
        b300_fp8::v2_reduce_swiglu_f16x_k<<<dim3((N + 255) / 256, M), 256, 0, st>>>(
            z, static_cast<const float*>(sg), static_cast<const float*>(su), static_cast<half*>(y_f16), M, N, sk, limit);
        return GB_CHECK_LAUNCH();
    }

    unsigned char* p = static_cast<unsigned char*>(ws);
    const size_t xf8_sz = ((size_t)M * K + 255) & ~size_t(255);
    const size_t sx_sz  = ((size_t)M * sizeof(float) + 255) & ~size_t(255);
    if (ws_bytes < xf8_sz + sx_sz) return (int)cudaErrorInvalidValue;
    uint8_t* x_f8 = p;
    float* s_x = reinterpret_cast<float*>(p + xf8_sz);
    unsigned char* rem = p + xf8_sz + sx_sz;
    const size_t rem_bytes = ws_bytes - (xf8_sz + sx_sz);

    b300_fp8::quant_x_row_fp8_k<<<M, 256, 0, st>>>(x, x_dtype, x_f8, s_x, M, K);

    if (M <= 64) {
        const int sk = b300_fp8::dense_sk_for(K, N);
        const size_t z_need = (size_t)2 * sk * M * N * sizeof(float);
        if (rem_bytes < z_need) return (int)cudaErrorInvalidValue;
        float* z = reinterpret_cast<float*>(rem);
        b300_fp8::fp8_dense_k128_kernel<2, false><<<dim3(N / 64, sk, 2), 128, 0, st>>>(
            x_f8, s_x, static_cast<const uint8_t*>(wg), static_cast<const float*>(sg),
            static_cast<const uint8_t*>(wu), static_cast<const float*>(su),
            nullptr, nullptr, 0, z, M, K, N, sk);
        b300_fp8::fp8_reduce_swiglu_k<<<dim3((N + 255) / 256, M), 256, 0, st>>>(
            z, s_x, static_cast<const float*>(sg), static_cast<const float*>(su), static_cast<half*>(y_f16), M, N, sk, limit);
        return GB_CHECK_LAUNCH();
    }

    const size_t two_rows = (size_t)2 * N * sizeof(__nv_bfloat16);
    int max_mc = (int)(rem_bytes / two_rows);
    max_mc = (max_mc / 16) * 16;
    if (max_mc < 16) return (int)cudaErrorInvalidValue;
    for (int m0 = 0; m0 < M; m0 += max_mc) {
        const int mc = (M - m0 < max_mc) ? (M - m0) : max_mc;
        __nv_bfloat16* raw_g = reinterpret_cast<__nv_bfloat16*>(rem);
        __nv_bfloat16* raw_u = raw_g + (size_t)mc * N;
        if (!b300_fp8::run_dense_lt_bf16(mc, K, N, static_cast<const uint8_t*>(wg), x_f8 + (size_t)m0 * K, raw_g, st))
            return -1;
        if (!b300_fp8::run_dense_lt_bf16(mc, K, N, static_cast<const uint8_t*>(wu), x_f8 + (size_t)m0 * K, raw_u, st))
            return -1;
        b300_fp8::fp8_bf16_swiglu_out_k<<<dim3((N / 4 + 255) / 256, mc), 256, 0, st>>>(
            raw_g, raw_u, s_x + m0, static_cast<const float*>(sg), static_cast<const float*>(su),
            static_cast<half*>(y_f16) + (size_t)m0 * N, mc, N, limit);
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_moe_decode_range(
    const void* x, int x_dtype, const void* pick, const void* wts, int wts_is_f32,
    const void* wg, const void* sg, const void* wu, const void* su, const void* wd, const void* sd,
    const void* shared, void* y_f32,
    void* uids, void* ucount, void* mcount, void* members,
    void* z_ws, size_t z_bytes,
    int rows, int topk, int K, int N, int e_lo, int e_local, float limit, void* stream) {
    if (rows <= 0 || rows > 64 || topk <= 0 || K <= 0 || N <= 0 || (K % 128) || (N % 128) || e_lo < 0 || e_local <= 0)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int P = rows * topk;

    // V2 2-KERNEL DIRECT FP8xFP16 FAST PATH FOR rows = 1..8 (ALL single-user decode + speculative verify!)
    // ZERO gb_moe_group, ZERO quant_x, ZERO z_out, ZERO epilogue_quant, ZERO combine, 100% 0-ULP row-invariant!
    if (rows <= 8 && x_dtype == 0) {
        const size_t xd_bytes = (size_t)P * N * sizeof(half);
        if (z_bytes < xd_bytes) return (int)cudaErrorInvalidValue;
        half* xd = static_cast<half*>(z_ws);
        // V3 B300 path: SMEM-cached X GU + 16-subwarp parallel ALL-16-experts DOWN (100% 0-ULP M-invariant!)
        if (topk == 16 && e_lo == 0 && K == 1536 && (N % 128) == 0 && (K % 6) == 0) {
            b300_fp8::v3_fp8_moe_gu_smem_f16_k<<<dim3(N / 8, P), 128, 0, st>>>(
                static_cast<const half*>(x), static_cast<const int*>(pick),
                static_cast<const uint8_t*>(wg), static_cast<const float*>(sg),
                static_cast<const uint8_t*>(wu), static_cast<const float*>(su),
                xd, topk, K, N, limit);
            if (rows <= 2) {
                b300_fp8::v3_fp8_moe_down_sub8_f16_k<2><<<dim3(K / 2, rows), 128, 0, st>>>(
                    xd, static_cast<const int*>(pick), wts, wts_is_f32,
                    static_cast<const uint8_t*>(wd), static_cast<const float*>(sd),
                    static_cast<const float*>(shared), static_cast<float*>(y_f32), topk, K, N);
            } else {
                b300_fp8::v3_fp8_moe_down_sub8_f16_k<6><<<dim3(K / 6, rows), 128, 0, st>>>(
                    xd, static_cast<const int*>(pick), wts, wts_is_f32,
                    static_cast<const uint8_t*>(wd), static_cast<const float*>(sd),
                    static_cast<const float*>(shared), static_cast<float*>(y_f32), topk, K, N);
            }
            return GB_CHECK_LAUNCH();
        }
        b300_fp8::v2_fp8_moe_gu_swiglu_f16_k<<<dim3(N / 8, P), 128, 0, st>>>(
            static_cast<const half*>(x), static_cast<const int*>(pick),
            static_cast<const uint8_t*>(wg), static_cast<const float*>(sg),
            static_cast<const uint8_t*>(wu), static_cast<const float*>(su),
            xd, topk, K, N, e_lo, e_local, limit);
        b300_fp8::v2_fp8_moe_down_combine_f16_k<<<dim3(K / 2, rows), 128, 0, st>>>(
            xd, static_cast<const int*>(pick), wts, wts_is_f32,
            static_cast<const uint8_t*>(wd), static_cast<const float*>(sd),
            static_cast<const float*>(shared), static_cast<float*>(y_f32), topk, K, N, e_lo, e_local);
        return GB_CHECK_LAUNCH();
    }

    // Concurrent rows = 9..64 (or non-F16 X): K128 mma.sync.m16n8k32 with 4x expert weight reuse (supports N in {1536, 768, 384})
    if (N != 1536 && N != 768 && N != 384) return (int)cudaErrorInvalidValue;
    const int umax = (P < e_local) ? P : e_local;
    const int sk_gu = ((K / 128) % 2 == 0) ? 2 : 1;
    const int sk_d  = ((N / 128) % 2 == 0) ? 2 : 1;

    const size_t pick_sz = ((size_t)P * sizeof(int) + 255) & ~size_t(255);
    const size_t xf8_sz  = ((size_t)rows * K + 255) & ~size_t(255);
    const size_t sx_sz   = ((size_t)rows * sizeof(float) + 255) & ~size_t(255);
    const size_t xdf8_sz = ((size_t)P * N + 255) & ~size_t(255);
    const size_t sxd_sz  = ((size_t)P * sizeof(float) + 255) & ~size_t(255);
    const size_t zgu_sz  = (size_t)2 * sk_gu * P * N * sizeof(float);
    const size_t zd_sz   = (size_t)sk_d * P * K * sizeof(float);
    const size_t zbuf_sz = (zgu_sz > zd_sz) ? zgu_sz : zd_sz;
    if (z_bytes < pick_sz + xf8_sz + sx_sz + xdf8_sz + sxd_sz + zbuf_sz) return (int)cudaErrorInvalidValue;

    unsigned char* p = static_cast<unsigned char*>(z_ws);
    int* pick_local = reinterpret_cast<int*>(p); p += pick_sz;
    uint8_t* x_f8 = p; p += xf8_sz;
    float* s_x = reinterpret_cast<float*>(p); p += sx_sz;
    uint8_t* xd_f8 = p; p += xdf8_sz;
    float* s_xd = reinterpret_cast<float*>(p); p += sxd_sz;
    float* z = reinterpret_cast<float*>(p);

    b300_fp8::mask_pick_range_k<<<(P + 127) / 128, 128, 0, st>>>(
        static_cast<const int*>(pick), pick_local, P, e_lo, e_local);
    int rc = gb_moe_group(pick_local, uids, ucount, mcount, members, rows, topk, e_local, stream);
    if (rc) return rc;
    b300_fp8::quant_x_row_fp8_k<<<rows, 256, 0, st>>>(x, x_dtype, x_f8, s_x, rows, K);

    b300_fp8::fp8_moe_k128_decode_kernel<2><<<dim3(N / 64, 2 * sk_gu, umax), 128, 0, st>>>(
        x_f8, static_cast<const uint8_t*>(wg), static_cast<const uint8_t*>(wu),
        static_cast<const int*>(uids), static_cast<const int*>(ucount),
        static_cast<const int*>(mcount), static_cast<const int*>(members),
        z, K, N, P, topk, sk_gu);

    if (N == 1536) {
        b300_fp8::fp8_moe_gu_epilogue_quant_k<1536, 256><<<P, 256, 0, st>>>(
            z, pick_local, s_x, static_cast<const float*>(sg), static_cast<const float*>(su),
            xd_f8, s_xd, P, topk, sk_gu, limit);
    } else if (N == 768) {
        b300_fp8::fp8_moe_gu_epilogue_quant_k<768, 256><<<P, 256, 0, st>>>(
            z, pick_local, s_x, static_cast<const float*>(sg), static_cast<const float*>(su),
            xd_f8, s_xd, P, topk, sk_gu, limit);
    } else {
        b300_fp8::fp8_moe_gu_epilogue_quant_k<384, 128><<<P, 128, 0, st>>>(
            z, pick_local, s_x, static_cast<const float*>(sg), static_cast<const float*>(su),
            xd_f8, s_xd, P, topk, sk_gu, limit);
    }

    b300_fp8::fp8_moe_k128_decode_kernel<1><<<dim3(K / 64, sk_d, umax), 128, 0, st>>>(
        xd_f8, static_cast<const uint8_t*>(wd), nullptr,
        static_cast<const int*>(uids), static_cast<const int*>(ucount),
        static_cast<const int*>(mcount), static_cast<const int*>(members),
        z, N, K, P, topk, sk_d);

    b300_fp8::fp8_moe_down_combine_k<<<dim3((K + 127) / 128, rows), 128, 0, st>>>(
        z, pick_local, s_xd, static_cast<const float*>(sd),
        wts, wts_is_f32, static_cast<const float*>(shared), static_cast<float*>(y_f32), rows, topk, K, sk_d);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_moe_decode(
    const void* x, int x_dtype, const void* pick, const void* wts, int wts_is_f32,
    const void* wg, const void* sg, const void* wu, const void* su, const void* wd, const void* sd,
    const void* shared, void* y_f32,
    void* uids, void* ucount, void* mcount, void* members,
    void* z_ws, size_t z_bytes,
    int rows, int topk, int K, int N, int E, float limit, void* stream) {
    return gb_b300_fp8_moe_decode_range(
        x, x_dtype, pick, wts, wts_is_f32, wg, sg, wu, su, wd, sd, shared, y_f32,
        uids, ucount, mcount, members, z_ws, z_bytes, rows, topk, K, N, 0, E, limit, stream);
}

GB_EXPORT int gb_b300_fp8_moe_prefill_range(
    const void* x, int x_dtype, const void* toff, const void* cnt, const void* spair,
    const void* wg, const void* sg, const void* wu, const void* su, const void* wd, const void* sd,
    void* xs_g_ws, size_t xs_g_bytes, void* xs_u_ws, size_t xs_u_bytes, void* xd_ws, size_t xd_bytes,
    void* y_pairs, int rows, int topk, int K, int N, int e_lo, int E, float limit, void* stream) {
    if (rows <= 0 || K != 1536 || (N != 1536 && N != 768 && N != 384) || e_lo < 0 || E < 1 || E > 512) return -1;
    b300_fp8::MoeFp8LtState& s = b300_fp8::moe_lt_state();
    if (!b300_fp8::ensure_moe_lt_plan(s, K, N) || !b300_fp8::ensure_moe_lt_plan(s, N, K)) return -1;
    cudaStream_t st = gb_stream(stream);

    const size_t xf8_sz = ((size_t)rows * K + 255) & ~size_t(255);
    const size_t sx_sz  = ((size_t)rows * sizeof(float) + 255) & ~size_t(255);
    if (xs_g_bytes <= xf8_sz + sx_sz + 4096) return -1;
    const size_t rem_g = xs_g_bytes - (xf8_sz + sx_sz);
    const size_t min_y = std::min(xs_u_bytes, xd_bytes);

    int* h_toff = s.h_meta_pin;
    int* h_cnt  = s.h_meta_pin + 512;
    cudaError_t ce = cudaMemcpyAsync(h_toff, static_cast<const int*>(toff) + e_lo, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(h_cnt, static_cast<const int*>(cnt) + e_lo, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) return (int)ce;

    // Quantize X once
    unsigned char* pg = static_cast<unsigned char*>(xs_g_ws);
    uint8_t* d_xf8 = pg; pg += xf8_sz;
    float* d_sx = reinterpret_cast<float*>(pg); pg += sx_sz;
    uint8_t* d_apad = pg;
    __nv_bfloat16* d_y0 = static_cast<__nv_bfloat16*>(xs_u_ws);
    __nv_bfloat16* d_y1 = static_cast<__nv_bfloat16*>(xd_ws);
    b300_fp8::quant_x_row_fp8_k<<<rows, 256, 0, st>>>(x, x_dtype, d_xf8, d_sx, rows, K);

    // Compute active stats and skew cap for zero-copy in-place contiguous CH=64 blocks
    int n_act = 0;
    long long tot_pairs = 0;
    for (int e = 0; e < E; ++e) if (h_cnt[e] > 0) { ++n_act; tot_pairs += h_cnt[e]; }
    if (n_act == 0) return 0;

    // Outlier cap: any expert with cnt > cap runs solo (in-place batch=1) so a single hot expert never inflates a 64-expert block!
    const int mean_c = (int)((tot_pairs + n_act - 1) / n_act);
    const int skew_cap = std::max(128, (mean_c * 4 + 15) & ~15); // 4x mean, at least 128

    // Prepare contiguous blocks + outlier list in pinned host staging
    int* h_eids = s.h_meta_pin + 2 * 512;
    int* h_row0 = s.h_meta_pin + 3 * 512;
    int* h_ecnt = s.h_meta_pin + 4 * 512;
    int outliers[512]; int n_out = 0;
    for (int e = 0; e < E; ++e) {
        h_eids[e] = e;
        h_row0[e] = h_toff[e] * 16;
        if (h_cnt[e] > skew_cap) {
            h_ecnt[e] = 0; // handled in solo outlier pass
            outliers[n_out++] = e;
        } else {
            h_ecnt[e] = h_cnt[e];
        }
    }
    int* d_eids = s.d_meta;
    int* d_row0 = s.d_meta + 512;
    int* d_ecnt = s.d_meta + 2 * 512;
    int* d_out_cnt = s.d_meta + 3 * 512;
    ce = cudaMemcpyAsync(d_eids, h_eids, (size_t)E * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(d_row0, h_row0, (size_t)E * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(d_ecnt, h_ecnt, (size_t)E * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;
    if (n_out > 0) {
        ce = cudaMemcpyAsync(d_out_cnt, h_cnt, (size_t)E * sizeof(int), cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) return (int)ce;
    }

    const size_t mat_bytes = (size_t)N * K;
    const uint8_t* wg_u8 = static_cast<const uint8_t*>(wg);
    const uint8_t* wu_u8 = static_cast<const uint8_t*>(wu);
    const uint8_t* wd_u8 = static_cast<const uint8_t*>(wd);

    // Pass 1: ZERO-COPY IN-PLACE contiguous expert blocks (up to CH=64 experts per cublasLt strided batch!)
    for (int base = 0; base < E; ) {
        // Trim leading/trailing empty experts in block
        while (base < E && h_ecnt[base] == 0) ++base;
        if (base >= E) break;
        int max_c = 0;
        int lim = std::min(E, base + 32);
        int n_e = 0;
        for (int e = base; e < lim; ++e) {
            int cand_max = std::max(max_c, h_ecnt[e]);
            int cand_pad = (cand_max + 15) & ~15;
            if (cand_pad < 16) cand_pad = 16;
            int cand_ne = e - base + 1;
            size_t need_a = (((size_t)cand_ne * cand_pad * K + 255) & ~size_t(255)) + (size_t)cand_ne * cand_pad * sizeof(float) + 256;
            size_t need_y = (size_t)cand_ne * cand_pad * std::max(K, N) * sizeof(__nv_bfloat16);
            if (need_a > rem_g || need_y > min_y) break;
            max_c = cand_max;
            n_e = cand_ne;
        }
        if (n_e == 0) return -1;
        // Shrink trailing zeros in this slice
        while (n_e > 1 && h_ecnt[base + n_e - 1] == 0) --n_e;
        const int n_pad = (max_c + 15) & ~15;
        const int* ce_p = d_eids + base;
        const int* cr_p = d_row0 + base;
        const int* cc_p = d_ecnt + base;
        float* d_sa = reinterpret_cast<float*>(d_apad + (((size_t)n_e * n_pad * K + 255) & ~size_t(255)));

        b300_fp8::gather_x_fp8_chunk_k<<<dim3(n_pad, n_e), 128, 0, st>>>(
            d_xf8, d_sx, static_cast<const int*>(spair), cr_p, cc_p, d_apad, d_sa, n_e, n_pad, K, topk);

        if (!b300_fp8::run_moe_lt_batch(s, n_e, n_pad, K, N, wg_u8 + (size_t)base * mat_bytes, d_apad, d_y0, st)) return -1;
        if (!b300_fp8::run_moe_lt_batch(s, n_e, n_pad, K, N, wu_u8 + (size_t)base * mat_bytes, d_apad, d_y1, st)) return -1;

        if (N == 1536) {
            b300_fp8::epilogue_gu_quant_chunk_k<1536, 256><<<dim3(n_pad, n_e), 256, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, n_e, n_pad, limit);
        } else if (N == 768) {
            b300_fp8::epilogue_gu_quant_chunk_k<768, 256><<<dim3(n_pad, n_e), 256, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, n_e, n_pad, limit);
        } else {
            b300_fp8::epilogue_gu_quant_chunk_k<384, 128><<<dim3(n_pad, n_e), 128, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, n_e, n_pad, limit);
        }

        if (!b300_fp8::run_moe_lt_batch(s, n_e, n_pad, N, K, wd_u8 + (size_t)base * mat_bytes, d_apad, d_y0, st)) return -1;

        b300_fp8::epilogue_down_chunk_fp8_k<<<dim3(n_pad, n_e), 256, 0, st>>>(
            d_y0, static_cast<const float*>(sd), d_sa, ce_p, cr_p, cc_p,
            static_cast<const int*>(spair), static_cast<float*>(y_pairs), n_e, n_pad, K);
        base += n_e;
    }

    // Pass 2: Any skew-outlier experts run solo in-place (ZERO weight copy, exact n_pad!)
    for (int oi = 0; oi < n_out; ++oi) {
        const int e = outliers[oi];
        const int n_pad = (h_cnt[e] + 15) & ~15;
        const size_t need_a = (((size_t)n_pad * K + 255) & ~size_t(255)) + (size_t)n_pad * sizeof(float) + 256;
        const size_t need_y = (size_t)n_pad * std::max(K, N) * sizeof(__nv_bfloat16);
        if (need_a > rem_g || need_y > min_y) return -1;
        const int* ce_p = d_eids + e;
        const int* cr_p = d_row0 + e;
        const int* cc_p = d_out_cnt + e;
        float* d_sa = reinterpret_cast<float*>(d_apad + (((size_t)n_pad * K + 255) & ~size_t(255)));

        b300_fp8::gather_x_fp8_chunk_k<<<dim3(n_pad, 1), 128, 0, st>>>(
            d_xf8, d_sx, static_cast<const int*>(spair), cr_p, cc_p, d_apad, d_sa, 1, n_pad, K, topk);
        if (!b300_fp8::run_moe_lt_batch(s, 1, n_pad, K, N, wg_u8 + (size_t)e * mat_bytes, d_apad, d_y0, st)) return -1;
        if (!b300_fp8::run_moe_lt_batch(s, 1, n_pad, K, N, wu_u8 + (size_t)e * mat_bytes, d_apad, d_y1, st)) return -1;
        if (N == 1536) {
            b300_fp8::epilogue_gu_quant_chunk_k<1536, 256><<<dim3(n_pad, 1), 256, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, 1, n_pad, limit);
        } else if (N == 768) {
            b300_fp8::epilogue_gu_quant_chunk_k<768, 256><<<dim3(n_pad, 1), 256, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, 1, n_pad, limit);
        } else {
            b300_fp8::epilogue_gu_quant_chunk_k<384, 128><<<dim3(n_pad, 1), 128, 0, st>>>(
                d_y0, d_y1, static_cast<const float*>(sg), static_cast<const float*>(su), d_sa,
                ce_p, cc_p, d_apad, d_sa, 1, n_pad, limit);
        }
        if (!b300_fp8::run_moe_lt_batch(s, 1, n_pad, N, K, wd_u8 + (size_t)e * mat_bytes, d_apad, d_y0, st)) return -1;
        b300_fp8::epilogue_down_chunk_fp8_k<<<dim3(n_pad, 1), 256, 0, st>>>(
            d_y0, static_cast<const float*>(sd), d_sa, ce_p, cr_p, cc_p,
            static_cast<const int*>(spair), static_cast<float*>(y_pairs), 1, n_pad, K);
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_moe_prefill(
    const void* x, int x_dtype, const void* toff, const void* cnt, const void* spair,
    const void* wg, const void* sg, const void* wu, const void* su, const void* wd, const void* sd,
    void* xs_g_ws, size_t xs_g_bytes, void* xs_u_ws, size_t xs_u_bytes, void* xd_ws, size_t xd_bytes,
    void* y_pairs, int rows, int topk, int K, int N, int E, float limit, void* stream) {
    return gb_b300_fp8_moe_prefill_range(
        x, x_dtype, toff, cnt, spair, wg, sg, wu, su, wd, sd,
        xs_g_ws, xs_g_bytes, xs_u_ws, xs_u_bytes, xd_ws, xd_bytes,
        y_pairs, rows, topk, K, N, 0, E, limit, stream);
}

GB_EXPORT int gb_b300_fp8_moe_prefill_combine_range(
    const void* y_pairs, const void* pick, const void* wts_f32, const void* shared,
    void* y_out, int rows, int topk, int K, int e_lo, int e_local, void* stream) {
    if (rows <= 0 || topk <= 0 || K <= 0 || e_lo < 0 || e_local <= 0) return (int)cudaErrorInvalidValue;
    b300_fp8::fp8_moe_prefill_combine_range_k<<<dim3((K + 127) / 128, rows), 128, 0, gb_stream(stream)>>>(
        static_cast<const float*>(y_pairs), static_cast<const int*>(pick),
        static_cast<const float*>(wts_f32), static_cast<const float*>(shared),
        static_cast<float*>(y_out), rows, topk, K, e_lo, e_local);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_fp8_prewarm(void* stream) {
    if (!gbx_cuda::is_sm_10x()) return 0;
    cudaFuncAttributes attr = {};
    (void)cudaFuncGetAttributes(&attr, b300_fp8::quant_x_row_fp8_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_fp8w_f16x_mma_k128<1, true>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_fp8w_f16x_mma_k128<1, false>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_fp8w_f16x_mma_k128<2, false>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_reduce_scale_f16x_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_reduce_swiglu_f16x_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_dense_k128_kernel<1, true>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_dense_k128_kernel<1, false>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_dense_k128_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_reduce_scale_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_reduce_swiglu_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_scale_bf16_out_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_bf16_swiglu_out_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_fp8_moe_gu_swiglu_f16_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v2_fp8_moe_down_combine_f16_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_k128_decode_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_k128_decode_kernel<1>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_dense_gemv_f16x_k<1, 4>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_dense_gemv_f16x_k<4, 4>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<1, 4>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_dense_gu_swiglu_f16x_k<4, 2>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_moe_gu_smem_f16_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_moe_down_sub8_f16_k<2>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::v3_fp8_moe_down_sub8_f16_k<6>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_gu_epilogue_quant_k<1536, 256>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_gu_epilogue_quant_k<768, 256>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_gu_epilogue_quant_k<384, 128>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::fp8_moe_down_combine_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::gather_x_fp8_chunk_k);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::epilogue_gu_quant_chunk_k<1536, 256>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::epilogue_gu_quant_chunk_k<768, 256>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::epilogue_gu_quant_chunk_k<384, 128>);
    (void)cudaFuncGetAttributes(&attr, b300_fp8::epilogue_down_chunk_fp8_k);

    cudaStream_t st = gb_stream(stream);
    void* tmp = nullptr;
    const size_t tot = 128ULL << 20;
    if (cudaMalloc(&tmp, tot) == cudaSuccess) {
        (void)cudaMemsetAsync(tmp, 0, tot, st);
        unsigned char* p = static_cast<unsigned char*>(tmp);
        const int shapes[][2] = {
            {3072, 16384}, {16384, 3072}, {1024, 16384},
            {3072, 8192},  {8192, 3072},  {1024, 8192},
            {3072, 4096},  {4096, 3072},  {1024, 4096},
            {3072, 2048},  {2048, 3072},  {1024, 2048},
            {3072, 1536},  {1536, 3072},  {3072, 9216}, {9216, 3072}
        };
        for (auto& sh : shapes) {
            (void)b300_fp8::run_dense_lt_bf16(512, sh[0], sh[1], p, p + (56ULL << 20), reinterpret_cast<__nv_bfloat16*>(p + (72ULL << 20)), st);
        }
        b300_fp8::MoeFp8LtState& ms = b300_fp8::moe_lt_state();
        const int moe_shapes[][2] = {
            {1536, 1536}, {1536, 768}, {768, 1536}, {1536, 384}, {384, 1536}
        };
        for (auto& msh : moe_shapes) {
            if (b300_fp8::ensure_moe_lt_plan(ms, msh[0], msh[1])) {
                (void)b300_fp8::run_moe_lt_batch(ms, 32, 128, msh[0], msh[1], p, p + (80ULL << 20), reinterpret_cast<__nv_bfloat16*>(p + (96ULL << 20)), st);
                (void)b300_fp8::run_moe_lt_batch(ms, 1, 512, msh[0], msh[1], p, p + (80ULL << 20), reinterpret_cast<__nv_bfloat16*>(p + (96ULL << 20)), st);
            }
        }
        (void)cudaStreamSynchronize(st);
        (void)cudaFree(tmp);
    }
    return 0;
}
