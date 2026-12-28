// gb-nvcc: --fmad=false
// The routed experts' outputs between two ranks of a NemoChonk group. The combine of nmc_ffn.cu starts with bf16(y[k] * weight[k]) for each
// of a token's ten picks and reads y for nothing else, so that product, in bf16, is all a rank has to send of a pair it computed.
//
//   pack     out[at(p)] = bf16(y[p] * weight[p]) for every pair p = row * 10 + k whose pick is one of this rank's experts [lo, hi)
//   combine  z = 0; for k = 0..9: z = bf16(z + v[k]), v[k] the pair's product from this rank's packed rows or the peer's by the
//            pick's owner; then the norm of nmc_ffn.cu's combine, step for step: var = sum(z^2) / LAT, a thread's 8 values chained,
//            a warp's 32 threads by the butterfly 16, 8, 4, 2, 1, the warps in order; r = 1 / sqrt(var + eps);
//            out = bf16(bf16(z * r) * w)
//
// at(p) is p itself (`where` null: each rank's buffer has a place for every pair), or where[p]: the pair's place among its owner's.
// The latent width LAT is 768 or 1536. pick i32 [rows][10]; weights f32 [rows][10]; y f32 [rows * 10][LAT]; products bf16 [..][LAT].

#include "common.cuh"
#include <cuda_bf16.h>

namespace {

constexpr int TOPK = 10;

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&x)[8]) {
    const uint4 w = *reinterpret_cast<const uint4*>(p);
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u[i]);
        x[2 * i] = __low2float(a);
        x[2 * i + 1] = __high2float(a);
    }
}

__device__ __forceinline__ void load8(const float* p, float (&x)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}

__device__ __forceinline__ void round_store8(__nv_bfloat16* p, const float (&x)[8]) {
    unsigned u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
        u[i] = *reinterpret_cast<const unsigned*>(&a);
    }
    *reinterpret_cast<uint4*>(p) = make_uint4(u[0], u[1], u[2], u[3]);
}

// A block per token: LAT / 8 threads, 8 latent values each.
template <int LAT>
__global__ void __launch_bounds__(LAT / 8) pack_kernel(const float* __restrict__ y, const float* __restrict__ wts,
                                                       const int* __restrict__ pick, const unsigned* __restrict__ where, int lo,
                                                       int hi, __nv_bfloat16* __restrict__ out) {
    const size_t row = blockIdx.x;
    const int at = threadIdx.x * 8;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const size_t p = row * TOPK + k;
        const int e = pick[p];
        if (e < lo || e >= hi) continue;
        const float w = wts[p];
        float v[8];
        load8(y + p * LAT + at, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * w;
        round_store8(out + (where ? (size_t)where[p] : p) * LAT + at, v);
    }
}

template <int LAT>
__global__ void __launch_bounds__(LAT / 8) combine_kernel(const __nv_bfloat16* __restrict__ mine,
                                                          const __nv_bfloat16* __restrict__ peer, const int* __restrict__ pick,
                                                          const unsigned* __restrict__ where, int lo, int hi,
                                                          const float* __restrict__ wn, float eps,
                                                          __nv_bfloat16* __restrict__ out) {
    static_assert(LAT % 256 == 0, "whole warps of 256 values");
    __shared__ float wsum[LAT / 256];
    const size_t row = blockIdx.x;
    const int at = threadIdx.x * 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float z[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const size_t p = row * TOPK + k;
        const int e = pick[p];
        float v[8];
        load8((e >= lo && e < hi ? mine : peer) + (where ? (size_t)where[p] : p) * LAT + at, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) z[i] = rbf(z[i] + v[i]);
    }
    float t = z[0] * z[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) t = t + z[i] * z[i];
#pragma unroll
    for (int b = 16; b > 0; b >>= 1) t = t + __shfl_xor_sync(0xffffffffu, t, b);
    if (lane == 0) wsum[warp] = t;
    __syncthreads();
    float sum = wsum[0];
#pragma unroll
    for (int w = 1; w < LAT / 256; ++w) sum = sum + wsum[w];
    const float r = 1.0f / sqrtf(sum / (float)LAT + eps);
    float wv[8];
    load8(wn + at, wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = rbf(z[i] * r) * wv[i];
    round_store8(out + row * LAT + at, z);
}

}  // namespace

GB_EXPORT int gb_nck_pairs_pack(int latent, const float* y, const float* wts, const int* pick, const unsigned* where, int lo, int hi,
                                void* out, int rows, void* stream) {
    if (rows <= 0) return 0;
    __nv_bfloat16* o = (__nv_bfloat16*)out;
    switch (latent) {
        case 768: pack_kernel<768><<<rows, 768 / 8, 0, gb_stream(stream)>>>(y, wts, pick, where, lo, hi, o); break;
        case 1536: pack_kernel<1536><<<rows, 1536 / 8, 0, gb_stream(stream)>>>(y, wts, pick, where, lo, hi, o); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nck_pairs_combine(int latent, const void* mine, const void* peer, const int* pick, const unsigned* where, int lo,
                                   int hi, const float* wn, float eps, void* out, int rows, void* stream) {
    if (rows <= 0) return 0;
    const __nv_bfloat16 *m = (const __nv_bfloat16*)mine, *q = (const __nv_bfloat16*)peer;
    __nv_bfloat16* o = (__nv_bfloat16*)out;
    switch (latent) {
        case 768: combine_kernel<768><<<rows, 768 / 8, 0, gb_stream(stream)>>>(m, q, pick, where, lo, hi, wn, eps, o); break;
        case 1536: combine_kernel<1536><<<rows, 1536 / 8, 0, gb_stream(stream)>>>(m, q, pick, where, lo, hi, wn, eps, o); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}
