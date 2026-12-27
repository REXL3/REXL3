// gb-nvcc: --fmad=false
// Wide residual (NemoChonk): three bf16 streams a token, of width D = 3072 (Nano) or 5632 (Flash); a sublayer reads a learned mix of them through an
// RMS norm and writes its update back with a learned gain and a learned decay per stream. Also the dynamic FP8 activation
// rounding the model applies to the input of some linears.
//
// The factors are constants of a sublayer and are computed on the host at load (crates/cuda/src/wres.rs):
//   read    f[s]  = bf16(sigmoid(read_logit[s]))
//   write   wf[s] = 2 * sigmoid(write_logit[s]);   rf[s] = 1 - max_forget * sigmoid(-retention_logit[s])
//
// Per token (everything is row-local; one arithmetic for decode, verify window and prefill):
//   write   u = update (+ extra, added in fp32);  x[s] = bf16(fma(u, wf[s], x[s] * rf[s]))
//   read    m = bf16(fma(f[2], x[2], fma(f[1], x[1], fma(f[0], x[0], 0))))
//           var = sum(m^2) / D;  r = 1 / sqrt(var + eps);  y = bf16((m * r) * w)
//           sum(m^2): a thread owns 8 consecutive values, t = ((((((m0^2 + m1^2) + m2^2) + ...) + m7^2);
//                     a warp's 32 threads reduce by the butterfly p[l] = p[l] + p[l ^ b] for b = 16, 8, 4, 2, 1;
//                     the D / 256 warp sums (12 or 22) are added in warp order, ((w0 + w1) + w2) + ....
//   fp8     (optional, after a read; also alone) per 32 consecutive values: amax = max |y|;
//           byte = the biased exponent of fl32(amax * fl32(1/448)), plus one when its mantissa is not zero (a subnormal
//           product: plus one only past half the smallest normal), at most 254; byte 0 writes zeros;
//           y = e4m3(y * 2^(127 - byte)) * 2^(byte - 127), e4m3 = clamp to +-448, round to 3 mantissa bits (ties to even),
//           steps of 2^-9 below 2^-6. The result is exact in bf16.
// A read that follows a write in the same launch takes the rounded bf16 stream values, as a separate launch would.
// The file is compiled with --fmad=false: the compiler fuses nothing; the two written fma are the model's.
//
// The arithmetic was agreed with the quantizer's host teacher from a reading of the model vendor's Apache-2.0 reference
// server (a specification only; no code is taken from it). See THIRD_PARTY_NOTICES.md.
//
// streams bf16 [rows][3][D]; update, extra, y bf16 [rows][D]; w f32 [D].

#include "common.cuh"
#include <cuda_bf16.h>

namespace {

constexpr int NSTR = 3;   // streams
constexpr int MAX_READS = 2;
// threads a block for streams D wide: a thread owns 8 values (12 warps at 3072, 22 at 5632), 4 neighbouring lanes one
// 32-value fp8 block
template <int D>
constexpr int THREADS = D / 8;

struct Write {
    const __nv_bfloat16* update;  // nullptr: no write
    const __nv_bfloat16* extra;   // nullptr: one update
    float wf[NSTR], rf[NSTR];
};

struct Read {
    __nv_bfloat16* y;
    const float* w;
    float f[NSTR];
    float eps;
    int fp8;
};

struct Reads {
    int n;
    Read r[MAX_READS];
};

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

// Rounds x to bf16 in place and stores it.
__device__ __forceinline__ void round_store8(__nv_bfloat16* p, float (&x)[8]) {
    unsigned u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
        u[i] = *reinterpret_cast<const unsigned*>(&a);
        x[2 * i] = __low2float(a);
        x[2 * i + 1] = __high2float(a);
    }
    *reinterpret_cast<uint4*>(p) = make_uint4(u[0], u[1], u[2], u[3]);
}

// x clamped to +-448 and rounded to the E4M3 grid, ties to even.
__device__ __forceinline__ float e4m3(float x) {
    const float a = fminf(fabsf(x), 448.0f);
    const int e = max((int)(__float_as_uint(a) >> 23) - 127, -6);
    const float step = __uint_as_float((unsigned)(e - 3 + 127) << 23);
    return copysignf(rintf(a / step) * step, x);
}

// The fp8 activation rounding of the 8 values of a thread; lanes 4g..4g+3 of a warp own one 32-value block.
__device__ __forceinline__ void act_quant8(float (&y)[8]) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
    const unsigned ex = (bits >> 23) & 0xffu, man = bits & 0x7fffffu;
    const unsigned byte = min(ex + ((man != 0u && (ex != 0u || man > 0x400000u)) ? 1u : 0u), 254u);
    const float inv = __uint_as_float((254u - byte) << 23), scale = __uint_as_float(byte << 23);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = byte ? e4m3(y[i] * inv) * scale : 0.0f;
}

// One block a row: an optional write, then up to two reads of the (written) streams.
template <int D>
__global__ void __launch_bounds__(THREADS<D>) wres_step_kernel(__nv_bfloat16* __restrict__ streams, Write wr, Reads rd) {
    constexpr int NW = THREADS<D> / 32;
    static_assert(D % 256 == 0 && THREADS<D> <= 1024, "whole warps of 256 values in one block");
    __shared__ float wsum[MAX_READS][NW];
    const size_t row = blockIdx.x;
    const int at = threadIdx.x * 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __nv_bfloat16* sp = streams + row * (NSTR * D) + at;
    float x[NSTR][8];
#pragma unroll
    for (int s = 0; s < NSTR; ++s) load8(sp + s * D, x[s]);
    if (wr.update) {
        float u[8];
        load8(wr.update + row * D + at, u);
        if (wr.extra) {
            float e[8];
            load8(wr.extra + row * D + at, e);
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = u[i] + e[i];
        }
#pragma unroll
        for (int s = 0; s < NSTR; ++s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[s][i] = __fmaf_rn(u[i], wr.wf[s], x[s][i] * wr.rf[s]);
            round_store8(sp + s * D, x[s]);
        }
    }
    if (rd.n == 0) return;
    float m[MAX_READS][8];
#pragma unroll
    for (int k = 0; k < MAX_READS; ++k) {
        if (k < rd.n) {
            float t = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __fmaf_rn(rd.r[k].f[0], x[0][i], 0.0f);
                v = __fmaf_rn(rd.r[k].f[1], x[1][i], v);
                v = __fmaf_rn(rd.r[k].f[2], x[2][i], v);
                v = __bfloat162float(__float2bfloat16_rn(v));
                m[k][i] = v;
                t = i ? t + v * v : v * v;
            }
#pragma unroll
            for (int b = 16; b; b >>= 1) t = t + __shfl_xor_sync(0xffffffffu, t, b);
            if (lane == 0) wsum[k][warp] = t;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < MAX_READS; ++k) {
        if (k < rd.n) {
            float ss = wsum[k][0];
#pragma unroll
            for (int w = 1; w < NW; ++w) ss = ss + wsum[k][w];
            const float r = 1.0f / sqrtf(ss / (float)D + rd.r[k].eps);
            float y[8];
            const float4 w0 = *reinterpret_cast<const float4*>(rd.r[k].w + at);
            const float4 w1 = *reinterpret_cast<const float4*>(rd.r[k].w + at + 4);
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = (m[k][i] * r) * wv[i];
            __nv_bfloat16* yp = rd.r[k].y + row * D + at;
            if (rd.r[k].fp8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
                act_quant8(y);
            }
            round_store8(yp, y);
        }
    }
}

// The embedding row copied into the three streams.
template <int D>
__global__ void __launch_bounds__(THREADS<D>) wres_fill_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ streams) {
    const size_t row = blockIdx.x;
    const int at = threadIdx.x * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(x + row * D + at);
#pragma unroll
    for (int s = 0; s < NSTR; ++s) *reinterpret_cast<uint4*>(streams + row * (NSTR * D) + s * D + at) = v;
}

// The fp8 activation rounding alone, in place, on rows of any width that is a multiple of 32: a warp per (row, 256 values).
__global__ void __launch_bounds__(128) act_quant_kernel(__nv_bfloat16* __restrict__ x, int width) {
    const size_t row = blockIdx.x;
    const int at = (blockIdx.y * 128 + threadIdx.x) * 8;
    const bool in = at < width;  // whole 4-lane groups are in or out together: width is a multiple of 32
    float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (in) load8(x + row * width + at, y);
    act_quant8(y);
    if (in) round_store8(x + row * width + at, y);
}

}  // namespace

// `dim` is the stream width, 3072 or 5632. `update` null: no write. `extra` null: one update. n_reads 0..2; read k writes y_k with factors f_k (3 floats), weight
// w_k (f32 [dim]), eps_k, and the fp8 activation rounding when fp8_k != 0.
GB_EXPORT int gb_wres_step(int dim, void* streams, const void* update, const void* extra, const float* wf, const float* rf,
                           int n_reads, void* y0, const float* w0, const float* f0, float eps0, int fp8_0, void* y1,
                           const float* w1, const float* f1, float eps1, int fp8_1, int rows, void* stream) {
    if (rows <= 0) return 0;
    if (n_reads < 0 || n_reads > MAX_READS || (!update && n_reads == 0)) return (int)cudaErrorInvalidValue;
    Write wr{};
    wr.update = (const __nv_bfloat16*)update;
    wr.extra = (const __nv_bfloat16*)extra;
    if (update) {
        for (int s = 0; s < NSTR; ++s) {
            wr.wf[s] = wf[s];
            wr.rf[s] = rf[s];
        }
    }
    Reads rd{};
    rd.n = n_reads;
    if (n_reads > 0) {
        rd.r[0].y = (__nv_bfloat16*)y0; rd.r[0].w = w0; rd.r[0].eps = eps0; rd.r[0].fp8 = fp8_0;
        for (int s = 0; s < NSTR; ++s) rd.r[0].f[s] = f0[s];
    }
    if (n_reads > 1) {
        rd.r[1].y = (__nv_bfloat16*)y1; rd.r[1].w = w1; rd.r[1].eps = eps1; rd.r[1].fp8 = fp8_1;
        for (int s = 0; s < NSTR; ++s) rd.r[1].f[s] = f1[s];
    }
    switch (dim) {
        case 3072: wres_step_kernel<3072><<<rows, THREADS<3072>, 0, gb_stream(stream)>>>((__nv_bfloat16*)streams, wr, rd); break;
        case 5632: wres_step_kernel<5632><<<rows, THREADS<5632>, 0, gb_stream(stream)>>>((__nv_bfloat16*)streams, wr, rd); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_wres_fill(int dim, const void* x, void* streams, int rows, void* stream) {
    if (rows <= 0) return 0;
    const __nv_bfloat16* in = (const __nv_bfloat16*)x;
    switch (dim) {
        case 3072: wres_fill_kernel<3072><<<rows, THREADS<3072>, 0, gb_stream(stream)>>>(in, (__nv_bfloat16*)streams); break;
        case 5632: wres_fill_kernel<5632><<<rows, THREADS<5632>, 0, gb_stream(stream)>>>(in, (__nv_bfloat16*)streams); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_wres_act_quant(void* x, int rows, int width, void* stream) {
    if (rows <= 0) return 0;
    if (width <= 0 || width % 32 != 0) return (int)cudaErrorInvalidValue;
    act_quant_kernel<<<dim3(rows, (width + 1023) / 1024), 128, 0, gb_stream(stream)>>>((__nv_bfloat16*)x, width);
    return GB_CHECK_LAUNCH();
}
