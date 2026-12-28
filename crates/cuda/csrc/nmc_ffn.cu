// gb-nvcc: --fmad=false
// Feed-forward kernels of NemoChonk that are not a linear: the mixture-of-experts router, the tanh-clamped squared ReLU
// with the model's roundings, and the weighted sum of a token's experts with the latent RMS norm. The linears between them
// (the latent projections, the experts, the shared expert, the dense feed-forward) are the engine's linear kernels.
//
// Everything is row-local and every reduction has one order fixed by the shape, so a row's bits do not depend on how many
// rows share a launch: decode, a verify window and prefill run the same arithmetic.
//
//   logits  l[e] = gate[e] . h in fp32, h and gate bf16. A lane owns 8 consecutive values of every 256 (lane L: values
//           256 c + 8 L .. + 8, c = 0 .. D / 256) and chains acc = fma(g, x, acc) over them in increasing order from 0;
//           the 32 lane sums reduce by the butterfly p[L] = p[L] + p[L ^ b], b = 16, 8, 4, 2, 1.
//   linear  the model's small bf16 linears (`gb_nmc_bf16_rows`): the logits' sums for any number n of outputs, y f32 [rows][n].
//           The sum of one output is that of mla_gated.cu's one-row kernel, bit for bit: the same chain in every lane, and lane
//           0 of the butterfly adds the same pairs as its reduction by __shfl_down_sync.
//   route   key[e] = sigmoid(l[e]) + bias[e] (the bias in score space) or l[e] + bias[e] (in logit space),
//           sigmoid(x) = 1 / (1 + exp(-x)); a NaN key counts as +infinity. The ten
//           largest keys win, in decreasing key order (IEEE total order), the lower expert first among equal keys.
//           weight[k] = (s[k] / (s[0] + s[1] + ... + s[9])) * scale with s the winners' sigmoids (no bias), summed in
//           rank order from 0.
//   act     per value, in this order, each step optional: a = bf16(x) (an fp32 input rounded first);
//           a = max(c * tanh(a * (1 / c)), 0)^2; a = bf16(a); then the FP8 activation rounding of 32 consecutive values:
//           amax = max |a|; byte = the biased exponent of fl32(amax * fl32(1/448)), plus one when its mantissa is not zero
//           (a subnormal product: plus one only past half the smallest normal), at most 254; byte 0 writes zeros;
//           a = e4m3(a * 2^(127 - byte)) * 2^(byte - 127), e4m3 = clamp to +-448, round to 3 mantissa bits (ties to even),
//           steps of 2^-9 below 2^-6. The output is bf16; an FP8-rounded value is exact in it.
//   combine z = 0; for rank k = 0..9: z = bf16(z + bf16(y[k] * weight[k])) (y fp32, the expert outputs of the token);
//           var = sum(z^2) / LAT; r = 1 / sqrt(var + eps); out = bf16(bf16(z * r) * w).
//           sum(z^2): a thread owns 8 consecutive values, t = (((z0^2 + z1^2) + z2^2) + ...) + z7^2; a warp's 32 threads
//           reduce by the butterfly above; the LAT / 256 warp sums (3 or 6) are added in order, (w0 + w1) + w2 ....
// The file is compiled with --fmad=false: the compiler fuses nothing; the one written fma (the logits chain) is the
// engine's choice of order for a sum the model does not fix.
//
// The FP8 rounding is the rule of wres.cu (the wide-residual read applies it to bf16 values); here it follows an fp32
// activation. The arithmetic was agreed with the quantizer's host teacher from a reading of the model vendor's Apache-2.0
// reference server (a specification only; no code is taken from it). See THIRD_PARTY_NOTICES.md.
//
// The model width D is 3072 or 5632 and the latent width LAT 768 or 1536 (NemoChonk Nano, Flash), both template parameters.
// h bf16 [rows][D]; gate bf16 [512][D]; logits f32 [rows][512]; bias f32 [512]; pick i32 [rows][10];
// weights f32 [rows][10]; y f32 [rows][10][LAT]; norm weight f32 [LAT]; combine output bf16 [rows][LAT].

#include "common.cuh"
#include "nmc_act.cuh"
#include <cuda_bf16.h>

namespace {

constexpr int NE = 512;     // experts
constexpr int TOPK = 10;    // experts a token
constexpr int LOGIT_RB = 8; // rows a block of the logits kernel carries
static_assert(NE % 32 == 0 && TOPK <= 32, "the lane layouts below");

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

// Rounds x to bf16 and stores it.
__device__ __forceinline__ void round_store8(__nv_bfloat16* p, const float (&x)[8]) {
    unsigned u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
        u[i] = *reinterpret_cast<const unsigned*>(&a);
    }
    *reinterpret_cast<uint4*>(p) = make_uint4(u[0], u[1], u[2], u[3]);
}

__device__ __forceinline__ float butterfly(float t) {
#pragma unroll
    for (int b = 16; b > 0; b >>= 1) t = t + __shfl_xor_sync(0xffffffffu, t, b);
    return t;
}

// ------------------------------------------------------------------------------------------------------------ router

// y[rows][n] = x . w^T in fp32 for bf16 x [rows][D] and w [n][D]. A warp per output, 8 outputs a block; a block carries up to
// LOGIT_RB rows so the weights are read once for them. n need not be a multiple of 8: a warp past the last output leaves whole.
template <int D>
__device__ __forceinline__ void rows_dot(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                         float* __restrict__ y, int rows, int n) {
    static_assert(D % 256 == 0, "a lane owns 8 of every 256 values");
    const int lane = threadIdx.x & 31, e = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (e >= n) return;
    const int r0 = blockIdx.y * LOGIT_RB, nr = min(LOGIT_RB, rows - r0);
    const __nv_bfloat16* g = w + (size_t)e * D;
    float acc[LOGIT_RB];
#pragma unroll
    for (int r = 0; r < LOGIT_RB; ++r) acc[r] = 0.0f;
    for (int c = 0; c < D / 256; ++c) {
        const int at = c * 256 + lane * 8;
        float wv[8];
        load8(g + at, wv);
#pragma unroll
        for (int r = 0; r < LOGIT_RB; ++r) {
            if (r < nr) {
                float xv[8];
                load8(x + (size_t)(r0 + r) * D + at, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(wv[i], xv[i], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < LOGIT_RB; ++r) {
        const float t = butterfly(acc[r]);
        if (lane == 0 && r < nr) y[(size_t)(r0 + r) * n + e] = t;
    }
}

template <int D>
__global__ void __launch_bounds__(256) router_logits_kernel(const __nv_bfloat16* __restrict__ h,
                                                            const __nv_bfloat16* __restrict__ gate,
                                                            float* __restrict__ logits, int rows) {
    rows_dot<D>(h, gate, logits, rows, NE);
}

// The same sums for any number of outputs, under its own name so that a trace tells it from the router.
template <int D>
__global__ void __launch_bounds__(256) bf16_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        float* __restrict__ y, int rows, int n) {
    rows_dot<D>(x, w, y, rows, n);
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// A float as an unsigned that orders like the IEEE total order; a NaN is +infinity.
__device__ __forceinline__ unsigned key_code(float k) {
    const unsigned b = (k != k) ? 0x7f800000u : __float_as_uint(k);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// A warp per row. Lane L holds experts L + 32 j. A candidate is (key code, ~id) as one 64-bit number, so the largest
// candidate is the largest key and, among equal keys, the lowest id; a taken candidate becomes 0 (no live one is 0).
// LOGIT_BIAS: the bias is added to the logit, not to its sigmoid. The weights are the unbiased sigmoids either way.
template <bool LOGIT_BIAS>
__global__ void __launch_bounds__(32) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   float scale, int* __restrict__ pick, float* __restrict__ wts) {
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + row * NE;
    unsigned long long cand[NE / 32];
#pragma unroll
    for (int j = 0; j < NE / 32; ++j) {
        const int id = lane + 32 * j;
        const float key = LOGIT_BIAS ? lg[id] + bias[id] : sigmoid_f(lg[id]) + bias[id];
        cand[j] = ((unsigned long long)key_code(key) << 32) | (unsigned long long)(~(unsigned)id);
    }
    int my_id = 0;
    float my_sig = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        unsigned long long best = 0;
#pragma unroll
        for (int j = 0; j < NE / 32; ++j) best = cand[j] > best ? cand[j] : best;
#pragma unroll
        for (int b = 16; b > 0; b >>= 1) {
            const unsigned long long o = ((unsigned long long)__shfl_xor_sync(0xffffffffu, (unsigned)(best >> 32), b) << 32) |
                                         (unsigned long long)__shfl_xor_sync(0xffffffffu, (unsigned)best, b);
            best = o > best ? o : best;
        }
#pragma unroll
        for (int j = 0; j < NE / 32; ++j)
            if (cand[j] == best) cand[j] = 0;
        if (lane == k) {
            my_id = (int)(~(unsigned)best);
            my_sig = sigmoid_f(lg[my_id]);  // in score space the expression of the key: the same bits
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) sum = sum + __shfl_sync(0xffffffffu, my_sig, k);
    if (lane < TOPK) {
        pick[row * TOPK + lane] = my_id;
        wts[row * TOPK + lane] = (my_sig / sum) * scale;
    }
}

// -------------------------------------------------------------------------------------------------------- activation

struct ActMode {
    int pre_round, act, post_round, fp8;
    float c, inv_c;
};

// 1,024 values a block: a thread owns 8, so 4 neighbouring lanes own one 32-value fp8 block. Threads past the width
// compute on zeros and store nothing (whole 4-lane groups are in or out together: the width is a multiple of 32).
template <typename T>
__global__ void __launch_bounds__(128) act_kernel(const T* __restrict__ in, __nv_bfloat16* __restrict__ out, int width,
                                                  ActMode m) {
    const size_t row = blockIdx.x;
    const int at = (blockIdx.y * 128 + threadIdx.x) * 8;
    const bool inside = at < width;
    float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (inside) load8(in + row * width + at, y);
    if (m.pre_round) {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = rbf(y[i]);
    }
    if (m.act) {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = nmc::relu2c(y[i], m.c, m.inv_c);
    }
    if (m.post_round) {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = rbf(y[i]);
    }
    if (m.fp8) nmc::fp8_block<8>(y);
    if (inside) round_store8(out + row * width + at, y);
}

// ----------------------------------------------------------------------------------------------------------- combine

// A block per token: LAT / 8 threads (96 or 192), 8 latent values each.
template <int LAT>
__global__ void __launch_bounds__(LAT / 8) combine_norm_kernel(const float* __restrict__ y, const float* __restrict__ wts,
                                                               const float* __restrict__ wn, float eps,
                                                               __nv_bfloat16* __restrict__ out) {
    static_assert(LAT % 256 == 0, "whole warps of 256 values");
    __shared__ float wsum[LAT / 256];
    const size_t row = blockIdx.x;
    const int at = threadIdx.x * 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float z[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float w = wts[row * TOPK + k];
        float v[8];
        load8(y + (row * TOPK + k) * LAT + at, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) z[i] = rbf(z[i] + rbf(v[i] * w));
    }
    float t = z[0] * z[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) t = t + z[i] * z[i];
    t = butterfly(t);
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

GB_EXPORT int gb_nmc_router_logits(int dim, const void* h, const void* gate, float* logits, int rows, void* stream) {
    if (rows <= 0) return 0;
    const dim3 grid(NE / 8, (rows + LOGIT_RB - 1) / LOGIT_RB);
    const __nv_bfloat16 *x = (const __nv_bfloat16*)h, *g = (const __nv_bfloat16*)gate;
    switch (dim) {
        case 3072: router_logits_kernel<3072><<<grid, 256, 0, gb_stream(stream)>>>(x, g, logits, rows); break;
        case 5632: router_logits_kernel<5632><<<grid, 256, 0, gb_stream(stream)>>>(x, g, logits, rows); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nmc_bf16_rows(int dim, const void* x, const void* w, float* y, int rows, int n, void* stream) {
    if (rows < 0 || n < 1) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const dim3 grid((n + 7) / 8, (rows + LOGIT_RB - 1) / LOGIT_RB);
    const __nv_bfloat16 *a = (const __nv_bfloat16*)x, *b = (const __nv_bfloat16*)w;
    switch (dim) {
        case 3072: bf16_rows_kernel<3072><<<grid, 256, 0, gb_stream(stream)>>>(a, b, y, rows, n); break;
        case 5632: bf16_rows_kernel<5632><<<grid, 256, 0, gb_stream(stream)>>>(a, b, y, rows, n); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

// `logit_bias` != 0: the keys are logit + bias; else sigmoid(logit) + bias.
GB_EXPORT int gb_nmc_route(int logit_bias, const float* logits, const float* bias, float scale, int* pick, float* wts, int rows,
                           void* stream) {
    if (rows <= 0) return 0;
    if (logit_bias)
        route_kernel<true><<<rows, 32, 0, gb_stream(stream)>>>(logits, bias, scale, pick, wts);
    else
        route_kernel<false><<<rows, 32, 0, gb_stream(stream)>>>(logits, bias, scale, pick, wts);
    return GB_CHECK_LAUNCH();
}

// `in` f32 (in_f32 != 0) or bf16 [rows][width]; `out` bf16 [rows][width], and may be `in` when that is bf16.
GB_EXPORT int gb_nmc_act(const void* in, int in_f32, void* out, int rows, int width, int pre_round, int act,
                         int post_round, int fp8, float clamp, void* stream) {
    if (rows <= 0) return 0;
    if (width <= 0 || width % 32 != 0 || (act && !(clamp > 0.0f))) return (int)cudaErrorInvalidValue;
    ActMode m{pre_round, act, post_round, fp8, clamp, act ? 1.0f / clamp : 0.0f};
    const dim3 grid(rows, (width + 1023) / 1024);
    if (in_f32)
        act_kernel<float><<<grid, 128, 0, gb_stream(stream)>>>((const float*)in, (__nv_bfloat16*)out, width, m);
    else
        act_kernel<__nv_bfloat16><<<grid, 128, 0, gb_stream(stream)>>>((const __nv_bfloat16*)in, (__nv_bfloat16*)out,
                                                                       width, m);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nmc_combine_norm(int latent, const float* y, const float* wts, const float* wn, float eps, void* out, int rows,
                                  void* stream) {
    if (rows <= 0) return 0;
    switch (latent) {
        case 768: combine_norm_kernel<768><<<rows, 768 / 8, 0, gb_stream(stream)>>>(y, wts, wn, eps, (__nv_bfloat16*)out); break;
        case 1536: combine_norm_kernel<1536><<<rows, 1536 / 8, 0, gb_stream(stream)>>>(y, wts, wn, eps, (__nv_bfloat16*)out); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}
