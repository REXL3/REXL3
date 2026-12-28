// gb-nvcc: --fmad=false
// The NemoChonk MTP drafter's glue on the device: its plain RMS norms (with the sums around them) and the head's argmax with
// the gap to the runner-up, so a draft round runs with no host step between its parts. The host glue
// (`gb_model::families::nemochonk::mtp`) is the specification and the test oracle; every value here has its bits.
//
//   norm    x per row of D (3072 or 5632), in one of three forms: x = a[src] (bf16; `src` an optional row index into a, e.g. the trunk's
//           hidden rows or an embedding table), x = a + b (bf16 + bf16 in fp32, also writing aux = bf16(x)), or
//           x = bf16(a + b) + c (fp32). Then var = (((x0^2 + x1^2) + x2^2) + ...) / D summed in order from 0 by one
//           thread (the host's sequential sum), r = 1 / sqrt(var + eps), out = bf16(bf16(x * r) * w) with w fp32; every
//           operation is the correctly rounded IEEE one (division, square root and products written as such).
//   argmax  per row of `vocab` fp32 logits: the largest non-NaN value, the lowest index holding it (index 0 when no value
//           exceeds -inf), and margin = that value - the largest non-NaN value at any other index (-inf when none). This is
//           the host's one-pass scan exactly (a value equal to the leader becomes the runner-up), computed as two exact
//           max reductions.
//
// The file is compiled with --fmad=false: nothing is fused.

#include "common.cuh"
#include <cuda_bf16.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace {

constexpr int NT = 256;
constexpr int AT = 1024;

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// round to nearest even (the host's `bf16`); NaN stays NaN
__device__ __forceinline__ uint16_t to_bf(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((b >> 16) | 0x40);
    b = b + 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}

// mode 0: x = a[src[row] or row]; mode 1: x = a + b, aux = bf16(x); mode 2: x = bf16(a + b) + c
template <int D>
__global__ void norm_kernel(int mode, const uint16_t* __restrict__ a, long long a_stride, const int* __restrict__ src,
                            const uint16_t* __restrict__ b, const uint16_t* __restrict__ c, const float* __restrict__ w, float eps,
                            uint16_t* __restrict__ out, long long out_stride, uint16_t* __restrict__ aux) {
    __shared__ float x[D];
    __shared__ float r;
    const int row = blockIdx.x;
    const long long ar = (long long)(src ? src[row] : row) * a_stride;
    const long long rr = (long long)row * D;
    for (int i = threadIdx.x; i < D; i += NT) {
        float v = bf(a[ar + i]);
        if (mode == 1) {
            v = __fadd_rn(v, bf(b[rr + i]));
            aux[rr + i] = to_bf(v);
        } else if (mode == 2) {
            v = __fadd_rn(bf(to_bf(__fadd_rn(v, bf(b[rr + i])))), bf(c[rr + i]));
        }
        x[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < D; ++i) s = __fadd_rn(s, __fmul_rn(x[i], x[i]));
        const float var = __fdiv_rn(s, (float)D);
        r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    }
    __syncthreads();
    const float rv = r;
    for (int i = threadIdx.x; i < D; i += NT) {
        out[(long long)row * out_stride + i] = to_bf(__fmul_rn(bf(to_bf(__fmul_rn(x[i], rv))), w[i]));
    }
}

// (value, index) of the larger; the lower index among equal values. NaN never enters.
__device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

__global__ void argmax_kernel(const float* __restrict__ logits, int vocab, int* __restrict__ pick, float* __restrict__ margin,
                              int stride, int* __restrict__ next) {
    __shared__ float sv[AT];
    __shared__ int si[AT];
    const int row = blockIdx.x, t = threadIdx.x;
    const float* l = logits + (size_t)row * vocab;
    float v = -INFINITY;
    int i = INT_MAX;
    for (int k = t; k < vocab; k += AT) {
        const float x = l[k];
        if (x == x && x > -INFINITY) better(v, i, x, k);
    }
    sv[t] = v;
    si[t] = i;
    __syncthreads();
    for (int s = AT / 2; s > 0; s >>= 1) {
        if (t < s) {
            float a = sv[t];
            int ai = si[t];
            better(a, ai, sv[t + s], si[t + s]);
            sv[t] = a;
            si[t] = ai;
        }
        __syncthreads();
    }
    const float lead = sv[0];
    const int best = si[0] == INT_MAX ? 0 : si[0];
    __syncthreads();
    float m2 = -INFINITY;
    for (int k = t; k < vocab; k += AT) {
        const float x = l[k];
        if (k != best && x == x && x > m2) m2 = x;
    }
    sv[t] = m2;
    __syncthreads();
    for (int s = AT / 2; s > 0; s >>= 1) {
        if (t < s && sv[t + s] > sv[t]) sv[t] = sv[t + s];
        __syncthreads();
    }
    if (t == 0) {
        const size_t o = (size_t)row * stride;
        pick[o] = best;
        margin[o] = __fsub_rn(lead, sv[0]);
        if (next) next[row] = best;
    }
}

}  // namespace

// a bf16 rows of stride a_stride (elements); src i32 [rows] or null; b, c bf16 [rows][dim] (modes 1, 2); w f32 [dim];
// out bf16 rows of stride out_stride; aux bf16 [rows][dim] (mode 1); dim 3072 or 5632.
GB_EXPORT int gb_nck_mtp_norm(int dim, int mode, const void* a, long long a_stride, const int* src, const void* b, const void* c,
                              const float* w, float eps, void* out, long long out_stride, void* aux, int rows, void* stream) {
    if (rows < 0 || mode < 0 || mode > 2 || a_stride < dim || out_stride < dim) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (!a || !w || !out || (mode >= 1 && !b) || (mode == 1 && !aux) || (mode == 2 && !c)) return (int)cudaErrorInvalidValue;
    const auto launch = [&](auto d) {
        norm_kernel<decltype(d)::value><<<rows, NT, 0, gb_stream(stream)>>>(
            mode, (const uint16_t*)a, a_stride, src, (const uint16_t*)b, (const uint16_t*)c, w, eps, (uint16_t*)out, out_stride,
            (uint16_t*)aux);
    };
    switch (dim) {
        case 3072: launch(std::integral_constant<int, 3072>{}); break;
        case 5632: launch(std::integral_constant<int, 5632>{}); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

// logits f32 [rows][vocab]; pick i32 and margin f32 written at row * stride; next i32 [rows] (or null) also takes the pick.
GB_EXPORT int gb_nck_mtp_argmax(const float* logits, int vocab, int rows, int* pick, float* margin, int stride, int* next,
                                void* stream) {
    if (rows < 0 || vocab <= 0 || stride < 1) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (!logits || !pick || !margin) return (int)cudaErrorInvalidValue;
    argmax_kernel<<<rows, AT, 0, gb_stream(stream)>>>(logits, vocab, pick, margin, stride, next);
    return GB_CHECK_LAUNCH();
}
