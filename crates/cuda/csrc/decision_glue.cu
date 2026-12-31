// gb-nvcc: --fmad=false
// Nemotron 3.5 Decision 8B: the glue of the bidirectional prefill between its linears, attention and RoPE.
//
// Embedding gather, RMSNorm, the activation quantizer in front of every projection, the output scale, the residual
// add, SwiGLU and the readout-row gather. Activations between kernels are fp32. The projections themselves run on
// `gb_bf16_linear` (csrc/dsv4_bf16.cu, fp16 operands on the tensor cores, fp32 accumulation), so the quantizer writes
// fp16.
//
// The quantizer is the checkpoint's own arithmetic (ModelOpt static activation quantization, as vLLM's
// `scaled_fp8_quant` and `scaled_fp4_quant` evaluate it), and every value it writes is exactly representable in fp16:
//   * FP8 projection: q = e4m3(clamp(x * (1 / input_scale), +-448)), round to nearest even;
//   * NVFP4 projection, per 16 inputs: sf = e4m3((1 / input_scale) * (max|x| * (1 / 6))),
//     q = e2m1(x * (1 / (sf * input_scale))) * sf, both round to nearest even, e2m1 saturating at 6;
//   * BF16 projection (the BF16 checkpoint, and the head): q = x clamped to the fp16 range.
// The GEMM then multiplies quantized activations by the stored quantized weights; `input_scale` and the weight's tensor
// scale are one fp32 factor applied to its fp32 output (`decision_scale_k`, `decision_axpy_k`). The two reciprocals of
// the NVFP4 path are exact fp32 divisions here where vLLM's kernel uses the approximate reciprocal instruction, so a
// block scale can differ from vLLM's by one E4M3 step at a rounding boundary.
//
// Conventions, as in glue.cu: --fmad=false, so every `a * b + c` is two rounded operations; reductions have a fixed
// order that depends on the row length alone (a row's bits do not depend on the other rows of the launch); a NaN input
// stays a NaN (no fminf/fmaxf on data). `gb_cuda::decision_glue` holds a host twin of every kernel, written with the
// same operations in the same order; only `expf` in SwiGLU differs between the device's and the host's math library.
#include "common.cuh"
#include <math.h>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int ERR_INVALID = 1;  // cudaErrorInvalidValue
constexpr int NT = 128;         // threads of a row block (RMSNorm)
constexpr int ET = 256;         // threads of an elementwise block
constexpr int QBLOCK = 16;      // inputs of one NVFP4 scale

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }

// Round to the nearest E4M3 value, ties to even, saturating at +-448 (float8_e4m3fn has no infinity). A NaN stays NaN.
__device__ __forceinline__ float e4m3_rne(float x) {
    const float ax = fabsf(x);
    if (ax != ax) return x;
    float q;
    if (ax >= 448.0f) {
        q = 448.0f;
    } else if (ax < 0.015625f) {
        q = rintf(ax * 512.0f) * 0.001953125f;  // below 2^-6 the grid is the multiples of 2^-9
    } else {
        const u32 e = (__float_as_uint(ax) >> 23) & 0xffu;        // biased exponent of a normal fp32
        const float step = __uint_as_float((e - 3u) << 23);       // three mantissa bits: 2^(exponent - 3)
        q = rintf(ax / step) * step;
    }
    return x < 0.0f ? -q : q;
}

// Round to the nearest E2M1 value {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code, saturating at +-6.
__device__ __forceinline__ float e2m1_rne(float x) {
    const float ax = fabsf(x);
    if (ax != ax) return x;
    float q;
    if (ax <= 0.25f) q = 0.0f;
    else if (ax < 0.75f) q = 0.5f;
    else if (ax <= 1.25f) q = 1.0f;
    else if (ax < 1.75f) q = 1.5f;
    else if (ax <= 2.5f) q = 2.0f;
    else if (ax < 3.5f) q = 3.0f;
    else if (ax <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return x < 0.0f ? -q : q;
}

// out[r, c] = table[ids[r], c] widened to fp32; an id outside the table gives a zero row (the launcher's caller checks ids).
__global__ void __launch_bounds__(ET) decision_embed_k(const u16* __restrict__ table,
                                                       const u32* __restrict__ ids,
                                                       float* __restrict__ out,
                                                       int rows,
                                                       int hidden,
                                                       int vocab) {
    const size_t i = (size_t)blockIdx.x * ET + threadIdx.x;
    if (i >= (size_t)rows * hidden) return;
    const size_t r = i / hidden;
    const size_t c = i % hidden;
    const u32 id = ids[r];
    out[i] = id < (u32)vocab ? bf2f(table[(size_t)id * hidden + c]) : 0.0f;
}

// out[r, c] = (x[r, c] * inv) * w[c], inv = 1 / sqrt(sum_c x[r, c]^2 / dim + eps).
// One block per row. Thread t sums the squares of columns t, t + 128, ... in ascending order; the 32 lanes of a warp are
// added by the xor butterfly 16, 8, 4, 2, 1 and the four warps in order.
__global__ void __launch_bounds__(NT) decision_rmsnorm_k(const float* __restrict__ x,
                                                         const float* __restrict__ w,
                                                         float* __restrict__ out,
                                                         int dim,
                                                         float eps) {
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int c = tid; c < dim; c += NT) {
        const float v = xr[c];
        ss += v * v;
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float sm[NT / 32];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    float total = sm[0];
#pragma unroll
    for (int q = 1; q < NT / 32; ++q) total += sm[q];
    const float inv = 1.0f / sqrtf(total / (float)dim + eps);
    float* outr = out + (size_t)blockIdx.x * dim;
    for (int c = tid; c < dim; c += NT) outr[c] = (xr[c] * inv) * w[c];
}

// The activation quantizer: one thread per 16 inputs. mode 0 plain, 1 FP8, 2 NVFP4 (see the file header).
// `inv_scale` is 1 / input_scale and `rscale` is 1 / inv_scale, both rounded once on the host.
__global__ void __launch_bounds__(ET) decision_act_quant_k(const float* __restrict__ x,
                                                           __half* __restrict__ y,
                                                           size_t blocks,
                                                           int mode,
                                                           float inv_scale,
                                                           float rscale) {
    const size_t b = (size_t)blockIdx.x * ET + threadIdx.x;
    if (b >= blocks) return;
    const float* xb = x + b * QBLOCK;
    __half* yb = y + b * QBLOCK;
    if (mode == 0) {
#pragma unroll
        for (int i = 0; i < QBLOCK; ++i) {
            float v = xb[i];
            if (v > 65504.0f) v = 65504.0f;
            else if (v < -65504.0f) v = -65504.0f;
            yb[i] = __float2half_rn(v);
        }
    } else if (mode == 1) {
#pragma unroll
        for (int i = 0; i < QBLOCK; ++i) {
            float v = xb[i] * inv_scale;
            if (v > 448.0f) v = 448.0f;
            else if (v < -448.0f) v = -448.0f;
            yb[i] = __float2half_rn(e4m3_rne(v));
        }
    } else {
        float peak = 0.0f;
        bool bad = false;
#pragma unroll
        for (int i = 0; i < QBLOCK; ++i) {
            const float a = fabsf(xb[i]);
            if (a != a) bad = true;
            if (a > peak) peak = a;
        }
        const float sf = e4m3_rne(inv_scale * (peak * (1.0f / 6.0f)));
        const float out_scale = sf != 0.0f ? 1.0f / (sf * rscale) : 0.0f;
#pragma unroll
        for (int i = 0; i < QBLOCK; ++i) {
            const float q = e2m1_rne(xb[i] * out_scale) * sf;
            yb[i] = __float2half_rn(bad ? NAN : q);
        }
    }
}

// y[i] *= s
__global__ void __launch_bounds__(ET) decision_scale_k(float* __restrict__ y, size_t n, float s) {
    const size_t i = (size_t)blockIdx.x * ET + threadIdx.x;
    if (i < n) y[i] = y[i] * s;
}

// h[i] += y[i] * s
__global__ void __launch_bounds__(ET) decision_axpy_k(float* __restrict__ h, const float* __restrict__ y, size_t n, float s) {
    const size_t i = (size_t)blockIdx.x * ET + threadIdx.x;
    if (i < n) {
        const float t = y[i] * s;
        h[i] = h[i] + t;
    }
}

// g[i] = silu(g[i]) * u[i], silu(x) = x / (1 + exp(-x)) with the accurate expf.
__global__ void __launch_bounds__(ET) decision_swiglu_k(float* __restrict__ g, const float* __restrict__ u, size_t n) {
    const size_t i = (size_t)blockIdx.x * ET + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        const float s = x / (1.0f + expf(-x));
        g[i] = s * u[i];
    }
}

// dst[i, :] = src[idx[i], :]
__global__ void __launch_bounds__(ET) decision_gather_k(const float* __restrict__ src,
                                                        const u32* __restrict__ idx,
                                                        float* __restrict__ dst,
                                                        int n,
                                                        int width) {
    const size_t i = (size_t)blockIdx.x * ET + threadIdx.x;
    if (i >= (size_t)n * width) return;
    dst[i] = src[(size_t)idx[i / width] * width + i % width];
}

inline unsigned blocks_of(size_t n) { return (unsigned)((n + ET - 1) / ET); }
// one grid dimension: 2^31 - 1 blocks of 256 threads
inline bool fits(size_t n) { return n > 0 && (n + ET - 1) / ET <= 0x7fffffffull; }

}  // namespace

GB_EXPORT int gb_decision_embed(const void* table, const void* ids, void* out, int rows, int hidden, int vocab, void* stream) {
    if (!table || !ids || !out || rows < 1 || hidden < 1 || vocab < 1 || !fits((size_t)rows * hidden)) return ERR_INVALID;
    decision_embed_k<<<blocks_of((size_t)rows * hidden), ET, 0, gb_stream(stream)>>>(
        static_cast<const u16*>(table), static_cast<const u32*>(ids), static_cast<float*>(out), rows, hidden, vocab);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_rmsnorm(const void* x, const void* w, void* out, int rows, int dim, float eps, void* stream) {
    if (!x || !w || !out || rows < 1 || dim < 1 || x == out) return ERR_INVALID;
    decision_rmsnorm_k<<<(unsigned)rows, NT, 0, gb_stream(stream)>>>(
        static_cast<const float*>(x), static_cast<const float*>(w), static_cast<float*>(out), dim, eps);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_act_quant(const void* x, void* y, int rows, int cols, int mode, float inv_scale, float rscale, void* stream) {
    if (!x || !y || rows < 1 || cols < QBLOCK || cols % QBLOCK != 0 || mode < 0 || mode > 2) return ERR_INVALID;
    const size_t blocks = (size_t)rows * (cols / QBLOCK);
    if (!fits(blocks)) return ERR_INVALID;
    decision_act_quant_k<<<blocks_of(blocks), ET, 0, gb_stream(stream)>>>(
        static_cast<const float*>(x), static_cast<__half*>(y), blocks, mode, inv_scale, rscale);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_scale(void* y, size_t n, float s, void* stream) {
    if (!y || !fits(n)) return ERR_INVALID;
    decision_scale_k<<<blocks_of(n), ET, 0, gb_stream(stream)>>>(static_cast<float*>(y), n, s);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_axpy(void* h, const void* y, size_t n, float s, void* stream) {
    if (!h || !y || h == y || !fits(n)) return ERR_INVALID;
    decision_axpy_k<<<blocks_of(n), ET, 0, gb_stream(stream)>>>(static_cast<float*>(h), static_cast<const float*>(y), n, s);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_swiglu(void* g, const void* u, size_t n, void* stream) {
    if (!g || !u || g == u || !fits(n)) return ERR_INVALID;
    decision_swiglu_k<<<blocks_of(n), ET, 0, gb_stream(stream)>>>(static_cast<float*>(g), static_cast<const float*>(u), n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_decision_gather(const void* src, const void* idx, void* dst, int n, int width, void* stream) {
    if (!src || !idx || !dst || src == dst || n < 1 || width < 1 || !fits((size_t)n * width)) return ERR_INVALID;
    decision_gather_k<<<blocks_of((size_t)n * width), ET, 0, gb_stream(stream)>>>(
        static_cast<const float*>(src), static_cast<const u32*>(idx), static_cast<float*>(dst), n, width);
    return GB_CHECK_LAUNCH();
}
