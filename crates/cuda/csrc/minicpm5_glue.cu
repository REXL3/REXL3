// gb-nvcc: --fmad=false
// MiniCPM5-MoE attention glue (`src/minicpm5_glue.rs`): exact T5-style RMSNorm and the gated q projection split +
// rotate-half RoPE with no q/k norm. These are new family-local kernels; the shape-generic attention output gate is the
// existing `glue::gate_mul` and deliberately is not duplicated here.
//
// Row invariance: the norm is one block per row with a reduction order fixed by `hidden`; the rope/split kernel gives
// every (row, head, pair) to one thread. No output depends on a row's index, on `rows`, or on how rows are split across
// launches. Every multiplication and addition is separately rounded (`--fmad=false`), so the Rust mirrors reproduce the
// device bits exactly.
#include "common.cuh"

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int M5_NORM_THREADS = 256;

__device__ __forceinline__ float m5g_bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 m5g_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

// T5 RMSNorm: variance in fp32, x * inv in fp32, round that product to bf16, then multiply by the bf16 weight (widened
// to fp32) and round the result. The intermediate cast is the T5 semantic that the shape-generic fp32-weight RMSNorm
// does not implement. Thread t owns columns t, t + 256, ... in ascending order, then shared partials fold pairwise.
__global__ void __launch_bounds__(M5_NORM_THREADS) m5_rmsnorm_t5_k(const u16* __restrict__ x, const u16* __restrict__ w,
                                                                    u16* __restrict__ out, int hidden, float eps) {
    __shared__ float sm[M5_NORM_THREADS];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const u16* xr = x + (size_t)row * hidden;
    u16* yr = out + (size_t)row * hidden;
    float ss = 0.0f;
    for (int i = t; i < hidden; i += M5_NORM_THREADS) {
        const float xv = m5g_bf2f(xr[i]);
        ss = ss + xv * xv;
    }
    sm[t] = ss;
    __syncthreads();
    for (int width = M5_NORM_THREADS / 2; width > 0; width >>= 1) {
        if (t < width) sm[t] = sm[t] + sm[t + width];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(sm[0] / (float)hidden + eps);
    __syncthreads();
    for (int i = t; i < hidden; i += M5_NORM_THREADS) {
        const float xv = m5g_bf2f(xr[i]);
        const u16 pre = m5g_f2bf(xv * inv);
        yr[i] = m5g_f2bf(m5g_bf2f(pre) * m5g_bf2f(w[i]));
    }
}

// qg is [rows, heads, 2 * head_dim], with each head's first head_dim columns query and second head_dim columns its output
// gate. k is [rows, kv_heads, head_dim]. One thread handles one rotate-half pair (d, d + head_dim / 2) of one head. The
// gate half is copied bit-for-bit. cos/sin are fp32 tables [max_pos, head_dim / 2], precomputed on the host in f64.
__global__ void m5_qgate_split_rope_k(const u16* __restrict__ qg, const u16* __restrict__ k, const float* __restrict__ cosT,
                                      const float* __restrict__ sinT, const int* __restrict__ positions,
                                      u16* __restrict__ q_out, u16* __restrict__ gate_out, u16* __restrict__ k_out, int rows,
                                      int heads, int kv_heads, int head_dim, int max_pos) {
    const int half = head_dim / 2;
    const int all_heads = heads + kv_heads;
    const long long total = (long long)rows * all_heads * half;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % half);
    const long long unit = idx / half;
    const int hh = (int)(unit % all_heads);
    const int row = (int)(unit / all_heads);
    const int pos = positions[row];
    const bool valid = 0 <= pos && pos < max_pos;

    const bool is_q = hh < heads;
    const u16* src;
    u16* dst;
    if (is_q) {
        const size_t head = ((size_t)row * heads + hh);
        src = qg + head * (2 * head_dim);
        dst = q_out + head * head_dim;
        u16* gd = gate_out + head * head_dim;
        const u16* gs = src + head_dim;
        gd[d] = gs[d];
        gd[d + half] = gs[d + half];
    } else {
        const size_t head = ((size_t)row * kv_heads + (hh - heads));
        src = k + head * head_dim;
        dst = k_out + head * head_dim;
    }
    if (!valid) {
        dst[d] = 0;
        dst[d + half] = 0;
        return;
    }
    const float c = cosT[(size_t)pos * half + d];
    const float s = sinT[(size_t)pos * half + d];
    const float a = m5g_bf2f(src[d]);
    const float b = m5g_bf2f(src[d + half]);
    dst[d] = m5g_f2bf(a * c - b * s);
    dst[d + half] = m5g_f2bf(b * c + a * s);
}

}  // namespace

// x/w/out bf16. x and out are [rows, hidden], w is [hidden]. Zero rows is a no-op.
GB_EXPORT int gb_m5_rmsnorm_t5(const void* x, const void* w, void* out, int rows, int hidden, float eps, void* stream) {
    if (rows < 0 || hidden < 1) return 1;
    if (rows == 0) return 0;
    if (!x || !w || !out) return 1;
    m5_rmsnorm_t5_k<<<rows, M5_NORM_THREADS, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)w, (u16*)out, hidden, eps);
    return GB_CHECK_LAUNCH();
}

// qg bf16 [rows, heads, 2 * head_dim], k bf16 [rows, kv_heads, head_dim], positions i32 [rows], cos/sin f32
// [max_pos, head_dim / 2]; q/gate outputs bf16 [rows, heads, head_dim], k_out like k. An out-of-range position writes
// zero rotated q/k rows rather than reading outside the table (the engine's position generation is itself bounds-checked).
GB_EXPORT int gb_m5_qgate_split_rope(const void* qg, const void* k, const void* cosT, const void* sinT, const void* positions,
                                     void* q_out, void* gate_out, void* k_out, int rows, int heads, int kv_heads, int head_dim,
                                     int max_pos, void* stream) {
    if (rows < 0 || heads < 1 || kv_heads < 1 || head_dim < 2 || (head_dim & 1) || max_pos < 1) return 1;
    if (rows == 0) return 0;
    if (!qg || !k || !cosT || !sinT || !positions || !q_out || !gate_out || !k_out) return 1;
    const long long total = (long long)rows * (heads + kv_heads) * (head_dim / 2);
    if (total > (long long)INT_MAX * 256) return 1;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    m5_qgate_split_rope_k<<<blocks, threads, 0, gb_stream(stream)>>>((const u16*)qg, (const u16*)k, (const float*)cosT,
                                                                      (const float*)sinT, (const int*)positions, (u16*)q_out,
                                                                      (u16*)gate_out, (u16*)k_out, rows, heads, kv_heads,
                                                                      head_dim, max_pos);
    return GB_CHECK_LAUNCH();
}
