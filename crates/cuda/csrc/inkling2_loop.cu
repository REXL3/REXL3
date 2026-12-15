// gb-nvcc: --fmad=false
// Inkling-2-Mini (`inkling2_loop`) custom ops that the dense REXL3 kernels do not cover: RMSNorm (weighted and unweighted),
// the value norm, block and message attention residual, the rank-64 message gate, causal short convolutions (static and
// dynamic), head-wise L2 clip with optional learnable scale and log scaling, GQA attention (24 query / 8 KV heads of 128)
// with a learned relative bias, per-token attention sinks and a sigmoid output gate over bf16 or q4 paged KV, the KV write,
// softcapped SwiGLU, the FP32 top-8 router, logit softcap, and the MTP RNN step.
//
// Reference: tf_modeling_inkling2_loop.py (each kernel names its class) and inkling2_mtp.py (Inkling2MTPHead).
// The Rust host mirror and the tests live in crates/cuda/src/inkling2_loop.rs; its formulas are the same as these kernels'.
//
// Conventions (as glue.cu / dspark.cu): bf16 activations are uint16_t, math is fp32, and each op rounds to bf16 exactly where
// the reference rounds (a bf16 linear output, a bf16 clip output, a bf16 gate multiply). Compiled with --fmad=false: every
// `a * b + c` below is two separately rounded ops, so the host mirror with the same order reproduces the bits.
//
// ROW INVARIANCE: a row's output bits depend on that row alone. One CTA (or one warp) owns each row, vector or (row, head)
// pair; every reduction runs in a fixed order that depends only on the vector length (lane or thread ownership by stride, an
// xor butterfly 16..1 inside a warp, warps 0..NT/32-1 summed in order inside a block). The row count is only a grid
// dimension, never a reduction extent.
//
// Q4 KV record (kv_fmt = 1): one (token, kv head) row of 128 dims is 68 bytes. Bytes 0..63 are nibbles, dim i in byte i/2 (low
// nibble for even i), each nibble = sign bit 3 | E2M1 magnitude code. Bytes 64..67 are E8M0 group scales (one per 32 dims),
// value = 2^(b - 127). A group's scale exponent is the smallest e with 2^e >= max(amax, 1e-4) / 6 (so |x| / 2^e <= 6);
// a magnitude exactly on a rounding midpoint takes the lower code.
//
// KV cache layout (both formats): pages of 256 tokens; page p of slot s is block_table[s * max_pages + p] (s < n_slots; a slot
// outside 0..n_slots reads no keys and writes nothing). A token's row is
// [kv_heads] records: bf16 [page][256][kv_heads][128] for kv_fmt 0, bytes [page][256][kv_heads][68] for kv_fmt 1.
#include "common.cuh"
#include "keyed.cuh"
#include <math.h>
#include <stdlib.h>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;
typedef uint8_t u8;

constexpr int ERR_INVALID = 1;   // cudaErrorInvalidValue
constexpr int NORM_NT = 256;     // threads per row for the block reductions (8 warps)
constexpr int WARP_NT = 128;     // 4 warps per CTA; one (row, head) pair or vector per warp
constexpr int PAGE = 256;        // tokens per KV page (attention.cu's block size)
constexpr int HEAD_DIM = 128;    // attention head dim (fixed by the record layout)
constexpr int D_REL = 16;        // relative-bias state width (config.d_rel)
constexpr int SCONV_W = 4;       // causal short-conv taps (config.sconv_kernel_size)
constexpr int Q4_REC = 68;       // bytes per (token, kv head) q4 record
constexpr int MAX_K = 16;        // stacked states in attn_res (block states + the partial state)
constexpr int MAX_Q = 8;         // queries in attn_res
constexpr int MIX_MAX_TAPS = 16; // target hidden-state taps of the DSpark mix (4 in the checkpoint)
constexpr int MAX_RANK = 128;    // message-gate rank (config.loop_config.gate_rank = 64)
constexpr int ROUTE_NT = 256;    // threads per row in the router (8 warps) for batched rows
constexpr int ROUTE_NT_WIDE = 1024;  // threads per row for decode-sized batches (<= ROUTE_WIDE_ROWS): 32 warps, 4 experts each
constexpr int ROUTE_WIDE_ROWS = 8;
constexpr int ROUTE_MAX_E = 256; // experts the router supports (a multiple of 32)
constexpr int TOPK = 8;          // experts per token (config.num_experts_per_tok)
constexpr float RMS_EPS = 1e-6f; // config.rms_norm_eps

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }  // round to bf16 precision
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
// tanh(x / cap) * cap, the reference's Inkling2LoopSoftcap (the tanh is taken of x / cap, then scaled by cap)
__device__ __forceinline__ float softcap_f(float x, float cap) { return tanhf(x / cap) * cap; }

// Sum over a warp with the fixed xor butterfly 16, 8, 4, 2, 1; every lane ends with the same bits.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Sum over a block of NT threads: warp butterfly, then warps 0..NT/32-1 added in order. `sm` has NT/32 floats.
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < NT / 32; ++w) s = s + sm[w];
    __syncthreads();  // sm may be reused by the caller
    return s;
}

// 2^(b - 127) from an E8M0 byte (b = 0 gives 0; the reference never stores 0xFF here).
__device__ __forceinline__ float e8m0_scale(u8 b) { return __int_as_float((u32)b << 23); }

// The E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 for codes 0..7, as arithmetic (no per-lane table lookup).
__device__ __forceinline__ float e2m1_mag(int c) {
    const float e = __int_as_float(((c >> 1) + 126) << 23);  // 2^((c >> 1) - 1)
    const float v = (1.0f + 0.5f * (float)(c & 1)) * e;
    return (c < 2) ? (0.5f * (float)c) : v;
}

// The nibble of an already-scaled value q (|q| <= 6): nearest E2M1 magnitude, ties to the lower code, sign in bit 3.
// Boundaries are the midpoints 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0; a magnitude above a boundary takes the next code.
__device__ __forceinline__ int e2m1_nibble(float q) {
    const float a = fabsf(q);
    const int code = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
    return code | (q < 0.0f ? 8 : 0);
}

// The E8M0 byte of a q4 group: e = smallest integer with 2^e >= max(amax, 1e-4) / 6, read from the bits of m (exact, no log2).
__device__ __forceinline__ int q4_scale_byte(float amax) {
    const float m = __fdiv_rn(fmaxf(amax, 1e-4f), 6.0f);
    const u32 bits = __float_as_uint(m);
    int e = (int)((bits >> 23) & 0xFFu) - 127 + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    e = e < -126 ? -126 : (e > 127 ? 127 : e);
    return e + 127;
}

// ------------------------------------------------------------------------------------------------- RMSNorm family

// y = bf16((x * inv) * gamma), inv = 1 / sqrtf(ss / dim + eps), ss = sum x^2 with the block order. gamma is the checkpoint's
// bf16 RMSNorm weight (raw gamma, not gamma - 1). The reference's `self.weight * hidden` multiplies in fp32.
__global__ void __launch_bounds__(NORM_NT) rmsnorm_k(const u16* __restrict__ x, const u16* __restrict__ gamma, u16* __restrict__ y,
                                                    int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += NORM_NT) {
        const float v = bf2f(x[base + i]);
        ss = ss + v * v;
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += NORM_NT) y[base + i] = f2bf((bf2f(x[base + i]) * inv) * bf2f(gamma[i]));
}

// y = bf16((x * inv) * gamma) with x FP32: the reference's `_rms` on a float32 input (block/message residual output, gated message),
// which is not rounded to bf16 before the norm. Same reduction and multiply order as rmsnorm_k.
__device__ __forceinline__ void rmsnorm_f32in_row(const float* __restrict__ x, const u16* __restrict__ gamma, u16* __restrict__ y,
                                                  int row, int dim, float eps, float* sm) {
    const size_t base = (size_t)row * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += NORM_NT) {
        const float v = x[base + i];
        ss = ss + v * v;
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += NORM_NT) y[base + i] = f2bf((x[base + i] * inv) * bf2f(gamma[i]));
}

__global__ void __launch_bounds__(NORM_NT) rmsnorm_f32in_k(const float* __restrict__ x, const u16* __restrict__ gamma, u16* __restrict__ y,
                                                           int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    rmsnorm_f32in_row(x, gamma, y, blockIdx.x, dim, eps, sm);
}

// Up to NORM3_MAX independent rmsnorm_f32in calls of the same shape in one launch (grid (rows, n)): the q/k/v sublayer inputs of a
// layer visit. Each (row, call) runs rmsnorm_f32in_row, so every output has rmsnorm_f32in_k's bits.
constexpr int NORM3_MAX = 3;
struct Norm3 {
    const float* x[NORM3_MAX];
    const u16* gamma[NORM3_MAX];
    u16* y[NORM3_MAX];
};
__global__ void __launch_bounds__(NORM_NT) rmsnorm_f32in3_k(Norm3 a, int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const int z = blockIdx.y;
    rmsnorm_f32in_row(a.x[z], a.gamma[z], a.y[z], blockIdx.x, dim, eps, sm);
}

// y = bf16(x * inv), no gamma: the UnweightedRMSNorm of the reference over one vector of `dim` per CTA.
__global__ void __launch_bounds__(NORM_NT) unweighted_rmsnorm_k(const u16* __restrict__ x, u16* __restrict__ y, int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += NORM_NT) {
        const float v = bf2f(x[base + i]);
        ss = ss + v * v;
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += NORM_NT) y[base + i] = f2bf(bf2f(x[base + i]) * inv);
}

// ------------------------------------------------------------------------------------------- attention residuals

// Element j of stacked state k for one row: block states k < kb are bf16, state kb is the fp32 partial state. The block buffer is
// laid out [rows, slots, hidden] (slots = MAX_ATTN_RES_BLOCKS, the storage row stride), NOT [rows, kb, hidden]: a row's block k sits
// at (row * slots + k) * hidden regardless of how many blocks are live.
__device__ __forceinline__ float stacked_at(const u16* blocks, const float* partial, int row, int kb, int slots, int k, int hidden,
                                            int j) {
    return k < kb ? bf2f(blocks[((size_t)row * slots + k) * hidden + j]) : partial[(size_t)row * hidden + j];
}

// Inkling2LoopBlockAttentionResidual / Inkling2LoopMessageAttentionResidual: stacked = [block states..., partial]; each
// stacked vector is unweighted-RMS-normalised in fp32; score_{q,k} = (query_q . n_k) * hidden^-0.5; softmax over k; output_q =
// sum_k p_{q,k} n_k. One CTA per row. blocks bf16 [rows, slots, hidden] (kb <= slots live, may be 0), partial f32 [rows, hidden],
// query f32 [nq, hidden], out f32 [nq, rows, hidden] (query-major: query q of row r is out[(q * rows + r) * hidden]).
// kb + 1 <= MAX_K, nq <= MAX_Q.
__global__ void __launch_bounds__(NORM_NT) block_attn_res_k(const u16* __restrict__ blocks, const float* __restrict__ partial,
                                                           const float* __restrict__ query, float* __restrict__ out, int kb, int nq,
                                                           int slots, int hidden, float eps) {
    __shared__ float sm[NORM_NT / 32];
    __shared__ float inv[MAX_K];
    __shared__ float sc[MAX_Q * MAX_K];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int rows = gridDim.x;
    const int K = kb + 1;
    for (int k = 0; k < K; ++k) {
        float ss = 0.f;
        for (int j = tid; j < hidden; j += NORM_NT) {
            const float v = stacked_at(blocks, partial, row, kb, slots, k, hidden, j);
            ss = ss + v * v;
        }
        ss = block_sum<NORM_NT>(ss, sm);
        if (tid == 0) inv[k] = 1.0f / sqrtf(ss / (float)hidden + eps);
    }
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)hidden);  // hidden^-0.5
    for (int q = 0; q < nq; ++q) {
        for (int k = 0; k < K; ++k) {
            float acc = 0.f;
            for (int j = tid; j < hidden; j += NORM_NT) {
                const float n = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv[k];
                acc = acc + query[(size_t)q * hidden + j] * n;
            }
            acc = block_sum<NORM_NT>(acc, sm);
            if (tid == 0) sc[q * MAX_K + k] = acc * scale;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < nq; ++q) {
            float mx = sc[q * MAX_K];
            for (int k = 1; k < K; ++k) mx = fmaxf(mx, sc[q * MAX_K + k]);
            float den = 0.f;
            for (int k = 0; k < K; ++k) {
                const float e = expf(sc[q * MAX_K + k] - mx);
                sc[q * MAX_K + k] = e;
                den = den + e;
            }
            for (int k = 0; k < K; ++k) sc[q * MAX_K + k] = sc[q * MAX_K + k] / den;
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
        for (int j = tid; j < hidden; j += NORM_NT) {
            float o = 0.f;
            for (int k = 0; k < K; ++k) {
                const float n = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv[k];
                o = o + sc[q * MAX_K + k] * n;
            }
            out[((size_t)q * rows + row) * hidden + j] = o;
        }
    }
}

// Multi-CTA block_attn_res for decode-sized calls (rows <= BAR_FAST_ROWS: decode steps and verify windows). block_attn_res_k runs a
// decode row in ONE CTA, (K + nq K) block reductions back to back on one SM (11.7 us a launch at decode). Here every reduction gets a
// CTA of its own, with block_attn_res_k's tree (thread tid sums j = tid, tid + 256, ... in order, the xor butterfly, warps 0..7 in order:
// block_sum), so the bits are the same: p1 grid (K, rows) the K norms; p2 grid (nq K, rows) the scores; p3 grid (hidden / 256, rows)
// the softmax (thread 0 of every CTA, in block_attn_res_k's order) and each CTA's 256 outputs. The norms and scores go through the
// module-scope g_bar_* buffers (no allocation, graph-capturable; calls that share them are stream-ordered, as for g_mg).
constexpr int BAR_FAST_ROWS = 8;
__device__ float g_bar_inv[BAR_FAST_ROWS * MAX_K];
__device__ float g_bar_sc[BAR_FAST_ROWS * MAX_Q * MAX_K];

__global__ void __launch_bounds__(NORM_NT) bar_norm_p1_k(const u16* __restrict__ blocks, const float* __restrict__ partial, int kb,
                                                        int slots, int hidden, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const int k = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    float ss = 0.f;
    for (int j = tid; j < hidden; j += NORM_NT) {
        const float v = stacked_at(blocks, partial, row, kb, slots, k, hidden, j);
        ss = ss + v * v;
    }
    ss = block_sum<NORM_NT>(ss, sm);
    if (tid == 0) g_bar_inv[row * MAX_K + k] = 1.0f / sqrtf(ss / (float)hidden + eps);
}

__global__ void __launch_bounds__(NORM_NT) bar_score_p2_k(const u16* __restrict__ blocks, const float* __restrict__ partial,
                                                         const float* __restrict__ query, int kb, int slots, int hidden) {
    __shared__ float sm[NORM_NT / 32];
    const int K = kb + 1;
    const int q = blockIdx.x / K, k = blockIdx.x % K, row = blockIdx.y, tid = threadIdx.x;
    const float inv = g_bar_inv[row * MAX_K + k];
    const float scale = 1.0f / sqrtf((float)hidden);  // hidden^-0.5
    float acc = 0.f;
    for (int j = tid; j < hidden; j += NORM_NT) {
        const float n = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv;
        acc = acc + query[(size_t)q * hidden + j] * n;
    }
    acc = block_sum<NORM_NT>(acc, sm);
    if (tid == 0) g_bar_sc[row * MAX_Q * MAX_K + q * MAX_K + k] = acc * scale;
}

__global__ void __launch_bounds__(NORM_NT) bar_out_p3_k(const u16* __restrict__ blocks, const float* __restrict__ partial,
                                                       float* __restrict__ out, int kb, int nq, int slots, int hidden) {
    __shared__ float inv[MAX_K];
    __shared__ float sc[MAX_Q * MAX_K];
    const int row = blockIdx.y, tid = threadIdx.x;
    const int rows = gridDim.y;
    const int K = kb + 1;
    for (int i = tid; i < K; i += NORM_NT) inv[i] = g_bar_inv[row * MAX_K + i];
    for (int i = tid; i < MAX_Q * MAX_K; i += NORM_NT) sc[i] = g_bar_sc[row * MAX_Q * MAX_K + i];
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < nq; ++q) {
            float mx = sc[q * MAX_K];
            for (int k = 1; k < K; ++k) mx = fmaxf(mx, sc[q * MAX_K + k]);
            float den = 0.f;
            for (int k = 0; k < K; ++k) {
                const float e = expf(sc[q * MAX_K + k] - mx);
                sc[q * MAX_K + k] = e;
                den = den + e;
            }
            for (int k = 0; k < K; ++k) sc[q * MAX_K + k] = sc[q * MAX_K + k] / den;
        }
    }
    __syncthreads();
    const int j = blockIdx.x * NORM_NT + tid;
    if (j >= hidden) return;
    for (int q = 0; q < nq; ++q) {
        float o = 0.f;
        for (int k = 0; k < K; ++k) {
            const float n = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv[k];
            o = o + sc[q * MAX_K + k] * n;
        }
        out[((size_t)q * rows + row) * hidden + j] = o;
    }
}

// N block sums at once, each with block_sum's tree (warp butterfly, then warps 0..NT/32-1 in order, summed by every thread), so
// v[i] ends with the bits block_sum(v[i]) gives; one barrier pair for all N. red is [NT/32][N] shared floats.
template <int NT, int N>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float (*red)[N]) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) red[wid][i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = red[0][i];
#pragma unroll
        for (int w = 1; w < NT / 32; ++w) s = s + red[w][i];
        v[i] = s;
    }
    __syncthreads();
}

// One-launch block_attn_res for decode-sized calls (rows <= BAR_FAST_ROWS), K = kb + 1 and NQ compile-time so every per-thread
// array is statically indexed (no local-memory spill). Grid (S, rows): every CTA of a row computes the K norms (one batched
// reduction) and the NQ x K scores (one batched reduction) itself, with block_attn_res_k's trees and expressions, then the softmax
// in block_attn_res_k's order, then writes its 1/S share of the outputs. The redundant reductions run in parallel on S SMs, so the
// call costs two reductions and one output slice instead of bar_*'s three launches; the bits equal block_attn_res_k's.
// Grid z runs independent query sets over the same states (BarZ: query set z reads q[z], writes o[z]): the 12 per-layer message
// reads of a loop pass, whose states (the previous pass's blocks and final state) are the same for all 12.
constexpr int BAR_Z_MAX = 16;
struct BarZ {
    const float* q[BAR_Z_MAX];
    float* o[BAR_Z_MAX];
};
template <int NQ, int K>
__global__ void __launch_bounds__(NORM_NT) bar_one_k(const u16* __restrict__ blocks, const float* __restrict__ partial, BarZ z, int slots,
                                                    int hidden, float eps) {
    __shared__ float red[NORM_NT / 32][NQ * K];
    const float* __restrict__ query = z.q[blockIdx.z];
    float* __restrict__ out = z.o[blockIdx.z];
    const int row = blockIdx.y, tid = threadIdx.x;
    const int rows = gridDim.y;
    const int kb = K - 1;
    float inv[K];
    {
        float ss[K];
#pragma unroll
        for (int k = 0; k < K; ++k) ss[k] = 0.f;
        for (int j = tid; j < hidden; j += NORM_NT) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float v = stacked_at(blocks, partial, row, kb, slots, k, hidden, j);
                ss[k] = ss[k] + v * v;
            }
        }
        block_sum_n<NORM_NT, K>(ss, reinterpret_cast<float(*)[K]>(&red[0][0]));
#pragma unroll
        for (int k = 0; k < K; ++k) inv[k] = 1.0f / sqrtf(ss[k] / (float)hidden + eps);
    }
    float p[NQ * K];
    {
        const float scale = 1.0f / sqrtf((float)hidden);  // hidden^-0.5
#pragma unroll
        for (int i = 0; i < NQ * K; ++i) p[i] = 0.f;
        for (int j = tid; j < hidden; j += NORM_NT) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float n = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv[k];
#pragma unroll
                for (int q = 0; q < NQ; ++q) p[q * K + k] = p[q * K + k] + query[(size_t)q * hidden + j] * n;
            }
        }
        block_sum_n<NORM_NT, NQ * K>(p, red);
#pragma unroll
        for (int i = 0; i < NQ * K; ++i) p[i] = p[i] * scale;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float mx = p[q * K];
#pragma unroll
        for (int k = 1; k < K; ++k) mx = fmaxf(mx, p[q * K + k]);
        float den = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const float e = expf(p[q * K + k] - mx);
            p[q * K + k] = e;
            den = den + e;
        }
#pragma unroll
        for (int k = 0; k < K; ++k) p[q * K + k] = p[q * K + k] / den;
    }
    const int per = (hidden + gridDim.x - 1) / gridDim.x;
    const int j1 = min(hidden, (int)(blockIdx.x + 1) * per);
    for (int j = blockIdx.x * per + tid; j < j1; j += NORM_NT) {
        float n[K];
#pragma unroll
        for (int k = 0; k < K; ++k) n[k] = stacked_at(blocks, partial, row, kb, slots, k, hidden, j) * inv[k];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < K; ++k) o = o + p[q * K + k] * n[k];
            out[((size_t)q * rows + row) * hidden + j] = o;
        }
    }
}

// Launch bar_one_k<NQ, K> for the shapes the loop uses (NQ 1, 3 or 4; K 1..6). Returns false for any other shape.
template <int NQ>
bool launch_bar_one(int K, dim3 grid, cudaStream_t s, const u16* bl, const float* pa, const BarZ& z, int slots, int hidden) {
    switch (K) {
        case 1: bar_one_k<NQ, 1><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        case 2: bar_one_k<NQ, 2><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        case 3: bar_one_k<NQ, 3><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        case 4: bar_one_k<NQ, 4><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        case 5: bar_one_k<NQ, 5><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        case 6: bar_one_k<NQ, 6><<<grid, NORM_NT, 0, s>>>(bl, pa, z, slots, hidden, RMS_EPS); return true;
        default: return false;
    }
}

// ------------------------------------------------------------------------------------------------- message gate

// Element k of the normalised concatenation [norm(h), norm(msg)], rounded to bf16 as the reference's down_proj input.
__device__ __forceinline__ float norm_cat_at(const float* hr, const float* mr, float ih, float im, int hidden, int k) {
    return k < hidden ? rbf(hr[k] * ih) : rbf(mr[k - hidden] * im);
}

// Inkling2LoopMessageGate: g = bf16(down . [norm(h); norm(msg)]) (rank values); forget = tanh(forget_w . g), gain = tanh(gain_w . g)
// in fp32; out = (1 - forget) * h + gain * msg (fp32). One CTA per row. h, msg, out f32 [rows, hidden]; down bf16 [rank, 2 hidden];
// forget, gain bf16 [hidden, rank]. rank <= MAX_RANK.
__global__ void __launch_bounds__(NORM_NT) message_gate_k(const float* __restrict__ h, const float* __restrict__ msg,
                                                         const u16* __restrict__ down, const u16* __restrict__ forget,
                                                         const u16* __restrict__ gain, float* __restrict__ out, int hidden, int rank,
                                                         float eps) {
    // Same reduction trees as before: every rank's k-sum keeps the (tid stride 256, butterfly, warps 0..7 in order) shape;
    // the 64 ranks of a pass share one barrier pair instead of one per 16-rank chunk.
    __shared__ float red[NORM_NT / 32][MAX_RANK];
    __shared__ float inv[2];
    __shared__ float gsh[MAX_RANK];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* hr = h + (size_t)row * hidden;
    const float* mr = msg + (size_t)row * hidden;
    float ssh = 0.f, ssm = 0.f;
#pragma unroll 8
    for (int j = tid; j < hidden; j += NORM_NT) {
        ssh = ssh + hr[j] * hr[j];
        ssm = ssm + mr[j] * mr[j];
    }
    ssh = warp_sum(ssh);
    ssm = warp_sum(ssm);
    if (lane == 0) {
        red[wid][0] = ssh;
        red[wid][1] = ssm;
    }
    __syncthreads();
    if (tid < 2) {
        float t = red[0][tid];
#pragma unroll
        for (int w = 1; w < NORM_NT / 32; ++w) t = t + red[w][tid];
        inv[tid] = 1.0f / sqrtf(t / (float)hidden + eps);
    }
    __syncthreads();
    const int k2 = 2 * hidden;
    for (int r0 = 0; r0 < rank; r0 += 64) {
        const int rc = (rank - r0) < 64 ? (rank - r0) : 64;
        float acc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[i] = 0.f;
        for (int k = tid; k < k2; k += NORM_NT) {
            const float xk = norm_cat_at(hr, mr, inv[0], inv[1], hidden, k);
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                if (i < rc) acc[i] = acc[i] + bf2f(down[(size_t)(r0 + i) * k2 + k]) * xk;
            }
        }
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            const float v = warp_sum(acc[i]);
            if (lane == 0) red[wid][i] = v;
        }
        __syncthreads();
        if (tid < rc) {
            float t = red[0][tid];
#pragma unroll
            for (int w = 1; w < NORM_NT / 32; ++w) t = t + red[w][tid];
            gsh[r0 + tid] = rbf(t);
        }
        __syncthreads();
    }
    // Gate projections: each output j is a serial r-ordered dot (kept as is); rank rows are 16-byte aligned when rank % 8 == 0.
    const bool vec = ((rank & 7) == 0) && ((((uintptr_t)forget) | ((uintptr_t)gain)) & 15u) == 0;
    for (int j = tid; j < hidden; j += NORM_NT) {
        float fp = 0.f, gp = 0.f;
        const u16* fr = forget + (size_t)j * rank;
        const u16* gr = gain + (size_t)j * rank;
        if (vec) {
            for (int r = 0; r < rank; r += 8) {
                const uint4 fv = *reinterpret_cast<const uint4*>(fr + r);
                const uint4 gv = *reinterpret_cast<const uint4*>(gr + r);
                const u32* fw = reinterpret_cast<const u32*>(&fv);
                const u32* gw = reinterpret_cast<const u32*>(&gv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int rr = r + 2 * q;
                    fp = fp + __uint_as_float(fw[q] << 16) * gsh[rr];
                    gp = gp + __uint_as_float(gw[q] << 16) * gsh[rr];
                    fp = fp + __uint_as_float(fw[q] & 0xffff0000u) * gsh[rr + 1];
                    gp = gp + __uint_as_float(gw[q] & 0xffff0000u) * gsh[rr + 1];
                }
            }
        } else {
            for (int r = 0; r < rank; ++r) {
                fp = fp + bf2f(fr[r]) * gsh[r];
                gp = gp + bf2f(gr[r]) * gsh[r];
            }
        }
        const float fg = tanhf(fp);
        const float mg = tanhf(gp);
        out[(size_t)row * hidden + j] = (1.0f - fg) * hr[j] + mg * mr[j];
    }
}

// Multi-CTA message gate (rows <= MG_FAST_ROWS). Phase 1 grid (rank, rows): one CTA per gate rank, with the same 256-thread
// reduction tree per rank as message_gate_k, so g[row, r] has the same bits. Phase 2 grid (ceil(hidden / 256), rows): one thread per
// output j with the same serial r-ordered gate dot as message_gate_k. g goes through the module-scope `g_mg` buffer below: a `__device__`
// array (one instance per device context), so there is no runtime allocation, no lazy init and nothing to capture into a CUDA graph.
// Used only for rows <= MG_FAST_ROWS (8 rows: decode/verify; larger prefill batches already saturate the GPU with message_gate_k).
// Up to MG3_MAX independent gates (the q/k/v sublayer inputs of one layer visit: own h, message and controller each) run in the same
// two launches as one, gate z on grid z with its own g_mg slice; each gate's arithmetic is the single-gate path's.
constexpr int MG_FAST_ROWS = 8;
constexpr int MG3_MAX = 3;
struct Gate3 {
    const float* h[MG3_MAX];
    const float* msg[MG3_MAX];
    const u16* down[MG3_MAX];
    const u16* forget[MG3_MAX];
    const u16* gain[MG3_MAX];
    float* out[MG3_MAX];
};
__device__ float g_mg[MG3_MAX * MG_FAST_ROWS * MAX_RANK];
__global__ void __launch_bounds__(NORM_NT) message_gate_p1_k(Gate3 a, int hidden, int rank, float eps) {
    __shared__ float red[NORM_NT / 32][2];
    __shared__ float inv[2];
    __shared__ float red1[NORM_NT / 32];
    const int r = blockIdx.x, row = blockIdx.y, z = blockIdx.z, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* __restrict__ h = a.h[z];
    const float* __restrict__ msg = a.msg[z];
    const u16* __restrict__ down = a.down[z];
    const float* hr = h + (size_t)row * hidden;
    const float* mr = msg + (size_t)row * hidden;
    float ssh = 0.f, ssm = 0.f;
#pragma unroll 8
    for (int j = tid; j < hidden; j += NORM_NT) {
        ssh = ssh + hr[j] * hr[j];
        ssm = ssm + mr[j] * mr[j];
    }
    ssh = warp_sum(ssh);
    ssm = warp_sum(ssm);
    if (lane == 0) {
        red[wid][0] = ssh;
        red[wid][1] = ssm;
    }
    __syncthreads();
    if (tid < 2) {
        float t = red[0][tid];
#pragma unroll
        for (int w = 1; w < NORM_NT / 32; ++w) t = t + red[w][tid];
        inv[tid] = 1.0f / sqrtf(t / (float)hidden + eps);
    }
    __syncthreads();
    const int k2 = 2 * hidden;
    const u16* dr = down + (size_t)r * k2;
    float acc = 0.f;
    for (int k = tid; k < k2; k += NORM_NT) {
        const float xk = norm_cat_at(hr, mr, inv[0], inv[1], hidden, k);
        acc = acc + bf2f(dr[k]) * xk;
    }
    const float v = warp_sum(acc);
    if (lane == 0) red1[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float t = red1[0];
#pragma unroll
        for (int w = 1; w < NORM_NT / 32; ++w) t = t + red1[w];
        g_mg[(z * MG_FAST_ROWS + row) * MAX_RANK + r] = rbf(t);
    }
}

__global__ void __launch_bounds__(NORM_NT) message_gate_p2_k(Gate3 a, int hidden, int rank) {
    __shared__ float gsh[MAX_RANK];
    const int row = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    const float* __restrict__ h = a.h[z];
    const float* __restrict__ msg = a.msg[z];
    const u16* __restrict__ forget = a.forget[z];
    const u16* __restrict__ gain = a.gain[z];
    float* __restrict__ out = a.out[z];
    for (int r = tid; r < rank; r += NORM_NT) gsh[r] = g_mg[(z * MG_FAST_ROWS + row) * MAX_RANK + r];
    __syncthreads();
    const int j = blockIdx.x * NORM_NT + tid;
    if (j >= hidden) return;
    const float* hr = h + (size_t)row * hidden;
    const float* mr = msg + (size_t)row * hidden;
    const bool vec = ((rank & 7) == 0) && ((((uintptr_t)forget) | ((uintptr_t)gain)) & 15u) == 0;
    float fp = 0.f, gp = 0.f;
    const u16* fr = forget + (size_t)j * rank;
    const u16* gr = gain + (size_t)j * rank;
    if (vec) {
        for (int r = 0; r < rank; r += 8) {
            const uint4 fv = *reinterpret_cast<const uint4*>(fr + r);
            const uint4 gv = *reinterpret_cast<const uint4*>(gr + r);
            const u32* fw = reinterpret_cast<const u32*>(&fv);
            const u32* gw = reinterpret_cast<const u32*>(&gv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int rr = r + 2 * q;
                fp = fp + __uint_as_float(fw[q] << 16) * gsh[rr];
                gp = gp + __uint_as_float(gw[q] << 16) * gsh[rr];
                fp = fp + __uint_as_float(fw[q] & 0xffff0000u) * gsh[rr + 1];
                gp = gp + __uint_as_float(gw[q] & 0xffff0000u) * gsh[rr + 1];
            }
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            fp = fp + bf2f(fr[r]) * gsh[r];
            gp = gp + bf2f(gr[r]) * gsh[r];
        }
    }
    const float fg = tanhf(fp);
    const float mg = tanhf(gp);
    out[(size_t)row * hidden + j] = (1.0f - fg) * hr[j] + mg * mr[j];
}

// Row-tiled message gate (rows > MG_FAST_ROWS: prompt passes). One CTA per MGT_R rows, so the down, forget and gain weights are read
// once for MGT_R rows instead of once per row (message_gate_k re-read 1.2 MB of weights from L2 for every row). Bits equal
// message_gate_k (and so the decode path): every (row, rank) k-sum keeps the same tree (thread tid sums k = tid, tid + 256, ... in
// order, the xor butterfly, then warps 0..7 in order), the norms keep theirs, and every output j keeps the serial r-ordered gate dot.
// The file builds with --fmad=false, so the same expression order gives the same bits. Ranks go in passes of MGT_RC.
constexpr int MGT_RC = 16;
template <int R>
__global__ void __launch_bounds__(NORM_NT) message_gate_tile_k(const float* __restrict__ h, const float* __restrict__ msg,
                                                              const u16* __restrict__ down, const u16* __restrict__ forget,
                                                              const u16* __restrict__ gain, float* __restrict__ out, int rows,
                                                              int hidden, int rank, float eps) {
    __shared__ float red[NORM_NT / 32][R * MGT_RC];
    __shared__ float inv[R][2];
    __shared__ float gsh[R][MAX_RANK];
    const int row0 = blockIdx.x * R, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nr = (rows - row0) < R ? (rows - row0) : R;
    const float* hb = h + (size_t)row0 * hidden;
    const float* mb = msg + (size_t)row0 * hidden;
    {
        float ssh[R], ssm[R];
#pragma unroll
        for (int q = 0; q < R; ++q) {
            ssh[q] = 0.f;
            ssm[q] = 0.f;
        }
        for (int j = tid; j < hidden; j += NORM_NT) {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                if (q < nr) {
                    const float hv = hb[(size_t)q * hidden + j], mv = mb[(size_t)q * hidden + j];
                    ssh[q] = ssh[q] + hv * hv;
                    ssm[q] = ssm[q] + mv * mv;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const float a = warp_sum(ssh[q]);
            const float b = warp_sum(ssm[q]);
            if (lane == 0) {
                red[wid][2 * q] = a;
                red[wid][2 * q + 1] = b;
            }
        }
        __syncthreads();
        if (tid < 2 * R) {
            float t = red[0][tid];
#pragma unroll
            for (int w = 1; w < NORM_NT / 32; ++w) t = t + red[w][tid];
            inv[tid >> 1][tid & 1] = 1.0f / sqrtf(t / (float)hidden + eps);
        }
        __syncthreads();
    }
    const int k2 = 2 * hidden;
    for (int r0 = 0; r0 < rank; r0 += MGT_RC) {
        const int rc = (rank - r0) < MGT_RC ? (rank - r0) : MGT_RC;
        float acc[R][MGT_RC];
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int i = 0; i < MGT_RC; ++i) acc[q][i] = 0.f;
        for (int k = tid; k < k2; k += NORM_NT) {
            float dk[MGT_RC];
#pragma unroll
            for (int i = 0; i < MGT_RC; ++i) dk[i] = i < rc ? bf2f(down[(size_t)(r0 + i) * k2 + k]) : 0.f;
#pragma unroll
            for (int q = 0; q < R; ++q) {
                if (q < nr) {
                    const float xk = norm_cat_at(hb + (size_t)q * hidden, mb + (size_t)q * hidden, inv[q][0], inv[q][1], hidden, k);
#pragma unroll
                    for (int i = 0; i < MGT_RC; ++i) acc[q][i] = acc[q][i] + dk[i] * xk;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int i = 0; i < MGT_RC; ++i) {
                const float v = warp_sum(acc[q][i]);
                if (lane == 0) red[wid][q * MGT_RC + i] = v;
            }
        __syncthreads();
        if (tid < R * MGT_RC) {
            const int q = tid / MGT_RC, i = tid % MGT_RC;
            if (q < nr && i < rc) {
                float t = red[0][tid];
#pragma unroll
                for (int w = 1; w < NORM_NT / 32; ++w) t = t + red[w][tid];
                gsh[q][r0 + i] = rbf(t);
            }
        }
        __syncthreads();
    }
    const bool vec = ((rank & 7) == 0) && ((((uintptr_t)forget) | ((uintptr_t)gain)) & 15u) == 0;
    for (int j = tid; j < hidden; j += NORM_NT) {
        float fp[R], gp[R];
#pragma unroll
        for (int q = 0; q < R; ++q) {
            fp[q] = 0.f;
            gp[q] = 0.f;
        }
        const u16* fr = forget + (size_t)j * rank;
        const u16* gr = gain + (size_t)j * rank;
        if (vec) {
            for (int r = 0; r < rank; r += 8) {
                const uint4 fv = *reinterpret_cast<const uint4*>(fr + r);
                const uint4 gv = *reinterpret_cast<const uint4*>(gr + r);
                const u32* fw = reinterpret_cast<const u32*>(&fv);
                const u32* gw = reinterpret_cast<const u32*>(&gv);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int rr = r + 2 * c;
                    const float f0 = __uint_as_float(fw[c] << 16), g0 = __uint_as_float(gw[c] << 16);
                    const float f1 = __uint_as_float(fw[c] & 0xffff0000u), g1 = __uint_as_float(gw[c] & 0xffff0000u);
#pragma unroll
                    for (int q = 0; q < R; ++q) {
                        fp[q] = fp[q] + f0 * gsh[q][rr];
                        gp[q] = gp[q] + g0 * gsh[q][rr];
                        fp[q] = fp[q] + f1 * gsh[q][rr + 1];
                        gp[q] = gp[q] + g1 * gsh[q][rr + 1];
                    }
                }
            }
        } else {
            for (int r = 0; r < rank; ++r) {
                const float f0 = bf2f(fr[r]), g0 = bf2f(gr[r]);
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    fp[q] = fp[q] + f0 * gsh[q][r];
                    gp[q] = gp[q] + g0 * gsh[q][r];
                }
            }
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            if (q < nr) {
                const size_t o = (size_t)(row0 + q) * hidden + j;
                const float fg = tanhf(fp[q]);
                const float mg = tanhf(gp[q]);
                out[o] = (1.0f - fg) * h[o] + mg * msg[o];
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- short convolutions

// Inkling2LoopShortConvolution (static taps). Per (sequence, channel) one thread walks the T tokens in order. The conv1d weight is
// w[c, k] with k = 0 the oldest tap (lag 3) and k = 3 the current token. out = bf16((conv + x) / sqrt(W + 1)). state is the
// sequence's last 3 inputs, bf16 [n_seq, 3, C]: state[.., 0] lag 3, state[.., 2] lag 1; it is read and rewritten.
// x, out bf16 [n_seq, T, C]; w bf16 [C, W]. A fresh sequence starts from a zeroed state.
// seq_slot (optional, i32 [n_seq]): the state row of sequence seq is seq_slot[seq] (a batched decode pass: one row per slot, rows of
// any slots in any order); a slot outside [0, state_slots) is skipped. nullptr: sequence seq is state row seq. Same arithmetic either way.
__global__ void __launch_bounds__(WARP_NT) sconv_static_k(const u16* __restrict__ x, const u16* __restrict__ w, u16* __restrict__ state,
                                                         u16* __restrict__ out, int t_len, int channels,
                                                         const int* __restrict__ seq_slot, int state_slots) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;
    if (c >= channels) return;
    int ss = seq;
    if (seq_slot != nullptr) {
        ss = seq_slot[seq];
        if (ss < 0 || ss >= state_slots) return;
    }
    const float w0 = bf2f(w[c * SCONV_W + 0]), w1 = bf2f(w[c * SCONV_W + 1]);
    const float w2 = bf2f(w[c * SCONV_W + 2]), w3 = bf2f(w[c * SCONV_W + 3]);
    float h0 = bf2f(state[((size_t)ss * 3 + 0) * channels + c]);
    float h1 = bf2f(state[((size_t)ss * 3 + 1) * channels + c]);
    float h2 = bf2f(state[((size_t)ss * 3 + 2) * channels + c]);
    const float div = sqrtf((float)(SCONV_W + 1));
    for (int t = 0; t < t_len; ++t) {
        const size_t idx = ((size_t)seq * t_len + t) * channels + c;
        const float xt = bf2f(x[idx]);
        float acc = 0.f;
        acc = acc + w0 * h0;  // lag 3
        acc = acc + w1 * h1;  // lag 2
        acc = acc + w2 * h2;  // lag 1
        acc = acc + w3 * xt;  // lag 0
        // The reference's F.conv1d runs on the bf16 weight and returns bf16, so the conv sum is rounded before the residual add.
        out[idx] = f2bf((rbf(acc) + xt) / div);
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    state[((size_t)ss * 3 + 0) * channels + c] = f2bf(h0);
    state[((size_t)ss * 3 + 1) * channels + c] = f2bf(h1);
    state[((size_t)ss * 3 + 2) * channels + c] = f2bf(h2);
}

// Inkling2LoopDynamicShortConvolution. The tap weights for token t, channel c (head h = c / head_dim) are
// static[L, c] + dyn[t, h, L] for lag L = 0..3 (static is lag-indexed, L = 0 is the current token). The sum is over lags in order
// L = 0..3 with the window of lag-L inputs; out = bf16((sum + x) / sqrt(2W + 1)) (= / 3 at W = 4). dyn bf16 [n_seq, T, heads * W];
// static_w bf16 [W, C]. State as in sconv_static_k.
__global__ void __launch_bounds__(WARP_NT) sconv_dynamic_k(const u16* __restrict__ x, const u16* __restrict__ dyn,
                                                          const u16* __restrict__ static_w, u16* __restrict__ state,
                                                          u16* __restrict__ out, int t_len, int channels, int heads,
                                                          const int* __restrict__ seq_slot, int state_slots) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int seq = blockIdx.y;
    if (c >= channels) return;
    int ss = seq;
    if (seq_slot != nullptr) {
        ss = seq_slot[seq];
        if (ss < 0 || ss >= state_slots) return;
    }
    const int head_dim = channels / heads;
    const int hd = c / head_dim;
    const float s0 = bf2f(static_w[0 * channels + c]), s1 = bf2f(static_w[1 * channels + c]);
    const float s2 = bf2f(static_w[2 * channels + c]), s3 = bf2f(static_w[3 * channels + c]);
    float h0 = bf2f(state[((size_t)ss * 3 + 0) * channels + c]);
    float h1 = bf2f(state[((size_t)ss * 3 + 1) * channels + c]);
    float h2 = bf2f(state[((size_t)ss * 3 + 2) * channels + c]);
    const float div = sqrtf((float)(2 * SCONV_W + 1));
    for (int t = 0; t < t_len; ++t) {
        const size_t idx = ((size_t)seq * t_len + t) * channels + c;
        const float xt = bf2f(x[idx]);
        const u16* dw = dyn + ((size_t)seq * t_len + t) * heads * SCONV_W + hd * SCONV_W;
        const float wt0 = s0 + bf2f(dw[0]);
        const float wt1 = s1 + bf2f(dw[1]);
        const float wt2 = s2 + bf2f(dw[2]);
        const float wt3 = s3 + bf2f(dw[3]);
        float acc = 0.f;
        acc = acc + xt * wt0;  // lag 0
        acc = acc + h2 * wt1;  // lag 1
        acc = acc + h1 * wt2;  // lag 2
        acc = acc + h0 * wt3;  // lag 3
        out[idx] = f2bf((acc + xt) / div);
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    state[((size_t)ss * 3 + 0) * channels + c] = f2bf(h0);
    state[((size_t)ss * 3 + 1) * channels + c] = f2bf(h1);
    state[((size_t)ss * 3 + 2) * channels + c] = f2bf(h2);
}

// Row-parallel short convolutions for prompt passes (t_len > SCONV_SERIAL_MAX_T). An output depends only on the inputs at lags 0..3
// (the state holds inputs, not outputs), so one thread per (token, channel) computes it with the serial kernels' exact sum order:
// the same bits. The state (the last 3 inputs) is rewritten by sconv_state_k after every row has read it (stream order).
constexpr int SCONV_SERIAL_MAX_T = 8;   // decode and verify passes keep the serial kernels (and their captured graphs)
constexpr int SCONV_ROWS_NT = 256;

__device__ __forceinline__ float sconv_in(const u16* __restrict__ x, const u16* __restrict__ state, int seq, int t_len, int channels,
                                          int c, int j) {
    return j < 0 ? bf2f(state[((size_t)seq * 3 + (3 + j)) * channels + c]) : bf2f(x[((size_t)seq * t_len + j) * channels + c]);
}

__global__ void __launch_bounds__(SCONV_ROWS_NT) sconv_static_rows_k(const u16* __restrict__ x, const u16* __restrict__ w,
                                                                    const u16* __restrict__ state, u16* __restrict__ out, int t_len,
                                                                    int channels) {
    const long long i = (long long)blockIdx.x * SCONV_ROWS_NT + threadIdx.x;
    const int seq = blockIdx.y;
    if (i >= (long long)t_len * channels) return;
    const int t = (int)(i / channels), c = (int)(i % channels);
    const float w0 = bf2f(w[c * SCONV_W + 0]), w1 = bf2f(w[c * SCONV_W + 1]);
    const float w2 = bf2f(w[c * SCONV_W + 2]), w3 = bf2f(w[c * SCONV_W + 3]);
    const float h0 = sconv_in(x, state, seq, t_len, channels, c, t - 3);
    const float h1 = sconv_in(x, state, seq, t_len, channels, c, t - 2);
    const float h2 = sconv_in(x, state, seq, t_len, channels, c, t - 1);
    const float xt = sconv_in(x, state, seq, t_len, channels, c, t);
    const float div = sqrtf((float)(SCONV_W + 1));
    float acc = 0.f;
    acc = acc + w0 * h0;  // lag 3
    acc = acc + w1 * h1;  // lag 2
    acc = acc + w2 * h2;  // lag 1
    acc = acc + w3 * xt;  // lag 0
    out[((size_t)seq * t_len + t) * channels + c] = f2bf((rbf(acc) + xt) / div);
}

__global__ void __launch_bounds__(SCONV_ROWS_NT) sconv_dynamic_rows_k(const u16* __restrict__ x, const u16* __restrict__ dyn,
                                                                     const u16* __restrict__ static_w, const u16* __restrict__ state,
                                                                     u16* __restrict__ out, int t_len, int channels, int heads) {
    const long long i = (long long)blockIdx.x * SCONV_ROWS_NT + threadIdx.x;
    const int seq = blockIdx.y;
    if (i >= (long long)t_len * channels) return;
    const int t = (int)(i / channels), c = (int)(i % channels);
    const int head_dim = channels / heads;
    const int hd = c / head_dim;
    const float s0 = bf2f(static_w[0 * channels + c]), s1 = bf2f(static_w[1 * channels + c]);
    const float s2 = bf2f(static_w[2 * channels + c]), s3 = bf2f(static_w[3 * channels + c]);
    const float h0 = sconv_in(x, state, seq, t_len, channels, c, t - 3);
    const float h1 = sconv_in(x, state, seq, t_len, channels, c, t - 2);
    const float h2 = sconv_in(x, state, seq, t_len, channels, c, t - 1);
    const float xt = sconv_in(x, state, seq, t_len, channels, c, t);
    const u16* dw = dyn + ((size_t)seq * t_len + t) * heads * SCONV_W + hd * SCONV_W;
    const float wt0 = s0 + bf2f(dw[0]);
    const float wt1 = s1 + bf2f(dw[1]);
    const float wt2 = s2 + bf2f(dw[2]);
    const float wt3 = s3 + bf2f(dw[3]);
    const float div = sqrtf((float)(2 * SCONV_W + 1));
    float acc = 0.f;
    acc = acc + xt * wt0;  // lag 0
    acc = acc + h2 * wt1;  // lag 1
    acc = acc + h1 * wt2;  // lag 2
    acc = acc + h0 * wt3;  // lag 3
    out[((size_t)seq * t_len + t) * channels + c] = f2bf((acc + xt) / div);
}

// The state after a pass of t_len >= 3 tokens: its last 3 inputs (bf16 already, so the serial kernels' f2bf(bf2f(x)) is x).
__global__ void __launch_bounds__(SCONV_ROWS_NT) sconv_state_k(const u16* __restrict__ x, u16* __restrict__ state, int t_len,
                                                              int channels) {
    const int i = blockIdx.x * SCONV_ROWS_NT + threadIdx.x;
    const int seq = blockIdx.y;
    if (i >= 3 * channels) return;
    const int j = i / channels, c = i % channels;
    state[((size_t)seq * 3 + j) * channels + c] = x[((size_t)seq * t_len + (t_len - 3 + j)) * channels + c];
}

// ------------------------------------------------------------------------------------------------- prompt log-prob readout

// Per-row log-sum-exp and chosen logit of f32 logits [rows, stride] over columns [0, valid): one CTA per row, a fixed order (each
// thread walks its columns tid, tid + 256, ... in order; the xor butterfly; warps 0..7 in order), so a row's bits do not depend on
// its index or on the number of rows in the call. norm f32 [rows, 2] = (lse, logit of chosen[r]); chosen i32 [rows] (outside
// [0, valid): -inf). A row holding a NaN gives NaN; a row whose max is +inf gives +inf; every column -inf gives -inf.
__global__ void __launch_bounds__(NORM_NT) logprob_norm_f32_k(const float* __restrict__ logits, int stride, int valid,
                                                             const int* __restrict__ chosen, float* __restrict__ norm) {
    __shared__ float sm[NORM_NT / 32];
    __shared__ int nan_sh;
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* x = logits + (size_t)row * stride;
    if (tid == 0) nan_sh = 0;
    __syncthreads();
    float mx = -INFINITY;
    int has_nan = 0;
    for (int j = tid; j < valid; j += NORM_NT) {
        const float v = x[j];
        if (isnan(v)) has_nan = 1;
        else mx = fmaxf(mx, v);
    }
    if (has_nan) atomicOr(&nan_sh, 1);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    float peak = sm[0];
#pragma unroll
    for (int w = 1; w < NORM_NT / 32; ++w) peak = fmaxf(peak, sm[w]);
    __syncthreads();
    float s = 0.f;
    if (isfinite(peak)) {
        for (int j = tid; j < valid; j += NORM_NT) s = s + expf(x[j] - peak);
    }
    s = block_sum<NORM_NT>(s, sm);
    if (tid == 0) {
        float lse = isfinite(peak) ? peak + logf(s) : peak;
        if (nan_sh) lse = NAN;
        const int c = chosen[row];
        norm[(size_t)row * 2] = lse;
        norm[(size_t)row * 2 + 1] = (c >= 0 && c < valid) ? x[c] : -INFINITY;
    }
}

// ------------------------------------------------------------------------------- sconv rollback window (zero replay)

// Rollback window of one sconv buffer: the sequence [state (3 rows), x (rows rows)] is saved before a speculative round so that
// the state after k rows of the round is window rows k .. k + 2, i.e. the window slice hist[k * C .. (k + 3) * C]. The window
// holds 3 + SCONV_SAVE_MAX_ROWS rows.
constexpr int SCONV_SAVE_MAX_ROWS = 8;
constexpr int SCONV_NT = 256;    // threads per CTA of the window save (one u32 pair or one bf16 per thread)
constexpr int REWIND_NT = 256;   // threads per CTA of the batched rewind

// hist bf16 [3 + rows, C] <- state rows (the 3 * C bf16 at state_off) then x[0 .. rows * C). `vec` (C even, all three addresses 4-byte
// aligned) copies u32 pairs: 3 * C and rows * C are even, so no pair straddles the state / x boundary.
__global__ void __launch_bounds__(SCONV_NT) sconv_save_window_k(const u16* __restrict__ st, const u16* __restrict__ x, u16* __restrict__ hist,
                                                                int rows, int channels, int vec) {
    const long long nstate = 3LL * channels;
    const long long total = (3LL + rows) * channels;
    if (vec) {
        const long long n = total / 2;
        const u32* s32 = (const u32*)st;
        const u32* x32 = (const u32*)x;
        u32* h32 = (u32*)hist;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
            h32[i] = (i < nstate / 2) ? s32[i] : x32[i - nstate / 2];
        }
    } else {
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
            hist[i] = (i < nstate) ? st[i] : x[i - nstate];
        }
    }
}

// One launch restores every sconv slot state. Entry idx (blockIdx.y): ch = channels_arr[idx]; the state is 3 * ch bf16 at
// state_ptrs[idx], copied from the window at hist_ptrs[idx] + keep * ch. Threads past 3 * ch do nothing.
__global__ void __launch_bounds__(REWIND_NT) sconv_rewind_batch_k(const unsigned long long* __restrict__ hist_ptrs,
                                                                  const unsigned long long* __restrict__ state_ptrs,
                                                                  const int* __restrict__ channels_arr, int keep) {
    const int idx = blockIdx.y;
    const long long ch = channels_arr[idx];
    const long long elem = (long long)blockIdx.x * REWIND_NT + threadIdx.x;
    if (elem >= 3LL * ch) return;
    u16* dst = (u16*)(uintptr_t)state_ptrs[idx];
    const u16* src = (const u16*)(uintptr_t)hist_ptrs[idx] + (size_t)keep * (size_t)ch;
    dst[elem] = src[elem];
}

// ------------------------------------------------------------------------------------------ L2 clip, value norm

// Element d of vector (row, head) of x, times the learnable scale of that head when one is given: the reference's
// `hidden.float() * self.scale.float()`.
__device__ __forceinline__ float scaled_at(const u16* x, const u16* scale, size_t base, int head, int dim, int d) {
    float a = bf2f(x[base + d]);
    if (scale) a = a * bf2f(scale[(size_t)head * dim + d]);
    return a;
}

// Inkling2LoopL2Clip / ScaledL2Clip / LogScaledL2Clip, one warp per vector of `dim` (heads per row): a = x * scale;
// clip = min(threshold / (||a|| + 1e-6), 1); out = bf16(a * clip), then with positions given, out = bf16(out * tau) with
// tau = 1 + log_alpha * log(max((pos + 1) / log_floor, 1)) (Inkling2LoopLogScale). Rows of x are [rows, heads, dim] bf16.
__global__ void __launch_bounds__(WARP_NT) qk_l2_clip_k(const u16* __restrict__ x, const u16* __restrict__ scale,
                                                       const int* __restrict__ pos, u16* __restrict__ out, int rows, int heads,
                                                       int dim, float threshold, float log_alpha, float log_floor) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * heads) return;  // warp-uniform
    const int row = wid / heads, head = wid - row * heads;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t)wid * dim;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) {
        const float a = scaled_at(x, scale, base, head, dim, d);
        ss = ss + a * a;
    }
    ss = warp_sum(ss);
    const float norm = sqrtf(ss);
    const float clip = fminf(threshold / (norm + 1e-6f), 1.0f);
    float tau = 1.0f;
    if (pos != nullptr) {
        const int p = pos[row];
        const float ratio = fmaxf((float)(p + 1) / log_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }
    for (int d = lane; d < dim; d += 32) {
        const float c = scaled_at(x, scale, base, head, dim, d) * clip;
        float v = rbf(c);
        if (pos != nullptr) v = v * tau;
        out[base + d] = f2bf(v);
    }
}

// Inkling2LoopUnweightedRMSNorm on value vectors: one CTA per (row, kv head) vector of head_dim (no gamma). Reuses
// unweighted_rmsnorm_k, launched over rows * kv_heads vectors (see the wrapper).

// -------------------------------------------------------------------------------------------- KV record helpers

// dims [4 lane, 4 lane + 4) of a bf16 record (4 bf16 per lane: one aligned 8-byte load).
__device__ __forceinline__ void load4_bf16(const u16* rec, int lane, float (&v)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(rec + 4 * lane);
    v[0] = __uint_as_float(w.x << 16);
    v[1] = __uint_as_float(w.x & 0xFFFF0000u);
    v[2] = __uint_as_float(w.y << 16);
    v[3] = __uint_as_float(w.y & 0xFFFF0000u);
}

// dims [4 lane, 4 lane + 4) of a q4 record: bytes 2 lane and 2 lane + 1, and group scale byte 64 + lane / 8.
__device__ __forceinline__ void load4_q4(const u8* rec, int lane, float (&v)[4]) {
    const u8 b0 = rec[2 * lane], b1 = rec[2 * lane + 1];
    const float sc = e8m0_scale(rec[64 + (lane >> 3)]);
    const int n[4] = {b0 & 15, b0 >> 4, b1 & 15, b1 >> 4};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mag = e2m1_mag(n[i] & 7) * sc;
        v[i] = (n[i] & 8) ? -mag : mag;
    }
}

// One (token, kv head) record of a cache, in the format fmt: 0 bf16 (128 values), 1 q4 (68 bytes).
__device__ __forceinline__ void load_rec4(const u8* cache, size_t tok, int fmt, int lane, float (&v)[4]) {
    if (fmt == 0) {
        load4_bf16((const u16*)cache + tok * HEAD_DIM, lane, v);
    } else {
        load4_q4(cache + tok * Q4_REC, lane, v);
    }
}

// Stores 4 values of one lane into a record of format fmt. Format 1 quantises the group of 32 dims (lanes 8g .. 8g + 7) with the
// same scale; the group amax is an xor reduction over lanes 4, 2, 1 (all within the group), so every lane sees the same scale.
__device__ __forceinline__ void store_rec4(const u16* src, u8* cache, size_t tok, int fmt, int lane) {
    if (fmt == 0) {
        uint2 w;
        w.x = (u32)src[4 * lane] | ((u32)src[4 * lane + 1] << 16);
        w.y = (u32)src[4 * lane + 2] | ((u32)src[4 * lane + 3] << 16);
        *reinterpret_cast<uint2*>((u16*)cache + tok * HEAD_DIM + 4 * lane) = w;
        return;
    }
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = bf2f(src[4 * lane + i]);
    float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const int b = q4_scale_byte(am);
    const int e = b - 127;
    int nib[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) nib[i] = e2m1_nibble(ldexpf(x[i], -e));
    u8* rec = cache + tok * Q4_REC;
    rec[2 * lane] = (u8)(nib[0] | (nib[1] << 4));
    rec[2 * lane + 1] = (u8)(nib[2] | (nib[3] << 4));
    if ((lane & 7) == 0) rec[64 + (lane >> 3)] = (u8)b;
}

// ------------------------------------------------------------------------------------------------ KV write

// One warp per (row, kv head): writes that row's K and V records into the pages of slots[row] at position pos[row]. A row with a
// negative position or an unallocated page (block_table < 0) writes nothing.
__global__ void __launch_bounds__(WARP_NT) kv_write_k(const u16* __restrict__ k, const u16* __restrict__ v, const int* __restrict__ slots,
                                                     const int* __restrict__ pos, const int* __restrict__ block_table,
                                                     u8* __restrict__ k_cache, u8* __restrict__ v_cache, int rows, int kv_heads,
                                                     int max_pages, int n_slots, int kv_fmt) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * kv_heads) return;  // warp-uniform
    const int row = wid / kv_heads, g = wid - row * kv_heads;
    const int lane = threadIdx.x & 31;
    const int p = pos[row];
    const int slot = slots[row];
    if (p < 0 || slot < 0 || slot >= n_slots || p / PAGE >= max_pages) return;  // warp-uniform
    const int page = block_table[(size_t)slot * max_pages + p / PAGE];
    if (page < 0) return;
    const size_t tok = ((size_t)page * PAGE + (p % PAGE)) * kv_heads + g;
    const size_t src = ((size_t)row * kv_heads + g) * HEAD_DIM;
    store_rec4(k + src, k_cache, tok, kv_fmt, lane);
    store_rec4(v + src, v_cache, tok, kv_fmt, lane);
}

// ----------------------------------------------------------------------------------------------------- attention

// A row's attention (one warp per (row, query head)) takes one of two shapes, picked by the row's own count of visible keys,
// L = p - lo + 1 (lo = 0 for full attention, p - window + 1 for sliding). L <= SPLIT_MIN_LEN: `attn_k` alone, the warp walks the keys
// in order. Longer: `attn_split_k` (split_count(L) slices of split_chunk(L) keys each, one warp per slice, its online-softmax state to
// scratch) and then `attn_split_reduce_k` (the exact log-sum-exp combine with the sink). Both depend on the row's L alone, so a row's
// bits never depend on the other rows of its call, nor on how its prompt was chunked. Each row is written by exactly one path.
constexpr int SPLIT_MIN_LEN = 64;            // visible keys above which a row takes the split pair (64: a decode row of
                                             // 1,024 keys runs 16 slices, so one row fills the GPU)
constexpr int SPLIT_MAX = 32;                // slices per (row, head): ceil(L / SPLIT_MIN_LEN), capped here
constexpr int HEADS_PER_CTA = WARP_NT / 32;  // one (row, head) warp per warp of a CTA
constexpr int SPLIT_ROW_FAST_MIN = 2;        // calls of more rows run the split pass row-fastest (see attn_split_k)

// First visible key of a row at position p.
__device__ __forceinline__ int row_lo(int p, int window) {
    return window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
}

// The smaller of two ints (device code; a local helper keeps the file independent of the CUDA overloads of min).
__device__ __forceinline__ int imin(int a, int b) {
    return a < b ? a : b;
}

// Slices of a split-path row of `len` visible keys, and the keys per slice (slice s covers [lo + s * chunk, lo + (s + 1) * chunk),
// clipped to p; the last slice takes the rest).
__device__ __forceinline__ int split_count(int len) {
    const int n = (len + SPLIT_MIN_LEN - 1) / SPLIT_MIN_LEN;
    return n > SPLIT_MAX ? SPLIT_MAX : n;
}
__device__ __forceinline__ int split_chunk(int len, int n) {
    return (len + n - 1) / n;
}

// Dot product of the query (fp32, bf16-valued, in shared memory `qs`) with one whole (token, kv head) record, in a fixed order
// (bf16: four chains interleaved by dim pair, then (d0 + d1) + (d2 + d3); q4: one chain over dims 0..127), built --fmad=false (two
// rounded ops a term). One lane owns one key.
__device__ __forceinline__ float dot_rec(const u8* __restrict__ cache, size_t tok, int fmt, const float* __restrict__ qs) {
    float dot = 0.f;
    if (fmt == 0) {
        // four chains, chain i over dims 8 c + 2 i and 8 c + 2 i + 1 in increasing c; then (d0 + d1) + (d2 + d3)
        const uint4* rec = reinterpret_cast<const uint4*>((const u16*)cache + tok * HEAD_DIM);
        float dd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < HEAD_DIM / 8; ++c) {
            const uint4 w = rec[c];
            const u32 ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dd[i] = dd[i] + qs[8 * c + 2 * i] * __uint_as_float(ws[i] << 16);
                dd[i] = dd[i] + qs[8 * c + 2 * i + 1] * __uint_as_float(ws[i] & 0xFFFF0000u);
            }
        }
        dot = (dd[0] + dd[1]) + (dd[2] + dd[3]);
    } else {
        const u8* rec = cache + tok * Q4_REC;
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const float sc = e8m0_scale(rec[64 + grp]);
            // 32 nibbles: dims 32 grp .. 32 grp + 31, as four 4-byte loads (a 68-byte record is 4-byte aligned, not 16)
            const u32* w = reinterpret_cast<const u32*>(rec + 16 * grp);
            const u32 ws[4] = {w[0], w[1], w[2], w[3]};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    const int n = (ws[i] >> (4 * nb)) & 15;
                    const float mag = e2m1_mag(n & 7) * sc;
                    dot = dot + qs[32 * grp + 8 * i + nb] * ((n & 8) ? -mag : mag);
                }
            }
        }
    }
    return dot;
}

// Online-softmax scan of keys [j0, j1) for one (row, head), key-parallel. Keys go in blocks of 32 starting at j0 (lane = key): each lane
// forms its key's token record, bias (rs . rel_proj[:, p - j] when p - j < extent, else 0; the same 16-term sum in d order) and score
// s_j = dot(q, k_j) * scale + bias_j (dot_rec: one chain over the 128 dims); a key whose page is unallocated (block table < 0, or past
// max_pages) or past j1 scores -inf. Then, per block: M = max over the block (xor butterfly of fmaxf, exact), m' = max(m, M),
// c = exp(m - m'), p_j = exp(s_j - m'), l = l * c + (xor-butterfly sum of p_j), acc = acc * c, then acc += p_j * v_j for the block's keys
// in increasing position (lane owns dims 4 lane .. 4 lane + 3). A block with no visible key changes nothing. Every number depends on the
// row's keys and the block grid from j0 alone (j0 is the row's lo, or its split slice's start), never on other rows: row invariant.
__device__ __forceinline__ void attn_scan(float& m, float& l, float (&acc)[4], int j0, int j1, const float (&qv)[4],
                                          const float (&rs)[D_REL], int p, int slot, const int* __restrict__ block_table,
                                          int max_pages, const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
                                          const u16* __restrict__ rel_proj, int kv_heads, int g, int kv_fmt, int extent, float scale,
                                          float* bsh, unsigned long long* tsh, float* qs, int lane) {
    constexpr unsigned long long NONE = ~0ull;
#pragma unroll
    for (int i = 0; i < 4; ++i) qs[4 * lane + i] = qv[i];
    __syncwarp();
    for (int jb = j0; jb < j1; jb += 32) {
        const int j = jb + lane;
        unsigned long long tok = NONE;
        float s = -INFINITY;
        if (j < j1) {
            const int pi = j / PAGE;
            const int page = pi < max_pages ? block_table[(size_t)slot * max_pages + pi] : -1;
            if (page >= 0) {
                tok = ((unsigned long long)page * PAGE + (unsigned long long)(j % PAGE)) * kv_heads + g;
                float bias = 0.f;
                const int dist = p - j;
                if (dist < extent) {
                    float b = 0.f;
#pragma unroll
                    for (int d = 0; d < D_REL; ++d) b = b + rs[d] * bf2f(rel_proj[(size_t)d * extent + dist]);
                    bias = b;
                }
                s = dot_rec(k_cache, tok, kv_fmt, qs) * scale + bias;
            }
        }
        float mb = s;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
        if (mb == -INFINITY) continue;  // warp-uniform: no visible key in this block
        const float mn = fmaxf(m, mb);
        const float c = expf(m - mn);   // 0 when m is -inf (an empty split slice so far), 1 when the max did not move
        const float pj = (tok != NONE) ? expf(s - mn) : 0.f;
        l = l * c + warp_sum(pj);
        m = mn;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] = acc[d] * c;
        tsh[lane] = tok;
        bsh[lane] = pj;
        __syncwarp();
        const int n = imin(32, j1 - jb);
        int i = 0;
        for (; i + 4 <= n; i += 4) {  // four keys' value loads in flight, then folded in key order
            float vv[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned long long t = tsh[i + u];
                if (t != NONE) {
                    load_rec4(v_cache, t, kv_fmt, lane, vv[u]);
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d) vv[u][d] = 0.f;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (tsh[i + u] == NONE) continue;
                const float pw = bsh[i + u];
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[d] = acc[d] + pw * vv[u][d];
            }
        }
        for (; i < n; ++i) {
            const unsigned long long t = tsh[i];
            if (t == NONE) continue;
            float vv[4];
            load_rec4(v_cache, t, kv_fmt, lane, vv);
            const float pw = bsh[i];
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] = acc[d] + pw * vv[d];
        }
        __syncwarp();  // the next block overwrites the shared rows
    }
}

// Short rows (L <= SPLIT_MIN_LEN) and the masked rows: one warp per (row, head), the head's 128 dims split 4 per lane. The sink is one
// extra logit per (row, head) with a zero value: it starts the online softmax and only absorbs mass. The output is
// bf16(attn) * sigmoid(gate), bf16 [rows, H*128]. A row with a negative position, or no slot, writes zeros; a row with more visible keys
// is left to the split pair.
__global__ void __launch_bounds__(WARP_NT) attn_k(const u16* __restrict__ q, const u16* __restrict__ rel, const u16* __restrict__ sink,
                                                  const u16* __restrict__ gate, const int* __restrict__ slots, int slot0,
                                                  const int* __restrict__ pos, const int* __restrict__ block_table,
                                                  const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
                                                  const u16* __restrict__ rel_proj, u16* __restrict__ out, int rows, int heads,
                                                  int kv_heads, int window, int kv_fmt, int max_pages, int n_slots, int extent,
                                                  float scale) {
    __shared__ float bsh[HEADS_PER_CTA][32];
    __shared__ unsigned long long tsh[HEADS_PER_CTA][32];
    __shared__ float qsh[HEADS_PER_CTA][HEAD_DIM];
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * heads) return;  // warp-uniform
    const int warp = threadIdx.x >> 5;
    const int row = wid / heads, h = wid - row * heads;
    const int lane = threadIdx.x & 31;
    const int grp = heads / kv_heads;
    const int g = h / grp;
    const size_t hrow = (size_t)wid;  // (row, head) pair; also the index of the head's first output element / HEAD_DIM
    const int p = pos[row];
    if (p < 0) {  // warp-uniform
        for (int i = 0; i < 4; ++i) out[hrow * HEAD_DIM + 4 * lane + i] = 0;
        return;
    }
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (slot < 0 || slot >= n_slots) {  // warp-uniform: no slot, no keys; the sink-only attention has a zero value: zeros
        for (int i = 0; i < 4; ++i) out[hrow * HEAD_DIM + 4 * lane + i] = 0;
        return;
    }
    const int lo = row_lo(p, window);
    if (p - lo + 1 > SPLIT_MIN_LEN) return;  // warp-uniform: the split pair writes this row
    float qv[4];
    load4_bf16(q + hrow * HEAD_DIM, lane, qv);
    float rs[D_REL];
#pragma unroll
    for (int d = 0; d < D_REL; ++d) rs[d] = bf2f(rel[hrow * D_REL + d]);
    float m = bf2f(sink[hrow]);
    float l = 1.0f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    attn_scan(m, l, acc, lo, p + 1, qv, rs, p, slot, block_table, max_pages, k_cache, v_cache, rel_proj, kv_heads, g, kv_fmt, extent,
              scale, bsh[warp], tsh[warp], qsh[warp], lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t idx = hrow * HEAD_DIM + 4 * lane + i;
        const float a = rbf(acc[i] / l);
        out[idx] = f2bf(a * sigmoid_f(bf2f(gate[idx])));
    }
}

// Split pair, pass 1: one CTA a (row, slice s, head group); warp w is the head h = 4 * group + w. With `row_fast` (calls of more than
// SPLIT_ROW_FAST_MIN rows: verify windows, q4 prompt passes) the grid is (row, slice, group), so the rows of a call scan the same slice
// of the same keys at the same time and share its K/V reads through L2; otherwise (slice, group, row), the layout a one-row decode step
// is fastest with. Scheduling only: a warp's arithmetic, and so every bit, is the same either way. Writes the slice's online-softmax state (m, l, acc[128]) into `part`, laid out as three planes over
// (row, head, slice): m [rows, heads, SPLIT_MAX], then l, then acc [rows, heads, SPLIT_MAX, 128]. Slices past the row's count do nothing.
__global__ void __launch_bounds__(WARP_NT) attn_split_k(const u16* __restrict__ q, const u16* __restrict__ rel,
                                                        const int* __restrict__ slots, int slot0, const int* __restrict__ pos,
                                                        const int* __restrict__ block_table, const u8* __restrict__ k_cache,
                                                        const u8* __restrict__ v_cache, const u16* __restrict__ rel_proj,
                                                        float* __restrict__ part, int rows, int heads, int kv_heads, int window,
                                                        int kv_fmt, int max_pages, int n_slots, int extent, float scale,
                                                        int row_fast) {
    __shared__ float bsh[HEADS_PER_CTA][32];
    __shared__ unsigned long long tsh[HEADS_PER_CTA][32];
    __shared__ float qsh[HEADS_PER_CTA][HEAD_DIM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = row_fast ? blockIdx.y : blockIdx.x;
    const int h = (row_fast ? blockIdx.z : blockIdx.y) * HEADS_PER_CTA + warp;
    const int row = row_fast ? blockIdx.x : blockIdx.z;
    if (row >= rows || h >= heads) return;  // warp-uniform
    const int p = pos[row];
    if (p < 0) return;
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (slot < 0 || slot >= n_slots) return;
    const int lo = row_lo(p, window);
    const int len = p - lo + 1;
    if (len <= SPLIT_MIN_LEN) return;
    const int nsplit = split_count(len);
    if (s >= nsplit) return;  // warp-uniform
    const int chunk = split_chunk(len, nsplit);
    const int j0 = lo + s * chunk;
    const int j1 = imin(lo + (s + 1) * chunk, p + 1);
    const int grp = heads / kv_heads;
    const int g = h / grp;
    const size_t hrow = (size_t)row * heads + h;
    float qv[4];
    load4_bf16(q + hrow * HEAD_DIM, lane, qv);
    float rs[D_REL];
#pragma unroll
    for (int d = 0; d < D_REL; ++d) rs[d] = bf2f(rel[hrow * D_REL + d]);
    float m = -INFINITY, l = 0.0f;  // an empty slice (no allocated page) contributes nothing
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    attn_scan(m, l, acc, j0, j1, qv, rs, p, slot, block_table, max_pages, k_cache, v_cache, rel_proj, kv_heads, g, kv_fmt, extent,
              scale, bsh[warp], tsh[warp], qsh[warp], lane);
    const size_t plane = (size_t)rows * heads * SPLIT_MAX;
    const size_t idx = hrow * SPLIT_MAX + s;
    if (lane == 0) {
        part[idx] = m;
        part[plane + idx] = l;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) part[2 * plane + idx * HEAD_DIM + 4 * lane + i] = acc[i];
}

// Split pair, pass 2: one warp per (row, head) combines the row's slices with the sink by the exact log-sum-exp:
// M = max(sink, m_s), L = exp(sink - M) + sum_s l_s exp(m_s - M), A = sum_s acc_s exp(m_s - M), out = bf16(bf16(A / L) * sigmoid(gate)).
// CTA (blockIdx.x = head group, blockIdx.y = row). Rows the short kernel owns (or that write nothing) return.
__global__ void __launch_bounds__(WARP_NT) attn_split_reduce_k(const u16* __restrict__ sink, const u16* __restrict__ gate,
                                                               const int* __restrict__ slots, int slot0, const int* __restrict__ pos,
                                                               const float* __restrict__ part, u16* __restrict__ out, int rows,
                                                               int heads, int window, int n_slots) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * HEADS_PER_CTA + warp;
    const int row = blockIdx.y;
    if (row >= rows || h >= heads) return;  // warp-uniform
    const int p = pos[row];
    if (p < 0) return;
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (slot < 0 || slot >= n_slots) return;
    const int lo = row_lo(p, window);
    const int len = p - lo + 1;
    if (len <= SPLIT_MIN_LEN) return;
    const int nsplit = split_count(len);
    const size_t hrow = (size_t)row * heads + h;
    const size_t plane = (size_t)rows * heads * SPLIT_MAX;
    const float* pm = part;
    const float* pl = part + plane;
    const float* pa = part + 2 * plane;
    const float sk = bf2f(sink[hrow]);
    float mx = sk;
    for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, pm[hrow * SPLIT_MAX + s]);
    float L = expf(sk - mx);
    float A[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < nsplit; ++s) {
        const size_t idx = hrow * SPLIT_MAX + s;
        const float w = expf(pm[idx] - mx);  // 0 for an empty slice (m = -inf)
        L = L + pl[idx] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) A[i] = A[i] + pa[idx * HEAD_DIM + 4 * lane + i] * w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t o = hrow * HEAD_DIM + 4 * lane + i;
        const float a = rbf(A[i] / L);
        out[o] = f2bf(a * sigmoid_f(bf2f(gate[o])));
    }
}

// ---------------------------------------------------------------------------------------- flash prefill attention (prompt rows)
//
// The prompt rows' attention: a tensor-core flash kernel (bf16 KV only; a q4 cache keeps the scan above for prompt rows too). It is a
// SECOND arithmetic: decode steps and verify windows keep `attn_k` / `attn_split_k` / `attn_split_reduce_k`, so a prompt row and a decode
// row at the same position agree to the formula's tolerance, not bit for bit (the engine dispatches by call kind, not by row count).
//
// One CTA = 128 consecutive rows of one slot (8 warps, warp w owns rows 16 w .. 16 w + 15, the m16 of m16n8k16) and one query head; the
// grid's x is the head, so the three heads of a kv head are neighbours and share its K/V tiles through L2. Keys go in tiles of 64 at
// ABSOLUTE 64-aligned positions (a tile never straddles a 256-token page), two stages of cp.async, in ascending order through an online
// softmax in the exp2 domain:
//   score  s = (dot(q, k) * scale + bias) * log2(e): Q K^T by mma (bf16 in, fp32 out; q and k are bf16 values, so the products are exact);
//   bias      = rel . rel_proj[:, p - j] for p - j < extent, else 0, by mma too: per 32-key half the warp forms rel (16 rows x 16) times
//               the 48 distances the half can need (rel_proj transposed to [extent][16] in `part` by `rel_t_k`), stages the 16 x 48 f32
//               block in shared memory and reads score (i, j)'s bias at distance column i - j + 31;
//   softmax   m starts at the row's sink (finite), l at 1 (held by lane t4 == 0 of the row's quad), o at 0; per tile the row max over the
//             quad, m' = max(m, tile max), c = exp2(m - m') when the max moved else exactly 1, p = exp2(s - m') for visible keys else
//             exactly 0, l = l c + sum p (fp32), o = o c + fp16(p) fp16(V) by mma (V converted in shared memory once per tile);
//   output    out = bf16(bf16(o / l) * sigmoid(gate)), l the quad sum (xor 1 then 2).
//
// Bits. A row's output is a function of its own position, query, rel, sink, gate and its slot's keys in [lo, p]: the tile grid is absolute;
// a key outside [lo, p] (above the row, below its window, or in an unallocated page) scores -inf by absolute index and takes p = 0
// exactly; a tile with no visible key for a row leaves its m, l (c = 1, sum 0) and o (times 1, plus 0 V) unchanged, so the row's state
// sees exactly the tiles that intersect [lo, p], in order; every reduction runs within the row's quad in a fixed order; an mma output
// element depends only on its own A row and B column. So neither the other rows of the call, nor the call's cut, nor the CTA the row sits
// in change a bit: chunked == whole and cached == cold hold for prompt rows. Keys a CTA loads outside [lo of its first row, p of its last]
// are zero-filled without a read; the ones inside are written keys (finite), so 0 * V is 0.
namespace fl {
constexpr int ROWS = 128;                 // query rows per CTA
constexpr int WARPS = ROWS / 16;          // one m16 per warp
constexpr int NT = WARPS * 32;            // 256 threads
constexpr int TK = 64;                    // keys per tile
constexpr int ROWB = HEAD_DIM * 2;        // bytes of one (token, kv head) bf16 record
constexpr int TILEB = TK * ROWB;          // 16 KiB
constexpr int STAGES = 2;
constexpr int BCOLS = 48;                 // distances one 32-key half can need: 16 rows + 32 keys - 1, as 6 n-tiles
constexpr int BSTR = 52;                  // floats per staged bias row (48 + 4: spreads the rows over the banks)
constexpr int BIASB = 16 * BSTR * 4;      // staged bias bytes per warp
constexpr int SMEM = STAGES * 2 * TILEB + WARPS * BIASB;  // 65,536 + 26,624 = 92,160 bytes (a block may take 99 KiB on this part)
constexpr float LOG2E = 1.4426950408889634f;
}  // namespace fl

// Shared tiles store the 16-byte chunk c of key row r at chunk c ^ (r & 7): the 8 rows one ldmatrix reads land in 8 bank groups.
__device__ __forceinline__ u32 fl_swz(int key, int chunk) { return (u32)(key * fl::ROWB + ((chunk ^ (key & 7)) << 4)); }
__device__ __forceinline__ u32 fl_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void fl_cp16(u32 dst, const void* src, bool valid) {
    const int sz = valid ? 16 : 0;  // 0: zero-fill, no global read
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void fl_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void fl_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void fl_ldsm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void fl_ldsm4_t(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
// d += a b, m16n8k16, fp16 in, f32 accumulate (P V)
__device__ __forceinline__ void fl_mma_h(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 fl_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const u32*>(&h);
}
// 8 bf16 -> 8 fp16 (exact for every |v| in [6.1e-5, 65504]: the values a normed V holds)
__device__ __forceinline__ uint4 fl_bf8_to_h8(uint4 w) {
    const u32 ws[4] = {w.x, w.y, w.z, w.w};
    u32 r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = fl_pack_h2(__uint_as_float(ws[i] << 16), __uint_as_float(ws[i] & 0xFFFF0000u));
    return make_uint4(r[0], r[1], r[2], r[3]);
}
// d += a b, m16n8k16, bf16 in, f32 accumulate
__device__ __forceinline__ void fl_mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float fl_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ u32 fl_ld32(const u16* p) { return *reinterpret_cast<const u32*>(p); }

// rel_proj bf16 [16, extent] -> rel_t bf16 [extent, 16] (one thread per element), so a B fragment of the bias mma is two 32-bit loads.
__global__ void __launch_bounds__(256) rel_t_k(const u16* __restrict__ rel_proj, u16* __restrict__ rel_t, int extent) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= extent * D_REL) return;
    const int dist = i / D_REL, d = i - dist * D_REL;
    rel_t[i] = rel_proj[(size_t)d * extent + dist];
}

// grid (heads, row blocks of fl::ROWS). Rows are consecutive positions of slot `slot` (pos[r] = pos[0] + r, the prefill contract).
__global__ void __launch_bounds__(fl::NT, 1)
attn_flash_k(const u16* __restrict__ q, const u16* __restrict__ rel, const u16* __restrict__ sink, const u16* __restrict__ gate,
             const int* __restrict__ pos, int slot, const int* __restrict__ block_table, const u16* __restrict__ k_cache,
             const u16* __restrict__ v_cache, const u16* __restrict__ rel_t, u16* __restrict__ out, int rows, int heads, int kv_heads,
             int window, int max_pages, int n_slots, int extent, float scale) {
    using namespace fl;
    extern __shared__ __align__(128) unsigned char fl_smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
    const int h = blockIdx.x;
    const int g = h / (heads / kv_heads);
    const int r0 = blockIdx.y * ROWS;
    if (r0 >= rows) return;  // CTA-uniform
    const int nr = imin(ROWS, rows - r0);
    const int wr0 = r0 + warp * 16;
    const int wn = imin(16, nr - warp * 16);  // rows of this warp (<= 0: none)
    const int ra = wr0 + g8, rb = wr0 + g8 + 8;
    const bool va = g8 < wn, vb = g8 + 8 < wn;
    const size_t ha = (size_t)ra * heads + h, hb = (size_t)rb * heads + h;
    if (slot < 0 || slot >= n_slots) {  // no slot, no keys: the sink-only attention has a zero value (as the scan)
        for (int dn = 0; dn < 16; ++dn) {
            const int d = dn * 8 + 2 * t4;
            if (va) *reinterpret_cast<u32*>(out + ha * HEAD_DIM + d) = 0u;
            if (vb) *reinterpret_cast<u32*>(out + hb * HEAD_DIM + d) = 0u;
        }
        return;
    }
    const int p_first = pos[r0], p_last = pos[r0 + nr - 1];
    const int lo_cta = row_lo(p_first, window);
    const int t_begin = lo_cta / TK, t_end = p_last / TK;  // inclusive
    const int pw = wn > 0 ? pos[wr0] : 0;                  // the warp's first row; row i of the warp is at pw + i
    const int pw_last = wn > 0 ? pos[wr0 + wn - 1] : -1;
    const int lo_w = row_lo(pw, window);
    const int pa = va ? pos[ra] : -1, pb = vb ? pos[rb] : -1;
    const int loa = row_lo(pa, window), lob = row_lo(pb, window);
    const int* tab = block_table + (size_t)slot * max_pages;
    const float sl2 = scale * LOG2E;

    // the warp's A operands: q (8 k steps of 16 over the head dim) and rel (one k step of 16)
    u32 qa[8][4], rela[4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int c0 = ks * 16 + 2 * t4;
        qa[ks][0] = va ? fl_ld32(q + ha * HEAD_DIM + c0) : 0u;
        qa[ks][1] = vb ? fl_ld32(q + hb * HEAD_DIM + c0) : 0u;
        qa[ks][2] = va ? fl_ld32(q + ha * HEAD_DIM + c0 + 8) : 0u;
        qa[ks][3] = vb ? fl_ld32(q + hb * HEAD_DIM + c0 + 8) : 0u;
    }
    rela[0] = va ? fl_ld32(rel + ha * D_REL + 2 * t4) : 0u;
    rela[1] = vb ? fl_ld32(rel + hb * D_REL + 2 * t4) : 0u;
    rela[2] = va ? fl_ld32(rel + ha * D_REL + 2 * t4 + 8) : 0u;
    rela[3] = vb ? fl_ld32(rel + hb * D_REL + 2 * t4 + 8) : 0u;

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float ma = va ? bf2f(sink[ha]) * LOG2E : 0.f, mb = vb ? bf2f(sink[hb]) * LOG2E : 0.f;  // the sink starts the softmax
    float la = t4 == 0 ? 1.f : 0.f, lb = t4 == 0 ? 1.f : 0.f;                              // exp2(sink - m) = 1, held once per row

    const u32 kb0 = fl_smem_u32(fl_smem), vb0 = kb0 + STAGES * TILEB;
    float* bstage = reinterpret_cast<float*>(fl_smem + STAGES * 2 * TILEB + warp * BIASB);

    // tile t (keys 64 t .. 64 t + 63) into `stage`: keys outside [lo_cta, p_last] or in an unallocated page are zero-filled
    auto load_tile = [&](int t, int stage) {
        const int ts = t * TK;
        const int pi = ts / PAGE;
        const int page = pi < max_pages ? tab[pi] : -1;
        const size_t tok0 = page >= 0 ? (size_t)page * PAGE + (ts % PAGE) : 0;
        const u32 ks_ = kb0 + stage * TILEB, vs_ = vb0 + stage * TILEB;
        const int ch = tid & 15;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = (tid >> 4) + 16 * i;
            const int j = ts + key;
            const bool ok = page >= 0 && j >= lo_cta && j <= p_last;
            const size_t src = ok ? ((tok0 + key) * kv_heads + g) * HEAD_DIM + ch * 8 : 0;
            fl_cp16(ks_ + fl_swz(key, ch), k_cache + src, ok);
            fl_cp16(vs_ + fl_swz(key, ch), v_cache + src, ok);
        }
    };

    if (t_begin <= t_end) load_tile(t_begin, 0);
    fl_commit();
    for (int t = t_begin; t <= t_end; ++t) {
        const int it = t - t_begin;
        if (t + 1 <= t_end) load_tile(t + 1, (it + 1) % STAGES);
        fl_commit();
        fl_wait1();
        __syncthreads();  // tile t is resident
        {
            // V to fp16 in place (P V runs in fp16: P keeps 11 bits), each thread its own 4 chunks of the tile
            unsigned char* vt = fl_smem + STAGES * TILEB + (it % STAGES) * TILEB;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = (tid >> 4) + 16 * i;
                uint4* c = reinterpret_cast<uint4*>(vt + fl_swz(key, tid & 15));
                *c = fl_bf8_to_h8(*c);
            }
        }
        __syncthreads();  // the fp16 V tile is complete
        const int ts = t * TK;
        const int pi = ts / PAGE;
        const bool tile_ok = (pi < max_pages ? tab[pi] : -1) >= 0;
        // warp-uniform: does any row of the warp see a key of this tile?
        if (wn > 0 && tile_ok && ts <= pw_last && ts + TK - 1 >= lo_w) {
            const u32 kst = kb0 + (it % STAGES) * TILEB, vst = vb0 + (it % STAGES) * TILEB;
            // S = Q K^T: 8 key n-tiles of 8, 8 k steps of 16; one ldmatrix gives two n-tiles' B fragments
            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    const int krow = jp * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int chunk = ks * 2 + ((lane >> 3) & 1);
                    u32 b[4];
                    fl_ldsm4(b, kst + fl_swz(krow, chunk));
                    fl_mma(s[2 * jp], qa[ks], b[0], b[1]);
                    fl_mma(s[2 * jp + 1], qa[ks], b[2], b[3]);
                }
            }
            // scale, bias, mask, per 32-key half
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int hs = ts + 32 * hh;           // the half's first key
                const int dbase = pw - hs - 31;        // distance of staged column 0: dist(i, jj) = dbase + i - jj + 31
                const bool need = dbase < extent && pw + 15 - hs >= 0;  // some (row, key) of the half has 0 <= dist < extent
                if (need) {
                    float bm[6][4];
#pragma unroll
                    for (int c6 = 0; c6 < 6; ++c6) {
                        bm[c6][0] = bm[c6][1] = bm[c6][2] = bm[c6][3] = 0.f;
                        const int col = dbase + c6 * 8 + g8;
                        const bool cok = col >= 0 && col < extent;
                        const u32 b0 = cok ? fl_ld32(rel_t + (size_t)col * D_REL + 2 * t4) : 0u;
                        const u32 b1 = cok ? fl_ld32(rel_t + (size_t)col * D_REL + 2 * t4 + 8) : 0u;
                        fl_mma(bm[c6], rela, b0, b1);
                    }
#pragma unroll
                    for (int c6 = 0; c6 < 6; ++c6) {
                        const int c = c6 * 8 + 2 * t4;
                        bstage[g8 * BSTR + c] = bm[c6][0];
                        bstage[g8 * BSTR + c + 1] = bm[c6][1];
                        bstage[(g8 + 8) * BSTR + c] = bm[c6][2];
                        bstage[(g8 + 8) * BSTR + c + 1] = bm[c6][3];
                    }
                    __syncwarp();
                }
#pragma unroll
                for (int n4 = 0; n4 < 4; ++n4) {
                    const int nt = 4 * hh + n4;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int jl = n4 * 8 + 2 * t4 + e;  // key within the half
                        const int j = hs + jl;
                        const float bia = need ? bstage[g8 * BSTR + (g8 - jl + 31)] : 0.f;
                        const float bib = need ? bstage[(g8 + 8) * BSTR + (g8 + 8 - jl + 31)] : 0.f;
                        const bool oka = va && j >= loa && j <= pa;
                        const bool okb = vb && j >= lob && j <= pb;
                        s[nt][e] = oka ? (s[nt][e] * scale + bia) * LOG2E : -INFINITY;
                        s[nt][2 + e] = okb ? (s[nt][2 + e] * scale + bib) * LOG2E : -INFINITY;
                    }
                }
                if (need) __syncwarp();  // the next half overwrites the staged block
            }
            // online softmax, per row (the quad of the row: xor 1, 2)
            float tma = -INFINITY, tmb = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                tma = fmaxf(tma, fmaxf(s[nt][0], s[nt][1]));
                tmb = fmaxf(tmb, fmaxf(s[nt][2], s[nt][3]));
            }
            tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 1));
            tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 1));
            tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 2));
            tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 2));
            const bool mva = tma > ma, mvb = tmb > mb;  // false for a row with no visible key here (tile max -inf)
            const float na = mva ? tma : ma, nb = mvb ? tmb : mb;
            const float ca = mva ? fl_exp2(ma - na) : 1.f, cb = mvb ? fl_exp2(mb - nb) : 1.f;
            ma = na;
            mb = nb;
            u32 pk[8][2];
            float sa = 0.f, sb = 0.f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float p0 = s[nt][0] == -INFINITY ? 0.f : fl_exp2(s[nt][0] - na);
                const float p1 = s[nt][1] == -INFINITY ? 0.f : fl_exp2(s[nt][1] - na);
                const float p2 = s[nt][2] == -INFINITY ? 0.f : fl_exp2(s[nt][2] - nb);
                const float p3 = s[nt][3] == -INFINITY ? 0.f : fl_exp2(s[nt][3] - nb);
                sa = sa + (p0 + p1);
                sb = sb + (p2 + p3);
                pk[nt][0] = fl_pack_h2(p0, p1);
                pk[nt][1] = fl_pack_h2(p2, p3);
            }
            la = la * ca + sa;
            lb = lb * cb + sb;
            if (__any_sync(0xffffffffu, mva || mvb)) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o[i][0] *= ca;
                    o[i][1] *= ca;
                    o[i][2] *= cb;
                    o[i][3] *= cb;
                }
            }
            // O += P V: 4 k steps of 16 keys, 16 n-tiles of 8 dims; V fragments by ldmatrix.trans (V is [key][dim])
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const u32 pa4[4] = {pk[2 * kc][0], pk[2 * kc][1], pk[2 * kc + 1][0], pk[2 * kc + 1][1]};
                const int vrow = kc * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int chunk = dp * 2 + (lane >> 4);
                    u32 b[4];
                    fl_ldsm4_t(b, vst + fl_swz(vrow, chunk));
                    fl_mma_h(o[2 * dp], pa4, b[0], b[1]);
                    fl_mma_h(o[2 * dp + 1], pa4, b[2], b[3]);
                }
            }
        }
        __syncthreads();  // every warp is done with this stage before the next iteration's load overwrites it
    }
    la = la + __shfl_xor_sync(0xffffffffu, la, 1);
    lb = lb + __shfl_xor_sync(0xffffffffu, lb, 1);
    la = la + __shfl_xor_sync(0xffffffffu, la, 2);
    lb = lb + __shfl_xor_sync(0xffffffffu, lb, 2);
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int d = dn * 8 + 2 * t4;
        if (va) {
            const size_t idx = ha * HEAD_DIM + d;
            const u32 gw = fl_ld32(gate + idx);
            const float a0 = rbf(o[dn][0] / la), a1 = rbf(o[dn][1] / la);
            const u32 w = (u32)f2bf(a0 * sigmoid_f(bf2f((u16)(gw & 0xFFFFu)))) | ((u32)f2bf(a1 * sigmoid_f(bf2f((u16)(gw >> 16)))) << 16);
            *reinterpret_cast<u32*>(out + idx) = w;
        }
        if (vb) {
            const size_t idx = hb * HEAD_DIM + d;
            const u32 gw = fl_ld32(gate + idx);
            const float a0 = rbf(o[dn][2] / lb), a1 = rbf(o[dn][3] / lb);
            const u32 w = (u32)f2bf(a0 * sigmoid_f(bf2f((u16)(gw & 0xFFFFu)))) | ((u32)f2bf(a1 * sigmoid_f(bf2f((u16)(gw >> 16)))) << 16);
            *reinterpret_cast<u32*>(out + idx) = w;
        }
    }
}

// ------------------------------------------------------------------------------------------------- softcapped SwiGLU

// Inkling2LoopSoftcappedSwiGLU: out = bf16((4 tanh(g / 4)) * sigmoid(g) * (25 tanh(u / 25))). The sigmoid sees the raw gate.
__global__ void __launch_bounds__(NORM_NT) softcapped_swiglu_k(const u16* __restrict__ g, const u16* __restrict__ u,
                                                              u16* __restrict__ out, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const float gg = bf2f(g[i]);
        const float uu = bf2f(u[i]);
        const float a = softcap_f(gg, 4.0f) * sigmoid_f(gg);
        out[i] = f2bf(a * softcap_f(uu, 25.0f));
    }
}

// ---------------------------------------------------------------------------------------------------------- router

__device__ __forceinline__ void route_pick8(const float* sc, const float* sel, int experts, int row, int lane, int* idx_out, float* w_out,
                                            float route_scale) {
    bool taken[ROUTE_MAX_E / 32];
#pragma unroll
    for (int t = 0; t < ROUTE_MAX_E / 32; ++t) taken[t] = false;
    int chosen[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float bsel = -INFINITY;
        int bidx = 0x7fffffff;
#pragma unroll
        for (int t = 0; t < ROUTE_MAX_E / 32; ++t) {
            const int e = lane + 32 * t;
            if (e < experts && !taken[t]) {
                float s = sel[e];
                if (s > bsel || (s == bsel && e < bidx)) {
                    bsel = s;
                    bidx = e;
                }
            }
        }
        // keep the better candidate of each butterfly pair: higher value, then lower index
        for (int off = 16; off >= 1; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bsel, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bidx, off);
            if (os > bsel || (os == bsel && oi < bidx)) {
                bsel = os;
                bidx = oi;
            }
        }
        chosen[k] = bidx;  // identical on every lane
#pragma unroll
        for (int t = 0; t < ROUTE_MAX_E / 32; ++t)
            if (lane + 32 * t == bidx) taken[t] = true;
    }
    if (lane == 0) {
        float tot = 0.f;
        float ws[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            ws[k] = sc[chosen[k]];
            tot = tot + ws[k];
            idx_out[(size_t)row * TOPK + k] = chosen[k];
        }
        for (int k = 0; k < TOPK; ++k) w_out[(size_t)row * TOPK + k] = (ws[k] / (tot + 1e-20f)) * route_scale;
    }
}

// Inkling2LoopTopKRouter in fp32. One CTA per row: logits = gate_w . x (warp per expert, lane stride, butterfly), scores =
// sigmoid(logits), selection values = scores + e_score_correction_bias. The top-8 by selection value (value descending, lower
// expert index on a tie; NaN ranks last) are taken in that order; the weights are the unbiased scores normalised over the 8:
// w_k = score_k / (sum + 1e-20) * route_scale. idx_out i32 [rows, 8], w_out f32 [rows, 8] (in selection order), logits_out f32
// [rows, experts] (nullable). experts % 32 == 0, experts <= ROUTE_MAX_E. gate_w bf16 [experts, hidden]; bias f32 [experts].
template <int NT>
__global__ void __launch_bounds__(NT) route_topk8_k(const u16* __restrict__ x, const u16* __restrict__ gate_w,
                                                         const float* __restrict__ bias, int* __restrict__ idx_out,
                                                         float* __restrict__ w_out, float* __restrict__ logits_out, int hidden,
                                                         int experts, float route_scale) {
    extern __shared__ float rsm[];
    float* sx = rsm;                 // [hidden]   the row, fp32
    float* lg = rsm + hidden;        // [experts]  logits
    float* sc = lg + experts;        // [experts]  scores
    float* sel = sc + experts;       // [experts]  selection values: score + bias (NaN ranks last)
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int NW = NT / 32;
    const u16* xr = x + (size_t)row * hidden;
    for (int i = tid; i < hidden; i += NT) sx[i] = bf2f(xr[i]);
    __syncthreads();
    // Four experts per warp pass: four independent lane-strided chains (each keeps its own summation order), so the
    // gate_w loads of the four rows are in flight together.
    for (int e0 = warp; e0 < experts; e0 += 4 * NW) {
        const int e1 = e0 + NW, e2 = e0 + 2 * NW, e3 = e0 + 3 * NW;
        const int c1 = e1 < experts ? e1 : e0, c2 = e2 < experts ? e2 : e0, c3 = e3 < experts ? e3 : e0;
        const u16* w0 = gate_w + (size_t)e0 * hidden;
        const u16* w1 = gate_w + (size_t)c1 * hidden;
        const u16* w2 = gate_w + (size_t)c2 * hidden;
        const u16* w3 = gate_w + (size_t)c3 * hidden;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 8
        for (int i = lane; i < hidden; i += 32) {
            const float xv = sx[i];
            a0 = a0 + xv * bf2f(w0[i]);
            a1 = a1 + xv * bf2f(w1[i]);
            a2 = a2 + xv * bf2f(w2[i]);
            a3 = a3 + xv * bf2f(w3[i]);
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        a3 = warp_sum(a3);
        if (lane == 0) {
            lg[e0] = a0;
            if (e1 < experts) lg[e1] = a1;
            if (e2 < experts) lg[e2] = a2;
            if (e3 < experts) lg[e3] = a3;
        }
    }
    __syncthreads();
    for (int e = tid; e < experts; e += NT) {
        sc[e] = sigmoid_f(lg[e]);
        const float sv = sc[e] + bias[e];
        sel[e] = isnan(sv) ? -INFINITY : sv;
    }
    __syncthreads();
    if (warp == 0) route_pick8(sc, sel, experts, row, lane, idx_out, w_out, route_scale);
    if (logits_out != nullptr) {
        for (int e = tid; e < experts; e += NT) logits_out[(size_t)row * experts + e] = lg[e];
    }
}

// Multi-CTA router for decode-sized batches (rows <= ROUTE_WIDE_ROWS). Phase 1, grid (ceil(experts / ROUTE_P1_EPC), rows):
// CTA b owns experts [b * 16, b * 16 + 16), warp w computes experts b * 16 + w and + 8. Each logit is the same lane-strided
// chain and warp_sum as route_topk8_k, so the bits match. Logits go to the module-scope g_route_lg (no allocation, graph-safe);
// phase 2, grid (rows), runs sigmoid, bias, route_pick8 and the logits write. Calls that share g_route_lg must be stream-ordered
// (they are: one stream per call).
constexpr int ROUTE_P1_NT = 256;
constexpr int ROUTE_P1_EPC = 16;               // experts per phase-1 CTA
constexpr int ROUTE_FAST_MAX_HIDDEN = 12288;   // phase 1 stages the row in dynamic smem: 4 * hidden <= 48 KB
__device__ float g_route_lg[ROUTE_WIDE_ROWS * ROUTE_MAX_E];

__global__ void __launch_bounds__(ROUTE_P1_NT) route_logits_p1_k(const u16* __restrict__ x, const u16* __restrict__ gate_w, int hidden,
                                                                 int experts) {
    extern __shared__ float sx1[];  // [hidden] the row, fp32
    const int row = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const u16* xr = x + (size_t)row * hidden;
    for (int i = tid; i < hidden; i += ROUTE_P1_NT) sx1[i] = bf2f(xr[i]);
    __syncthreads();
    constexpr int NW = ROUTE_P1_NT / 32;
#pragma unroll
    for (int t = 0; t < ROUTE_P1_EPC / NW; ++t) {
        const int e = blockIdx.x * ROUTE_P1_EPC + t * NW + warp;
        if (e >= experts) continue;  // warp-uniform
        const u16* wr = gate_w + (size_t)e * hidden;
        float a = 0.f;
        for (int i = lane; i < hidden; i += 32) a = a + sx1[i] * bf2f(wr[i]);
        a = warp_sum(a);
        if (lane == 0) g_route_lg[(size_t)row * ROUTE_MAX_E + e] = a;
    }
}

__global__ void __launch_bounds__(ROUTE_P1_NT) route_select_k(const float* __restrict__ bias, int* __restrict__ idx_out,
                                                               float* __restrict__ w_out, float* __restrict__ logits_out, int experts,
                                                               float route_scale) {
    __shared__ float sc[ROUTE_MAX_E];
    __shared__ float sel[ROUTE_MAX_E];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* lg = g_route_lg + (size_t)row * ROUTE_MAX_E;
    for (int e = tid; e < experts; e += ROUTE_P1_NT) {
        sc[e] = sigmoid_f(lg[e]);
        const float sv = sc[e] + bias[e];
        sel[e] = isnan(sv) ? -INFINITY : sv;
    }
    __syncthreads();
    if (warp == 0) route_pick8(sc, sel, experts, row, lane, idx_out, w_out, route_scale);
    if (logits_out != nullptr) {
        for (int e = tid; e < experts; e += ROUTE_P1_NT) logits_out[(size_t)row * experts + e] = lg[e];
    }
}

// ---------------------------------------------------------------------------------------------------- logit softcap

// Inkling2LoopSoftcap over the logits: columns [0, valid) get 30 tanh(x / 30); the padded tail [valid, stride) is masked to -inf
// (never a sampling candidate). logits f32 [rows, stride], in place.
__global__ void __launch_bounds__(NORM_NT) logit_softcap_k(float* __restrict__ logits, long long total, int stride, int valid,
                                                          float cap) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int col = (int)(i % stride);
        logits[i] = col < valid ? softcap_f(logits[i], cap) : -INFINITY;
    }
}

// ------------------------------------------------------------------------------------------------------ MTP RNN

// Inkling2MTPHead._rnn_step: z = [state (R) | markov_w1[prev] (R) | hidden (H) | f_rnn (H)] (bf16; a prev token outside
// [0, vocab) gives a zero embedding); pre = bf16(proj_w . z + proj_b) with 3R outputs; then, chunked as (gate, candidate, output):
//   gate = bf16(sigmoid(gate)), kept = bf16(gate * state), blend = bf16(bf16(1 - gate) * bf16(tanh(candidate))),
//   state' = bf16(kept + blend),  latent = bf16(tanh(output))   (sglang_kernel_inkling2_mtp.py `_rnn_gates`, the same roundings).
// The concatenation order and the chunk order are the ones the reference's Inkling2MTPHead implies (rnn_proj has 2R + 2H inputs and
// 3R outputs, chunked into three R-wide groups); inkling2_mtp.py only calls the sglang kernels that build them. One CTA per row;
// dynamic smem = 4 * (2R + 2H + 3R) bytes. proj_w bf16 [3R, 2R + 2H]; proj_b bf16 [3R] (nullable).
__global__ void __launch_bounds__(NORM_NT) mtp_rnn_step_k(const u16* __restrict__ state, const int* __restrict__ prev,
                                                         const u16* __restrict__ w1, const u16* __restrict__ hid,
                                                         const u16* __restrict__ fr, const u16* __restrict__ proj_w,
                                                         const u16* __restrict__ proj_b, u16* __restrict__ state_out,
                                                         u16* __restrict__ latent, int vocab, int rank, int hidden) {
    extern __shared__ float msm[];
    const int zin = 2 * rank + 2 * hidden, nout = 3 * rank;
    float* z = msm;
    float* pre = msm + zin;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < rank; i += NORM_NT) z[i] = bf2f(state[(size_t)row * rank + i]);
    const int p = prev[row];
    const bool ok = (unsigned)p < (unsigned)vocab;
    for (int i = tid; i < rank; i += NORM_NT) z[rank + i] = ok ? bf2f(w1[(size_t)p * rank + i]) : 0.f;
    for (int i = tid; i < hidden; i += NORM_NT) {
        z[2 * rank + i] = bf2f(hid[(size_t)row * hidden + i]);
        z[2 * rank + hidden + i] = bf2f(fr[(size_t)row * hidden + i]);
    }
    __syncthreads();
    for (int o = warp; o < nout; o += NORM_NT / 32) {
        const u16* wr = proj_w + (size_t)o * zin;
        float acc = 0.f;
        for (int k = lane; k < zin; k += 32) acc = acc + bf2f(wr[k]) * z[k];
        acc = warp_sum(acc);
        if (lane == 0) {
            const float b = proj_b != nullptr ? bf2f(proj_b[o]) : 0.f;
            pre[o] = rbf(acc + b);
        }
    }
    __syncthreads();
    // The gate chain of sglang_kernel_inkling2_mtp.py `_rnn_gates`, which rounds each eager op to bf16: gate = bf16(sigmoid(raw)),
    // kept = bf16(gate * state), blend = bf16(bf16(1 - gate) * bf16(tanh(cand))), state' = bf16(kept + blend);
    // latent = bf16(tanh(out)). The chunks are (gate, candidate, output) of the R-wide pieces of the 3R projection.
    for (int r = tid; r < rank; r += NORM_NT) {
        const float gate = rbf(sigmoid_f(pre[r]));
        const float kept = rbf(gate * z[r]);
        const float blend = rbf(rbf(1.0f - gate) * rbf(tanhf(pre[rank + r])));
        state_out[(size_t)row * rank + r] = f2bf(kept + blend);
        latent[(size_t)row * rank + r] = f2bf(tanhf(pre[2 * rank + r]));
    }
}

// Inkling2 DSpark tap mix (`mix_rmsnorm` of sglang_kernel_inkling2_mtp.py, `_mix_rmsnorm`): for one row of `taps` target
// hidden states, mixed[h] = sum over taps t in order of x[t, h] * alpha[t] (fp32), then y[h] = bf16((mixed[h] * inv) * weight[h]),
// inv = 1 / sqrt(sum(mixed^2) / hidden + eps). alpha is a row of softmax(fuse_weight) (bf16, `[taps]`). One CTA per row; the
// mix is recomputed for the output pass (same operands in the same order, so the same bits).
__global__ void __launch_bounds__(NORM_NT) mix_rmsnorm_k(const u16* __restrict__ x, const u16* __restrict__ alpha,
                                                        const u16* __restrict__ weight, u16* __restrict__ y, int taps, int hidden,
                                                        float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t row_base = (size_t)blockIdx.x * taps * hidden;
    float ss = 0.f;
    for (int h = threadIdx.x; h < hidden; h += NORM_NT) {
        float m = 0.f;
        for (int t = 0; t < taps; ++t) m = m + bf2f(x[row_base + (size_t)t * hidden + h]) * bf2f(alpha[t]);
        ss = ss + m * m;
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)hidden + eps);
    for (int h = threadIdx.x; h < hidden; h += NORM_NT) {
        float m = 0.f;
        for (int t = 0; t < taps; ++t) m = m + bf2f(x[row_base + (size_t)t * hidden + h]) * bf2f(alpha[t]);
        y[(size_t)blockIdx.x * hidden + h] = f2bf((m * inv) * bf2f(weight[h]));
    }
}

// Row-invariant plain BF16 linear: y[r, j] = bf16(sum_k x[r, k] * w[j, k] + (bias ? bias[j] : 0)).
// x bf16 [rows, k], w bf16 [n, k], bias bf16 [n] or null, y bf16 [rows, n]. CTA tile 64 rows x 64 outputs, 16 x 16 threads, each
// thread 4 x 4 outputs. The k loop walks the tiles in order and each output accumulates k = 0, 1, ... in order, one fp32 multiply and
// one add per term (fmad=false), so every output has the bits of the one-thread-per-output walk it replaces.
constexpr int LIN_BM = 64, LIN_BN = 64, LIN_BK = 32;
__global__ void __launch_bounds__(256) bf16_linear_k(const u16* __restrict__ x, const u16* __restrict__ w,
                                                     const u16* __restrict__ bias, u16* __restrict__ y, int rows, int k, int n) {
    __shared__ float xs[LIN_BM][LIN_BK + 1];
    __shared__ float ws[LIN_BN][LIN_BK + 1];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.y * LIN_BM, j0 = blockIdx.x * LIN_BN;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[i][jj] = 0.f;
    for (int kb = 0; kb < k; kb += LIN_BK) {
        for (int e = tid; e < LIN_BM * LIN_BK; e += 256) {
            const int rr = e / LIN_BK, kk = e - rr * LIN_BK;
            const int gr = r0 + rr, gk = kb + kk;
            xs[rr][kk] = (gr < rows && gk < k) ? bf2f(x[(size_t)gr * k + gk]) : 0.f;
            const int gj = j0 + rr;
            ws[rr][kk] = (gj < n && gk < k) ? bf2f(w[(size_t)gj * k + gk]) : 0.f;
        }
        __syncthreads();
        const int kmax = imin(LIN_BK, k - kb);
        float part[4][4];  // this k tile's chain from +0, then added to the running sum (the matvec's order)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) part[i][jj] = 0.f;
        for (int kk = 0; kk < kmax; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = xs[ty * 4 + i][kk];
                b[i] = ws[tx * 4 + i][kk];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) part[i][jj] = part[i][jj] + a[i] * b[jj];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) acc[i][jj] = acc[i][jj] + part[i][jj];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gr = r0 + ty * 4 + i;
        if (gr >= rows) continue;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int gj = j0 + tx * 4 + jj;
            if (gj >= n) continue;
            float v = acc[i][jj];
            if (bias != nullptr) v = v + bf2f(bias[gj]);
            y[(size_t)gr * n + gj] = f2bf(v);
        }
    }
}

// Decode-sized linear (rows <= 8): one warp per output (r, j). The sum is bf16_linear_k's: k in tiles of LIN_BK = 32, each tile a
// serial fp32 chain from +0 (acc = acc + x * w, fmad=false), the tiles' partials added to the running sum in tile order. Lane l
// computes tiles l, l + 32, ... (coalesced 64-byte reads), the partials go to shared memory and lane 0 adds them in order, so the bits
// equal the tile kernel's for every row.
constexpr int MV_WARPS = 4;
constexpr int MV_MAX_TILES = 512;  // k up to 16,384
__global__ void __launch_bounds__(MV_WARPS * 32) bf16_matvec_k(const u16* __restrict__ x, const u16* __restrict__ w,
                                                              const u16* __restrict__ bias, u16* __restrict__ y, int rows, int k,
                                                              int n) {
    __shared__ float parts[MV_WARPS][MV_MAX_TILES];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * MV_WARPS + warp;
    const int r = blockIdx.y;
    if (j >= n || r >= rows) return;  // warp-uniform
    const u16* xr = x + (size_t)r * k;
    const u16* wr = w + (size_t)j * k;
    const int tiles = (k + LIN_BK - 1) / LIN_BK;
    const bool vec = ((k & (LIN_BK - 1)) == 0) && ((((uintptr_t)x) | ((uintptr_t)w)) & 15u) == 0;
    for (int t = lane; t < tiles; t += 32) {
        const int k0 = t * LIN_BK;
        float part = 0.f;
        if (vec) {
            uint4 xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = *reinterpret_cast<const uint4*>(xr + k0 + 8 * i);
                wv[i] = *reinterpret_cast<const uint4*>(wr + k0 + 8 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32* xw = reinterpret_cast<const u32*>(&xv[i]);
                const u32* ww = reinterpret_cast<const u32*>(&wv[i]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    part = part + __uint_as_float(xw[q] << 16) * __uint_as_float(ww[q] << 16);
                    part = part + __uint_as_float(xw[q] & 0xffff0000u) * __uint_as_float(ww[q] & 0xffff0000u);
                }
            }
        } else {
            const int k1 = imin(k0 + LIN_BK, k);
            for (int kk = k0; kk < k1; ++kk) part = part + bf2f(xr[kk]) * bf2f(wr[kk]);
        }
        parts[warp][t] = part;
    }
    __syncwarp();
    if (lane == 0) {
        float acc = 0.f;
        for (int t = 0; t < tiles; ++t) acc = acc + parts[warp][t];
        if (bias != nullptr) acc = acc + bf2f(bias[j]);
        y[(size_t)r * n + j] = f2bf(acc);
    }
}

__global__ void __launch_bounds__(256) cast_f32_to_bf16_k(const float* __restrict__ x, u16* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = f2bf(x[i]);
}

__global__ void __launch_bounds__(256) cast_bf16_to_f32_k(const u16* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = bf2f(x[i]);
}

__global__ void __launch_bounds__(256) add_bf16_to_f32_k(float* __restrict__ acc, const u16* __restrict__ delta, long long n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) acc[i] = acc[i] + bf2f(delta[i]);
}

__global__ void __launch_bounds__(256) add_weighted_bf16_to_f32_k(float* __restrict__ acc, const u16* __restrict__ delta,
                                                                  float weight, long long n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) acc[i] = acc[i] + weight * bf2f(delta[i]);
}

// Per-row top-k over fp32 logits [rows, stride], valid columns [0, valid), k <= 64.
// Deterministic tie-break: higher value wins; equal values prefer smaller token id.
__global__ void __launch_bounds__(NORM_NT) topk_f32_k(const float* __restrict__ logits, int* __restrict__ out_ids,
                                                      float* __restrict__ out_vals, int stride, int valid, int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_p = logits + (size_t)row * stride;
    __shared__ float s_val[NORM_NT];
    __shared__ int s_id[NORM_NT];
    __shared__ int picked[64];

    for (int pick = 0; pick < k; ++pick) {
        float best_v = -INFINITY;
        int best_i = valid;
        for (int c = tid; c < valid; c += NORM_NT) {
            bool used = false;
            for (int p = 0; p < pick; ++p) {
                if (picked[p] == c) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float v = row_p[c];
            if (v > best_v || (v == best_v && c < best_i)) {
                best_v = v;
                best_i = c;
            }
        }
        s_val[tid] = best_v;
        s_id[tid] = best_i;
        __syncthreads();
        for (int s = NORM_NT / 2; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const int oi = s_id[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                    s_val[tid] = ov;
                    s_id[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked[pick] = s_id[0];
            out_ids[(size_t)row * k + pick] = s_id[0];
            out_vals[(size_t)row * k + pick] = s_val[0];
        }
        __syncthreads();
    }
}

// Two-stage top-k for wide rows (rows <= TOPK_MAX_ROWS, k <= TOPK_MAX_K, valid >= TOPK_FAST_MIN_COLS). The result is the same as
// topk_f32_k: the non-NaN logits in (value desc, token id asc) order, first k, padded with (valid, -inf) when fewer exist.
// Stage 1 (grid (TOPK_BLOCKS, rows)): CTA b owns the contiguous slice [b * slice, ...) and writes its own top-k, in order, to the
// scratch. Every global top-k member is in its slice's top-k (the key is a strict total order over token ids), so stage 2
// (grid (1, rows)) selects the top-k of the TOPK_BLOCKS * k candidates. Both stages run the same key-max rounds, so the picked
// values are the same bits. The scratch is module-scope `__device__` memory (like g_mg): no allocation, graph-capturable, and
// calls that share it must be stream-ordered (they are: one stream per call).
constexpr int TOPK_BLOCKS = 64;
constexpr int TOPK_MAX_ROWS = 8;
constexpr int TOPK_MAX_K = 64;
constexpr int TOPK_NT = 256;
constexpr int TOPK_SLICE_MAX = 4096;      // items per CTA in stage 1; stage 2 holds TOPK_BLOCKS * k <= 4096 candidates
constexpr int TOPK_FAST_MIN_COLS = 4096;
__device__ float g_topk_val[TOPK_MAX_ROWS * TOPK_BLOCKS * TOPK_MAX_K];
__device__ int g_topk_idx[TOPK_MAX_ROWS * TOPK_BLOCKS * TOPK_MAX_K];

// Order key, larger is better. NaN and idx < 0 give 0, which is never picked. -0 and +0 compare equal, so they share one key
// (the picked value keeps its own bits). Equal values prefer the smaller token id. Every other key is nonzero.
__device__ __forceinline__ unsigned long long topk_key(float v, int idx) {
    if (idx < 0 || v != v) return 0ull;
    v = (v == 0.0f) ? 0.0f : v;
    const u32 u = __float_as_uint(v);
    const u32 o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)o << 32) | (unsigned long long)(0xFFFFFFFFu - (u32)idx);
}

// k rounds of block argmax over the n items (s_v[i], s_i[i]) in shared memory. rem is the bitmask of items already picked: the
// caller zeroes it and syncs after loading s_v and s_i. Pick p goes to p_v[p], p_i[p]; p_i[p] = -1 (p_v = -inf) when no candidate
// is left. Each round ends in a barrier, so the next round sees the cleared bit.
__device__ void topk_select(const float* s_v, const int* s_i, int n, int k, u32* rem, unsigned long long* s_key, float* p_v, int* p_i) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int p = 0; p < k; ++p) {
        unsigned long long lk = 0ull;
        float lv = 0.f;
        int li = -1, lpos = -1;
        for (int i = tid; i < n; i += TOPK_NT) {
            if ((rem[i >> 5] >> (i & 31)) & 1u) continue;
            const unsigned long long kk = topk_key(s_v[i], s_i[i]);
            if (kk > lk) {
                lk = kk;
                lv = s_v[i];
                li = s_i[i];
                lpos = i;
            }
        }
        unsigned long long wk = lk;
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, wk, m);
            if (o > wk) wk = o;
        }
        if (lane == 0) s_key[wid] = wk;
        __syncthreads();
        unsigned long long best = s_key[0];
#pragma unroll
        for (int w = 1; w < TOPK_NT / 32; ++w)
            if (s_key[w] > best) best = s_key[w];
        if (best == 0ull) {
            if (tid == 0) {
                p_v[p] = -INFINITY;
                p_i[p] = -1;
            }
        } else if (lk == best) {
            p_v[p] = lv;
            p_i[p] = li;
            rem[lpos >> 5] |= 1u << (lpos & 31);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(TOPK_NT) topk_stage1_k(const float* __restrict__ logits, int stride, int valid, int k, int slice) {
    __shared__ float s_v[TOPK_SLICE_MAX];
    __shared__ int s_i[TOPK_SLICE_MAX];
    __shared__ u32 rem[TOPK_SLICE_MAX / 32];
    __shared__ unsigned long long s_key[TOPK_NT / 32];
    __shared__ float p_v[TOPK_MAX_K];
    __shared__ int p_i[TOPK_MAX_K];
    const int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int c0 = blk * slice;
    const int left = valid - c0;
    const int n = left <= 0 ? 0 : (left < slice ? left : slice);
    const float* row_p = logits + (size_t)row * stride + c0;
    for (int i = tid; i < n; i += TOPK_NT) {
        s_v[i] = row_p[i];
        s_i[i] = c0 + i;
    }
    for (int w = tid; w < TOPK_SLICE_MAX / 32; w += TOPK_NT) rem[w] = 0u;
    __syncthreads();
    topk_select(s_v, s_i, n, k, rem, s_key, p_v, p_i);
    for (int p = tid; p < k; p += TOPK_NT) {
        const size_t o = ((size_t)row * TOPK_BLOCKS + blk) * k + p;
        g_topk_val[o] = p_v[p];
        g_topk_idx[o] = p_i[p];
    }
}

__global__ void __launch_bounds__(TOPK_NT) topk_stage2_k(int* __restrict__ out_ids, float* __restrict__ out_vals, int valid, int k) {
    __shared__ float s_v[TOPK_SLICE_MAX];
    __shared__ int s_i[TOPK_SLICE_MAX];
    __shared__ u32 rem[TOPK_SLICE_MAX / 32];
    __shared__ unsigned long long s_key[TOPK_NT / 32];
    __shared__ float p_v[TOPK_MAX_K];
    __shared__ int p_i[TOPK_MAX_K];
    const int row = blockIdx.y, tid = threadIdx.x;
    const int n = TOPK_BLOCKS * k;
    const size_t base = (size_t)row * n;
    for (int i = tid; i < n; i += TOPK_NT) {
        s_v[i] = g_topk_val[base + i];
        s_i[i] = g_topk_idx[base + i];
    }
    for (int w = tid; w < TOPK_SLICE_MAX / 32; w += TOPK_NT) rem[w] = 0u;
    __syncthreads();
    topk_select(s_v, s_i, n, k, rem, s_key, p_v, p_i);
    for (int p = tid; p < k; p += TOPK_NT) {
        const size_t o = (size_t)row * k + p;
        if (p_i[p] >= 0) {
            out_ids[o] = p_i[p];
            out_vals[o] = p_v[p];
        } else {
            out_ids[o] = valid;
            out_vals[o] = -INFINITY;
        }
    }
}

// --------------------------------------------------------------------------------------- expert groups: gather, combine, round

// dst[i, :] = src[idx[i], :] for i < n: the normalised MLP input of each expert slot, in expert order. src bf16 [rows, h], idx i32 [n]
// (every index in [0, rows)), dst bf16 [n, h]. Pure copies, so the bits are the source's.
__global__ void __launch_bounds__(256) gather_rows_bf16_k(const u16* __restrict__ src, const int* __restrict__ idx,
                                                          u16* __restrict__ dst, long long n, int h) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n * (long long)h) return;
    const long long r = i / h;
    const int c = (int)(i - r * h);
    dst[i] = src[(size_t)idx[r] * h + c];
}

// acc[r, j] (f32, zeroed before) accumulates the routed experts of row r in slot order k = 0..7: acc = acc + w * bf2f(down[p, j]) for
// each slot whose sorted position p = slot_pos[r * 8 + k] is >= 0 (the others are skipped). down bf16 [n, h] in sorted order; wts f32
// [rows, 8]. The per-element expression is the one of `add_weighted_bf16_to_f32_k`, in the same slot order, so the bits are the same
// as the per-slot loop it replaces.
__global__ void __launch_bounds__(256) moe_combine_k(float* __restrict__ acc, const u16* __restrict__ down,
                                                     const int* __restrict__ slot_pos, const float* __restrict__ wts, int rows, int h) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long long)rows * h) return;
    const int r = (int)(i / h);
    const int j = (int)(i - (long long)r * h);
    float a = acc[i];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const int p = slot_pos[r * TOPK + k];
        if (p >= 0) a = a + wts[r * TOPK + k] * bf2f(down[(size_t)p * h + j]);
    }
    acc[i] = a;
}

// x[i] = bf16-rounded x[i] in place (the value a `cast_f32_to_bf16` followed by `cast_bf16_to_f32` leaves behind).
__global__ void __launch_bounds__(256) round_bf16_inplace_k(float* __restrict__ x, long long n) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = rbf(x[i]);
}

// ------------------------------------------------------------------------------------------------- DSpark drafter kernels

// Per-(row, head) RMSNorm with the bf16 weight norm_w [HEAD_DIM], then NeoX RoPE over the head's 128 dims, in place. One warp per
// (row, head). Lane l owns dims l, l + 32, l + 64, l + 96, so the RoPE pairs (d, d + 64) are (l, l + 64) and (l + 32, l + 96).
// Mirrors dspark.py `_rms` + `_rope` (host: rms_head, rope_host): fp32 throughout, the rope in double like rope_host, one bf16
// rounding at the store. Row r sits at pos_base + r; positions i32 [rows] (nullable) overrides that, and a negative entry skips the row.
__global__ void __launch_bounds__(WARP_NT) rope_rmsnorm_k(u16* __restrict__ x, const u16* __restrict__ norm_w,
                                                          const int* __restrict__ positions, int pos_base, int rows, int heads,
                                                          float eps, float theta) {
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * heads) return;  // warp-uniform
    const int row = wid / heads;
    const int lane = threadIdx.x & 31;
    int pos = pos_base + row;
    if (positions != nullptr) {
        pos = positions[row];
        if (pos < 0) return;  // warp-uniform
    }
    u16* v = x + (size_t)wid * HEAD_DIM;
    float e[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) e[i] = bf2f(v[lane + 32 * i]);
    float ss = (e[0] * e[0] + e[1] * e[1]) + (e[2] * e[2] + e[3] * e[3]);
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / (float)HEAD_DIM + eps);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (e[i] * inv) * bf2f(norm_w[lane + 32 * i]);
    // Pair h of this lane: (dims pi, pi + 64) with pi = lane + 32 h, i.e. (y[h], y[h + 2]).
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int pi = lane + 32 * h;
        const double inv_freq = 1.0 / pow((double)theta, (double)(2 * pi) / (double)HEAD_DIM);
        double s, c;
        sincos((double)pos * inv_freq, &s, &c);
        const double x1 = (double)y[h], x2 = (double)y[h + 2];
        v[pi] = f2bf((float)(x1 * c - x2 * s));
        v[pi + 64] = f2bf((float)(x2 * c + x1 * s));
    }
}

// Online-softmax step: fold one key (score s, value v) into (m, l, acc). A -inf running max contributes nothing.
__device__ __forceinline__ void online_fold(float s, const float (&v)[4], float& m, float& l, float (&acc)[4]) {
    const float mn = fmaxf(m, s);
    const float corr = (m == -INFINITY) ? 0.f : expf(m - mn);
    const float pw = (s == -INFINITY) ? 0.f : expf(s - mn);
    l = l * corr + pw;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * corr + pw * v[i];
    m = mn;
}

// Non-causal block attention of the DSpark drafter (dspark.rs block_attention_host). Grid (heads, block_rows), one warp each:
// block row j (position q_pos = ctx_len + j) and head h attend to (a) the context keys p in [lo, ctx_len) read from the paged bf16
// KV cache of `slot` (mapped position mp = p % swa_ring if swa_ring > 0, page = block_table[slot][mp / PAGE], skipped when the
// page is < 0 or past max_pages) and (b) the block keys b in [0, block_rows). A key is masked when q_pos - key >= window (window 0 =
// full). Scores are dot * 128^-0.5 with the warp butterfly sum; the softmax is online. Record layout as kv_write (kv_fmt 0):
// tok = (page * PAGE + offset) * kv_heads + g, one 128-wide bf16 record each. A slot outside 0..n_slots reads no context keys.
__global__ void __launch_bounds__(32) dspark_block_attn_k(const u16* __restrict__ q, const u16* __restrict__ k_block,
                                                          const u16* __restrict__ v_block, const u16* __restrict__ k_cache,
                                                          const u16* __restrict__ v_cache, const int* __restrict__ block_table,
                                                          u16* __restrict__ out, int slot, int ctx_len, int block_rows, int heads,
                                                          int kv_heads, int window, int swa_ring, int max_pages, int n_slots) {
    const int h = blockIdx.x, j = blockIdx.y;
    const int lane = threadIdx.x;
    const int g = h / (heads / kv_heads);
    const int q_pos = ctx_len + j;
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float qv[4];
    load4_bf16(q + ((size_t)j * heads + h) * HEAD_DIM, lane, qv);
    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int lo = (window > 0 && q_pos >= window) ? (q_pos - window + 1) : 0;
    if (slot >= 0 && slot < n_slots) {  // warp-uniform
        for (int p = lo; p < ctx_len; ++p) {
            const int mp = swa_ring > 0 ? p % swa_ring : p;
            const int pi = mp / PAGE;
            if (pi >= max_pages) continue;  // warp-uniform
            const int page = block_table[(size_t)slot * max_pages + pi];
            if (page < 0) continue;  // warp-uniform
            const size_t tok = ((size_t)page * PAGE + (size_t)(mp % PAGE)) * kv_heads + g;
            float kv[4], vv[4];
            load4_bf16(k_cache + tok * HEAD_DIM, lane, kv);
            load4_bf16(v_cache + tok * HEAD_DIM, lane, vv);
            const float dot = warp_sum(qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3]);
            online_fold(dot * scale, vv, m, l, acc);
        }
    }
    for (int b = 0; b < block_rows; ++b) {
        if (window > 0 && j - b >= window) continue;  // warp-uniform: q_pos - (ctx_len + b) >= window
        const size_t rec = ((size_t)b * kv_heads + g) * HEAD_DIM;
        float kv[4], vv[4];
        load4_bf16(k_block + rec, lane, kv);
        load4_bf16(v_block + rec, lane, vv);
        const float dot = warp_sum(qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3]);
        online_fold(dot * scale, vv, m, l, acc);
    }
    u16* o = out + ((size_t)j * heads + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[4 * lane + i] = f2bf(l > 0.f ? acc[i] / l : 0.f);
}

// Split-context DSpark block attention (the drafter's attention at depth). dspark_block_attn_k above runs one warp per (head, block row)
// serially over every context key, which at a 261K context is ~190 ms of latency a draft round. Here the context [lo0, ctx_len) is cut
// into fixed splits of DSA_SPLIT keys (from lo0 = the lowest key any block row may see); a CTA (split s, kv head g) loads each 32-key
// K/V tile of its split into shared memory ONCE and its warps (warp w = block row w) fold it for every query head of the kv head's group
// (G heads), so the context is read from DRAM once a round. Each (head, row) writes the split's partial (m, l, acc[128]) f32; the reduce
// kernel combines the splits in split order, then folds the block keys, and writes the row. Per-row masking (window) is per key and
// warp-uniform. The drafter's arithmetic changes (another fold order than dspark_block_attn_k): proposals only, never a committed token.
constexpr int DSA_SPLIT = 512;
constexpr int DSA_TILE = 32;
constexpr int DSA_REC = 2 + HEAD_DIM;  // m, l, acc[128]

template <int G>
__global__ void __launch_bounds__(256) dspark_attn_split_k(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                                                           const u16* __restrict__ v_cache, const int* __restrict__ block_table,
                                                           float* __restrict__ part, int part_cap, int slot, int ctx_len, int lo0,
                                                           int block_rows, int heads, int kv_heads, int window, int swa_ring,
                                                           int max_pages) {
    __shared__ __align__(16) u16 ks[DSA_TILE][HEAD_DIM];
    __shared__ __align__(16) u16 vs[DSA_TILE][HEAD_DIM];
    __shared__ int ok[DSA_TILE];
    const int s = blockIdx.x, g = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = warp;  // block row
    const bool live = j < block_rows;
    const int q_pos = ctx_len + j;
    const int lo = (window > 0 && q_pos >= window) ? (q_pos - window + 1) : 0;
    const int p0 = lo0 + s * DSA_SPLIT;
    const int p1 = min(p0 + DSA_SPLIT, ctx_len);
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float qv[G][4], acc[G][4], m[G], l[G];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int h = g * G + gi;
        if (live) {
            load4_bf16(q + ((size_t)j * heads + h) * HEAD_DIM, lane, qv[gi]);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[gi][i] = 0.f;
        }
        m[gi] = -INFINITY;
        l[gi] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[gi][i] = 0.f;
    }
    for (int t0 = p0; t0 < p1; t0 += DSA_TILE) {
        const int nt = min(DSA_TILE, p1 - t0);
        __syncthreads();  // the previous tile is consumed
        if (threadIdx.x < DSA_TILE) {
            int good = 0;
            if (threadIdx.x < nt) {
                const int p = t0 + threadIdx.x;
                const int mp = swa_ring > 0 ? p % swa_ring : p;
                const int pi = mp / PAGE;
                if (pi < max_pages) good = block_table[(size_t)slot * max_pages + pi] >= 0;
            }
            ok[threadIdx.x] = good;
        }
        // 32 keys x 128 dims x 2 B = 8 KB each for K and V: 256 threads x 16 B, two passes
        for (int c = threadIdx.x; c < DSA_TILE * (HEAD_DIM / 8); c += 256) {
            const int t = c / (HEAD_DIM / 8), part8 = c % (HEAD_DIM / 8);
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (t < nt) {
                const int p = t0 + t;
                const int mp = swa_ring > 0 ? p % swa_ring : p;
                const int pi = mp / PAGE;
                const int page = pi < max_pages ? block_table[(size_t)slot * max_pages + pi] : -1;
                if (page >= 0) {
                    const size_t tok = ((size_t)page * PAGE + (size_t)(mp % PAGE)) * kv_heads + g;
                    kw = *reinterpret_cast<const uint4*>(k_cache + tok * HEAD_DIM + part8 * 8);
                    vw = *reinterpret_cast<const uint4*>(v_cache + tok * HEAD_DIM + part8 * 8);
                }
            }
            *reinterpret_cast<uint4*>(&ks[t][part8 * 8]) = kw;
            *reinterpret_cast<uint4*>(&vs[t][part8 * 8]) = vw;
        }
        __syncthreads();
        if (live) {
            for (int t = 0; t < nt; ++t) {
                const int p = t0 + t;
                if (!ok[t] || p < lo) continue;  // warp-uniform
                float kv[4], vv[4];
                load4_bf16(&ks[t][0], lane, kv);
                load4_bf16(&vs[t][0], lane, vv);
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
                    const float dot =
                        warp_sum(qv[gi][0] * kv[0] + qv[gi][1] * kv[1] + qv[gi][2] * kv[2] + qv[gi][3] * kv[3]);
                    online_fold(dot * scale, vv, m[gi], l[gi], acc[gi]);
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int h = g * G + gi;
        float* rec = part + (((size_t)h * block_rows + j) * part_cap + s) * DSA_REC;
        if (lane == 0) {
            rec[0] = m[gi];
            rec[1] = l[gi];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) rec[2 + 4 * lane + i] = acc[gi][i];
    }
}

// dspark_attn_split_k's second form: lane t scores key t of the tile for the warp's block row (one dot of 128 against the query in
// shared memory, no butterfly a key), then the tile is folded once per head (one max and one sum butterfly a tile) and P.V reads each
// key's V once with the lane's weight broadcast. Same splits, partials and reduce as dspark_attn_split_k; another fold order (drafter
// arithmetic only).
template <int G>
__global__ void __launch_bounds__(256) dspark_attn_split2_k(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                                                            const u16* __restrict__ v_cache, const int* __restrict__ block_table,
                                                            float* __restrict__ part, int part_cap, int slot, int ctx_len, int lo0,
                                                            int block_rows, int heads, int kv_heads, int window, int swa_ring,
                                                            int max_pages) {
    __shared__ unsigned ks[DSA_TILE][HEAD_DIM / 2 + 1];  // bf16 pairs, a padded row: lane t reads row t conflict-free
    __shared__ __align__(16) u16 vs[DSA_TILE][HEAD_DIM];
    __shared__ __align__(16) float qs[8][G][HEAD_DIM];
    __shared__ int ok[DSA_TILE];
    const int s = blockIdx.x, g = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = warp;
    const bool live = j < block_rows;
    const int q_pos = ctx_len + j;
    const int lo = (window > 0 && q_pos >= window) ? (q_pos - window + 1) : 0;
    const int p0 = lo0 + s * DSA_SPLIT;
    const int p1 = min(p0 + DSA_SPLIT, ctx_len);
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    for (int e = threadIdx.x; e < 8 * G * HEAD_DIM; e += 256) {
        const int jj = e / (G * HEAD_DIM), gi = (e / HEAD_DIM) % G, d = e % HEAD_DIM;
        qs[jj][gi][d] = jj < block_rows ? bf2f(q[((size_t)jj * heads + g * G + gi) * HEAD_DIM + d]) : 0.f;
    }
    float acc[G][4], m[G], l[G];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        m[gi] = -INFINITY;
        l[gi] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[gi][i] = 0.f;
    }
    for (int t0 = p0; t0 < p1; t0 += DSA_TILE) {
        const int nt = min(DSA_TILE, p1 - t0);
        __syncthreads();
        if (threadIdx.x < DSA_TILE) {
            int good = 0;
            if (threadIdx.x < nt) {
                const int p = t0 + threadIdx.x;
                const int mp = swa_ring > 0 ? p % swa_ring : p;
                const int pi = mp / PAGE;
                if (pi < max_pages) good = block_table[(size_t)slot * max_pages + pi] >= 0;
            }
            ok[threadIdx.x] = good;
        }
        for (int c = threadIdx.x; c < DSA_TILE * (HEAD_DIM / 8); c += 256) {
            const int t = c / (HEAD_DIM / 8), part8 = c % (HEAD_DIM / 8);
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (t < nt) {
                const int p = t0 + t;
                const int mp = swa_ring > 0 ? p % swa_ring : p;
                const int pi = mp / PAGE;
                const int page = pi < max_pages ? block_table[(size_t)slot * max_pages + pi] : -1;
                if (page >= 0) {
                    const size_t tok = ((size_t)page * PAGE + (size_t)(mp % PAGE)) * kv_heads + g;
                    kw = *reinterpret_cast<const uint4*>(k_cache + tok * HEAD_DIM + part8 * 8);
                    vw = *reinterpret_cast<const uint4*>(v_cache + tok * HEAD_DIM + part8 * 8);
                }
            }
            ks[t][part8 * 4 + 0] = kw.x;
            ks[t][part8 * 4 + 1] = kw.y;
            ks[t][part8 * 4 + 2] = kw.z;
            ks[t][part8 * 4 + 3] = kw.w;
            *reinterpret_cast<uint4*>(&vs[t][part8 * 8]) = vw;
        }
        __syncthreads();
        if (!live) continue;
        const int p = t0 + lane;
        const bool valid = lane < nt && ok[lane] && p >= lo;
        float sc[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) sc[gi] = 0.f;
        if (valid) {
#pragma unroll 8
            for (int w = 0; w < HEAD_DIM / 2; ++w) {
                const unsigned kw = ks[lane][w];
                const float k0 = __uint_as_float(kw << 16), k1 = __uint_as_float(kw & 0xFFFF0000u);
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
                    const float2 qq = *reinterpret_cast<const float2*>(&qs[j][gi][2 * w]);
                    sc[gi] = fmaf(qq.x, k0, sc[gi]);
                    sc[gi] = fmaf(qq.y, k1, sc[gi]);
                }
            }
        }
        float pw[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            const float sv = valid ? sc[gi] * scale : -INFINITY;
            float tm = sv;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            if (tm == -INFINITY) {  // warp-uniform: no live key in the tile
                pw[gi] = 0.f;
                continue;
            }
            const float mn = fmaxf(m[gi], tm);
            const float corr = (m[gi] == -INFINITY) ? 0.f : expf(m[gi] - mn);
            pw[gi] = valid ? expf(sv - mn) : 0.f;
            l[gi] = l[gi] * corr + warp_sum(pw[gi]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[gi][i] *= corr;
            m[gi] = mn;
        }
        for (int t = 0; t < nt; ++t) {
            float vv[4];
            load4_bf16(&vs[t][0], lane, vv);
#pragma unroll
            for (int gi = 0; gi < G; ++gi) {
                const float pt = __shfl_sync(0xffffffffu, pw[gi], t);
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[gi][i] = fmaf(pt, vv[i], acc[gi][i]);
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const int h = g * G + gi;
        float* rec = part + (((size_t)h * block_rows + j) * part_cap + s) * DSA_REC;
        if (lane == 0) {
            rec[0] = m[gi];
            rec[1] = l[gi];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) rec[2 + 4 * lane + i] = acc[gi][i];
    }
}

// Combine the splits of (head h = blockIdx.x, block row j = blockIdx.y) in split order, fold the block keys (as dspark_block_attn_k), write
// the row. One warp.
__global__ void __launch_bounds__(32) dspark_attn_reduce_k(const u16* __restrict__ q, const u16* __restrict__ k_block,
                                                          const u16* __restrict__ v_block, const float* __restrict__ part,
                                                          u16* __restrict__ out, int part_cap, int n_split, int block_rows,
                                                          int heads, int kv_heads, int window) {
    const int h = blockIdx.x, j = blockIdx.y;
    const int lane = threadIdx.x;
    const int g = h / (heads / kv_heads);
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float m = -INFINITY, l = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float* base = part + ((size_t)h * block_rows + j) * part_cap * DSA_REC;
    for (int s = 0; s < n_split; ++s) {
        const float* rec = base + (size_t)s * DSA_REC;
        const float ms = rec[0], ls = rec[1];
        if (ms == -INFINITY) continue;  // an empty split (every key masked or unpaged)
        const float mn = fmaxf(m, ms);
        const float ca = (m == -INFINITY) ? 0.f : expf(m - mn);
        const float cb = expf(ms - mn);
        l = l * ca + ls * cb;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * ca + rec[2 + 4 * lane + i] * cb;
        m = mn;
    }
    float qv[4];
    load4_bf16(q + ((size_t)j * heads + h) * HEAD_DIM, lane, qv);
    for (int b = 0; b < block_rows; ++b) {
        if (window > 0 && j - b >= window) continue;  // warp-uniform
        const size_t rec = ((size_t)b * kv_heads + g) * HEAD_DIM;
        float kv[4], vv[4];
        load4_bf16(k_block + rec, lane, kv);
        load4_bf16(v_block + rec, lane, vv);
        const float dot = warp_sum(qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3]);
        online_fold(dot * scale, vv, m, l, acc);
    }
    u16* o = out + ((size_t)j * heads + h) * HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[4 * lane + i] = f2bf(l > 0.f ? acc[i] / l : 0.f);
}

// MTP RNN input pack (Inkling2MTPHead._rnn_step concat, one row): z = [state[0..R] | markov_w1[tok][0..R] | hidden[0..H] | f_tap[0..H]],
// all bf16. tok = prev_tok[0]; an out-of-range token (not in 0..vocab) uses row 0. One thread per element of z.
__global__ void __launch_bounds__(256) mtp_rnn_pack_z_k(const u16* __restrict__ state, const int* __restrict__ prev_tok,
                                                        const u16* __restrict__ markov_w1, const u16* __restrict__ hidden,
                                                        const u16* __restrict__ f_tap, u16* __restrict__ z, int vocab, int rank,
                                                        int hidden_size) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 2 * rank + 2 * hidden_size) return;
    if (i < rank) {
        z[i] = state[i];
    } else if (i < 2 * rank) {
        int tok = prev_tok[0];
        if (tok < 0 || tok >= vocab) tok = 0;
        z[i] = markov_w1[(size_t)tok * rank + (i - rank)];
    } else if (i < 2 * rank + hidden_size) {
        z[i] = hidden[i - 2 * rank];
    } else {
        z[i] = f_tap[i - 2 * rank - hidden_size];
    }
}

// MTP RNN gates (dspark.py rnn_gates, one row): proj bf16 [3R] = [gate | candidate | output]. With g = sigmoid(proj[i]):
// state'[i] = bf16(g * state[i] + (1 - g) * tanh(proj[R + i])), latent[i] = bf16(tanh(proj[2R + i])). Fp32 math, one rounding at the store.
__global__ void __launch_bounds__(256) mtp_rnn_gates_k(const u16* __restrict__ proj, const u16* __restrict__ state,
                                                       u16* __restrict__ state_next, u16* __restrict__ latent, int rank) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rank) return;
    const float g = sigmoid_f(bf2f(proj[i]));
    state_next[i] = f2bf(g * bf2f(state[i]) + (1.0f - g) * tanhf(bf2f(proj[rank + i])));
    latent[i] = f2bf(tanhf(bf2f(proj[2 * rank + i])));
}

// dst_prev[0] = dst_arr[arr_index] = max(src_first[0], 0), without a host sync (src_first is an i32 device scalar).
__global__ void copy_i32_to_slot_k(const int* __restrict__ src_first, int* __restrict__ dst_prev, int* __restrict__ dst_arr,
                                   int arr_index) {
    int v = src_first[0];
    if (v < 0) v = 0;
    dst_prev[0] = v;
    dst_arr[arr_index] = v;
}

// The DSpark draft head's pick for one draft step, over the step's base candidates (the reference's top-k Markov correction): the base logits
// of the step's block row were computed once per round (one unembed of every drafted row) and their best `k` kept by `topk_f32`; here each
// candidate c gets the Markov correction of this step, `fold[:, c] . latent + fold_b[c]` (`fold` = unembed(hidden_out), f32 `[rank, ld]`,
// built once at load), then `softcap * tanh(x / softcap)`. The pick is the argmax (value desc, id asc) or, for a keyed (sampled) request, the
// TARGET's keyed draw over the corrected candidates (gb_keyed::keyed_choose on the first `top_k` of them in (value desc, id asc) order, the
// noise keyed on (seed, first_position + step, id)). The pick goes to `dst_prev[0]` (the next step's Markov input) and `dst_arr[step]`.
// Proposals only: the verify window decides every committed token. One CTA of `k` (<= 64) threads.
struct DraftKeyed {
    unsigned long long seed;
    unsigned long long first_position;
    double temperature, top_p, min_p;
    int top_k;
    int keyed;
};

__global__ void dspark_markov_pick_k(const int* __restrict__ cand_ids, const float* __restrict__ cand_vals, int k, const float* __restrict__ fold,
                                     const float* __restrict__ fold_b, long long ld, const u16* __restrict__ latent, int rank, int valid,
                                     float softcap, DraftKeyed p, int step, int* __restrict__ dst_prev, int* __restrict__ dst_arr) {
    __shared__ float val[64];
    __shared__ int ids[64];
    const int c = threadIdx.x;
    if (c < k) {
        const int id = cand_ids[c];
        float v = -INFINITY;
        if (id >= 0 && id < valid && cand_vals[c] > -INFINITY) {
            if (fold == nullptr) {
                v = cand_vals[c];  // already corrected and softcapped (dspark_markov_logits_k)
            } else {
                float acc = 0.f;
                for (int r = 0; r < rank; ++r) acc = fmaf(fold[(long long)r * ld + id], bf2f(latent[r]), acc);
                const float x = cand_vals[c] + fold_b[id] + acc;
                v = softcap > 0.f ? softcap * tanhf(x / softcap) : x;
            }
        }
        val[c] = v;
        ids[c] = id;
    }
    __syncthreads();
    if (c != 0) return;
    int ord[64];
    for (int i = 0; i < k; ++i) {  // (value desc, id asc), -inf last
        int j = i;
        while (j > 0 && (val[i] > val[ord[j - 1]] || (val[i] == val[ord[j - 1]] && ids[i] < ids[ord[j - 1]]))) {
            ord[j] = ord[j - 1];
            --j;
        }
        ord[j] = i;
    }
    int tok = ids[ord[0]];
    if (p.keyed && p.temperature > 0.0) {
        float sv[64];
        int si[64];
        int n = 0;
        for (int i = 0; i < k && val[ord[i]] > -INFINITY; ++i) {
            sv[n] = val[ord[i]];
            si[n] = ids[ord[i]];
            ++n;
        }
        const int kk = (p.top_k > 0 && p.top_k < n) ? p.top_k : n;
        if (kk > 0) tok = si[gb_keyed::keyed_choose(sv, si, kk, p.seed, p.temperature, p.top_p, p.min_p, p.first_position + (unsigned long long)step)];
    }
    if (tok < 0) tok = 0;
    dst_prev[0] = tok;
    dst_arr[step] = tok;
}

// One DSpark draft step's corrected logits over the WHOLE vocabulary (the Markov correction can lift a token far from the top of the base
// logits, so the pick is taken over every token, not a base top-k): out[v] = softcap(base[v] + fold_b[v] + sum_r fold[r, v] * latent[r]) for
// v < valid, -inf for valid <= v < ld. `fold` bf16 [rank, ld] (row r = unembed(hidden_out(e_r))), read coalesced across v; one thread per v.
__global__ void dspark_markov_logits_k(const float* __restrict__ base, const u16* __restrict__ fold, const float* __restrict__ fold_b,
                                       const u16* __restrict__ latent, int rank, long long ld, int valid, float softcap, float* __restrict__ out) {
    extern __shared__ float lat[];
    for (int r = threadIdx.x; r < rank; r += blockDim.x) lat[r] = bf2f(latent[r]);
    __syncthreads();
    const long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= ld) return;
    if (v >= valid) {
        out[v] = -INFINITY;
        return;
    }
    float acc = 0.f;
    for (int r = 0; r < rank; ++r) acc = fmaf(bf2f(fold[(long long)r * ld + v]), lat[r], acc);
    const float x = base[v] + fold_b[v] + acc;
    out[v] = softcap > 0.f ? softcap * tanhf(x / softcap) : x;
}

// ------------------------------------------------------------------------------- shared-KV decode attention (bf16 cache)
//
// Decode steps and verify windows on a bf16 cache. The split pair above gives every (row, query head) its own warp, so the 3 query
// heads of a KV head and the rows of a verify window each read the same K/V records again, and short rows wait on a serial scan.
// Here a CTA owns one (split, kv head) item: it loads each 32-key K/V tile of the item ONCE into shared memory (cp.async, two
// stages) and every (row, query head) combo of that KV head among the call's rows runs on it.
//
// Splits are FIXED and ABSOLUTE: split s covers keys [s S, (s + 1) S) (S = split_keys, a multiple of DS_TILE), tiles are the 32-key
// blocks [32 t, 32 t + 32). A row at position p with first key lo uses the splits lo / S .. p / S, and in split s its online softmax
// walks the split's tiles in ascending order with attn_scan's per-block update (block max by the xor butterfly, m' = max(m, M),
// c = exp(m - m'), p_j = exp(s_j - m'), l = l c + butterfly sum, acc = acc c + p_j v_j in key order; a tile with no visible key changes
// nothing); s_j = dot_rec order over the 128 dims * scale + the 16-term rel bias. So a row's partials depend only on its own position,
// slot and keys, never on the other rows of its call or the grid (verify rows == serial steps). The reduce combines the row's
// splits in ascending order with the sink (attn_split_reduce_k's formula). Splits a row does not touch are neither written nor read.
//
// Work list: blockIdx.y = group of DS_ROWS consecutive rows; the CTAs of a group loop over its items (split-major, kv head fastest)
// with stride gridDim.x, so one grid shape serves every depth (CUDA-graph replay) and items never depend on the CTA. Rows of a group
// with different slots run one slot at a time (their keys differ). Partials: three planes over (row, head, split): m, l [rows,
// heads, cap], acc [rows, heads, cap, 128], cap = nsplit_cap (max context / S + 1).
constexpr int DS_TILE = 32;                    // keys per tile
constexpr int DS_ROWS = 8;                     // rows per group (a decode step or a verify window of up to 8 rows)
constexpr int DS_NT = 256;                     // 8 warps
constexpr int DS_WARPS = DS_NT / 32;
constexpr int DS_GRP_MAX = 3;                  // query heads per kv head the kernel supports (shared memory: 48 KiB static)
constexpr int DS_COMBO_MAX = DS_ROWS * DS_GRP_MAX;
constexpr int DS_KSTR = HEAD_DIM + 8;          // u16 per staged K record: 272 B, so 8 lanes' 16-byte loads of 8 keys hit 32 banks

// The dot of a staged bf16 K record with the fp32 query in qs: dot_rec's bf16 order (four chains by dim pair, then (d0 + d1) + (d2 + d3)).
__device__ __forceinline__ float dot_smem_bf16(const u16* __restrict__ rec, const float* __restrict__ qs) {
    const uint4* r = reinterpret_cast<const uint4*>(rec);
    float dd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < HEAD_DIM / 8; ++c) {
        const uint4 w = r[c];
        const u32 ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dd[i] = dd[i] + qs[8 * c + 2 * i] * __uint_as_float(ws[i] << 16);
            dd[i] = dd[i] + qs[8 * c + 2 * i + 1] * __uint_as_float(ws[i] & 0xFFFF0000u);
        }
    }
    return (dd[0] + dd[1]) + (dd[2] + dd[3]);
}

template <int CPW>  // combos per warp: ceil(rows_in_group * grp / DS_WARPS)
__global__ void __launch_bounds__(DS_NT) attn_ds_k(const u16* __restrict__ q, const u16* __restrict__ rel, const int* __restrict__ slots,
                                                   const int* __restrict__ pos, const int* __restrict__ block_table,
                                                   const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
                                                   const u16* __restrict__ rel_proj, float* __restrict__ part, int rows, int heads,
                                                   int kv_heads, int window, int max_pages, int n_slots, int extent, float scale,
                                                   int split_keys, int cap) {
    __shared__ __align__(16) u16 ks[2][DS_TILE][DS_KSTR];
    __shared__ __align__(16) u16 vs[2][DS_TILE][HEAD_DIM];
    __shared__ float qsh[DS_COMBO_MAX][HEAD_DIM];
    __shared__ float rsh[DS_COMBO_MAX][D_REL];
    __shared__ float psh[DS_WARPS][DS_TILE];
    __shared__ int rp[DS_ROWS], rlo[DS_ROWS], rslot[DS_ROWS], rdone[DS_ROWS];
    __shared__ int sub[DS_ROWS];
    __shared__ int nsub;
    __shared__ int tpage[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = blockIdx.y * DS_ROWS;
    const int nr = imin(DS_ROWS, rows - r0);
    const int grp = heads / kv_heads;
    if (tid < DS_ROWS) {
        int p = -1, lo = 0, sl = -1;
        if (tid < nr) {
            p = pos[r0 + tid];
            sl = slots[r0 + tid];
            if (sl < 0 || sl >= n_slots) p = -1;
            lo = p >= 0 ? row_lo(p, window) : 0;
        }
        rp[tid] = p;
        rlo[tid] = lo;
        rslot[tid] = sl;
        rdone[tid] = p < 0 ? 1 : 0;
    }
    __syncthreads();
    // the group's split range (over its valid rows)
    int s_lo = 1 << 30, s_hi = -1;
    for (int r = 0; r < nr; ++r) {
        if (rp[r] < 0) continue;
        s_lo = imin(s_lo, rlo[r] / split_keys);
        s_hi = rp[r] / split_keys > s_hi ? rp[r] / split_keys : s_hi;
    }
    if (s_hi < 0) return;  // CTA-uniform
    const int n_items = (s_hi - s_lo + 1) * kv_heads;
    const size_t plane = (size_t)rows * heads * cap;
    // one slot at a time: the rows sharing the slot of the first row not yet done
    for (int lead = 0; lead < nr; ++lead) {
        if (rdone[lead]) continue;  // CTA-uniform (shared, written before a barrier)
        const int slot = rslot[lead];
        if (tid == 0) {
            int n = 0;
            for (int r = lead; r < nr; ++r)
                if (!rdone[r] && rslot[r] == slot) sub[n++] = r;
            nsub = n;
        }
        __syncthreads();
        const int ns = nsub;
        const int ncombo = ns * grp;
        // Few (split, kv head) items (short rows): the combos of an item also spread over CTAs, a multiple of DS_WARPS each, so short
        // rows still fill the GPU. Which CTA or warp runs a combo never changes its arithmetic.
        const int base_items = n_items;
        const int max_cg = (ncombo + DS_WARPS - 1) / DS_WARPS;
        int n_cg = (int)gridDim.x / base_items;
        n_cg = n_cg < 1 ? 1 : (n_cg > max_cg ? max_cg : n_cg);
        const int cper = ((ncombo + n_cg - 1) / n_cg + DS_WARPS - 1) / DS_WARPS * DS_WARPS;  // combos per item, <= CPW * DS_WARPS
        n_cg = (ncombo + cper - 1) / cper;
        for (int item = blockIdx.x; item < base_items * n_cg; item += gridDim.x) {
            const int cg = item / base_items;
            const int it = item - cg * base_items;
            const int s = s_lo + it / kv_heads;
            const int g = it - (it / kv_heads) * kv_heads;
            const int c0 = cg * cper, c1 = imin(ncombo, c0 + cper);
            // keys this item covers for its combos' rows
            int a = 1 << 30, b = -1;
            for (int i = c0 / grp; i <= (c1 - 1) / grp; ++i) {
                const int r = sub[i];
                const int ra = rlo[r] > s * split_keys ? rlo[r] : s * split_keys;
                const int rb = imin(rp[r], (s + 1) * split_keys - 1);
                if (ra <= rb) {
                    a = imin(a, ra);
                    b = rb > b ? rb : b;
                }
            }
            if (b < 0) continue;  // CTA-uniform: no row of the subset sees this split
            const int t0 = a / DS_TILE, t1 = b / DS_TILE;
            // queries and rel states of the combos (combo c: row sub[c / grp], head g * grp + c % grp)
            __syncthreads();  // the previous item's readers of qsh are done
            for (int i = tid; i < (c1 - c0) * HEAD_DIM; i += DS_NT) {
                const int c = c0 + i / HEAD_DIM, d = i % HEAD_DIM;
                const int row = r0 + sub[c / grp], h = g * grp + c % grp;
                qsh[c - c0][d] = bf2f(q[((size_t)row * heads + h) * HEAD_DIM + d]);
            }
            for (int i = tid; i < (c1 - c0) * D_REL; i += DS_NT) {
                const int c = c0 + i / D_REL, d = i % D_REL;
                const int row = r0 + sub[c / grp], h = g * grp + c % grp;
                rsh[c - c0][d] = bf2f(rel[((size_t)row * heads + h) * D_REL + d]);
            }
            float m[CPW], l[CPW], acc[CPW][4];
#pragma unroll
            for (int i = 0; i < CPW; ++i) {
                m[i] = -INFINITY;
                l[i] = 0.f;
                acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
            }
            // tile loader: stage st <- tile t (keys 32 t .. 32 t + 31; one 256-token page)
            auto load = [&](int st, int t) {
                const int j0 = t * DS_TILE;
                const int pi = j0 / PAGE;
                const int page = pi < max_pages ? block_table[(size_t)slot * max_pages + pi] : -1;
                if (tid == 0) tpage[st] = page;
                // 32 keys x 16 chunks of 16 bytes, K and V
                for (int i = tid; i < DS_TILE * 16; i += DS_NT) {
                    const int key = i >> 4, ch = i & 15;
                    const size_t tok = page >= 0 ? (((size_t)page * PAGE + (size_t)((j0 + key) % PAGE)) * kv_heads + g) : 0;
                    fl_cp16(fl_smem_u32(&ks[st][key][ch * 8]), k_cache + tok * HEAD_DIM + ch * 8, page >= 0);
                    fl_cp16(fl_smem_u32(&vs[st][key][ch * 8]), v_cache + tok * HEAD_DIM + ch * 8, page >= 0);
                }
                fl_commit();
            };
            load(0, t0);
            for (int t = t0; t <= t1; ++t) {
                const int st = (t - t0) & 1;
                if (t < t1) {
                    load(st ^ 1, t + 1);
                    fl_wait1();
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::);
                }
                __syncthreads();
                const int page = tpage[st];
                const int jb = t * DS_TILE;
#pragma unroll
                for (int ci = 0; ci < CPW; ++ci) {
                    const int cl = warp + ci * DS_WARPS;  // the combo's index in this item
                    const int c = c0 + cl;
                    if (c >= c1) break;  // warp-uniform
                    const int r = sub[c / grp];
                    const int p = rp[r];
                    const int lo_r = rlo[r] > s * split_keys ? rlo[r] : s * split_keys;
                    const int hi_r = imin(p, (s + 1) * split_keys - 1);
                    const int j = jb + lane;
                    const bool vis = page >= 0 && j >= lo_r && j <= hi_r;
                    float sc = -INFINITY;
                    if (vis) {
                        float bias = 0.f;
                        const int dist = p - j;
                        if (dist < extent) {
                            float bb = 0.f;
#pragma unroll
                            for (int d = 0; d < D_REL; ++d) bb = bb + rsh[cl][d] * bf2f(rel_proj[(size_t)d * extent + dist]);
                            bias = bb;
                        }
                        sc = dot_smem_bf16(&ks[st][lane][0], qsh[cl]) * scale + bias;
                    }
                    float mb = sc;
#pragma unroll
                    for (int o = 16; o >= 1; o >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
                    if (mb == -INFINITY) continue;  // warp-uniform: no visible key of this combo in the tile
                    const float mn = fmaxf(m[ci], mb);
                    const float cc = expf(m[ci] - mn);
                    const float pj = vis ? expf(sc - mn) : 0.f;
                    l[ci] = l[ci] * cc + warp_sum(pj);
                    m[ci] = mn;
#pragma unroll
                    for (int d = 0; d < 4; ++d) acc[ci][d] = acc[ci][d] * cc;
                    psh[warp][lane] = vis ? pj : -1.f;  // -1: not visible (skipped, as attn_scan skips unallocated keys)
                    __syncwarp();
                    for (int i = 0; i < DS_TILE; ++i) {
                        const float pw = psh[warp][i];
                        if (pw < 0.f) continue;
                        const uint2 w = *reinterpret_cast<const uint2*>(&vs[st][i][4 * lane]);
                        acc[ci][0] = acc[ci][0] + pw * __uint_as_float(w.x << 16);
                        acc[ci][1] = acc[ci][1] + pw * __uint_as_float(w.x & 0xFFFF0000u);
                        acc[ci][2] = acc[ci][2] + pw * __uint_as_float(w.y << 16);
                        acc[ci][3] = acc[ci][3] + pw * __uint_as_float(w.y & 0xFFFF0000u);
                    }
                    __syncwarp();
                }
                __syncthreads();  // the stage is reloaded two tiles on
            }
            // partials of the combos whose row sees this split
#pragma unroll
            for (int ci = 0; ci < CPW; ++ci) {
                const int c = c0 + warp + ci * DS_WARPS;
                if (c >= c1) break;
                const int r = sub[c / grp];
                const int ra = rlo[r] > s * split_keys ? rlo[r] : s * split_keys;
                const int rb = imin(rp[r], (s + 1) * split_keys - 1);
                if (ra > rb) continue;
                const int row = r0 + r, h = g * grp + c % grp;
                const size_t idx = ((size_t)row * heads + h) * cap + s;
                if (lane == 0) {
                    part[idx] = m[ci];
                    part[plane + idx] = l[ci];
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) part[2 * plane + idx * HEAD_DIM + 4 * lane + d] = acc[ci][d];
            }
        }
        __syncthreads();
        if (tid < ns) rdone[sub[tid]] = 1;
        __syncthreads();
    }
}

// The reduce of attn_ds_k: one warp per (row, head) combines the row's splits lo / S .. p / S in ascending order with the sink
// (attn_split_reduce_k's formula): M = max(sink, m_s), L = exp(sink - M) + sum l_s exp(m_s - M), A = sum acc_s exp(m_s - M),
// out = bf16(bf16(A / L) * sigmoid(gate)). A row with a negative position or no slot writes zeros (as attn_k).
__global__ void __launch_bounds__(WARP_NT) attn_ds_reduce_k(const u16* __restrict__ sink, const u16* __restrict__ gate,
                                                            const int* __restrict__ slots, const int* __restrict__ pos,
                                                            const float* __restrict__ part, u16* __restrict__ out, int rows, int heads,
                                                            int window, int n_slots, int split_keys, int cap) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * HEADS_PER_CTA + warp;
    const int row = blockIdx.y;
    if (row >= rows || h >= heads) return;  // warp-uniform
    const size_t hrow = (size_t)row * heads + h;
    const int p = pos[row];
    const int slot = slots[row];
    if (p < 0 || slot < 0 || slot >= n_slots) {
        for (int i = 0; i < 4; ++i) out[hrow * HEAD_DIM + 4 * lane + i] = 0;
        return;
    }
    const int lo = row_lo(p, window);
    const int s0 = lo / split_keys, s1 = p / split_keys;
    const size_t plane = (size_t)rows * heads * cap;
    const float* pm = part;
    const float* pl = part + plane;
    const float* pa = part + 2 * plane;
    const float sk = bf2f(sink[hrow]);
    float mx = sk;
    for (int s = s0; s <= s1; ++s) mx = fmaxf(mx, pm[hrow * cap + s]);
    float L = expf(sk - mx);
    float A[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = s0; s <= s1; ++s) {
        const size_t idx = hrow * cap + s;
        const float w = expf(pm[idx] - mx);
        L = L + pl[idx] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) A[i] = A[i] + pa[idx * HEAD_DIM + 4 * lane + i] * w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t o = hrow * HEAD_DIM + 4 * lane + i;
        const float av = rbf(A[i] / L);
        out[o] = f2bf(av * sigmoid_f(bf2f(gate[o])));
    }
}

// ------------------------------------------------------------------------------------------------------- launch helpers

inline bool bad_ptr(const void* p, int rows) { return rows > 0 && p == nullptr; }

inline unsigned blocks_for(long long n, int nt) {
    long long b = (n + nt - 1) / nt;
    if (b > (1LL << 30)) b = 1LL << 30;
    return (unsigned)(b < 1 ? 1 : b);
}

}  // namespace

// ----------------------------------------------------------------------------------------------------- C entry points

// x bf16 [rows, dim], gamma bf16 [dim] (raw gamma), y bf16 [rows, dim]. dim >= 1. y may alias x.
GB_EXPORT int gb_inkling2_rmsnorm(const void* x, const void* gamma, void* y, int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows) || gamma == nullptr) return ERR_INVALID;
    rmsnorm_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)gamma, (u16*)y, dim, eps);
    return GB_CHECK_LAUNCH();
}

// x bf16 [rows, dim] -> y bf16 [rows, dim], unweighted. y may alias x.
GB_EXPORT int gb_inkling2_unweighted_rmsnorm(const void* x, void* y, int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows)) return ERR_INVALID;
    unweighted_rmsnorm_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (u16*)y, dim, eps);
    return GB_CHECK_LAUNCH();
}

// The value norm (Inkling2LoopKeyValueProjection with is_key = false): v bf16 [rows, kv_heads, head_dim] -> out, unweighted per
// (row, head) vector.
GB_EXPORT int gb_inkling2_value_norm(const void* v, void* out, int rows, int kv_heads, int head_dim, float eps, void* stream) {
    if (rows < 0 || kv_heads <= 0 || head_dim <= 0) return ERR_INVALID;
    const long long vecs = (long long)rows * kv_heads;
    if (vecs == 0) return 0;
    if (bad_ptr(v, rows) || bad_ptr(out, rows)) return ERR_INVALID;
    unweighted_rmsnorm_k<<<(unsigned)vecs, NORM_NT, 0, gb_stream(stream)>>>((const u16*)v, (u16*)out, head_dim, eps);
    return GB_CHECK_LAUNCH();
}

// A/B switches, set by gb_inkling2_set_switches (the Rust side reads REXL3_INKLING2_BAR_FAST and REXL3_INKLING2_MG_TILE once). Every
// choice gives the same bits. bar_fast: decode-sized block_attn_res runs the one-launch bar_one_k (2), the three-kernel multi-CTA path
// (1) or the one-CTA kernel (0). mg_tile: rows per CTA of the prompt-pass message gate (2, 4, 8; 0 = message_gate_k).
int g_bar_fast_mode = 2;
int g_mg_tile = 2;
inline int bar_fast_mode() { return g_bar_fast_mode; }

// bar_one_k over nz query sets for a supported shape (nq 1, 3, 4; kb + 1 <= 6); false (nothing launched) otherwise.
inline bool launch_bar_one_shape(const BarZ& z, int nz, const void* blocks, const void* partial, int rows, int kb, int nq, int slots,
                                 int hidden, void* stream) {
    const dim3 grid((unsigned)((hidden + NORM_NT - 1) / NORM_NT), (unsigned)rows, (unsigned)nz);
    const u16* bl = (const u16*)blocks;
    const float* pa = (const float*)partial;
    const cudaStream_t s = gb_stream(stream);
    return nq == 1   ? launch_bar_one<1>(kb + 1, grid, s, bl, pa, z, slots, hidden)
           : nq == 3 ? launch_bar_one<3>(kb + 1, grid, s, bl, pa, z, slots, hidden)
           : nq == 4 ? launch_bar_one<4>(kb + 1, grid, s, bl, pa, z, slots, hidden)
                     : false;
}

// The A/B switches above (process-wide; same bits under every value). bar_fast in {0, 1, 2}, mg_tile in {0, 2, 4, 8}.
GB_EXPORT int gb_inkling2_set_switches(int bar_fast, int mg_tile) {
    if (bar_fast < 0 || bar_fast > 2 || !(mg_tile == 0 || mg_tile == 2 || mg_tile == 4 || mg_tile == 8)) return ERR_INVALID;
    g_bar_fast_mode = bar_fast;
    g_mg_tile = mg_tile;
    return 0;
}

// Block / message attention residual. blocks bf16 [rows, slots, hidden] (row stride `slots` = MAX_ATTN_RES_BLOCKS; the first kb
// slots of each row are live; may be null when kb == 0), partial f32 [rows, hidden], query f32 [nq, hidden] (the block residual's
// [hidden] or [3, hidden], or one loop layer's [4, hidden] message queries), out f32 [nq, rows, hidden] (query-major).
// kb + 1 <= 16, nq <= 8, kb <= slots.
GB_EXPORT int gb_inkling2_block_attn_res(const void* blocks, const void* partial, const void* query, void* out, int rows, int kb,
                                         int nq, int slots, int hidden, void* stream) {
    if (rows < 0 || kb < 0 || nq <= 0 || slots < kb || hidden <= 0) return ERR_INVALID;
    if (kb + 1 > MAX_K || nq > MAX_Q) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(partial, rows) || bad_ptr(query, 1) || bad_ptr(out, rows)) return ERR_INVALID;
    if (kb > 0 && bad_ptr(blocks, rows)) return ERR_INVALID;
    // Decode-sized calls (same bits on every path): the one-launch bar_one_k (default), or with REXL3_INKLING2_BAR_FAST=1 the
    // three-kernel multi-CTA path; REXL3_INKLING2_BAR_FAST=0 keeps the one-CTA kernel for A/B.
    const int fast = bar_fast_mode();
    if (fast == 2 && rows <= BAR_FAST_ROWS) {
        BarZ z{};
        z.q[0] = (const float*)query;
        z.o[0] = (float*)out;
        if (launch_bar_one_shape(z, 1, blocks, partial, rows, kb, nq, slots, hidden, stream)) return GB_CHECK_LAUNCH();
    }
    if (fast != 0 && rows <= BAR_FAST_ROWS) {
        const u16* bl = (const u16*)blocks;
        const float* pa = (const float*)partial;
        bar_norm_p1_k<<<dim3((unsigned)(kb + 1), (unsigned)rows), NORM_NT, 0, gb_stream(stream)>>>(bl, pa, kb, slots, hidden, RMS_EPS);
        bar_score_p2_k<<<dim3((unsigned)(nq * (kb + 1)), (unsigned)rows), NORM_NT, 0, gb_stream(stream)>>>(bl, pa, (const float*)query, kb,
                                                                                                        slots, hidden);
        bar_out_p3_k<<<dim3((unsigned)((hidden + NORM_NT - 1) / NORM_NT), (unsigned)rows), NORM_NT, 0, gb_stream(stream)>>>(
            bl, pa, (float*)out, kb, nq, slots, hidden);
        return GB_CHECK_LAUNCH();
    }
    block_attn_res_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)blocks, (const float*)partial, (const float*)query, (float*)out,
                                                             kb, nq, slots, hidden, RMS_EPS);
    return GB_CHECK_LAUNCH();
}

// nz (1..16) block_attn_res calls over the same states (blocks, partial, rows, kb) with their own query sets: queries[z] f32
// [nq, hidden] -> outs[z] f32 [nq, rows, hidden]. Decode-sized calls of a supported shape run as one bar_one_k launch (grid z = set;
// every output has the bits of its own gb_inkling2_block_attn_res call); anything else runs gb_inkling2_block_attn_res nz times.
GB_EXPORT int gb_inkling2_block_attn_res_multi(const void* blocks, const void* partial, const void* const* queries, void* const* outs,
                                               int nz, int rows, int kb, int nq, int slots, int hidden, void* stream) {
    if (queries == nullptr || outs == nullptr || nz <= 0 || nz > BAR_Z_MAX) return ERR_INVALID;
    if (rows < 0 || kb < 0 || nq <= 0 || slots < kb || hidden <= 0 || kb + 1 > MAX_K || nq > MAX_Q) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(partial, rows) || (kb > 0 && bad_ptr(blocks, rows))) return ERR_INVALID;
    BarZ z{};
    for (int i = 0; i < nz; ++i) {
        if (queries[i] == nullptr || bad_ptr(outs[i], rows)) return ERR_INVALID;
        z.q[i] = (const float*)queries[i];
        z.o[i] = (float*)outs[i];
    }
    if (bar_fast_mode() == 2 && rows <= BAR_FAST_ROWS && launch_bar_one_shape(z, nz, blocks, partial, rows, kb, nq, slots, hidden, stream))
        return GB_CHECK_LAUNCH();
    for (int i = 0; i < nz; ++i) {
        const int rc = gb_inkling2_block_attn_res(blocks, partial, queries[i], outs[i], rows, kb, nq, slots, hidden, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

// The RMSNorm of an FP32 input (the reference's `_rms` on a float32 tensor): x f32 [rows, dim], gamma bf16 [dim], y bf16 [rows, dim].
GB_EXPORT int gb_inkling2_rmsnorm_f32in(const void* x, const void* gamma, void* y, int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows) || gamma == nullptr) return ERR_INVALID;
    rmsnorm_f32in_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const float*)x, (const u16*)gamma, (u16*)y, dim, eps);
    return GB_CHECK_LAUNCH();
}


// Inkling2LoopMessageGate. h, msg, out f32 [rows, hidden]; down bf16 [rank, 2 hidden]; forget, gain bf16 [hidden, rank].
// rank in [1, 128]. out may not alias h or msg.
GB_EXPORT int gb_inkling2_message_gate(const void* h, const void* msg, const void* down, const void* forget, const void* gain, void* out,
                                       int rows, int hidden, int rank, float eps, void* stream) {
    if (rows < 0 || hidden <= 0 || rank <= 0 || rank > MAX_RANK) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(h, rows) || bad_ptr(msg, rows) || bad_ptr(out, rows) || down == nullptr || forget == nullptr || gain == nullptr)
        return ERR_INVALID;
    if (rows <= MG_FAST_ROWS) {
        // Two-kernel path; g lives in the module-scope `g_mg` symbol, so there is no allocation here and the launches are graph-capturable.
        Gate3 a{};
        a.h[0] = (const float*)h;
        a.msg[0] = (const float*)msg;
        a.down[0] = (const u16*)down;
        a.forget[0] = (const u16*)forget;
        a.gain[0] = (const u16*)gain;
        a.out[0] = (float*)out;
        message_gate_p1_k<<<dim3((unsigned)rank, (unsigned)rows, 1u), NORM_NT, 0, gb_stream(stream)>>>(a, hidden, rank, eps);
        message_gate_p2_k<<<dim3((unsigned)((hidden + NORM_NT - 1) / NORM_NT), (unsigned)rows, 1u), NORM_NT, 0, gb_stream(stream)>>>(
            a, hidden, rank);
        return GB_CHECK_LAUNCH();
    }
    // Prompt passes: the row-tiled kernel (same bits). g_mg_tile (REXL3_INKLING2_MG_TILE) 0 keeps the one-CTA-per-row kernel for A/B;
    // 2, 4 or 8 picks the rows per CTA. Default 2: GB10, rank 64, hidden 2304, 512 rows 671 -> 338 us (4 rows 477 us, 8 rows 478 us:
    // fewer CTAs leave the 48 SMs short of warps).
    const int tile = g_mg_tile;
    if (tile == 2) {
        message_gate_tile_k<2><<<(unsigned)((rows + 1) / 2), NORM_NT, 0, gb_stream(stream)>>>(
            (const float*)h, (const float*)msg, (const u16*)down, (const u16*)forget, (const u16*)gain, (float*)out, rows, hidden, rank, eps);
        return GB_CHECK_LAUNCH();
    }
    if (tile == 4) {
        message_gate_tile_k<4><<<(unsigned)((rows + 3) / 4), NORM_NT, 0, gb_stream(stream)>>>(
            (const float*)h, (const float*)msg, (const u16*)down, (const u16*)forget, (const u16*)gain, (float*)out, rows, hidden, rank, eps);
        return GB_CHECK_LAUNCH();
    }
    if (tile == 8) {
        message_gate_tile_k<8><<<(unsigned)((rows + 7) / 8), NORM_NT, 0, gb_stream(stream)>>>(
            (const float*)h, (const float*)msg, (const u16*)down, (const u16*)forget, (const u16*)gain, (float*)out, rows, hidden, rank, eps);
        return GB_CHECK_LAUNCH();
    }
    message_gate_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const float*)h, (const float*)msg, (const u16*)down, (const u16*)forget,
                                                           (const u16*)gain, (float*)out, hidden, rank, eps);
    return GB_CHECK_LAUNCH();
}

// n (1..3) independent message gates of the same shape: ptrs = n x {h, msg, down, forget, gain, out} (each as for
// gb_inkling2_message_gate; no out may alias any h or msg). Decode-sized calls (rows <= 8) run all n in the single-gate path's two
// launches (grid z = gate, same per-gate arithmetic, so the same bits); prompt passes run gb_inkling2_message_gate n times.
GB_EXPORT int gb_inkling2_message_gate_n(const void* const* ptrs, int n, int rows, int hidden, int rank, float eps, void* stream) {
    if (ptrs == nullptr || n <= 0 || n > MG3_MAX || rows < 0 || hidden <= 0 || rank <= 0 || rank > MAX_RANK) return ERR_INVALID;
    if (rows == 0) return 0;
    for (int z = 0; z < n; ++z) {
        const void* const* p = ptrs + 6 * z;
        if (bad_ptr(p[0], rows) || bad_ptr(p[1], rows) || bad_ptr(p[5], rows) || p[2] == nullptr || p[3] == nullptr || p[4] == nullptr)
            return ERR_INVALID;
    }
    if (rows > MG_FAST_ROWS) {
        for (int z = 0; z < n; ++z) {
            const void* const* p = ptrs + 6 * z;
            const int rc = gb_inkling2_message_gate(p[0], p[1], p[2], p[3], p[4], (void*)p[5], rows, hidden, rank, eps, stream);
            if (rc != 0) return rc;
        }
        return 0;
    }
    Gate3 a{};
    for (int z = 0; z < n; ++z) {
        const void* const* p = ptrs + 6 * z;
        a.h[z] = (const float*)p[0];
        a.msg[z] = (const float*)p[1];
        a.down[z] = (const u16*)p[2];
        a.forget[z] = (const u16*)p[3];
        a.gain[z] = (const u16*)p[4];
        a.out[z] = (float*)p[5];
    }
    message_gate_p1_k<<<dim3((unsigned)rank, (unsigned)rows, (unsigned)n), NORM_NT, 0, gb_stream(stream)>>>(a, hidden, rank, eps);
    message_gate_p2_k<<<dim3((unsigned)((hidden + NORM_NT - 1) / NORM_NT), (unsigned)rows, (unsigned)n), NORM_NT, 0, gb_stream(stream)>>>(
        a, hidden, rank);
    return GB_CHECK_LAUNCH();
}

// n (1..3) independent rmsnorm_f32in calls of the same shape in one launch: ptrs = n x {x, gamma, y} (as for gb_inkling2_rmsnorm_f32in).
GB_EXPORT int gb_inkling2_rmsnorm_f32in_n(const void* const* ptrs, int n, int rows, int dim, float eps, void* stream) {
    if (ptrs == nullptr || n <= 0 || n > NORM3_MAX || rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    Norm3 a{};
    for (int z = 0; z < n; ++z) {
        const void* const* p = ptrs + 3 * z;
        if (bad_ptr(p[0], rows) || bad_ptr(p[2], rows) || p[1] == nullptr) return ERR_INVALID;
        a.x[z] = (const float*)p[0];
        a.gamma[z] = (const u16*)p[1];
        a.y[z] = (u16*)p[2];
    }
    rmsnorm_f32in3_k<<<dim3((unsigned)rows, (unsigned)n), NORM_NT, 0, gb_stream(stream)>>>(a, dim, eps);
    return GB_CHECK_LAUNCH();
}

// Static causal short convolution with W = 4. x, out bf16 [n_seq, t, channels]; w bf16 [channels, 4] (conv1d.weight[:, 0, :]);
// state bf16 [n_seq, 3, channels] (read, then overwritten with the last 3 inputs).
GB_EXPORT int gb_inkling2_sconv_static(const void* x, const void* w, void* state, void* out, int n_seq, int t, int channels, void* stream) {
    if (n_seq < 0 || t < 0 || channels <= 0) return ERR_INVALID;
    if (n_seq == 0 || t == 0) return 0;
    if (bad_ptr(x, 1) || bad_ptr(out, 1) || bad_ptr(state, 1) || w == nullptr) return ERR_INVALID;
    if (t > SCONV_SERIAL_MAX_T) {
        // prompt pass: every (token, channel) at once, then the state from the last 3 inputs (same bits as the serial walk)
        sconv_static_rows_k<<<dim3(blocks_for((long long)t * channels, SCONV_ROWS_NT), (unsigned)n_seq), SCONV_ROWS_NT, 0,
                              gb_stream(stream)>>>((const u16*)x, (const u16*)w, (const u16*)state, (u16*)out, t, channels);
        sconv_state_k<<<dim3(blocks_for(3LL * channels, SCONV_ROWS_NT), (unsigned)n_seq), SCONV_ROWS_NT, 0, gb_stream(stream)>>>(
            (const u16*)x, (u16*)state, t, channels);
        return GB_CHECK_LAUNCH();
    }
    dim3 grid(blocks_for(channels, WARP_NT), (unsigned)n_seq);
    sconv_static_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)w, (u16*)state, (u16*)out, t, channels, nullptr, 0);
    return GB_CHECK_LAUNCH();
}

// Dynamic short convolution with W = 4. x, out bf16 [n_seq, t, channels]; dyn bf16 [n_seq, t, heads * 4] (weight_proj(input));
// static_w bf16 [4, channels] (lag-indexed); state bf16 [n_seq, 3, channels]. channels % heads == 0.
GB_EXPORT int gb_inkling2_sconv_dynamic(const void* x, const void* dyn, const void* static_w, void* state, void* out, int n_seq, int t,
                                        int channels, int heads, void* stream) {
    if (n_seq < 0 || t < 0 || channels <= 0 || heads <= 0 || channels % heads != 0) return ERR_INVALID;
    if (n_seq == 0 || t == 0) return 0;
    if (bad_ptr(x, 1) || bad_ptr(out, 1) || bad_ptr(state, 1) || dyn == nullptr || static_w == nullptr) return ERR_INVALID;
    if (t > SCONV_SERIAL_MAX_T) {
        sconv_dynamic_rows_k<<<dim3(blocks_for((long long)t * channels, SCONV_ROWS_NT), (unsigned)n_seq), SCONV_ROWS_NT, 0,
                               gb_stream(stream)>>>((const u16*)x, (const u16*)dyn, (const u16*)static_w, (const u16*)state, (u16*)out,
                                                    t, channels, heads);
        sconv_state_k<<<dim3(blocks_for(3LL * channels, SCONV_ROWS_NT), (unsigned)n_seq), SCONV_ROWS_NT, 0, gb_stream(stream)>>>(
            (const u16*)x, (u16*)state, t, channels);
        return GB_CHECK_LAUNCH();
    }
    dim3 grid(blocks_for(channels, WARP_NT), (unsigned)n_seq);
    sconv_dynamic_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)dyn, (const u16*)static_w, (u16*)state, (u16*)out,
                                                            t, channels, heads, nullptr, 0);
    return GB_CHECK_LAUNCH();
}

// The serial short convolutions of a batched decode pass: sequence (row group) seq reads and rewrites state row seq_slot[seq] of a
// state bf16 [state_slots, 3, channels] (x, out, dyn as gb_inkling2_sconv_static / _dynamic, t <= SCONV_SERIAL_MAX_T). Every
// (sequence, channel) thread runs the serial kernel's exact sum, so a slot's bits equal its own n_seq = 1 call on its state row.
GB_EXPORT int gb_inkling2_sconv_static_slots(const void* x, const void* w, void* state, const void* seq_slot, int state_slots, void* out,
                                             int n_seq, int t, int channels, void* stream) {
    if (n_seq < 0 || t < 0 || channels <= 0 || state_slots <= 0 || t > SCONV_SERIAL_MAX_T) return ERR_INVALID;
    if (n_seq == 0 || t == 0) return 0;
    if (bad_ptr(x, 1) || bad_ptr(out, 1) || bad_ptr(state, 1) || w == nullptr || seq_slot == nullptr) return ERR_INVALID;
    dim3 grid(blocks_for(channels, WARP_NT), (unsigned)n_seq);
    sconv_static_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)w, (u16*)state, (u16*)out, t, channels,
                                                           (const int*)seq_slot, state_slots);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_sconv_dynamic_slots(const void* x, const void* dyn, const void* static_w, void* state, const void* seq_slot,
                                              int state_slots, void* out, int n_seq, int t, int channels, int heads, void* stream) {
    if (n_seq < 0 || t < 0 || channels <= 0 || heads <= 0 || channels % heads != 0 || state_slots <= 0 || t > SCONV_SERIAL_MAX_T)
        return ERR_INVALID;
    if (n_seq == 0 || t == 0) return 0;
    if (bad_ptr(x, 1) || bad_ptr(out, 1) || bad_ptr(state, 1) || dyn == nullptr || static_w == nullptr || seq_slot == nullptr)
        return ERR_INVALID;
    dim3 grid(blocks_for(channels, WARP_NT), (unsigned)n_seq);
    sconv_dynamic_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)dyn, (const u16*)static_w, (u16*)state, (u16*)out,
                                                            t, channels, heads, (const int*)seq_slot, state_slots);
    return GB_CHECK_LAUNCH();
}

// Row r of src (row_bytes each, a multiple of 16) to dst + slot_ids[r] * row_bytes; a slot outside [0, n_slots) is skipped. One CTA
// per row. A batched decode pass saves each slot's last-row DSpark taps with it.
__global__ void __launch_bounds__(256) scatter_rows_slot_k(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                                          const int* __restrict__ slot_ids, int row_vec, int n_slots) {
    const int r = blockIdx.x;
    const int sl = slot_ids[r];
    if (sl < 0 || sl >= n_slots) return;
    const uint4* s = src + (size_t)r * row_vec;
    uint4* d = dst + (size_t)sl * row_vec;
    for (int i = threadIdx.x; i < row_vec; i += 256) d[i] = s[i];
}

GB_EXPORT int gb_inkling2_scatter_rows_slot(const void* src, void* dst, const void* slot_ids, int rows, long long row_bytes, int n_slots,
                                            void* stream) {
    if (rows < 0 || row_bytes <= 0 || row_bytes % 16 != 0 || n_slots <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (src == nullptr || dst == nullptr || slot_ids == nullptr) return ERR_INVALID;
    scatter_rows_slot_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>((const uint4*)src, (uint4*)dst, (const int*)slot_ids,
                                                                      (int)(row_bytes / 16), n_slots);
    return GB_CHECK_LAUNCH();
}

// Save the rollback window of one sconv buffer before a round of `rows` (1..=8) tokens: hist (bf16 [3 + rows, channels], at
// hist_byte_off) = state rows (bf16 [3, channels] at state_byte_off) then x[0 .. rows * channels). One launch, no allocation.
GB_EXPORT int gb_inkling2_sconv_save_window(const void* state, size_t state_byte_off, const void* x, void* hist, size_t hist_byte_off,
                                            int rows, int channels, void* stream) {
    if (rows < 1 || rows > SCONV_SAVE_MAX_ROWS || channels <= 0) return ERR_INVALID;
    if (state == nullptr || x == nullptr || hist == nullptr) return ERR_INVALID;
    const u8* st = (const u8*)state + state_byte_off;
    u16* h = (u16*)((u8*)hist + hist_byte_off);
    const int vec = (channels % 2 == 0) && ((((uintptr_t)st) | ((uintptr_t)x) | ((uintptr_t)h)) & 3u) == 0;
    const long long total = (3LL + rows) * channels;
    const long long units = vec ? total / 2 : total;
    sconv_save_window_k<<<blocks_for(units, SCONV_NT), SCONV_NT, 0, gb_stream(stream)>>>((const u16*)st, (const u16*)x, h, rows, channels,
                                                                                           vec);
    return GB_CHECK_LAUNCH();
}

// Restore the sconv states of `count` buffers (one entry per buffer and pass) to the state after `keep` rows of their saved
// rounds, in one launch. hist_ptrs / state_ptrs: device u64 byte addresses [count]; channels_arr: device i32 [count], each <=
// max_channels. keep in 0..=8; the caller must only keep up to the rows saved. No allocation; graph safe.
GB_EXPORT int gb_inkling2_sconv_rewind_batch(const void* hist_ptrs, const void* state_ptrs, const void* channels_arr, int count, int keep,
                                             int max_channels, void* stream) {
    if (count < 0 || keep < 0 || keep > SCONV_SAVE_MAX_ROWS || count > 65535) return ERR_INVALID;
    if (count == 0) return 0;
    if (max_channels <= 0) return ERR_INVALID;
    if (hist_ptrs == nullptr || state_ptrs == nullptr || channels_arr == nullptr) return ERR_INVALID;
    dim3 grid(blocks_for(3LL * max_channels, REWIND_NT), (unsigned)count);
    sconv_rewind_batch_k<<<grid, REWIND_NT, 0, gb_stream(stream)>>>((const unsigned long long*)hist_ptrs, (const unsigned long long*)state_ptrs,
                                                                   (const int*)channels_arr, keep);
    return GB_CHECK_LAUNCH();
}
// Head-wise L2 clip. x bf16 [rows, heads, dim] -> out bf16 (same shape); scale bf16 [heads, dim] or null (no learnable scale);
// positions i32 [rows] or null (no log scaling; then log_alpha / log_floor are ignored). dim <= 128. Clip threshold per vector:
// min(threshold / (||x * scale|| + 1e-6), 1). Log scaling multiplies by 1 + log_alpha * log(max((pos + 1) / log_floor, 1)).
GB_EXPORT int gb_inkling2_qk_l2_clip(const void* x, const void* scale, const void* positions, void* out, int rows, int heads, int dim,
                                     float threshold, float log_alpha, float log_floor, void* stream) {
    if (rows < 0 || heads <= 0 || dim <= 0 || dim > HEAD_DIM) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(out, rows)) return ERR_INVALID;
    if (positions != nullptr && !(log_floor > 0.0f)) return ERR_INVALID;
    const long long warps = (long long)rows * heads;
    qk_l2_clip_k<<<blocks_for(warps, WARP_NT / 32), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)x, (const u16*)scale, (const int*)positions, (u16*)out, rows, heads, dim, threshold, log_alpha, log_floor);
    return GB_CHECK_LAUNCH();
}

// The KV write. k, v bf16 [rows, kv_heads, 128]; slots i32 [rows]; pos i32 [rows] (absolute); block_table i32 [slots, max_pages];
// k_cache, v_cache: the page pool, bf16 (kv_fmt 0) or 68-byte q4 records (kv_fmt 1). Writes into the pages of each row's
// slot. Call it before the attention that reads those positions.
GB_EXPORT int gb_inkling2_kv_write(const void* k, const void* v, const void* slots, const void* pos, const void* block_table,
                                   void* k_cache, void* v_cache, int rows, int kv_heads, int max_pages, int n_slots, int kv_fmt,
                                   void* stream) {
    if (rows < 0 || kv_heads <= 0 || max_pages <= 0 || n_slots < 0 || (kv_fmt != 0 && kv_fmt != 1)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(k, rows) || bad_ptr(v, rows) || slots == nullptr || pos == nullptr || block_table == nullptr || k_cache == nullptr ||
        v_cache == nullptr)
        return ERR_INVALID;
    const long long warps = (long long)rows * kv_heads;
    kv_write_k<<<blocks_for(warps, WARP_NT / 32), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)k, (const u16*)v, (const int*)slots, (const int*)pos, (const int*)block_table, (u8*)k_cache, (u8*)v_cache, rows,
        kv_heads, max_pages, n_slots, kv_fmt);
    return GB_CHECK_LAUNCH();
}

// Shared checks for the two attention entry points.
static int attn_check(const void* q, const void* rel, const void* sink, const void* gate, const void* pos, const void* block_table,
                      const void* k_cache, const void* v_cache, const void* rel_proj, const void* part, const void* out, int rows,
                      int heads, int kv_heads, int window, int kv_fmt, int max_pages, int n_slots, int extent) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || window < 0 || max_pages <= 0 || n_slots < 0 || extent <= 0)
        return ERR_INVALID;
    if (kv_fmt != 0 && kv_fmt != 1) return ERR_INVALID;
    if (rows == 0) return 0;
    if (q == nullptr || rel == nullptr || sink == nullptr || gate == nullptr || pos == nullptr || block_table == nullptr ||
        k_cache == nullptr || v_cache == nullptr || rel_proj == nullptr || part == nullptr || out == nullptr)
        return ERR_INVALID;
    return -1;  // ok, continue
}

// The attention launch of one call: `attn_k` for the rows of at most SPLIT_MIN_LEN visible keys, then the split pair for the rest.
// Each row is written by exactly one of the paths, so the order of the two launches does not matter to the bits. `slots` null: every
// row is `slot0`. `part` holds attn_split_bytes = rows * heads * SPLIT_MAX * (2 + 128) f32.
static int attn_launch(const u16* q, const u16* rel, const u16* sink, const u16* gate, const int* slots, int slot0, const int* pos,
                       const int* block_table, const u8* k_cache, const u8* v_cache, const u16* rel_proj, float* part, u16* out,
                       int rows, int heads, int kv_heads, int window, int kv_fmt, int max_pages, int n_slots, int extent, float scale,
                       void* stream) {
    const long long attn_warps = (long long)rows * heads;
    attn_k<<<blocks_for(attn_warps, WARP_NT / 32), WARP_NT, 0, gb_stream(stream)>>>(
        q, rel, sink, gate, slots, slot0, pos, block_table, k_cache, v_cache, rel_proj, out, rows, heads, kv_heads, window, kv_fmt,
        max_pages, n_slots, extent, scale);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    const unsigned head_groups = (unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA);
    const int row_fast = rows > SPLIT_ROW_FAST_MIN ? 1 : 0;
    const dim3 grid = row_fast ? dim3((unsigned)rows, SPLIT_MAX, head_groups) : dim3(SPLIT_MAX, head_groups, (unsigned)rows);
    attn_split_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>(q, rel, slots, slot0, pos, block_table, k_cache, v_cache, rel_proj, part, rows,
                                                          heads, kv_heads, window, kv_fmt, max_pages, n_slots, extent, scale, row_fast);
    rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    attn_split_reduce_k<<<dim3(head_groups, (unsigned)rows), WARP_NT, 0, gb_stream(stream)>>>(sink, gate, slots, slot0, pos, part, out, rows,
                                                                                            heads, window, n_slots);
    return GB_CHECK_LAUNCH();
}

// Decode / verify attention: row r reads slot slots[r] at position pos[r] (`slots` i32 [rows]). Output bf16 [rows, heads * 128] =
// bf16(attn) * sigmoid(gate). The keys of a row must already be in the cache (see gb_inkling2_kv_write). q bf16 [rows, heads, 128]
// (log-scaled, clipped); rel bf16 [rows, heads, 16] (the rel-bias states, clipped and log-scaled); sink bf16 [rows, heads]; gate bf16
// [rows, heads * 128] (the gate_attn projection, pre-sigmoid); pos i32 [rows]; block_table i32 [n_slots, max_pages]; rel_proj bf16
// [16, extent]; part f32 [rows * heads * SPLIT_MAX * 130] (the split pair's scratch). window = 0 for full attention, else the sliding
// window (keys p - window + 1 .. p). kv_fmt 0 or 1. scale = 128^-0.5 (passed, f32).
GB_EXPORT int gb_inkling2_attn_decode(const void* q, const void* rel, const void* sink, const void* gate, const void* pos,
                                      const void* slots, const void* block_table, const void* k_cache, const void* v_cache,
                                      const void* rel_proj, void* part, void* out, int rows, int heads, int kv_heads, int window,
                                      int kv_fmt, int max_pages, int n_slots, int extent, float scale, void* stream) {
    const int chk = attn_check(q, rel, sink, gate, pos, block_table, k_cache, v_cache, rel_proj, part, out, rows, heads, kv_heads,
                               window, kv_fmt, max_pages, n_slots, extent);
    if (chk != -1) return chk;
    if (slots == nullptr) return ERR_INVALID;
    return attn_launch((const u16*)q, (const u16*)rel, (const u16*)sink, (const u16*)gate, (const int*)slots, 0, (const int*)pos,
                       (const int*)block_table, (const u8*)k_cache, (const u8*)v_cache, (const u16*)rel_proj, (float*)part, (u16*)out,
                       rows, heads, kv_heads, window, kv_fmt, max_pages, n_slots, extent, scale, stream);
}

// Shared-KV decode / verify attention on a bf16 cache (attn_ds_k + attn_ds_reduce_k): arguments as gb_inkling2_attn_decode, plus
// split_keys (S, a multiple of 32), cap (splits per (row, head) the partials hold: >= max context / S + 1) and ctas (CTAs per row
// group; 0 = 3 per SM). part f32 [3 planes: rows * heads * cap, rows * heads * cap, rows * heads * cap * 128].
GB_EXPORT int gb_inkling2_attn_decode_ds(const void* q, const void* rel, const void* sink, const void* gate, const void* pos,
                                         const void* slots, const void* block_table, const void* k_cache, const void* v_cache,
                                         const void* rel_proj, void* part, void* out, int rows, int heads, int kv_heads, int window,
                                         int max_pages, int n_slots, int extent, float scale, int split_keys, int cap, int ctas,
                                         void* stream) {
    const int chk = attn_check(q, rel, sink, gate, pos, block_table, k_cache, v_cache, rel_proj, part, out, rows, heads, kv_heads,
                               window, 0, max_pages, n_slots, extent);
    if (chk != -1) return chk;
    if (slots == nullptr || split_keys <= 0 || split_keys % DS_TILE != 0 || cap <= 0) return ERR_INVALID;
    const int grp = heads / kv_heads;
    if (grp > DS_GRP_MAX) return ERR_INVALID;
    if ((long long)max_pages * PAGE / split_keys + 1 > cap) return ERR_INVALID;
    if (ctas <= 0) {
        static const int sms = [] {
            int dev = 0, n = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) n = 48;
            return n > 0 ? n : 48;
        }();
        ctas = 3 * sms;
    }
    const int ngroups = (rows + DS_ROWS - 1) / DS_ROWS;
    const int cpw = ((rows < DS_ROWS ? rows : DS_ROWS) * grp + DS_WARPS - 1) / DS_WARPS;
    const dim3 grid((unsigned)ctas, (unsigned)ngroups);
    const cudaStream_t st = gb_stream(stream);
#define DS_ARGS (const u16*)q, (const u16*)rel, (const int*)slots, (const int*)pos, (const int*)block_table, (const u16*)k_cache, \
                (const u16*)v_cache, (const u16*)rel_proj, (float*)part, rows, heads, kv_heads, window, max_pages, n_slots, extent, scale, \
                split_keys, cap
    switch (cpw) {
        case 1: attn_ds_k<1><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
        case 2: attn_ds_k<2><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
        case 3: attn_ds_k<3><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
        case 4: attn_ds_k<4><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
        case 5: attn_ds_k<5><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
        default: attn_ds_k<6><<<grid, DS_NT, 0, st>>>(DS_ARGS); break;
    }
#undef DS_ARGS
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    const unsigned head_groups = (unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA);
    attn_ds_reduce_k<<<dim3(head_groups, (unsigned)rows), WARP_NT, 0, st>>>((const u16*)sink, (const u16*)gate, (const int*)slots,
                                                                           (const int*)pos, (const float*)part, (u16*)out, rows, heads,
                                                                           window, n_slots, split_keys, cap);
    return GB_CHECK_LAUNCH();
}

// Prefill attention for a chunk of one sequence: rows are consecutive tokens of slot `slot`, row r at position pos[r] (the chunk's
// keys must already be in the cache, see gb_inkling2_kv_write). Same per-row arithmetic as the decode entry: a row's bits do not
// depend on the chunking. Arguments as gb_inkling2_attn_decode, with one slot instead of a slots array.
GB_EXPORT int gb_inkling2_attn_prefill(const void* q, const void* rel, const void* sink, const void* gate, const void* pos, int slot,
                                       const void* block_table, const void* k_cache, const void* v_cache, const void* rel_proj, void* part,
                                       void* out, int rows, int heads, int kv_heads, int window, int kv_fmt, int max_pages, int n_slots,
                                       int extent, float scale, void* stream) {
    const int chk = attn_check(q, rel, sink, gate, pos, block_table, k_cache, v_cache, rel_proj, part, out, rows, heads, kv_heads,
                               window, kv_fmt, max_pages, n_slots, extent);
    if (chk != -1) return chk;
    if (slot < 0) return ERR_INVALID;
    return attn_launch((const u16*)q, (const u16*)rel, (const u16*)sink, (const u16*)gate, nullptr, slot, (const int*)pos,
                       (const int*)block_table, (const u8*)k_cache, (const u8*)v_cache, (const u16*)rel_proj, (float*)part, (u16*)out,
                       rows, heads, kv_heads, window, kv_fmt, max_pages, n_slots, extent, scale, stream);
}

// Prompt-row attention (the flash kernel above; bf16 KV only): rows are consecutive tokens of slot `slot` (pos[r] = pos[0] + r), each
// row's keys already in the cache (gb_inkling2_kv_write). Output as gb_inkling2_attn_prefill. `part` is scratch of at least
// extent * 16 bf16 (rel_proj transposed; the split scratch of any call of one row or more is larger). A row's bits do not depend on
// the cut of its prompt; they are NOT the decode entry's bits (another summation order, the formula's tolerance).
GB_EXPORT int gb_inkling2_attn_flash_prefill(const void* q, const void* rel, const void* sink, const void* gate, const void* pos,
                                             int slot, const void* block_table, const void* k_cache, const void* v_cache,
                                             const void* rel_proj, void* part, void* out, int rows, int heads, int kv_heads, int window,
                                             int max_pages, int n_slots, int extent, float scale, void* stream) {
    const int chk = attn_check(q, rel, sink, gate, pos, block_table, k_cache, v_cache, rel_proj, part, out, rows, heads, kv_heads,
                               window, 0, max_pages, n_slots, extent);
    if (chk != -1) return chk;
    if (slot < 0) return ERR_INVALID;
    static bool attr_set = false;
    if (!attr_set) {
        const cudaError_t e = cudaFuncSetAttribute(attn_flash_k, cudaFuncAttributeMaxDynamicSharedMemorySize, fl::SMEM);
        if (e != cudaSuccess) return (int)e;
        attr_set = true;
    }
    cudaStream_t s = gb_stream(stream);
    rel_t_k<<<blocks_for((long long)extent * D_REL, 256), 256, 0, s>>>((const u16*)rel_proj, (u16*)part, extent);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    const dim3 grid((unsigned)heads, (unsigned)((rows + fl::ROWS - 1) / fl::ROWS));
    attn_flash_k<<<grid, fl::NT, fl::SMEM, s>>>((const u16*)q, (const u16*)rel, (const u16*)sink, (const u16*)gate, (const int*)pos, slot,
                                                (const int*)block_table, (const u16*)k_cache, (const u16*)v_cache, (const u16*)part,
                                                (u16*)out, rows, heads, kv_heads, window, max_pages, n_slots, extent, scale);
    return GB_CHECK_LAUNCH();
}

// out = bf16((4 tanh(g / 4)) * sigmoid(g) * (25 tanh(u / 25))) over n elements; g, u bf16 (the two halves of gate_up); out may alias g.
GB_EXPORT int gb_inkling2_softcapped_swiglu(const void* g, const void* u, void* out, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (g == nullptr || u == nullptr || out == nullptr) return ERR_INVALID;
    softcapped_swiglu_k<<<blocks_for(n, NORM_NT), NORM_NT, 0, gb_stream(stream)>>>((const u16*)g, (const u16*)u, (u16*)out, n);
    return GB_CHECK_LAUNCH();
}

// The router. x bf16 [rows, hidden]; gate_w bf16 [experts, hidden]; bias f32 [experts] (e_score_correction_bias); idx_out i32
// [rows, 8]; w_out f32 [rows, 8]; logits_out f32 [rows, experts] or null. experts % 32 == 0, 8 <= experts <= 256.
GB_EXPORT int gb_inkling2_route_topk8(const void* x, const void* gate_w, const void* bias, void* idx_out, void* w_out, void* logits_out,
                                      int rows, int hidden, int experts, float route_scale, void* stream) {
    if (rows < 0 || hidden <= 0 || experts < TOPK || experts > ROUTE_MAX_E || experts % 32 != 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || gate_w == nullptr || bias == nullptr || idx_out == nullptr || w_out == nullptr) return ERR_INVALID;
    const size_t smem = sizeof(float) * ((size_t)hidden + 3 * (size_t)experts);
    if (rows <= ROUTE_WIDE_ROWS && hidden <= ROUTE_FAST_MAX_HIDDEN) {
        // Two kernels: 16 experts per CTA (experts / 16 CTAs per row) for the logits, then the selection for each row.
        const dim3 g1((unsigned)((experts + ROUTE_P1_EPC - 1) / ROUTE_P1_EPC), (unsigned)rows);
        route_logits_p1_k<<<g1, ROUTE_P1_NT, sizeof(float) * (size_t)hidden, gb_stream(stream)>>>((const u16*)x, (const u16*)gate_w, hidden,
                                                                                               experts);
        const int rc = GB_CHECK_LAUNCH();
        if (rc != 0) return rc;
        route_select_k<<<rows, ROUTE_P1_NT, 0, gb_stream(stream)>>>((const float*)bias, (int*)idx_out, (float*)w_out, (float*)logits_out,
                                                                    experts, route_scale);
    } else if (rows <= ROUTE_WIDE_ROWS) {
        route_topk8_k<ROUTE_NT_WIDE><<<rows, ROUTE_NT_WIDE, smem, gb_stream(stream)>>>((const u16*)x, (const u16*)gate_w, (const float*)bias,
                                                                                        (int*)idx_out, (float*)w_out, (float*)logits_out, hidden, experts, route_scale);
    } else {
        route_topk8_k<ROUTE_NT><<<rows, ROUTE_NT, smem, gb_stream(stream)>>>((const u16*)x, (const u16*)gate_w, (const float*)bias,
                                                                              (int*)idx_out, (float*)w_out, (float*)logits_out, hidden, experts, route_scale);
    }
    return GB_CHECK_LAUNCH();
}

// Logit softcap in place: logits f32 [rows, stride]; columns [0, valid) -> 30 tanh(x / 30) (cap), columns [valid, stride) -> -inf.
GB_EXPORT int gb_inkling2_logit_softcap(void* logits, long long rows, int stride, int valid, float cap, void* stream) {
    if (rows < 0 || stride <= 0 || valid < 0 || valid > stride || !(cap > 0.0f)) return ERR_INVALID;
    const long long total = rows * (long long)stride;
    if (total == 0) return 0;
    if (logits == nullptr) return ERR_INVALID;
    logit_softcap_k<<<blocks_for(total, NORM_NT), NORM_NT, 0, gb_stream(stream)>>>((float*)logits, total, stride, valid, cap);
    return GB_CHECK_LAUNCH();
}

// The DSpark tap mix + RMSNorm. x bf16 [rows, taps, hidden]; alpha bf16 [taps] (a row of softmax(fuse_weight)); weight bf16 [hidden]
// (raw gamma); y bf16 [rows, hidden]. taps in [1, 16], hidden in [1, 8192].
GB_EXPORT int gb_inkling2_mix_rmsnorm(const void* x, const void* alpha, const void* weight, void* y, int rows, int taps, int hidden,
                                      float eps, void* stream) {
    if (rows < 0 || taps <= 0 || taps > MIX_MAX_TAPS || hidden <= 0 || hidden > 8192) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows) || alpha == nullptr || weight == nullptr) return ERR_INVALID;
    mix_rmsnorm_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)alpha, (const u16*)weight, (u16*)y, taps, hidden,
                                                          eps);
    return GB_CHECK_LAUNCH();
}

// One MTP RNN step for `rows` draft rows. state bf16 [rows, R]; prev i32 [rows]; w1 bf16 [vocab, R] (markov_w1); hidden bf16
// [rows, H]; f_rnn bf16 [rows, H]; proj_w bf16 [3R, 2R + 2H]; proj_b bf16 [3R] or null; state_out, latent bf16 [rows, R].
// R <= 256 and H <= 4096 (the dynamic smem is 4 * (2R + 2H + 3R) bytes).
GB_EXPORT int gb_inkling2_mtp_rnn_step(const void* state, const void* prev, const void* w1, const void* hidden, const void* f_rnn,
                                       const void* proj_w, const void* proj_b, void* state_out, void* latent, int rows, int vocab,
                                       int rank, int hidden_size, void* stream) {
    if (rows < 0 || vocab <= 0 || rank <= 0 || rank > 256 || hidden_size <= 0 || hidden_size > 4096) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(state, rows) || prev == nullptr || w1 == nullptr || bad_ptr(hidden, rows) || bad_ptr(f_rnn, rows) || proj_w == nullptr ||
        state_out == nullptr || latent == nullptr)
        return ERR_INVALID;
    const size_t smem = sizeof(float) * ((size_t)(2 * rank + 2 * hidden_size) + (size_t)(3 * rank));
    mtp_rnn_step_k<<<rows, NORM_NT, smem, gb_stream(stream)>>>((const u16*)state, (const int*)prev, (const u16*)w1, (const u16*)hidden,
                                                              (const u16*)f_rnn, (const u16*)proj_w, (const u16*)proj_b, (u16*)state_out,
                                                              (u16*)latent, vocab, rank, hidden_size);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_bf16_linear(const void* x, const void* w, const void* bias, void* y, int rows, int k, int n, void* stream) {
    if (rows < 0 || k <= 0 || n <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (x == nullptr || w == nullptr || y == nullptr) return ERR_INVALID;
    if (rows <= 8 && k <= MV_MAX_TILES * LIN_BK) {
        const dim3 mv((unsigned)((n + MV_WARPS - 1) / MV_WARPS), (unsigned)rows);
        bf16_matvec_k<<<mv, MV_WARPS * 32, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)w, (const u16*)bias, (u16*)y, rows, k, n);
        return GB_CHECK_LAUNCH();
    }
    const dim3 grid((unsigned)((n + LIN_BN - 1) / LIN_BN), (unsigned)((rows + LIN_BM - 1) / LIN_BM));
    bf16_linear_k<<<grid, 256, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)w, (const u16*)bias, (u16*)y, rows, k, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_cast_f32_to_bf16(const void* x, void* y, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (x == nullptr || y == nullptr) return ERR_INVALID;
    cast_f32_to_bf16_k<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>((const float*)x, (u16*)y, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_cast_bf16_to_f32(const void* x, void* y, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (x == nullptr || y == nullptr) return ERR_INVALID;
    cast_bf16_to_f32_k<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>((const u16*)x, (float*)y, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_add_bf16_to_f32(void* acc, const void* delta, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (acc == nullptr || delta == nullptr) return ERR_INVALID;
    add_bf16_to_f32_k<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>((float*)acc, (const u16*)delta, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_add_weighted_bf16_to_f32(void* acc, const void* delta, float weight, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (acc == nullptr || delta == nullptr) return ERR_INVALID;
    add_weighted_bf16_to_f32_k<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>((float*)acc, (const u16*)delta, weight, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_topk_f32(const void* logits, void* out_ids, void* out_vals, int rows, int stride, int valid, int k,
                                   void* stream) {
    if (rows < 0 || stride <= 0 || valid <= 0 || valid > stride || k <= 0 || k > 64 || k > valid) return ERR_INVALID;
    if (rows == 0) return 0;
    if (logits == nullptr || out_ids == nullptr || out_vals == nullptr) return ERR_INVALID;
    if (rows <= TOPK_MAX_ROWS && k <= TOPK_MAX_K && valid >= TOPK_FAST_MIN_COLS && valid <= TOPK_BLOCKS * TOPK_SLICE_MAX) {
        // Two-stage path (same results as topk_f32_k, see the kernels above): 64 slice CTAs per row, then one merge CTA per row.
        const int slice = (valid + TOPK_BLOCKS - 1) / TOPK_BLOCKS;
        topk_stage1_k<<<dim3(TOPK_BLOCKS, (unsigned)rows), TOPK_NT, 0, gb_stream(stream)>>>((const float*)logits, stride, valid, k, slice);
        topk_stage2_k<<<dim3(1, (unsigned)rows), TOPK_NT, 0, gb_stream(stream)>>>((int*)out_ids, (float*)out_vals, valid, k);
        return GB_CHECK_LAUNCH();
    }
    topk_f32_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const float*)logits, (int*)out_ids, (float*)out_vals, stride, valid, k);
    return GB_CHECK_LAUNCH();
}

// The prompt log-prob readout's normalisers (see logprob_norm_f32_k). rows >= 0; 1 <= valid <= stride.
GB_EXPORT int gb_inkling2_logprob_norm_f32(const void* logits, int rows, int stride, int valid, const void* chosen, void* norm,
                                           void* stream) {
    if (rows < 0 || valid < 1 || valid > stride) return ERR_INVALID;
    if (rows == 0) return 0;
    if (logits == nullptr || chosen == nullptr || norm == nullptr) return ERR_INVALID;
    logprob_norm_f32_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const float*)logits, stride, valid, (const int*)chosen, (float*)norm);
    return GB_CHECK_LAUNCH();
}

// Row gather: dst bf16 [n, h] with dst[i] = src[idx[i]]. src bf16 [rows_src, h]; idx i32 [n] (each in [0, rows_src)).
GB_EXPORT int gb_inkling2_gather_rows_bf16(const void* src, const void* idx, void* dst, long long n, int h, void* stream) {
    if (n < 0 || h <= 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (src == nullptr || idx == nullptr || dst == nullptr) return ERR_INVALID;
    gather_rows_bf16_k<<<blocks_for(n * (long long)h, 256), 256, 0, gb_stream(stream)>>>((const u16*)src, (const int*)idx, (u16*)dst, n, h);
    return GB_CHECK_LAUNCH();
}

// acc f32 [rows, h] += the routed experts of each row in slot order (see moe_combine_k). slot_pos i32 [rows, 8]; wts f32 [rows, 8];
// down bf16 [n, h] in sorted order. acc must be zeroed on the stream first.
GB_EXPORT int gb_inkling2_moe_combine(void* acc, const void* down, const void* slot_pos, const void* wts, int rows, int h, void* stream) {
    if (rows < 0 || h <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (acc == nullptr || down == nullptr || slot_pos == nullptr || wts == nullptr) return ERR_INVALID;
    moe_combine_k<<<blocks_for((long long)rows * h, 256), 256, 0, gb_stream(stream)>>>((float*)acc, (const u16*)down, (const int*)slot_pos,
                                                                                      (const float*)wts, rows, h);
    return GB_CHECK_LAUNCH();
}

// x f32 [n] rounded to bf16 precision in place.
GB_EXPORT int gb_inkling2_round_bf16_inplace(void* x, long long n, void* stream) {
    if (n < 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (x == nullptr) return ERR_INVALID;
    round_bf16_inplace_k<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>((float*)x, n);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------------------- DSpark drafter entry points

// Per-(row, head) RMSNorm (norm_w bf16 [128]) + NeoX RoPE, in place on x bf16 [rows, heads, 128]. Row r is at pos_base + r, or at
// positions[r] when positions (i32 [rows]) is non-null; a negative positions[r] leaves that row untouched.
GB_EXPORT int gb_inkling2_rope_rmsnorm_bf16(void* x, const void* norm_w, const void* positions, int pos_base, int rows, int heads,
                                            float eps, float theta, void* stream) {
    if (rows < 0 || heads <= 0 || pos_base < 0 || !(theta > 0.0f)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (x == nullptr || norm_w == nullptr) return ERR_INVALID;
    const long long warps = (long long)rows * heads;
    const int nt = warps <= 128 ? 32 : WARP_NT;  // one warp per CTA for small launches
    rope_rmsnorm_k<<<blocks_for(warps, nt / 32), nt, 0, gb_stream(stream)>>>((u16*)x, (const u16*)norm_w, (const int*)positions,
                                                                             pos_base, rows, heads, eps, theta);
    return GB_CHECK_LAUNCH();
}

// Non-causal DSpark block attention: q bf16 [block_rows, heads * 128]; k_block, v_block bf16 [block_rows, kv_heads * 128]; k_cache,
// v_cache bf16 paged pool (kv_fmt 0 layout); block_table i32 [n_slots, max_pages]; out bf16 [block_rows, heads * 128]. The context is
// ctx_len paged keys of `slot` (see dspark_block_attn_k). window 0 = full attention, else keys with q_pos - key < window; swa_ring 0 =
// unmapped positions, else p % swa_ring. A row with block_rows == 0 does nothing.
GB_EXPORT int gb_inkling2_dspark_block_attn(const void* q, const void* k_block, const void* v_block, const void* k_cache,
                                            const void* v_cache, const void* block_table, void* out, int slot, int ctx_len,
                                            int block_rows, int heads, int kv_heads, int window, int swa_ring, int max_pages,
                                            int n_slots, void* stream) {
    if (block_rows < 0 || ctx_len < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || window < 0 || swa_ring < 0 ||
        max_pages <= 0 || n_slots < 0)
        return ERR_INVALID;
    if (block_rows == 0) return 0;
    if (block_rows > 65535 || heads > 65535) return ERR_INVALID;
    if (q == nullptr || k_block == nullptr || v_block == nullptr || out == nullptr) return ERR_INVALID;
    if (ctx_len > 0 && (k_cache == nullptr || v_cache == nullptr || block_table == nullptr)) return ERR_INVALID;
    dspark_block_attn_k<<<dim3((unsigned)heads, (unsigned)block_rows), 32, 0, gb_stream(stream)>>>(
        (const u16*)q, (const u16*)k_block, (const u16*)v_block, (const u16*)k_cache, (const u16*)v_cache, (const int*)block_table,
        (u16*)out, slot, ctx_len, block_rows, heads, kv_heads, window, swa_ring, max_pages, n_slots);
    return GB_CHECK_LAUNCH();
}

// Split-context DSpark block attention (dspark_attn_split_k + dspark_attn_reduce_k): the arguments of gb_inkling2_dspark_block_attn plus
// `part`, f32 partials of [heads, block_rows, part_cap, 2 + 128], and `part_cap`, the splits a (head, row) holds. block_rows <= 8 and
// heads / kv_heads in 1..4; a context needing more than part_cap splits of DSA_SPLIT keys is refused.
// Which split form gb_inkling2_dspark_block_attn_split launches: 2 = dspark_attn_split2_k (default), 1 = dspark_attn_split_k.
static int g_dsa_form = 2;
GB_EXPORT int gb_inkling2_dspark_split_form(int form) {
    if (form != 1 && form != 2) return ERR_INVALID;
    g_dsa_form = form;
    return 0;
}
GB_EXPORT int gb_inkling2_dspark_block_attn_split(const void* q, const void* k_block, const void* v_block, const void* k_cache,
                                                  const void* v_cache, const void* block_table, void* out, void* part, int part_cap,
                                                  int slot, int ctx_len, int block_rows, int heads, int kv_heads, int window,
                                                  int swa_ring, int max_pages, int n_slots, void* stream) {
    if (block_rows < 0 || block_rows > 8 || ctx_len < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || window < 0 ||
        swa_ring < 0 || max_pages <= 0 || n_slots < 0 || part_cap <= 0)
        return ERR_INVALID;
    if (block_rows == 0) return 0;
    if (q == nullptr || k_block == nullptr || v_block == nullptr || out == nullptr || part == nullptr) return ERR_INVALID;
    const int G = heads / kv_heads;
    if (G < 1 || G > 4) return ERR_INVALID;
    const bool has_ctx = ctx_len > 0 && slot >= 0 && slot < n_slots;
    if (has_ctx && (k_cache == nullptr || v_cache == nullptr || block_table == nullptr)) return ERR_INVALID;
    const int lo0 = (window > 0 && ctx_len >= window) ? (ctx_len - window + 1) : 0;
    const int n_split = has_ctx ? (ctx_len - lo0 + DSA_SPLIT - 1) / DSA_SPLIT : 0;
    if (n_split > part_cap || n_split > 65535) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    if (n_split > 0) {
        const dim3 grid((unsigned)n_split, (unsigned)kv_heads);
#define DSA_LAUNCH(GG)                                                                                                          \
    if (g_dsa_form == 2)                                                                                                        \
        dspark_attn_split2_k<GG><<<grid, 256, 0, st>>>((const u16*)q, (const u16*)k_cache, (const u16*)v_cache,                   \
                                                       (const int*)block_table, (float*)part, part_cap, slot, ctx_len, lo0,       \
                                                       block_rows, heads, kv_heads, window, swa_ring, max_pages);                 \
    else                                                                                                                        \
        dspark_attn_split_k<GG><<<grid, 256, 0, st>>>((const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const int*)block_table, \
                                                  (float*)part, part_cap, slot, ctx_len, lo0, block_rows, heads, kv_heads, window,  \
                                                  swa_ring, max_pages)
        switch (G) {
            case 1: DSA_LAUNCH(1); break;
            case 2: DSA_LAUNCH(2); break;
            case 3: DSA_LAUNCH(3); break;
            default: DSA_LAUNCH(4); break;
        }
#undef DSA_LAUNCH
        const int e = GB_CHECK_LAUNCH();
        if (e != 0) return e;
    }
    dspark_attn_reduce_k<<<dim3((unsigned)heads, (unsigned)block_rows), 32, 0, st>>>(
        (const u16*)q, (const u16*)k_block, (const u16*)v_block, (const float*)part, (u16*)out, part_cap, n_split, block_rows, heads,
        kv_heads, window);
    return GB_CHECK_LAUNCH();
}

// MTP RNN input pack for one row: z_out bf16 [2 * rank + 2 * hidden_size] = [state | markov_w1[prev_tok[0]] | hidden | f_tap].
GB_EXPORT int gb_inkling2_mtp_rnn_pack_z(const void* state, const void* prev_tok, const void* markov_w1, const void* hidden,
                                         const void* f_tap, void* z_out, int vocab, int rank, int hidden_size, void* stream) {
    if (vocab <= 0 || rank <= 0 || hidden_size <= 0) return ERR_INVALID;
    if ((long long)2 * rank + 2 * hidden_size > (1LL << 24)) return ERR_INVALID;
    if (state == nullptr || prev_tok == nullptr || markov_w1 == nullptr || hidden == nullptr || f_tap == nullptr || z_out == nullptr)
        return ERR_INVALID;
    const int total = 2 * rank + 2 * hidden_size;
    mtp_rnn_pack_z_k<<<blocks_for(total, 256), 256, 0, gb_stream(stream)>>>((const u16*)state, (const int*)prev_tok, (const u16*)markov_w1,
                                                                            (const u16*)hidden, (const u16*)f_tap, (u16*)z_out, vocab,
                                                                            rank, hidden_size);
    return GB_CHECK_LAUNCH();
}

// MTP RNN gates for one row: proj bf16 [3 * rank]; state bf16 [rank]; state_next, latent bf16 [rank] (may not alias the inputs).
GB_EXPORT int gb_inkling2_mtp_rnn_gates(const void* proj, const void* state, void* state_next, void* latent, int rank, void* stream) {
    if (rank <= 0 || rank > (1 << 24)) return ERR_INVALID;
    if (proj == nullptr || state == nullptr || state_next == nullptr || latent == nullptr) return ERR_INVALID;
    mtp_rnn_gates_k<<<blocks_for(rank, 256), 256, 0, gb_stream(stream)>>>((const u16*)proj, (const u16*)state, (u16*)state_next,
                                                                          (u16*)latent, rank);
    return GB_CHECK_LAUNCH();
}

// base f32 [ld] (one row of the round's base logits), fold bf16 [rank, ld], fold_b f32 [ld], latent bf16 [rank] -> out f32 [ld].
GB_EXPORT int gb_inkling2_dspark_markov_logits(const void* base, const void* fold, const void* fold_b, const void* latent, int rank, long long ld,
                                               int valid, float softcap, void* out, void* stream) {
    if (rank < 1 || rank > 4096 || valid < 1 || ld < valid) return ERR_INVALID;
    if (!base || !fold || !fold_b || !latent || !out) return ERR_INVALID;
    const int nt = 256;
    dspark_markov_logits_k<<<(unsigned)((ld + nt - 1) / nt), nt, rank * sizeof(float), gb_stream(stream)>>>(
        (const float*)base, (const u16*)fold, (const float*)fold_b, (const u16*)latent, rank, ld, valid, softcap, (float*)out);
    return GB_CHECK_LAUNCH();
}

// One DSpark draft step's pick (see dspark_markov_pick_k): cand_ids i32 / cand_vals f32 [k] (k in 1..=64), fold f32 [rank, ld], fold_b f32 [ld],
// latent bf16 [rank]; `params` is a DraftKeyed record by value (48 bytes; keyed 0 = argmax). Writes the pick to dst_prev[0] and dst_arr[step].
GB_EXPORT int gb_inkling2_dspark_markov_pick(const void* cand_ids, const void* cand_vals, int k, const void* fold, const void* fold_b, long long ld,
                                             const void* latent, int rank, int valid, float softcap, const void* params, int step, void* dst_prev,
                                             void* dst_arr, void* stream) {
    if (k < 1 || k > 64 || ld < valid || valid < 1 || step < 0) return ERR_INVALID;
    if (fold != nullptr && (rank < 1 || !fold_b || !latent)) return ERR_INVALID;  // fold null: the candidates are already corrected
    if (!cand_ids || !cand_vals || !params || !dst_prev || !dst_arr) return ERR_INVALID;
    const DraftKeyed p = *(const DraftKeyed*)params;
    dspark_markov_pick_k<<<1, 64, 0, gb_stream(stream)>>>((const int*)cand_ids, (const float*)cand_vals, k, (const float*)fold,
                                                          (const float*)fold_b, ld, (const u16*)latent, rank, valid, softcap, p, step,
                                                          (int*)dst_prev, (int*)dst_arr);
    return GB_CHECK_LAUNCH();
}

// dst_prev[0] = dst_arr[arr_index] = max(src_first[0], 0) (i32). One thread; no host sync.
GB_EXPORT int gb_inkling2_copy_i32_to_slot(const void* src_first, void* dst_prev, void* dst_arr, int arr_index, void* stream) {
    if (arr_index < 0) return ERR_INVALID;
    if (src_first == nullptr || dst_prev == nullptr || dst_arr == nullptr) return ERR_INVALID;
    copy_i32_to_slot_k<<<1, 1, 0, gb_stream(stream)>>>((const int*)src_first, (int*)dst_prev, (int*)dst_arr, arr_index);
    return GB_CHECK_LAUNCH();
}
