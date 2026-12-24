// DFlash2 draft kernels: grouped dynamic convolution, context K/V write (k_norm + rope into a ring), draft attention
// (split-key, deterministic) and the candidate-selector chain walk.
//
// Conventions (docs/QWEN38_SPEC.md section 8): activations bf16, fp32 accumulation, one rounding to bf16 per op
// boundary, no atomics, fixed reduction orders, no cudaMalloc and no host sync in any launcher.
//
// Derived from (MIT): ExLlamaV3 fork r0b0tlab/exllamav3 @44636f0 exllamav3_ext/dflash2.cu (dynconv recurrence,
// selector-walk reduction structure) and exllamav3/architecture/dflash.py (ctx K/V recipe). See THIRD_PARTY_NOTICES.md.
#include "common.cuh"
#include "keyed.cuh"
#include "exl3_linear_decode.cuh"  // gbx::mma16816 / gbx::fwht128 / gbx::HAD_SCALE: EXL3's exact rotate-in arithmetic
#include <math.h>

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16_rn(v); }
// glue.cu's silu and its bf16 round-to-precision helper, so the fused SwiGLU is the same bits as `glue::swiglu`.
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float rbf(float f) { return __uint_as_float((uint32_t)(__bfloat16_as_ushort(__float2bfloat16_rn(f))) << 16); }
// bf16 pair packed in a 32-bit word: low half is the lower address
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// ---------------------------------------------------------------------------------------------------------------
// 1. Grouped dynamic conv (two taps), one row block = `rows` consecutive rows of one sequence.
//    out[t,c] = bf16( [resid[t,c] +] sum_{tap<2} (base[which,tap,c] + dyn[t,which,tap,c/G]) * u[t-tap,c] )
//    dyn row layout [which(2)][tap(2)][group(hidden/G)]. u[t<0] = 0 inside a block (never crosses blocks).
// ---------------------------------------------------------------------------------------------------------------
// 64 threads a block (2 warps): at hidden 2048 the single-stream draft's 16 rows launch 4 blocks a row (64 blocks) instead
// of 2 (32 blocks), so every SM of the 48-SM part gets a block instead of a third of them idling; each thread still owns
// the same 8 channels with the same arithmetic (row/channel invariant).
constexpr int DC_THREADS = 64;
constexpr int DC_VEC = 8;  // channels per thread (one 16-byte load of bf16)

__global__ void __launch_bounds__(DC_THREADS)
    dynconv_kernel(const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dyn, const __half* __restrict__ base,
                   const __nv_bfloat16* resid, __nv_bfloat16* out, int which, int rows, int hidden, int group) {
    const int c0 = (blockIdx.x * DC_THREADS + threadIdx.x) * DC_VEC;
    if (c0 >= hidden) return;
    const int row = blockIdx.y;
    const int t = row % rows;
    const int groups = hidden / group;
    const int g = c0 / group;  // group is a multiple of 8, so the 8 channels share one group
    const __nv_bfloat16* d = dyn + (size_t)row * 4 * groups + (size_t)which * 2 * groups;
    const float dy0 = bf2f(d[g]);
    const float dy1 = bf2f(d[groups + g]);

    const uint4 b0 = *reinterpret_cast<const uint4*>(base + ((size_t)which * 2 + 0) * hidden + c0);
    const uint4 b1 = *reinterpret_cast<const uint4*>(base + ((size_t)which * 2 + 1) * hidden + c0);
    const uint4 x0 = *reinterpret_cast<const uint4*>(u + (size_t)row * hidden + c0);
    uint4 x1 = make_uint4(0, 0, 0, 0);
    if (t >= 1) x1 = *reinterpret_cast<const uint4*>(u + (size_t)(row - 1) * hidden + c0);

    const __half2* b0h = reinterpret_cast<const __half2*>(&b0);
    const __half2* b1h = reinterpret_cast<const __half2*>(&b1);
    const uint32_t* x0w = reinterpret_cast<const uint32_t*>(&x0);
    const uint32_t* x1w = reinterpret_cast<const uint32_t*>(&x1);
    float r[DC_VEC];
#pragma unroll
    for (int i = 0; i < DC_VEC / 2; ++i) {
        const float2 bw0 = __half22float2(b0h[i]);
        const float2 bw1 = __half22float2(b1h[i]);
        const float xa0 = bf_lo(x0w[i]), xb0 = bf_hi(x0w[i]);
        const float xa1 = bf_lo(x1w[i]), xb1 = bf_hi(x1w[i]);
        // tap 0 then tap 1, each (base + dyn) formed in fp32, fused multiply-adds in a fixed order
        float acc_a = __fmaf_rn(bw0.x + dy0, xa0, 0.0f);
        float acc_b = __fmaf_rn(bw0.y + dy0, xb0, 0.0f);
        if (t >= 1) {
            acc_a = __fmaf_rn(bw1.x + dy1, xa1, acc_a);
            acc_b = __fmaf_rn(bw1.y + dy1, xb1, acc_b);
        }
        r[2 * i] = acc_a;
        r[2 * i + 1] = acc_b;
    }
    if (resid) {
        const uint4 rv = *reinterpret_cast<const uint4*>(resid + (size_t)row * hidden + c0);
        const uint32_t* rw = reinterpret_cast<const uint32_t*>(&rv);
#pragma unroll
        for (int i = 0; i < DC_VEC / 2; ++i) {
            r[2 * i] = bf_lo(rw[i]) + r[2 * i];
            r[2 * i + 1] = bf_hi(rw[i]) + r[2 * i + 1];
        }
    }
    uint4 o;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < DC_VEC / 2; ++i) oh[i] = __floats2bfloat162_rn(r[2 * i], r[2 * i + 1]);
    *reinterpret_cast<uint4*>(out + (size_t)row * hidden + c0) = o;
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Context K/V write. One block per context row, one warp per kv head.
//    k = rope(rmsnorm_plain(kproj_head) * gamma, pos)   (one rounding, at the store),  v = vproj copied.
//    `neox` 1: rotate-half pairs (d, d + 64) (every DFlash2 draft but LFM3's); 0: GPT-J interleaved pairs (2i, 2i + 1)
//    (LiquidAI/LFM3-*-DFlash2, rope_is_neox_style false). Both use inv_freq[i] = theta^(-2i/128).
//    Cache layout: [slots, cap, kv_heads, 128] bf16 for K and for V; position pos lives at ring index pos % cap.
// ---------------------------------------------------------------------------------------------------------------
constexpr int HD = 128;

__global__ void __launch_bounds__(32 * 8)
    ctx_kv_kernel(const __nv_bfloat16* __restrict__ kproj, const __nv_bfloat16* __restrict__ vproj, const float* __restrict__ gamma,
                  const int* __restrict__ positions, const int* __restrict__ slots, __nv_bfloat16* kc, __nv_bfloat16* vc, int cap,
                  int kv_heads, float eps, double theta, int neox) {
    __shared__ float s_cos[HD / 2], s_sin[HD / 2];
    const int row = blockIdx.x;
    const int pos = positions[row];
    const int slot = slots[row];
    for (int i = threadIdx.x; i < HD / 2; i += blockDim.x) {
        // angle in double: pos * theta^(-2i/128) reaches ~1e5 rad, fp32 would lose ~1e-2 rad
        const double inv_freq = pow(theta, -(double)i / (double)(HD / 2));
        double sn, cs;
        sincos((double)pos * inv_freq, &sn, &cs);
        s_cos[i] = (float)cs;
        s_sin[i] = (float)sn;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t ring = (size_t)slot * cap + (size_t)(pos % cap);
    for (int h = warp; h < kv_heads; h += 8) {
        const size_t src = ((size_t)row * kv_heads + h) * HD;
        const size_t dst = (ring * kv_heads + h) * HD;
        float x[4];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = bf2f(kproj[src + lane + 32 * j]);
            ss = __fmaf_rn(x[j], x[j], ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / HD) + eps);
        float y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) y[j] = x[j] * inv * gamma[lane + 32 * j];
        if (neox) {
            // rotate-half pairs (d, d+64): lane -> (j0, j2) uses freq `lane`; (j1, j3) uses freq `lane+32`
            const float c0 = s_cos[lane], n0 = s_sin[lane], c1 = s_cos[lane + 32], n1 = s_sin[lane + 32];
            kc[dst + lane] = f2bf(y[0] * c0 - y[2] * n0);
            kc[dst + lane + 64] = f2bf(y[2] * c0 + y[0] * n0);
            kc[dst + lane + 32] = f2bf(y[1] * c1 - y[3] * n1);
            kc[dst + lane + 96] = f2bf(y[3] * c1 + y[1] * n1);
        } else {
            // GPT-J interleaved pairs (2i, 2i+1): dim d's partner d^1 sits in lane^1 of the same warp, same j.
            // pair index p = (lane + 32*j) / 2 = (lane >> 1) + 16*j (32*j is even).
            const int even = (lane & 1) == 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = (lane >> 1) + 16 * j;
                const float c = s_cos[p], s = s_sin[p];
                const float yp = __shfl_xor_sync(0xffffffffu, y[j], 1);
                kc[dst + lane + 32 * j] = f2bf(even ? (y[j] * c - yp * s) : (y[j] * c + yp * s));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) vc[dst + lane + 32 * j] = vproj[src + lane + 32 * j];
    }
}

// 2b. Block Q/K prep for the draft round: q <- rope(rmsnorm_plain(q) * q_w), k <- rope(rmsnorm_plain(k) * k_w),
//     one block per row, one warp per head. Mirrors the shared `glue.cu` attn_prep_k at head_dim 128, rotary 128, no gate
//     (`rbf` rounding of the normed value, then one rounding at the store), plus the GPT-J interleaved pairing for
//     `neox == 0` (LFM3's drafter, rope_is_neox_style false). `neox == 1` is the rotate-half kernel's arithmetic.
__global__ void qk_prep_kernel(const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ k_in,
                               const int* __restrict__ positions, const float* __restrict__ q_w, const float* __restrict__ k_w,
                               __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, int n_q_heads,
                               int n_kv_heads, float eps, double theta, int neox) {
    __shared__ float s_cos[HD / 2], s_sin[HD / 2];
    const int row = blockIdx.x;
    if (threadIdx.x < HD / 2) {
        // the angle in double, exactly as ctx_kv_kernel rotates the context K rows: pos * theta^(-2i/128) reaches
        // ~1e5 rad at the draft's 32K-128K contexts, where fp32 would lose ~1e-2 rad between query and key
        const double inv_freq = pow(theta, -(double)(2 * threadIdx.x) / (double)HD);
        double sn, cs;
        sincos((double)positions[row] * inv_freq, &sn, &cs);
        s_cos[threadIdx.x] = (float)cs;
        s_sin[threadIdx.x] = (float)sn;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    // grid = (rows, ceil(total / nw)) so the blocks spread over the SMs instead of one per row on a quarter of them;
    // every (row, head) is still prepared by one warp with the same arithmetic (`h` selects only the head's data).
    const int total = n_q_heads + n_kv_heads;
    for (int h = blockIdx.y * nw + wid; h < total; h += nw * gridDim.y) {
        const bool isq = h < n_q_heads;
        const __nv_bfloat16* src = isq ? q_in + ((size_t)row * n_q_heads + h) * HD : k_in + ((size_t)row * n_kv_heads + (h - n_q_heads)) * HD;
        const float* w = isq ? q_w : k_w;
        __nv_bfloat16* dst = isq ? q_out + ((size_t)row * n_q_heads + h) * HD : k_out + ((size_t)row * n_kv_heads + (h - n_q_heads)) * HD;
        float x[4];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = bf2f(src[lane + 32 * j]);
            ss = ss + x[j] * x[j];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss = ss + __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = 1.0f / sqrtf(ss / (float)HD + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = bf2f(f2bf((x[j] * inv) * w[lane + 32 * j]));
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = x[j];
        if (neox) {
            // rotate-half pairs (d, d + 64) sit in the same lane (j and j + 2)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = lane + 32 * j;
                const float c = s_cos[d], s = s_sin[d];
                const float a = x[j], b = x[j + 2];
                o[j] = a * c - b * s;
                o[j + 2] = b * c + a * s;
            }
        } else {
            // GPT-J interleaved pairs (2i, 2i + 1): partner d ^ 1 is in lane ^ 1, same j
            const bool even = (lane & 1) == 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = (lane >> 1) + 16 * j;
                const float c = s_cos[p], s = s_sin[p];
                const float xp = __shfl_xor_sync(0xffffffffu, x[j], 1);
                o[j] = even ? (x[j] * c - xp * s) : (x[j] * c + xp * s);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = f2bf(o[j]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Draft attention. 4, 8 or 16 query rows per sequence (the draft block: REXL3_DRAFT_BLOCK, 8 the trained value), 32 q heads,
//    8 kv heads (group 4), head_dim 128; or 16 q heads over 2 kv heads (group 8: the Qwen4 draft), the same kernel built with
//    GQA = 8 for the 4- and 8-row blocks (rows 4 and 8; 16 is refused at group 8 since 128 queries a kv head is past the shared-memory
//    budget). A query's arithmetic does not
//    depend on the group: its scores, its running softmax and its P.V sums are its own, in the same order. Row t (query position P+t) sees ctx keys kpos in [max(0,P-window)... with
//    kpos >= P+t-window, kpos < P] and block keys 0..=t. Phase 1: one block per (key chunk, kv head, sequence) writes
//    (m, l, acc[128]) per (row, q head); chunk `nchunks` is the in-block chunk (causal, or bidirectional for a draft trained so), ONE 64-key tile whatever the
//    block: keys `block..63` of it are padding and never visible (vis = key <= i). Phase 2 merges chunks in index order.
//    m is kept in the log2 domain (scores pre-multiplied by scale * log2(e)).
//
//    The per-query reduction structure is the same at every block (8 lanes x 8 keys a query in the softmax, the P.V fmaf
//    order over the tile's keys; the queries past 32 run as further passes of the same shape). For a CAUSAL block a row's
//    visible keys (the context ring plus block rows 0..=t) do not change with the block, so rows 0..3 of a 4-block equal
//    rows 0..3 of an 8-block and rows 0..7 of an 16-block equal an 8-block bit for bit (attn_block4_rows_equal_block8_rows
//    and attn_block16_levels_1_to_7_equal_block8 pin it). A BIDIRECTIONAL block sees block rows 0..rows-1, so its rows attend
//    only keys 0..rows-1 and a 4-block is NOT the 8-block's rows 0..3 (attn_group4_block4_bidirectional_matches_the_reference).
// ---------------------------------------------------------------------------------------------------------------
constexpr int KT = 64;          // keys per chunk
constexpr int AT = 256;         // threads
constexpr int KSTRIDE_W = 65;   // K tile row stride in 32-bit words (odd: conflict free per-thread row reads)
constexpr int VSTRIDE_E = 136;  // V tile row stride in bf16 elements
constexpr int SSTRIDE = KT + 1;
constexpr int WS_STRIDE = 132;  // floats per (row, q head, chunk): m, l, pad, pad, acc[128]
constexpr float LOG2E = 1.4426950408889634f;

constexpr int TPB = 2;      // tiles (of KT keys) per block; the block keeps a running softmax across them
constexpr int QSUB = 32;    // queries the softmax and P.V passes handle at once (one pass at the trained block 8)

template <int GQA, int ROWS>
__global__ void __launch_bounds__(AT)
    attn_split_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ bk, const __nv_bfloat16* __restrict__ bv,
                      const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc, const int* __restrict__ slots,
                      const int* __restrict__ Pv, float* __restrict__ ws, int cap, int window, int nchunks, int n_kv_heads, int n_q_heads,
                      int causal) {
    constexpr int NQ = GQA * ROWS;  // queries per kv head
    extern __shared__ float smem_dyn[];  // Qs, Ss, s_alpha, s_m, s_l (dynamic: NQ=64 needs more than the static limit)
    float* Qs = smem_dyn;
    float* Ss = Qs + NQ * HD;
    float* s_alpha = Ss + NQ * SSTRIDE;
    float* s_m = s_alpha + NQ;
    float* s_l = s_m + NQ;
    __shared__ __align__(16) uint32_t tile[KT * KSTRIDE_W > KT * (VSTRIDE_E / 2) ? KT * KSTRIDE_W : KT * (VSTRIDE_E / 2)];

    const int c = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x;
    const int P = Pv[s];
    const bool is_blk = (c == nchunks);
    const int lo_min = max(0, P - window);
    const int kpos_chunk = lo_min + c * (KT * TPB);
    const size_t wrow_base = ((size_t)s * ROWS) * n_q_heads;  // (s*8 + t) * n_q_heads + head

    auto ws_ptr = [&](int qi, int chunk) -> float* {
        const int hq = qi / ROWS, t = qi % ROWS;
        return ws + ((wrow_base + (size_t)t * n_q_heads + h * GQA + hq) * (nchunks + 1) + chunk) * WS_STRIDE;
    };

    if (!is_blk && kpos_chunk >= P) {  // nothing to attend in this chunk
        if (tid < NQ) {
            float* w = ws_ptr(tid, c);
            w[0] = -INFINITY;
            w[1] = 0.f;
        }
        return;
    }

    // ---- Q (pre-scaled to the log2 domain) ----
    const float qscale = rsqrtf((float)HD) * LOG2E;
#pragma unroll 4
    for (int i = tid; i < NQ * HD; i += AT) {
        const int qi = i >> 7, d = i & (HD - 1);
        const int hq = qi / ROWS, t = qi % ROWS;
        Qs[i] = bf2f(q[(((size_t)s * ROWS + t) * n_q_heads + h * GQA + hq) * HD + d]) * qscale;
    }
    if (tid < NQ) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.f;
    }

    // PV accumulators: thread = (4 dims, 4 queries); NQ > QSUB (a 16-block) runs further passes of the same shape
    constexpr int NPASS = (NQ + QSUB - 1) / QSUB;
    const int dq = tid & 31, g8 = tid >> 5;
    float acc[NPASS][4][4];
#pragma unroll
    for (int p = 0; p < NPASS; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[p][i][j] = 0.f;

#pragma unroll
    for (int tl = 0; tl < TPB; ++tl) {
        if (is_blk && tl > 0) break;
        const int kpos0 = kpos_chunk + tl * KT;
        if (!is_blk && kpos0 >= P) break;  // uniform across the block

        // ---- K tile ----
        {
            const int seg = tid & 15, r0 = tid >> 4;  // 16 threads per key row, 16 rows per pass
#pragma unroll
            for (int pass = 0; pass < KT / 16; ++pass) {
                const int r = r0 + pass * 16;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (is_blk) {
                    if (r < ROWS) v = *reinterpret_cast<const uint4*>(bk + (((size_t)s * ROWS + r) * n_kv_heads + h) * HD + seg * 8);
                } else {
                    const int kp = kpos0 + r;
                    if (kp < P) {
                        const size_t ring = (size_t)slots[s] * cap + (size_t)(kp % cap);
                        v = *reinterpret_cast<const uint4*>(kc + (ring * n_kv_heads + h) * HD + seg * 8);
                    }
                }
                uint32_t* dst = tile + r * KSTRIDE_W + seg * 4;
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            }
        }
        __syncthreads();

        // ---- scores: thread = (key, q head); loops over the block's rows (4 q heads a pass: one pass at group 4, two at group 8) ----
#pragma unroll
        for (int hp = 0; hp < GQA / 4; ++hp) {
            const int key = tid & (KT - 1), hq = (tid >> 6) + 4 * hp;
            float sc[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) sc[i] = 0.f;
            const uint32_t* krow = tile + key * KSTRIDE_W;
#pragma unroll
            for (int dc = 0; dc < HD / 32; ++dc) {
                float kv[32];
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    const uint32_t word = krow[dc * 16 + w];
                    kv[2 * w] = bf_lo(word);
                    kv[2 * w + 1] = bf_hi(word);
                }
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    const float4* qp = reinterpret_cast<const float4*>(Qs + (hq * ROWS + i) * HD + dc * 32);
                    float a = sc[i];
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const float4 qv = qp[w];
                        a = __fmaf_rn(qv.x, kv[4 * w], a);
                        a = __fmaf_rn(qv.y, kv[4 * w + 1], a);
                        a = __fmaf_rn(qv.z, kv[4 * w + 2], a);
                        a = __fmaf_rn(qv.w, kv[4 * w + 3], a);
                    }
                    sc[i] = a;
                }
            }
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                bool vis;
                if (is_blk) {
                    // causal: block keys 0..=i; bidirectional: every real block row. Keys `block..63` of the tile are padding and
                    // never visible either way.
                    vis = causal ? (key <= i) : (key < ROWS);
                } else {
                    const int kp = kpos0 + key;
                    vis = (kp < P) && (kp + window >= P + i);
                }
                Ss[(hq * ROWS + i) * SSTRIDE + key] = vis ? sc[i] : -INFINITY;
            }
        }
        __syncthreads();

        // ---- V tile (overwrites the K tile) ----
        {
            const int seg = tid & 15, r0 = tid >> 4;
            __nv_bfloat16* vt = reinterpret_cast<__nv_bfloat16*>(tile);
#pragma unroll
            for (int pass = 0; pass < KT / 16; ++pass) {
                const int r = r0 + pass * 16;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (is_blk) {
                    if (r < ROWS) v = *reinterpret_cast<const uint4*>(bv + (((size_t)s * ROWS + r) * n_kv_heads + h) * HD + seg * 8);
                } else {
                    const int kp = kpos0 + r;
                    if (kp < P) {
                        const size_t ring = (size_t)slots[s] * cap + (size_t)(kp % cap);
                        v = *reinterpret_cast<const uint4*>(vc + (ring * n_kv_heads + h) * HD + seg * 8);
                    }
                }
                *reinterpret_cast<uint4*>(vt + r * VSTRIDE_E + seg * 8) = v;
            }
        }
        // ---- running softmax: 8 lanes per query, 8 keys each, butterfly reductions; QSUB queries a pass ----
        // (a query's 8 lanes always enter or skip together: NQ is a multiple of 4 and a warp covers 4 consecutive queries)
#pragma unroll
        for (int q0 = 0; q0 < NQ; q0 += QSUB) {
            const int qi = q0 + (tid >> 3), sub = tid & 7;
            if (qi >= NQ) break;
            float* srow = Ss + qi * SSTRIDE + sub * 8;
            float mt = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) mt = fmaxf(mt, srow[j]);
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, mt);
            const float alpha = (m_new == -INFINITY || m_old == -INFINITY) ? ((m_new == -INFINITY) ? 1.f : 0.f) : exp2f(m_old - m_new);
            float lt = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = (m_new == -INFINITY) ? 0.f : exp2f(srow[j] - m_new);
                srow[j] = p;
                lt += p;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
            __syncwarp();  // every lane of the query has read s_m before lane 0 updates it
            if (sub == 0) {
                s_alpha[qi] = alpha;
                s_l[qi] = s_l[qi] * alpha + lt;
                s_m[qi] = m_new;
            }
        }
        __syncthreads();

        // ---- P.V: QSUB queries a pass; the keys past a causal row's own carry p = 0 and change nothing ----
        {
            const __nv_bfloat16* vt = reinterpret_cast<const __nv_bfloat16*>(tile);
            const int nk = is_blk ? ROWS : KT;
#pragma unroll
            for (int q0 = 0; q0 < NQ; q0 += QSUB) {
                if (q0 + g8 * 4 >= NQ) break;  // whole 32-lane group past the queries of this pass
                const int p = q0 / QSUB;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = s_alpha[q0 + g8 * 4 + i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[p][i][j] *= a;
                }
                for (int k = 0; k < nk; ++k) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(vt + k * VSTRIDE_E + dq * 4);
                    const float v0 = bf_lo(raw.x), v1 = bf_hi(raw.x), v2 = bf_lo(raw.y), v3 = bf_hi(raw.y);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float p_s = Ss[(q0 + g8 * 4 + i) * SSTRIDE + k];
                        acc[p][i][0] = __fmaf_rn(p_s, v0, acc[p][i][0]);
                        acc[p][i][1] = __fmaf_rn(p_s, v1, acc[p][i][1]);
                        acc[p][i][2] = __fmaf_rn(p_s, v2, acc[p][i][2]);
                        acc[p][i][3] = __fmaf_rn(p_s, v3, acc[p][i][3]);
                    }
                }
            }
        }
        __syncthreads();  // tile and Ss are rewritten by the next tile
    }

    // ---- partial (m, l, acc) of this chunk ----
    if (tid < NQ) {
        float* w = ws_ptr(tid, c);
        w[0] = s_m[tid];
        w[1] = s_l[tid];
    }
#pragma unroll
    for (int q0 = 0; q0 < NQ; q0 += QSUB) {
        if (q0 + g8 * 4 >= NQ) break;
        const int p = q0 / QSUB;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* w = ws_ptr(q0 + g8 * 4 + i, c);
            *reinterpret_cast<float4*>(w + 4 + dq * 4) = make_float4(acc[p][i][0], acc[p][i][1], acc[p][i][2], acc[p][i][3]);
        }
    }
}

// The same arithmetic for a draft whose window spans many chunks (LFM3-*-DFlash2's full 32,768-token context: 256
// context chunks + the block chunk) on a 48-SM GB10, where attn_split_kernel's per-CTA footprint (NQ = 64 queries, a
// 50,176-byte dynamic shared-memory tile past the 48 KiB default) leaves one block an SM and a launch of one block per
// chunk spends almost all its time scheduling blocks a short context never reads. Two changes:
//   * the block's rows are split across NT = ROWS / ATTN_RT row tiles (ATTN_RT = 4, so a 16-row block runs four 4-row
//     tiles): a CTA holds only GQA * ATTN_RT queries, cutting its dynamic shared memory 4x (NQ = 64 -> 16 at group 4 x
//     16 rows: 50,176 B -> 12,544 B, so several CTAs fit an SM) and giving n_seq * kv_heads * NT independent CTAs per
//     active worker to fill the 48 SMs even when the context holds only a couple of chunks.
//   * ATTN_WORKERS workers per (kv head, sequence, row tile) walk the chunks `c = w, w + nw, ...` into the same
//     workspace slots, so every query's arithmetic (score FMA order, softmax, P.V fmaf order) is attn_split_kernel's
//     bit for bit and the merge is unchanged. The block chunk is the last worker's when that worker has no context
//     chunk (a short context) and worker 0's otherwise. `grid.x` is ATTN_WORKERS (>= 2), `grid.z` is `s * NT + tile`.
constexpr int ATTN_WORKERS = 16;
constexpr int ATTN_RT = 4;  // block rows per CTA in the wide-window kernel (every block is 4, 8 or 16 rows)

template <int GQA, int ROWS>
__global__ void __launch_bounds__(AT)
    attn_split_loop_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ bk,
                           const __nv_bfloat16* __restrict__ bv, const __nv_bfloat16* __restrict__ kc,
                           const __nv_bfloat16* __restrict__ vc, const int* __restrict__ slots, const int* __restrict__ Pv,
                           float* __restrict__ ws, int cap, int window, int nchunks, int n_kv_heads, int n_q_heads,
                           int causal) {
    constexpr int RT = ATTN_RT;       // block rows this CTA handles
    constexpr int NT = ROWS / RT;     // row tiles of the block
    constexpr int NQ = GQA * RT;      // queries per CTA per kv head
    extern __shared__ float smem_dyn[];
    float* Qs = smem_dyn;
    float* Ss = Qs + NQ * HD;
    float* s_alpha = Ss + NQ * SSTRIDE;
    float* s_m = s_alpha + NQ;
    float* s_l = s_m + NQ;
    __shared__ __align__(16) uint32_t tile[KT * KSTRIDE_W > KT * (VSTRIDE_E / 2) ? KT * KSTRIDE_W : KT * (VSTRIDE_E / 2)];

    const int widx = blockIdx.x, h = blockIdx.y;
    const int s = blockIdx.z / NT, rt = blockIdx.z - s * NT;  // sequence, row tile
    const int tid = threadIdx.x;
    const int nw = gridDim.x;
    const int P = Pv[s];
    const int lo_min = max(0, P - window);
    const int span = P - lo_min;
    int live = span > 0 ? (span + KT * TPB - 1) / (KT * TPB) : 0;
    if (live > nchunks) live = nchunks;
    // the block chunk's worker: the last one when that worker has no context chunk, else worker 0
    const int blk_worker = live < nw ? nw - 1 : 0;
    const bool has_ctx = widx < live;
    const bool has_blk = widx == blk_worker;
    if (!has_ctx && !has_blk) return;
    const int t0 = rt * RT;  // this tile's first block row
    const size_t wrow_base = ((size_t)s * ROWS) * n_q_heads;  // (s*ROWS + t) * n_q_heads + head

    auto ws_ptr = [&](int qi, int chunk) -> float* {
        const int hq = qi / RT, t = t0 + qi % RT;
        return ws + ((wrow_base + (size_t)t * n_q_heads + h * GQA + hq) * (nchunks + 1) + chunk) * WS_STRIDE;
    };

    // ---- Q (pre-scaled to the log2 domain), loaded once for every chunk this worker visits ----
    const float qscale = rsqrtf((float)HD) * LOG2E;
#pragma unroll 4
    for (int i = tid; i < NQ * HD; i += AT) {
        const int qi = i >> 7, d = i & (HD - 1);
        const int hq = qi / RT, t = t0 + qi % RT;
        Qs[i] = bf2f(q[(((size_t)s * ROWS + t) * n_q_heads + h * GQA + hq) * HD + d]) * qscale;
    }

    // PV accumulators: thread = (4 dims, 4 queries); NQ > QSUB (a 16-block) runs further passes of the same shape
    constexpr int NPASS = (NQ + QSUB - 1) / QSUB;
    const int dq = tid & 31, g8 = tid >> 5;
    for (int c = widx, blk_done = 0;;) {
        bool is_blk;
        int chunk;
        if (c < live) {
            is_blk = false;
            chunk = c;
            c += nw;
        } else if (!blk_done && has_blk) {
            is_blk = true;
            chunk = nchunks;
            blk_done = 1;
        } else {
            break;
        }
        if (tid < NQ) {
            s_m[tid] = -INFINITY;
            s_l[tid] = 0.f;
        }
        const int kpos_chunk = lo_min + chunk * (KT * TPB);
        float acc[NPASS][4][4];
#pragma unroll
        for (int p = 0; p < NPASS; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[p][i][j] = 0.f;

#pragma unroll
        for (int tl = 0; tl < TPB; ++tl) {
            if (is_blk && tl > 0) break;
            const int kpos0 = kpos_chunk + tl * KT;
            if (!is_blk && kpos0 >= P) break;  // uniform across the block

            // ---- K tile ----
            {
                const int seg = tid & 15, r0 = tid >> 4;  // 16 threads per key row, 16 rows per pass
    #pragma unroll
                for (int pass = 0; pass < KT / 16; ++pass) {
                    const int r = r0 + pass * 16;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (is_blk) {
                        if (r < ROWS) v = *reinterpret_cast<const uint4*>(bk + (((size_t)s * ROWS + r) * n_kv_heads + h) * HD + seg * 8);
                    } else {
                        const int kp = kpos0 + r;
                        if (kp < P) {
                            const size_t ring = (size_t)slots[s] * cap + (size_t)(kp % cap);
                            v = *reinterpret_cast<const uint4*>(kc + (ring * n_kv_heads + h) * HD + seg * 8);
                        }
                    }
                    uint32_t* dst = tile + r * KSTRIDE_W + seg * 4;
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                }
            }
            __syncthreads();

            // ---- scores: thread = (key, q head); loops over this tile's RT rows (4 q heads a pass: one pass at group 4, two at group 8) ----
    #pragma unroll
            for (int hp = 0; hp < GQA / 4; ++hp) {
                const int key = tid & (KT - 1), hq = (tid >> 6) + 4 * hp;
                float sc[RT];
    #pragma unroll
                for (int i = 0; i < RT; ++i) sc[i] = 0.f;
                const uint32_t* krow = tile + key * KSTRIDE_W;
    #pragma unroll
                for (int dc = 0; dc < HD / 32; ++dc) {
                    const uint32_t* kdc = krow + dc * 16;
    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t wa = kdc[2 * w], wb = kdc[2 * w + 1];
                        const float k0 = bf_lo(wa), k1 = bf_hi(wa), k2 = bf_lo(wb), k3 = bf_hi(wb);
    #pragma unroll
                        for (int i = 0; i < RT; ++i) {
                            const float4 qv = reinterpret_cast<const float4*>(Qs + (hq * RT + i) * HD + dc * 32)[w];
                            float a = sc[i];
                            a = __fmaf_rn(qv.x, k0, a);
                            a = __fmaf_rn(qv.y, k1, a);
                            a = __fmaf_rn(qv.z, k2, a);
                            a = __fmaf_rn(qv.w, k3, a);
                            sc[i] = a;
                        }
                    }
                }
    #pragma unroll
                for (int i = 0; i < RT; ++i) {
                    const int t = t0 + i;
                    bool vis;
                    if (is_blk) {
                        // causal: block keys 0..=t; bidirectional: every real block row. Keys `block..63` of the tile are padding and
                        // never visible either way.
                        vis = causal ? (key <= t) : (key < ROWS);
                    } else {
                        const int kp = kpos0 + key;
                        vis = (kp < P) && (kp + window >= P + t);
                    }
                    Ss[(hq * RT + i) * SSTRIDE + key] = vis ? sc[i] : -INFINITY;
                }
            }
            __syncthreads();

            // ---- V tile (overwrites the K tile) ----
            {
                const int seg = tid & 15, r0 = tid >> 4;
                __nv_bfloat16* vt = reinterpret_cast<__nv_bfloat16*>(tile);
    #pragma unroll
                for (int pass = 0; pass < KT / 16; ++pass) {
                    const int r = r0 + pass * 16;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (is_blk) {
                        if (r < ROWS) v = *reinterpret_cast<const uint4*>(bv + (((size_t)s * ROWS + r) * n_kv_heads + h) * HD + seg * 8);
                    } else {
                        const int kp = kpos0 + r;
                        if (kp < P) {
                            const size_t ring = (size_t)slots[s] * cap + (size_t)(kp % cap);
                            v = *reinterpret_cast<const uint4*>(vc + (ring * n_kv_heads + h) * HD + seg * 8);
                        }
                    }
                    *reinterpret_cast<uint4*>(vt + r * VSTRIDE_E + seg * 8) = v;
                }
            }
            // ---- running softmax: 8 lanes per query, 8 keys each, butterfly reductions; QSUB queries a pass ----
            // (a query's 8 lanes always enter or skip together: NQ is a multiple of 4 and a warp covers 4 consecutive queries)
    #pragma unroll
            for (int q0 = 0; q0 < NQ; q0 += QSUB) {
                const int qi = q0 + (tid >> 3), sub = tid & 7;
                if (qi >= NQ) break;
                float* srow = Ss + qi * SSTRIDE + sub * 8;
                float mt = -INFINITY;
    #pragma unroll
                for (int j = 0; j < 8; ++j) mt = fmaxf(mt, srow[j]);
    #pragma unroll
                for (int o = 1; o < 8; o <<= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
                const float m_old = s_m[qi];
                const float m_new = fmaxf(m_old, mt);
                const float alpha = (m_new == -INFINITY || m_old == -INFINITY) ? ((m_new == -INFINITY) ? 1.f : 0.f) : exp2f(m_old - m_new);
                float lt = 0.f;
    #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float p = (m_new == -INFINITY) ? 0.f : exp2f(srow[j] - m_new);
                    srow[j] = p;
                    lt += p;
                }
    #pragma unroll
                for (int o = 1; o < 8; o <<= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
                __syncwarp();  // every lane of the query has read s_m before lane 0 updates it
                if (sub == 0) {
                    s_alpha[qi] = alpha;
                    s_l[qi] = s_l[qi] * alpha + lt;
                    s_m[qi] = m_new;
                }
            }
            __syncthreads();

            // ---- P.V: QSUB queries a pass; the keys past a causal row's own carry p = 0 and change nothing ----
            {
                const __nv_bfloat16* vt = reinterpret_cast<const __nv_bfloat16*>(tile);
                const int nk = is_blk ? ROWS : KT;
    #pragma unroll
                for (int q0 = 0; q0 < NQ; q0 += QSUB) {
                    if (q0 + g8 * 4 >= NQ) break;  // whole 32-lane group past the queries of this pass
                    const int p = q0 / QSUB;
    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float a = s_alpha[q0 + g8 * 4 + i];
    #pragma unroll
                        for (int j = 0; j < 4; ++j) acc[p][i][j] *= a;
                    }
                    for (int k = 0; k < nk; ++k) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(vt + k * VSTRIDE_E + dq * 4);
                        const float v0 = bf_lo(raw.x), v1 = bf_hi(raw.x), v2 = bf_lo(raw.y), v3 = bf_hi(raw.y);
    #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float p_s = Ss[(q0 + g8 * 4 + i) * SSTRIDE + k];
                            acc[p][i][0] = __fmaf_rn(p_s, v0, acc[p][i][0]);
                            acc[p][i][1] = __fmaf_rn(p_s, v1, acc[p][i][1]);
                            acc[p][i][2] = __fmaf_rn(p_s, v2, acc[p][i][2]);
                            acc[p][i][3] = __fmaf_rn(p_s, v3, acc[p][i][3]);
                        }
                    }
                }
            }
            __syncthreads();  // tile and Ss are rewritten by the next tile
        }

        // ---- partial (m, l, acc) of this chunk ----
        if (tid < NQ) {
            float* w = ws_ptr(tid, chunk);
            w[0] = s_m[tid];
            w[1] = s_l[tid];
        }
#pragma unroll
        for (int q0 = 0; q0 < NQ; q0 += QSUB) {
            if (q0 + g8 * 4 >= NQ) break;
            const int p = q0 / QSUB;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* w = ws_ptr(q0 + g8 * 4 + i, chunk);
                *reinterpret_cast<float4*>(w + 4 + dq * 4) = make_float4(acc[p][i][0], acc[p][i][1], acc[p][i][2], acc[p][i][3]);
            }
        }
        __syncthreads();
        if (is_blk) break;
    }
}

// grid (rows * n_q_heads, n_seq), 128 threads (one per dim); `rows` matches the split kernel's block
// The split kernel leaves every context chunk whose first key is past P empty (w[0] = -inf). A chunk is empty iff its
// index is at least ceil(min(P, window) / (KT * TPB)), so the merge only walks the live context chunks and the block
// chunk: the same set of non-empty chunks as before, in the same ascending order (the -inf chunks were skipped there too).
__global__ void __launch_bounds__(HD)
    attn_merge_kernel(const float* __restrict__ ws, __nv_bfloat16* out, const int* __restrict__ Pv, int nsplit, int window,
                      int n_q_heads, int rows) {
    const int rh = blockIdx.x;  // t * n_q_heads + head
    const int s = blockIdx.y;
    const int d = threadIdx.x;
    const float* base = ws + ((size_t)s * rows * n_q_heads + rh) * nsplit * WS_STRIDE;
    const int nchunks = nsplit - 1;
    const int P = Pv[s];
    const int span = P - max(0, P - window);
    int live = span > 0 ? (span + KT * TPB - 1) / (KT * TPB) : 0;
    if (live > nchunks) live = nchunks;
    float M = -INFINITY;
    for (int c = 0; c < live; ++c) M = fmaxf(M, base[(size_t)c * WS_STRIDE]);
    M = fmaxf(M, base[(size_t)nchunks * WS_STRIDE]);
    float L = 0.f, O = 0.f;
    auto merge_chunk = [&](int c) {
        const float* w = base + (size_t)c * WS_STRIDE;
        const float mc = w[0];
        if (mc == -INFINITY) return;  // empty chunk: its accumulator was never written
        const float f = exp2f(mc - M);
        L = __fmaf_rn(w[1], f, L);
        O = __fmaf_rn(w[4 + d], f, O);
    };
    for (int c = 0; c < live; ++c) merge_chunk(c);
    merge_chunk(nchunks);
    out[((size_t)s * rows * n_q_heads + rh) * HD + d] = f2bf(O / L);
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Selector chain walk, one block per sequence. score[c] = unary[c] + sum_r (A[pred,r]*gate[t,r]) * B[cand[c],r].
// ---------------------------------------------------------------------------------------------------------------
constexpr int WT = 256;

__device__ __forceinline__ float gate_at(const void* g, bool f32, size_t i) {
    return f32 ? reinterpret_cast<const float*>(g)[i] : bf2f(reinterpret_cast<const __nv_bfloat16*>(g)[i]);
}

using gb_keyed::keyed_choose;  // csrc/keyed.cuh: the target sampler's keyed draw, shared with the GLM NextN head

struct WalkSampling {
    unsigned long long seed;
    unsigned long long first_position;  // absolute position of draft row 0 (the token the target samples after the anchor)
    double temperature, top_p, min_p;
    int keyed;  // 0: argmax of the selector score (the temperature-0 path)
};

__global__ void __launch_bounds__(WT)
    walk_kernel(const int* __restrict__ anchor, const int* __restrict__ ids, const float* __restrict__ vals, const void* gate, int gate_f32,
                const __half* __restrict__ pred_cb, const __half* __restrict__ succ_cb, int* __restrict__ out, float* conf, int rows, int k,
                int rank, const WalkSampling* __restrict__ ws, const int* __restrict__ row_off, float* margin, float cap) {
    extern __shared__ float smem[];
    float* a_g = smem;          // [rank]
    float* scores = smem + rank;  // [k]
    __shared__ int s_pred;
    const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    // uniform blocks of `rows` rows each, or (row_off != nullptr) sequence b owns rows row_off[b] .. row_off[b + 1] of a packed array
    const int base = row_off ? row_off[b] : b * rows;
    const int nrows = row_off ? row_off[b + 1] - base : rows;
    if (t == 0) s_pred = anchor[b];
    __syncthreads();
    for (int i = 0; i < nrows; ++i) {
        const __half* a_row = pred_cb + (size_t)s_pred * rank;
        for (int r = t; r < rank; r += WT) a_g[r] = __half2float(a_row[r]) * gate_at(gate, gate_f32 != 0, ((size_t)(base + i)) * rank + r);
        __syncthreads();
        const int* c_row = ids + ((size_t)(base + i)) * k;
        const float* u_row = vals + ((size_t)(base + i)) * k;
        for (int c = warp; c < k; c += WT / 32) {
            const __half* b_row = succ_cb + (size_t)c_row[c] * rank;
            float dot = 0.f;
            for (int r = lane; r < rank; r += 32) dot = __fmaf_rn(a_g[r], __half2float(b_row[r]), dot);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) {
                // cap > 0: the selector's score softcapped after the correction (`cap * tanh(s / cap)`, Inkling-2-Mini's draft);
                // cap == 0 is the plain sum, as every other draft has always run it
                const float s = u_row[c] + dot;
                scores[c] = cap > 0.f ? cap * tanhf(s / cap) : s;
            }
        }
        __syncthreads();
        if (t == 0) {
            int best = 0;
            float bs = scores[0], mg = 30.f;
            if (ws != nullptr && ws[b].keyed) {
                best = keyed_choose(scores, c_row, k, ws[b].seed, ws[b].temperature, ws[b].top_p, ws[b].min_p, ws[b].first_position + i,
                                    margin ? &mg : nullptr);
                bs = scores[best];
            } else {
                for (int c = 1; c < k; ++c)
                    if (scores[c] > bs) {
                        bs = scores[c];
                        best = c;
                    }
                if (margin) {  // the gap to the runner-up (0 when two candidates tie for the lead)
                    float second = -INFINITY;
                    for (int c = 0; c < k; ++c)
                        if (c != best && scores[c] > second) second = scores[c];
                    mg = k > 1 ? fminf(bs - second, 30.f) : 30.f;
                }
            }
            s_pred = c_row[best];
            out[(size_t)(base + i)] = s_pred;
            if (conf) conf[(size_t)(base + i)] = bs;
            if (margin) margin[(size_t)(base + i)] = mg;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4b. Small tensor-core linear of the draft's conv projections and selector hidden projection:
//    y [m, n] = bf16(x [m, k] @ w [n, k]^T), x bf16, w the fp16 matrix the draft loads (its pack's bf16 weight narrowed
//    losslessly at load; the selector's and both conv pairs' kernel_projection / hidden_projection), 1 <= m <= 16,
//    k % 64 == 0, n % 32 == 0. Ten kernel_projection calls + one hidden_projection call read 21 MB of weights a round:
//    one CTA per 8 output columns, 4 warps split K (k / 4 each, a multiple of 16), each warp accumulates a 16 x 8 fp32
//    tile with m16n8k16 tensor-core MMAs from 32-byte-coalesced weight sectors (one read of the weights, not the
//    register-block FMA kernel's two), and the four partial tiles are summed in warp order in shared memory. A row's
//    output depends on its own data and k alone.
// ---------------------------------------------------------------------------------------------------------------
constexpr int SLM_WARPS = 4;
constexpr int SLM_NT = SLM_WARPS * 32;
constexpr int SLM_N = 8;

// Two bf16 packed in a 32-bit word (low half first) as an fp16 pair: exact for the normal range (fp16 has three more
// mantissa bits than bf16), which is what the fp16 weights and bf16 activations of this draft live in.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t w) {
    const __half2 h = __floats2half2_rn(bf_lo(w), bf_hi(w));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(SLM_NT) dflash_small_linear_mma_kernel(const uint16_t* __restrict__ x,
                                                                        const __half* __restrict__ w,
                                                                        uint16_t* __restrict__ y, int m, int k, int n) {
    __shared__ float sm[SLM_WARPS][16 * SLM_N];
    const int col0 = blockIdx.x * SLM_N;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int kseg = k / SLM_WARPS;  // k % 64 == 0: a multiple of 16, so every warp's K slice is whole MMA steps
    const int k0 = wid * kseg, k1 = k0 + kseg;
    const size_t wrow = (size_t)(col0 + g) * k;  // this lane's B row (output column col0 + g)
    const int r0 = g, r1 = g + 8;                // this lane's A rows
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kk = k0; kk < k1; kk += 16) {
        uint32_t a[4];
        const int c0 = kk + 2 * t, c1 = c0 + 8;
        a[0] = (r0 < m) ? bf16x2_to_f16x2(__ldg(reinterpret_cast<const uint32_t*>(x + (size_t)r0 * k + c0))) : 0u;
        a[1] = (r1 < m) ? bf16x2_to_f16x2(__ldg(reinterpret_cast<const uint32_t*>(x + (size_t)r1 * k + c0))) : 0u;
        a[2] = (r0 < m) ? bf16x2_to_f16x2(__ldg(reinterpret_cast<const uint32_t*>(x + (size_t)r0 * k + c1))) : 0u;
        a[3] = (r1 < m) ? bf16x2_to_f16x2(__ldg(reinterpret_cast<const uint32_t*>(x + (size_t)r1 * k + c1))) : 0u;
        const uint32_t b[2] = {
            __ldg(reinterpret_cast<const uint32_t*>(w + wrow + kk + 2 * t)),
            __ldg(reinterpret_cast<const uint32_t*>(w + wrow + kk + 2 * t + 8)),
        };
        gbx::mma16816(acc, a, b);
    }
    // Lane (g, t) holds rows g and g + 8, columns 2t and 2t + 1 of the 16 x 8 tile.
    const int c = 2 * t;
    sm[wid][r0 * SLM_N + c] = acc[0];
    sm[wid][r0 * SLM_N + c + 1] = acc[1];
    sm[wid][r1 * SLM_N + c] = acc[2];
    sm[wid][r1 * SLM_N + c + 1] = acc[3];
    __syncthreads();
    // 128 threads, one output element each: warp 0..3 summed in order.
    const int row = tid >> 3, col = tid & 7;
    if (row < m) {
        const int o = row * SLM_N + col;
        float s = sm[0][o];
        s += sm[1][o];
        s += sm[2][o];
        s += sm[3][o];
        y[(size_t)row * n + col0 + col] = (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(s));
    }
}

// 4c. Vectorized fp32 small linear for the LFM3 draft's k = 2048 projections (the two kernel_projection pairs and
//     the selector hidden projection): y [m, n] = bf16(x [m, k] @ w [n, k]^T), x bf16 [m, k], w fp16 [n, k],
//     1 <= m <= 16, k == 2048, n % 64 == 0. One CTA per 8 output columns (n / 8 CTAs: 64 at n = 512, 32 at n = 256)
//     and 128 threads, 16 threads a column. Each thread holds its column's share of the weights in registers as 16
//     coalesced uint4 sectors (two per warp-pair of small_linear_cols_k's 256-thread layout) so the weights are read
//     once a launch, and streams each input row's uint4 tile from L1/L2. The arithmetic is small_linear_cols_k's bit
//     for bit: an in-order fp32 fmaf chain per eight-wide vector, its xor-16 lane pair as the first tree step, the
//     xor-8/4/2/1 butterfly across the 16 threads of the column (same association) and the eight warp partials summed
//     in warp order 0..7 — so every output bit matches glue.cu's rows kernel (zero acceptance drift) while the weight
//     read is not repeated across row slices (n / 8 CTAs fill the 48 SMs at full bandwidth).
constexpr int SLV_NT = 128;  // 8 columns x 16 threads
constexpr int SLV_COLS = 8;
constexpr int SLV_K = 2048;
constexpr int SLV_WP = 8;    // cols_k's 8 warps of 32 lanes: thread t pairs lanes t and t + 16 of each warp

__device__ __forceinline__ float slv_chain8(const uint4& xu, const uint4& wu) {
    float xf[8];
    xf[0] = bf_lo(xu.x);
    xf[1] = bf_hi(xu.x);
    xf[2] = bf_lo(xu.y);
    xf[3] = bf_hi(xu.y);
    xf[4] = bf_lo(xu.z);
    xf[5] = bf_hi(xu.z);
    xf[6] = bf_lo(xu.w);
    xf[7] = bf_hi(xu.w);
    const __half2* h2 = reinterpret_cast<const __half2*>(&wu);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        acc = __fmaf_rn(xf[2 * i], f.x, acc);
        acc = __fmaf_rn(xf[2 * i + 1], f.y, acc);
    }
    return acc;
}

__global__ void __launch_bounds__(SLV_NT)
    dflash_small_linear_vec_kernel(const uint16_t* __restrict__ x, const __half* __restrict__ w, uint16_t* __restrict__ y,
                                   int m, int n) {
    const int tid = threadIdx.x;
    const int col = blockIdx.x * SLV_COLS + (tid >> 4);
    const int t = tid & 15;  // lane in the column's 16-thread group (the half-warp)
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t)col * SLV_K);
    uint4 wlo[SLV_WP], whi[SLV_WP];
#pragma unroll
    for (int q = 0; q < SLV_WP; ++q) {
        // cols_k's warp q is vectors 32q .. 32q + 31; its first butterfly step (xor 16) pairs lanes t and t + 16
        wlo[q] = __ldg(wrow + 32 * q + t);
        whi[q] = __ldg(wrow + 32 * q + t + 16);
    }
    for (int r = 0; r < m; ++r) {
        const uint4* xrow = reinterpret_cast<const uint4*>(x + (size_t)r * SLV_K);
        float tw[SLV_WP];
#pragma unroll
        for (int q = 0; q < SLV_WP; ++q) {
            const float alo = slv_chain8(__ldg(xrow + 32 * q + t), wlo[q]);
            const float ahi = slv_chain8(__ldg(xrow + 32 * q + t + 16), whi[q]);
            tw[q] = alo + ahi;
        }
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1)
#pragma unroll
            for (int q = 0; q < SLV_WP; ++q) tw[q] = tw[q] + __shfl_xor_sync(0xffffffffu, tw[q], mask);
        float s = tw[0];
#pragma unroll
        for (int q = 1; q < SLV_WP; ++q) s = s + tw[q];
        if (t == 0) y[(size_t)r * n + col] = (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(s));
    }
}

// Fused SwiGLU + EXL3 rotate-in of the draft's down projection: out = rot_in(bf16(silu(gate) * up)) in the fp16
// [rows, hidden] row-major layout `Exl3Weights::forward_plan_prerotated` reads (1..16 rows). The exact lane ownership
// of exl3_linear.cu's rot_in_kernel / lfm3_ops.cu's swiglu_rot_in_frag: lane l owns columns k .. k + 3, multiplies the
// bf16-rounded swiglu value by the fp16 `suh` scale, runs gbx::fwht128 and scales by gbx::HAD_SCALE. The bits equal
// glue::swiglu followed by gb_exl3_rotate_in bit for bit, with two fewer launches per layer.
__global__ void __launch_bounds__(128) dflash_silu_mul_rot_in_kernel(const uint16_t* __restrict__ gate,
                                                                    const uint16_t* __restrict__ up,
                                                                    const __half* __restrict__ suh,
                                                                    __half* __restrict__ xh, int hidden) {
    const int row = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= hidden) return;
    const int k = blk * 128 + 4 * lane;
    const size_t at = (size_t)row * hidden + k;
    const uint2 gb = __ldg(reinterpret_cast<const uint2*>(gate + at));
    const uint2 ub = __ldg(reinterpret_cast<const uint2*>(up + at));
    const uint2 sb = __ldg(reinterpret_cast<const uint2*>(suh + k));
    const float g[4] = {bf_lo(gb.x), bf_hi(gb.x), bf_lo(gb.y), bf_hi(gb.y)};
    const float u[4] = {bf_lo(ub.x), bf_hi(ub.x), bf_lo(ub.y), bf_hi(ub.y)};
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sb.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sb.y));
    const float s[4] = {s01.x, s01.y, s23.x, s23.y};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = rbf(silu_f(g[j]) * u[j]) * s[j];
    gbx::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
    const __half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&pair[0]);
    o.y = *reinterpret_cast<const uint32_t*>(&pair[1]);
    *reinterpret_cast<uint2*>(xh + at) = o;
}

}  // namespace

// =================================================================================================================
// Launchers
// =================================================================================================================

// u,dyn,out: bf16 [n_seq*rows, ...]; base: f16 [2][2][hidden]; resid (optional, may alias out): bf16 [n_seq*rows, hidden].
// dyn row stride is 4*(hidden/group) elements. Every block of `rows` consecutive rows is an independent causal block.
GB_EXPORT int gb_dflash_dynconv(const void* u, const void* dyn, const void* base, int which, int n_seq, int rows, int hidden, int group,
                                const void* resid, void* out, void* stream) {
    if (n_seq <= 0 || rows <= 0) return 0;
    if (hidden % DC_VEC != 0 || group % DC_VEC != 0 || hidden % group != 0 || which < 0 || which > 1) return (int)cudaErrorInvalidValue;
    const int nthreads = hidden / DC_VEC;
    dim3 grid((nthreads + DC_THREADS - 1) / DC_THREADS, n_seq * rows);
    dynconv_kernel<<<grid, DC_THREADS, 0, gb_stream(stream)>>>((const __nv_bfloat16*)u, (const __nv_bfloat16*)dyn, (const __half*)base,
                                                               (const __nv_bfloat16*)resid, (__nv_bfloat16*)out, which, rows, hidden, group);
    return GB_CHECK_LAUNCH();
}

// kproj,vproj: bf16 [n, kv_heads*128]; gamma: f32 [128]; positions, slots: i32 [n] (per row); kc,vc: bf16 [n_slots, cap, kv_heads, 128].
// Rows of one slot in one launch must span fewer than `cap` consecutive positions (otherwise two rows share a ring entry).
// `neox`: 1 rotate-half (all DFlash2 drafts but LFM3's), 0 GPT-J interleaved (LiquidAI/LFM3-*-DFlash2).
GB_EXPORT int gb_dflash_ctx_kv_ex(const void* kproj, const void* vproj, const void* gamma, const void* positions, const void* slots,
                                  int n, int kv_heads, int cap, float eps, double rope_theta, int neox, void* kc, void* vc,
                                  void* stream) {
    if (n <= 0) return 0;
    if (cap <= 0 || kv_heads <= 0 || (neox != 0 && neox != 1)) return (int)cudaErrorInvalidValue;
    // one warp per kv head (heads beyond 8 run as extra passes); the 8-warp block of the 8-head drafts is kept, and
    // the 4-head LFM3 draft runs half the warps (the shared cos/sin fill loops over whatever blockDim it gets)
    const int warps = kv_heads < 8 ? kv_heads : 8;
    ctx_kv_kernel<<<n, 32 * warps, 0, gb_stream(stream)>>>((const __nv_bfloat16*)kproj, (const __nv_bfloat16*)vproj, (const float*)gamma,
                                                           (const int*)positions, (const int*)slots, (__nv_bfloat16*)kc, (__nv_bfloat16*)vc,
                                                           cap, kv_heads, eps, rope_theta, neox);
    return GB_CHECK_LAUNCH();
}

// The rotate-half entry point (unchanged arithmetic for every geometry but LFM3's).
GB_EXPORT int gb_dflash_ctx_kv(const void* kproj, const void* vproj, const void* gamma, const void* positions, const void* slots, int n,
                               int kv_heads, int cap, float eps, double rope_theta, void* kc, void* vc, void* stream) {
    return gb_dflash_ctx_kv_ex(kproj, vproj, gamma, positions, slots, n, kv_heads, cap, eps, rope_theta, 1, kc, vc, stream);
}

// q_in bf16 [rows, n_q_heads, 128]; k_in bf16 [rows, n_kv_heads, 128]; q_w/k_w f32 [128] (plain gamma);
// positions i32 [rows]; q_out/k_out like q_in/k_in. `neox`: 1 rotate-half, 0 GPT-J interleaved.
GB_EXPORT int gb_dflash_qk_prep(const void* q_in, const void* k_in, const void* positions, const void* q_w, const void* k_w,
                                void* q_out, void* k_out, int rows, int n_q_heads, int n_kv_heads, float eps, double theta, int neox,
                                void* stream) {
    if (rows < 0 || n_q_heads <= 0 || n_kv_heads <= 0 || (neox != 0 && neox != 1)) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int total = n_q_heads + n_kv_heads;
    const int nw = total < 8 ? total : 8;  // 8 warps a block, ceil(total / 8) blocks a row
    const int ny = (total + nw - 1) / nw;
    qk_prep_kernel<<<dim3(rows, ny), 32 * nw, 0, gb_stream(stream)>>>((const __nv_bfloat16*)q_in, (const __nv_bfloat16*)k_in,
                                                             (const int*)positions, (const float*)q_w, (const float*)k_w,
                                                             (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_out, n_q_heads, n_kv_heads,
                                                             eps, theta, neox);
    return GB_CHECK_LAUNCH();
}

static int attn_nchunks(int window) { return (window + KT * TPB - 1) / (KT * TPB); }

// The blocks the attention is built for: the trained 8-row block, the 4-row one a low-acceptance (prose) turn drafts
// with (it need not pay for rows the target will not verify), and the 16-row one the depth study runs
// (`REXL3_DRAFT_BLOCK`). Anything else is refused at the launcher, as before.
static bool attn_rows_ok(int rows) { return rows == 4 || rows == 8 || rows == 16; }

// Opt one attention instantiation into its dynamic shared-memory size once, before any CUDA graph capture. The CUDA
// call is illegal inside capture, so the draft calls this at load (`gb_dflash_prepare_attn`) and every later launch
// only reads the host-side flag. Both NQ = 64 instantiations (GQA 8 x ROWS 8 and GQA 4 x ROWS 16) need 50,176 B; the
// wide-window row-tiled kernel (`attn_split_loop_kernel`, GQA * ATTN_RT = 16 or 32 queries) stays under the 48 KiB
// default and needs no opt-in.
template <int GQA, int ROWS>
static int attn_prepare() {
    constexpr int NQ = GQA * ROWS;
    constexpr size_t smem = (size_t)(NQ * HD + NQ * SSTRIDE + 3 * NQ) * sizeof(float);
    if (smem <= 48 * 1024) return 0;
    // Running `cudaFuncSetAttribute` inside CUDA graph capture is illegal. A function-local static is initialized once
    // (thread-safe guard), so the load-time `gb_dflash_prepare_attn` call does the CUDA work and every later launch,
    // including one captured in a graph, only reads the initialized flag.
    static const int err =
        (int)cudaFuncSetAttribute(attn_split_kernel<GQA, ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    return err;
}

// Reserve the dynamic shared-memory opt-in for the attention blocks the draft will run: `gqa` query heads per kv head
// (4 or 8) and `rows` block rows (4, 8 or 16, where group 8 has no 16-row block). Call once at draft load, before any
// CUDA graph captures a draft round. Returns 0 or a cudaError_t.
GB_EXPORT int gb_dflash_prepare_attn(int gqa, int rows) {
    if (gqa == 8) {
        if (rows == 4) return attn_prepare<8, 4>();
        if (rows == 8) return attn_prepare<8, 8>();
        return (int)cudaErrorInvalidValue;
    }
    if (gqa == 4) {
        if (rows == 4) return attn_prepare<4, 4>();
        if (rows == 8) return attn_prepare<4, 8>();
        if (rows == 16) return attn_prepare<4, 16>();
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaErrorInvalidValue;
}

template <int GQA, int ROWS>
static int attn_launch(const void* q, const void* block_k, const void* block_v, const void* kc, const void* vc, const void* slots,
                       const void* P, int n_seq, int n_q_heads, int n_kv_heads, int cap, int window, int causal, void* ws,
                       void* out, void* stream) {
    constexpr int NQ = GQA * ROWS;
    // Qs, Ss, s_alpha, s_m, s_l: dynamic shared (NQ=64 of a 16-block is past the 48 KB static limit); the tile stays static
    const size_t smem = (size_t)(NQ * HD + NQ * SSTRIDE + 3 * NQ) * sizeof(float);
    // the wide-window kernel runs ATTN_RT-row tiles: its dynamic shared memory is a quarter (group 4 x 16 rows: 12,544 B)
    constexpr int NT = ROWS / ATTN_RT;
    constexpr int NQW = GQA * ATTN_RT;
    const size_t wsmem = (size_t)(NQW * HD + NQW * SSTRIDE + 3 * NQW) * sizeof(float);
    const int pre = attn_prepare<GQA, ROWS>();  // no CUDA call once the load-time prepare ran
    if (pre) return pre;
    const int nchunks = attn_nchunks(window);
    int rc;
    if (nchunks > 32) {
        // a wide window (an LFM3 draft's full 32,768-token context: 256 chunks): ATTN_WORKERS chunk workers per
        // (kv head, sequence, row tile); grid.z = s * NT + row_tile
        dim3 grid(ATTN_WORKERS, n_kv_heads, n_seq * NT);
        attn_split_loop_kernel<GQA, ROWS><<<grid, AT, wsmem, gb_stream(stream)>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)block_k, (const __nv_bfloat16*)block_v, (const __nv_bfloat16*)kc,
            (const __nv_bfloat16*)vc, (const int*)slots, (const int*)P, (float*)ws, cap, window, nchunks, n_kv_heads,
            n_q_heads, causal);
    } else {
        dim3 grid(nchunks + 1, n_kv_heads, n_seq);
        attn_split_kernel<GQA, ROWS><<<grid, AT, smem, gb_stream(stream)>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)block_k, (const __nv_bfloat16*)block_v, (const __nv_bfloat16*)kc,
            (const __nv_bfloat16*)vc, (const int*)slots, (const int*)P, (float*)ws, cap, window, nchunks, n_kv_heads,
            n_q_heads, causal);
    }
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    dim3 mg(ROWS * n_q_heads, n_seq);
    attn_merge_kernel<<<mg, HD, 0, gb_stream(stream)>>>((const float*)ws, (__nv_bfloat16*)out, (const int*)P, nchunks + 1, window,
                                                        n_q_heads, ROWS);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT size_t gb_dflash_attn_workspace_bytes(int n_seq, int window, int n_q_heads, int rows) {
    if (!attn_rows_ok(rows)) return 0;
    return (size_t)n_seq * rows * n_q_heads * (attn_nchunks(window) + 1) * WS_STRIDE * sizeof(float);
}

// q: bf16 [n_seq*rows, n_q_heads, 128] (q_norm + rope applied); block_k, block_v: bf16 [n_seq*rows, n_kv_heads, 128] (k_norm + rope for k);
// kc, vc: bf16 [n_slots, cap, n_kv_heads, 128] (this layer's ring); slots, P: i32 [n_seq] (cache slot, position of block row 0 = number of
// committed context tokens); out: bf16 [n_seq*rows, n_q_heads*128]. n_q_heads == 4 * n_kv_heads (rows 4, 8 or 16), or 8 * n_kv_heads
// (rows 4 or 8; 16 is refused). window: the context window (2048 for the sliding-window drafts, 32768 for LFM3-*-DFlash2).
// cap >= window.
// rows: the draft block, 8 (the trained value), 4 (a low-acceptance block) or 16 (the depth study's; REXL3_DRAFT_BLOCK).
// `causal`: 1 for block rows that see block rows 0..=t (the Qwen3.8 draft, as the engine has always run it), 0 for a bidirectional block
// (every row sees every block row; the GLM-5.3-Flash draft, whose config says `is_causal: false`). The context keys are the same either way.
GB_EXPORT int gb_dflash_attn_vis(const void* q, const void* block_k, const void* block_v, const void* kc, const void* vc, const void* slots,
                                 const void* P, int n_seq, int n_q_heads, int n_kv_heads, int cap, int window, int rows, int causal,
                                 void* ws, void* out, void* stream) {
    if (n_seq <= 0) return 0;
    if (n_kv_heads <= 0 || cap < window || window <= 0 || !attn_rows_ok(rows) || (causal != 0 && causal != 1))
        return (int)cudaErrorInvalidValue;
    if (n_q_heads == 8 * n_kv_heads) {  // group 8 is built for the trained 8-row block and the 4-row block (NQ = 32)
        if (rows == 4)
            return attn_launch<8, 4>(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, causal, ws,
                                     out, stream);
        if (rows == 8)
            return attn_launch<8, 8>(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, causal, ws,
                                     out, stream);
        return (int)cudaErrorInvalidValue;
    }
    if (n_q_heads != 4 * n_kv_heads) return (int)cudaErrorInvalidValue;
    if (rows == 4)  // the low-acceptance block: a quarter of the trained block's rows
        return attn_launch<4, 4>(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, causal, ws, out,
                                 stream);
    if (rows == 16)
        return attn_launch<4, 16>(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, causal, ws, out,
                                  stream);
    return attn_launch<4, 8>(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, causal, ws, out, stream);
}

// The causal block (the Qwen3.8 draft's): `gb_dflash_attn_vis` with causal = 1.
GB_EXPORT int gb_dflash_attn(const void* q, const void* block_k, const void* block_v, const void* kc, const void* vc, const void* slots,
                             const void* P, int n_seq, int n_q_heads, int n_kv_heads, int cap, int window, int rows, void* ws, void* out,
                             void* stream) {
    return gb_dflash_attn_vis(q, block_k, block_v, kc, vc, slots, P, n_seq, n_q_heads, n_kv_heads, cap, window, rows, 1, ws, out, stream);
}

// anchor: i32 [n_seq]; topk_ids: i32 [n_seq, rows, k]; topk_vals: f32 [n_seq, rows, k]; gate: bf16 or f32 [n_seq, rows, rank];
// codebooks: f16 [V, rank]; out_tokens: i32 [n_seq, rows] (the d_1..d_rows, anchor not included); conf (nullable): f32 [n_seq, rows].
// As above, with `sampling` (device array of `n_seq` WalkSampling records, nullable = all greedy): a keyed sequence picks each draft with the
// target's own sampler draw at that draft's absolute position, so the draft agrees with the target wherever their distributions do.
GB_EXPORT int gb_dflash_selector_walk_keyed(const void* anchor, const void* topk_ids, const void* topk_vals, const void* gate, int gate_is_f32,
                                            const void* pred_codebook, const void* succ_codebook, int n_seq, int rows, int k, int rank,
                                            const void* sampling, void* out_tokens, void* conf, void* stream) {
    if (n_seq <= 0 || rows <= 0) return 0;
    if (k < 1 || k > 64 || rank < 1) return (int)cudaErrorInvalidValue;
    const size_t smem = (size_t)(rank + k) * sizeof(float);
    walk_kernel<<<n_seq, WT, smem, gb_stream(stream)>>>((const int*)anchor, (const int*)topk_ids, (const float*)topk_vals, gate, gate_is_f32,
                                                        (const __half*)pred_codebook, (const __half*)succ_codebook, (int*)out_tokens,
                                                        (float*)conf, rows, k, rank, (const WalkSampling*)sampling, nullptr, nullptr, 0.f);
    return GB_CHECK_LAUNCH();
}

// The same walk over sequences that have different numbers of rows. topk_ids, topk_vals, gate, out_tokens and conf hold the
// sequences' rows packed one after another; `row_off` (device i32 [n_seq + 1], row_off[0] = 0) says where each sequence's rows start, so
// sequence b walks row_off[b + 1] - row_off[b] rows. Row i of sequence b is drawn at absolute position first_position + i exactly as in
// the uniform launcher, so a sequence's first r picks are the same whether it was given r rows or more.
GB_EXPORT int gb_dflash_selector_walk_ragged(const void* anchor, const void* topk_ids, const void* topk_vals, const void* gate, int gate_is_f32,
                                             const void* pred_codebook, const void* succ_codebook, int n_seq, int k, int rank,
                                             const void* sampling, const void* row_off, void* out_tokens, void* conf, void* margin, void* stream) {
    if (n_seq <= 0) return 0;
    if (k < 1 || k > 64 || rank < 1 || !row_off) return (int)cudaErrorInvalidValue;
    const size_t smem = (size_t)(rank + k) * sizeof(float);
    walk_kernel<<<n_seq, WT, smem, gb_stream(stream)>>>((const int*)anchor, (const int*)topk_ids, (const float*)topk_vals, gate, gate_is_f32,
                                                        (const __half*)pred_codebook, (const __half*)succ_codebook, (int*)out_tokens,
                                                        (float*)conf, 0, k, rank, (const WalkSampling*)sampling, (const int*)row_off, (float*)margin, 0.f);
    return GB_CHECK_LAUNCH();
}

// `gb_dflash_selector_walk_ragged` with the score softcapped after the correction: each candidate's score is `cap * tanh((unary + edge) /
// cap)` before the pick (argmax or the keyed draw), as Inkling-2-Mini's DFlash2 selector was trained (`selector_softcap_mode:
// after_correction`, cap = its `final_logit_softcapping`). `cap > 0`; the unary values are the head's raw logits.
GB_EXPORT int gb_dflash_selector_walk_ragged_capped(const void* anchor, const void* topk_ids, const void* topk_vals, const void* gate,
                                                    int gate_is_f32, const void* pred_codebook, const void* succ_codebook, int n_seq, int k,
                                                    int rank, const void* sampling, const void* row_off, float cap, void* out_tokens,
                                                    void* conf, void* margin, void* stream) {
    if (n_seq <= 0) return 0;
    if (k < 1 || k > 64 || rank < 1 || !row_off || !(cap > 0.f)) return (int)cudaErrorInvalidValue;
    const size_t smem = (size_t)(rank + k) * sizeof(float);
    walk_kernel<<<n_seq, WT, smem, gb_stream(stream)>>>((const int*)anchor, (const int*)topk_ids, (const float*)topk_vals, gate, gate_is_f32,
                                                        (const __half*)pred_codebook, (const __half*)succ_codebook, (int*)out_tokens,
                                                        (float*)conf, 0, k, rank, (const WalkSampling*)sampling, (const int*)row_off, (float*)margin, cap);
    return GB_CHECK_LAUNCH();
}

// Map top-k ids from a restricted candidate set back to token ids. The set is up to 4 ranges of token ids laid end to end:
// compact id c in [cum[r], cum[r + 1]) is token base[r] + (c - cum[r]). Ranges ascend, so top-k's tie order (lowest id first) is the same
// in both numberings.
namespace {
struct IdRanges {
    int n;
    int cum[5];   // cum[0] = 0, cum[r + 1] = ids in ranges 0..=r
    int base[4];  // token id of the first id of range r
};

__global__ void remap_ids_kernel(int* __restrict__ ids, int count, IdRanges rg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int c = ids[i];
    int r = 0;
    while (r + 1 < rg.n && c >= rg.cum[r + 1]) ++r;
    ids[i] = rg.base[r] + (c - rg.cum[r]);
}
}  // namespace

// ids: i32 [count], in place. cum has n + 1 entries (n <= 4), base n entries.
GB_EXPORT int gb_dflash_remap_ids(void* ids, int count, int n_ranges, const int* cum, const int* base, void* stream) {
    if (count <= 0) return 0;
    if (n_ranges < 1 || n_ranges > 4 || !cum || !base || !ids) return (int)cudaErrorInvalidValue;
    IdRanges rg;
    rg.n = n_ranges;
    for (int r = 0; r <= n_ranges; ++r) rg.cum[r] = cum[r];
    for (int r = 0; r < n_ranges; ++r) rg.base[r] = base[r];
    remap_ids_kernel<<<(count + 127) / 128, 128, 0, gb_stream(stream)>>>((int*)ids, count, rg);
    return GB_CHECK_LAUNCH();
}

// Map top-k ids from a pack-bundled BPE-indexed sub-head (`sub_lm_head`, columns `0..sub_vocab - 1`) back to original
// token ids through its LUT: ids[i] = map[ids[i]]. An id outside [0, sub_vocab) is left unchanged (bounds-safe; top-k
// over the sub-head always yields ids in range). One tiny launch (~1 us), no host sync, CUDA-graph safe.
namespace {
__global__ void remap_ids_lut_kernel(int* __restrict__ ids, const int* __restrict__ map, int n, int sub_vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = ids[i];
    if (c >= 0 && c < sub_vocab) ids[i] = map[c];
}
}  // namespace

// ids: i32 [n], in place; map: i32 [sub_vocab] (the pack's strictly ascending sub_lm_head.ids).
GB_EXPORT int gb_dflash_remap_ids_lut(int* ids, const int* map, int n, int sub_vocab, void* stream) {
    if (n <= 0) return 0;
    if (!ids || !map || sub_vocab <= 0) return (int)cudaErrorInvalidValue;
    remap_ids_lut_kernel<<<(n + 127) / 128, 128, 0, gb_stream(stream)>>>(ids, map, n, sub_vocab);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dflash_selector_walk(const void* anchor, const void* topk_ids, const void* topk_vals, const void* gate, int gate_is_f32,
                                      const void* pred_codebook, const void* succ_codebook, int n_seq, int rows, int k, int rank,
                                      void* out_tokens, void* conf, void* stream) {
    return gb_dflash_selector_walk_keyed(anchor, topk_ids, topk_vals, gate, gate_is_f32, pred_codebook, succ_codebook, n_seq, rows, k, rank,
                                         nullptr, out_tokens, conf, stream);
}

// =================================================================================================================
// 5. Selector lattice edges (tree drafting). The chain walk scores a candidate c of row i given the previous pick `pred` as
//    unary[c] + dot(A[pred] * gate_i, B[c]); the dot depends on the previous pick only through A[pred]. A tree search needs it
//    for every parent a node can have: the anchor for the first row, the 16 candidates of row i - 1 for row i. This kernel
//    computes them with the walk kernel's own arithmetic (the same A * gate product, the same fmaf lane loop and butterfly), so
//    the chain through the lattice reproduces the walk's scores bit for bit (unary + edge[parent][c]).
// =================================================================================================================
namespace {
__global__ void __launch_bounds__(WT)
    edge_kernel(const int* __restrict__ anchor, const int* __restrict__ ids, const void* gate, int gate_f32,
                const __half* __restrict__ pred_cb, const __half* __restrict__ succ_cb, int n_seq, int k, int rank,
                const int* __restrict__ row_off, float* __restrict__ edge) {
    extern __shared__ float smem[];
    float* a_g = smem;  // [rank]
    const int g = blockIdx.x, p = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int b = 0;
    while (b + 1 < n_seq && row_off[b + 1] <= g) ++b;
    const int i = g - row_off[b];
    float* out = edge + ((size_t)g * k + p) * k;
    if (i == 0 && p > 0) {  // the first row has one parent, the anchor
        for (int c = t; c < k; c += WT) out[c] = 0.0f;
        return;
    }
    const int parent = i == 0 ? anchor[b] : ids[(size_t)(g - 1) * k + p];
    const __half* a_row = pred_cb + (size_t)parent * rank;
    for (int r = t; r < rank; r += WT) a_g[r] = __half2float(a_row[r]) * gate_at(gate, gate_f32 != 0, (size_t)g * rank + r);
    __syncthreads();
    const int* c_row = ids + (size_t)g * k;
    for (int c = warp; c < k; c += WT / 32) {
        const __half* b_row = succ_cb + (size_t)c_row[c] * rank;
        float dot = 0.f;
        for (int r = lane; r < rank; r += 32) dot = __fmaf_rn(a_g[r], __half2float(b_row[r]), dot);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) out[c] = dot;
    }
}
}  // namespace

// anchor: i32 [n_seq]; topk_ids: i32 [total_rows, k] (the rows of every sequence packed, `row_off` i32 [n_seq + 1] as in the ragged walk);
// gate: bf16 or f32 [total_rows, rank]; codebooks f16 [V, rank]; edge: f32 [total_rows, k parents, k candidates]. edge[row][p][c] is the
// dot term of candidate c of the row when the previous pick is the row's parent p (the anchor, p = 0, for a sequence's first row; the
// candidates of the row before it otherwise). Rows past the first of a sequence fill every p; a first row fills p = 0 and zeroes the rest.
GB_EXPORT int gb_dflash_selector_edges(const void* anchor, const void* topk_ids, const void* gate, int gate_is_f32, const void* pred_codebook,
                                       const void* succ_codebook, int n_seq, int total_rows, int k, int rank, const void* row_off, void* edge,
                                       void* stream) {
    if (n_seq <= 0 || total_rows <= 0) return 0;
    if (k < 1 || k > 64 || rank < 1 || !row_off) return (int)cudaErrorInvalidValue;
    const size_t smem = (size_t)rank * sizeof(float);
    edge_kernel<<<dim3(total_rows, k), WT, smem, gb_stream(stream)>>>((const int*)anchor, (const int*)topk_ids, gate, gate_is_f32,
                                                                    (const __half*)pred_codebook, (const __half*)succ_codebook, n_seq, k, rank,
                                                                    (const int*)row_off, (float*)edge);
    return GB_CHECK_LAUNCH();
}

// y [m, n] = bf16(x [m, k] @ w [n, k]^T): x bf16, w fp16 [n, k] (the draft's kernel_projection / hidden_projection weights),
// y bf16. Specialized for the LFM3 draft's small linears: 1 <= m <= 16, k % 64 == 0, n % 32 == 0. One CTA per 8 output
// columns, 4 warps split K (k / 4 each), m16n8k16 fp16 MMA with fp32 accumulation; the four partial tiles are summed in
// warp order. Returns cudaErrorInvalidValue outside that domain. CUDA-graph safe (no attribute call, no host sync).
GB_EXPORT int gb_dflash_small_linear_mma(const void* x, const void* w, void* y, int m, int k, int n, void* stream) {
    if (m < 0 || k <= 0 || n < 0) return (int)cudaErrorInvalidValue;
    if (m == 0 || n == 0) return 0;
    if (m > 16 || (k & 63) != 0 || (n & 31) != 0 || !x || !w || !y) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)(n / SLM_N));
    dflash_small_linear_mma_kernel<<<grid, SLM_NT, 0, gb_stream(stream)>>>((const uint16_t*)x, (const __half*)w, (uint16_t*)y, m, k, n);
    return GB_CHECK_LAUNCH();
}

// y [m, n] = bf16(x [m, k] @ w [n, k]^T), x bf16 [m, k], w fp16 [n, k], y bf16 [m, n]. Specialized for the LFM3
// draft's k == 2048 projections: 1 <= m <= 16, k == 2048, n % 64 == 0 (other shapes are cudaErrorInvalidValue). One CTA
// per 8 output columns, 128 threads, coalesced uint4 weight rows held in registers, fp32 accumulation bit-identical to
// glue.cu's small_linear_cols_k (the shared rows kernel). x and w must be 16-byte aligned (the launcher refuses
// misaligned pointers instead of taking another code path). CUDA-graph safe: no attribute call, no host sync.
GB_EXPORT int gb_dflash_small_linear_vec(const void* x, const void* w, void* y, int m, int k, int n, void* stream) {
    if (m < 0 || k != SLV_K || n < 0) return (int)cudaErrorInvalidValue;
    if (m == 0 || n == 0) return 0;
    if (m > 16 || (n & 63) != 0 || !x || !w || !y) return (int)cudaErrorInvalidValue;
    if ((((size_t)x) & 15) != 0 || (((size_t)w) & 15) != 0) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)(n / SLV_COLS));
    dflash_small_linear_vec_kernel<<<grid, SLV_NT, 0, gb_stream(stream)>>>((const uint16_t*)x, (const __half*)w, (uint16_t*)y, m, n);
    return GB_CHECK_LAUNCH();
}

// gate / up bf16 [rows, hidden], suh fp16 [hidden], xh fp16 [rows, hidden] (row-major, `forward_plan_prerotated`'s
// 1..16-row layout): xh = rot_in(bf16(silu(gate) * up)), bit for bit `glue::swiglu` followed by `gb_exl3_rotate_in`.
// rows <= 16, hidden a multiple of 128. CUDA-graph safe.
GB_EXPORT int gb_dflash_silu_mul_rot_in(const void* gate, const void* up, const void* suh, void* xh, int rows, int hidden, void* stream) {
    if (rows < 0 || hidden <= 0 || (hidden & 127) != 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (rows > 16 || !gate || !up || !suh || !xh) return (int)cudaErrorInvalidValue;
    const int nblk = hidden / 128;
    const dim3 grid((unsigned)rows, (unsigned)((nblk + 3) / 4));
    dflash_silu_mul_rot_in_kernel<<<grid, 128, 0, gb_stream(stream)>>>((const uint16_t*)gate, (const uint16_t*)up, (const __half*)suh,
                                                                      (__half*)xh, hidden);
    return GB_CHECK_LAUNCH();
}
