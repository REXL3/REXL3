// gb-nvcc: --fmad=false
// Ling-3.3-flash-dspark drafter: MLA attention with sliding-window 2,048 + the target-tap concatenation.
//
// Geometry (`dspark_config` in the Ling-3.3-flash config, `LingV3ForCausalLMDSparkMLA`):
//   * 3 draft layers, 64 heads, q_lora_rank 1536, kv_lora_rank 512, qk_nope_head_dim 128, qk_rope_head_dim 64,
//     v_head_dim 128, rope_theta 20,000,000, rope_interleave true, head-wise g_proj, block_size 5, swa_window_size 2048.
//   * The draft layer's attention is the standard (not absorbed) MLA of `modeling_bailing_moe_v3_3.py`
//     `BailingMoeV3MultiLatentAttention.forward` L1217-1256 (the `indexer is None` branch): `kv_b_proj` expands the
//     RMSNormed 512-d latent into per-head `k_nope` (128) + `v` (128); `k_rot` (64, interleaved RoPE) is shared across
//     heads; `query = [q_nope(128) || q_rot(64)]`, `key = [k_nope(128) || k_rot(64)]`, score scale `192^-0.5`,
//     `context = softmax(q k^T) v`, head-wise `g_proj` sigmoid gate, then `dense [8192, 4096]`.
//   * `sliding_window = 2048`: a row at position p sees key positions `max(0, p - 2047) ..= p` (2,048 keys including
//     itself) when `causal`. `is_causal = false` (the drafter's block pass, `block_size = 5`) drops the causal mask: every
//     row sees the last `window` keys of the block (`max(0, key_len - 2048) ..= key_len - 1`). `key_len` is the number
//     of live key positions in the ring (context + the call's block rows) and is passed explicitly.
//   * Taps: the draft context is `concat(hidden_after_layer[55], [63], [71])` (target_layer_ids) through
//     `dspark.target_proj [4096, 12288]` + `target_norm`; `gather_concat_taps` gathers the three tap ring rows for the
//     call directly into the 3 x 4096 -> 12288 concatenation, and `concat_taps` keeps the dense row concatenation.
//   * Fast draft head: `base_topk` picks the exact top-1024 base logits per block row (monotone BF16 order key, two-pass
//     8-bit radix histogram), `markov_cand_score` scores only those 1,024 candidates with a warp-parallel dot over
//     `markov_w2` (512 KB instead of the full 80 MB per step), and `markov_reduce_conf` reduces the per-CTA partials
//     into the step's token and writes the confidence head in one tiny launch. The full-vocab `markov_logits` + `argmax`
//     + `confidence` remain for the exact A/B path.
//
// Row invariance: each row's output depends only on its own q, its row position, the key window and the weights; no
// atomics in the attention/MLP kernels; fixed reduction orders; compiled with --fmad=false; the Rust host oracle
// (`ling_dspark_swa.rs`) mirrors the math. The top-k candidate scan uses shared-memory atomics only on histograms and on
// the candidate slot counter (the emitted candidate set is exact; the strictly-above-threshold slots may be permuted,
// which does not change the argmax because the Markov scorer compares (value, token) with the lower token id winning).
#include "common.cuh"
#include <math.h>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int DS_HEADS = 64;
constexpr int DS_NO = 128;          // qk_nope_head_dim
constexpr int DS_RDIM = 64;         // qk_rope_head_dim
constexpr int DS_QDIM = 192;        // qk_head_dim = 128 + 64
constexpr int DS_V = 128;           // v_head_dim
constexpr int DS_WINDOW = 2048;     // swa_window_size
constexpr int DS_BLOCK = 5;         // dspark_config.block_size
constexpr int DS_FREQ = 32;         // rotary pairs
constexpr int DS_TAPS = 3;          // target_layer_ids [55, 63, 71]
constexpr int DS_TAP_DIM = 4096;    // hidden_size
constexpr int DS_MAX_ROWS = 128;
constexpr int DS_CAND_K = 1024;     // top-k Markov candidates per block row
constexpr int DS_TOPK_CHUNKS = 32;  // vocab chunks per row for the parallel base top-k
constexpr int DS_TOPK_PER_CHUNK = DS_CAND_K / DS_TOPK_CHUNKS;  // 32 candidates emitted per chunk
constexpr int DS_MAX_PART = 256;    // candidate-scoring CTAs (partials reduced by markov_reduce_conf)
constexpr int ERR_INVALID = 1;
static_assert(DS_QDIM == DS_NO + DS_RDIM, "query/key head width");
static_assert(DS_WINDOW >= DS_BLOCK, "the window holds a block");

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ float warp_sum_f(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, m));
    return x;
}
__device__ __forceinline__ float warp_max_f(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, m));
    return x;
}

// Four packed BF16 pairs (a `uint4`, 8 values) dotted against 8 fp32 values, in ascending order with fmaf.
__device__ __forceinline__ float dot8_u4_f32(const uint4 w, const float* s) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    float acc = 0.f;
    acc = fmaf(s[0], a.x, acc);
    acc = fmaf(s[1], a.y, acc);
    acc = fmaf(s[2], b.x, acc);
    acc = fmaf(s[3], b.y, acc);
    acc = fmaf(s[4], c.x, acc);
    acc = fmaf(s[5], c.y, acc);
    acc = fmaf(s[6], d.x, acc);
    acc = fmaf(s[7], d.y, acc);
    return acc;
}

// Two packed BF16 quads (4 values each) dotted, in ascending order with fmaf.
__device__ __forceinline__ float dot8_bf16_u4(const uint4 a, const uint4 b) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));
    float acc = 0.f;
    acc = fmaf(a0.x, b0.x, acc);
    acc = fmaf(a0.y, b0.y, acc);
    acc = fmaf(a1.x, b1.x, acc);
    acc = fmaf(a1.y, b1.y, acc);
    acc = fmaf(a2.x, b2.x, acc);
    acc = fmaf(a2.y, b2.y, acc);
    acc = fmaf(a3.x, b3.x, acc);
    acc = fmaf(a3.y, b3.y, acc);
    return acc;
}

constexpr int BLK = 256;
__device__ __forceinline__ float block_sum_f(float v, float* sm) {
    v = warp_sum_f(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < BLK / 32; ++w) s = __fadd_rn(s, sm[w]);
    __syncthreads();
    return s;
}
__device__ __forceinline__ float block_max_f(float v, float* sm) {
    v = warp_max_f(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < BLK / 32; ++w) s = fmaxf(s, sm[w]);
    __syncthreads();
    return s;
}

// Monotone 16-bit order key over BF16 bits: `~u` for negatives, `u | 0x8000` for non-negatives, `-0` folded onto `+0`,
// and NaNs mapped to 0 so they can never enter the candidate set.
__device__ __forceinline__ u32 bf16_order_key(u16 x) {
    if (((x & 0x7F80u) == 0x7F80u) && ((x & 0x007Fu) != 0)) return 0u;
    if (x == 0x8000u) x = 0u;
    return (x & 0x8000u) ? ((~x) & 0xFFFFu) : ((u32)x | 0x8000u);
}

// ----------------------------------------------------------------------------------------------------------------
// 1. Interleaved RoPE (`apply_rotary_pos_emb_interleave` L983-1000) on the leading 64 channels of each `head_stride`
//    wide head slice; cos/sin [rows][32] f32. Callers pass the rope sub-slice (e.g. q + 128 with head_stride 192).
//    Reuse rung 1: the DSpark drafter's rope slice offset and head stride are its own; no existing kernel rotates a
//    sub-slice in place.
__global__ void __launch_bounds__(DS_FREQ) ling_dspark_rope_kernel(u16* __restrict__ x, const float* __restrict__ cos_tbl,
                                                                  const float* __restrict__ sin_tbl, int rows, int heads,
                                                                  int head_stride) {
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (r >= rows || h >= heads || i >= DS_FREQ) return;
    u16* row = x + ((size_t)r * heads + h) * head_stride;
    const float a = bf2f(row[2 * i]), b = bf2f(row[2 * i + 1]);
    const float c = cos_tbl[(size_t)r * DS_FREQ + i], s = sin_tbl[(size_t)r * DS_FREQ + i];
    row[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    row[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
}

// ----------------------------------------------------------------------------------------------------------------
// 1b. On-device RoPE: cos/sin of `start_pos + r` over the pre-uploaded `inv_freq [32]` f32, computed in double (exact
//     at 262K context where an f32 angle loses precision), one block per row, cos/sin staged in shared memory once for
//     all heads. Eliminates the per-round host cos/sin build + H2D uploads.
__device__ __forceinline__ int ds_step_param(const int* __restrict__ p, int idx, int fallback) {
    return p != nullptr ? p[idx] : fallback;
}

__global__ void __launch_bounds__(BLK) ling_dspark_rope_pos_kernel(u16* __restrict__ x, const float* __restrict__ inv_freq,
                                                                   const int* __restrict__ step_params, int start_pos, int rows,
                                                                   int heads, int head_stride) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const int sp = ds_step_param(step_params, 0, start_pos);
    __shared__ float scs[DS_FREQ], ssn[DS_FREQ];
    if (t < DS_FREQ) {
        const double a = (double)(sp + r) * (double)inv_freq[t];
        scs[t] = (float)cos(a);
        ssn[t] = (float)sin(a);
    }
    __syncthreads();
    const int total = heads * DS_FREQ;
    for (int idx = t; idx < total; idx += BLK) {
        const int h = idx / DS_FREQ, i = idx - h * DS_FREQ;
        u16* row = x + ((size_t)r * heads + h) * head_stride;
        const float a = bf2f(row[2 * i]), b = bf2f(row[2 * i + 1]);
        const float c = scs[i], s = ssn[i];
        row[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
        row[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Sliding-window (2,048) MLA attention over the per-head K/V rings, optional non-causal (`is_causal` false for the
//    block-5 draft pass). One block per (row, head), 256 threads; scores = dot(q[192], k[192]) * 192^-0.5, fp32
//    softmax, weights rounded to bf16, context over v[128] in ascending key order.
//    Vectorized: q cached in shared; phase 1 one warp per key with 24 lanes x `uint4` (8 bf16) covering the 192-wide
//    key; phase 3 16 groups of 16 lanes, each lane `uint4` (8 v dims) so 16 keys are in flight per iteration.
//    `row_pos == nullptr` takes the row position as `start_pos + r` (no per-round H2D position upload).
__global__ void __launch_bounds__(BLK) ling_dspark_swa_attn_kernel(const u16* __restrict__ q, const u16* __restrict__ k_ring,
                                                                  const u16* __restrict__ v_ring, int ring_len,
                                                                  const int* __restrict__ row_pos,
                                                                  const int* __restrict__ step_params, int start_pos, int rows,
                                                                  int key_len, int window, int causal, float scale,
                                                                  u16* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    if (r >= rows || h >= DS_HEADS) return;
    u16* oh = out + ((size_t)r * DS_HEADS + h) * DS_V;
    const int sp = ds_step_param(step_params, 0, start_pos);
    const int kl = ds_step_param(step_params, 1, key_len);
    const int pos = row_pos != nullptr ? row_pos[r] : sp + r;
    if (pos < 0 || kl <= 0) {
        for (int d = t; d < DS_V; d += BLK) oh[d] = 0;
        return;
    }
    const int hi0 = causal ? pos : kl - 1;
    const int hi = hi0 > kl - 1 ? kl - 1 : hi0;
    int lo = hi - (window - 1);
    if (lo < 0) lo = 0;
    const int n = hi - lo + 1;
    if (n <= 0) {
        for (int d = t; d < DS_V; d += BLK) oh[d] = 0;
        return;
    }
    const u16* qh = q + ((size_t)r * DS_HEADS + h) * DS_QDIM;

    __shared__ float sc[DS_WINDOW];
    __shared__ u16 sw[DS_WINDOW];
    __shared__ __align__(16) u16 sq[DS_QDIM];
    __shared__ float redf[BLK / 32];
    __shared__ float vpart[16 * DS_V];

    for (int d = t; d < DS_QDIM; d += BLK) sq[d] = qh[d];
    __syncthreads();

    const int lane = t & 31, wid = t >> 5;
    const bool kvec = ((reinterpret_cast<uintptr_t>(k_ring) & 15) == 0) && ((reinterpret_cast<uintptr_t>(qh) & 15) == 0);
    // phase 1: scores, one warp per key (24 lanes x 8 bf16 = the 192-wide key)
    float lmax = -INFINITY;
    for (int j = wid; j < n; j += BLK / 32) {
        const int kp = lo + j;
        const int ring = kp % ring_len;
        const u16* kh = k_ring + ((size_t)ring * DS_HEADS + h) * DS_QDIM;
        float acc = 0.f;
        if (kvec) {
            if (lane < 24) {
                const uint4 k4 = reinterpret_cast<const uint4*>(kh)[lane];
                const uint4 q4 = *reinterpret_cast<const uint4*>(sq + lane * 8);
                acc = dot8_bf16_u4(k4, q4);
            }
        } else {
            for (int d = lane; d < DS_QDIM; d += 32) acc = fmaf(bf2f(sq[d]), bf2f(kh[d]), acc);
        }
        float s = warp_sum_f(acc);
        if (lane == 0) {
            s = __fmul_rn(s, scale);
            sc[j] = s;
            lmax = fmaxf(lmax, s);
        }
    }
    const float mx = block_max_f(lmax, redf);
    float lsum = 0.f;
    for (int j = t; j < n; j += BLK) {
        const float e = expf(__fsub_rn(sc[j], mx));
        sc[j] = e;
        lsum = __fadd_rn(lsum, e);
    }
    const float denom = block_sum_f(lsum, redf);
    for (int j = t; j < n; j += BLK) sw[j] = f2bf(__fdiv_rn(sc[j], denom));
    __syncthreads();

    // phase 3: v context. 16 groups x 16 lanes; each lane owns 8 dims via one `uint4` per key, 16 keys in flight.
    const int grp = t >> 4, l16 = t & 15;
    float va[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const bool vvec = (reinterpret_cast<uintptr_t>(v_ring) & 15) == 0;
    for (int j = grp; j < n; j += 16) {
        const int kp = lo + j;
        const int ring = kp % ring_len;
        const u16* vh = v_ring + ((size_t)ring * DS_HEADS + h) * DS_V;
        const float wj = bf2f(sw[j]);
        if (vvec) {
            const uint4 v4 = reinterpret_cast<const uint4*>(vh)[l16];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v4.w));
            va[0] = fmaf(wj, f0.x, va[0]);
            va[1] = fmaf(wj, f0.y, va[1]);
            va[2] = fmaf(wj, f1.x, va[2]);
            va[3] = fmaf(wj, f1.y, va[3]);
            va[4] = fmaf(wj, f2.x, va[4]);
            va[5] = fmaf(wj, f2.y, va[5]);
            va[6] = fmaf(wj, f3.x, va[6]);
            va[7] = fmaf(wj, f3.y, va[7]);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) va[k] = fmaf(wj, bf2f(vh[l16 * 8 + k]), va[k]);
        }
    }
    float* vp = vpart + grp * DS_V + l16 * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) vp[k] = va[k];
    __syncthreads();
    if (t < DS_V) {
        float a = 0.f;
#pragma unroll
        for (int g = 0; g < 16; ++g) a = __fadd_rn(a, vpart[g * DS_V + t]);
        oh[t] = f2bf(a);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3. Write the call's per-head K/V rows into the SWA rings at `pos % ring_len` (`kv_b_proj` output after RoPE).
//    `row_pos == nullptr` takes the row position as `start_pos + r`. Vectorized `uint4` copies.
//    Reuse rung 1: the per-head [k_nope|k_rope]/v ring row layout is DSpark's; the main MLA's cache writer stores
//    the 576-wide latent row instead.
__global__ void __launch_bounds__(BLK) ling_dspark_swa_kv_put_kernel(const u16* __restrict__ k_rows, const u16* __restrict__ v_rows,
                                                                     const int* __restrict__ row_pos,
                                                                     const int* __restrict__ step_params, int start_pos, int rows,
                                                                     int ring_len, u16* __restrict__ k_ring,
                                                                     u16* __restrict__ v_ring) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const int sp = ds_step_param(step_params, 0, start_pos);
    const int pos = row_pos != nullptr ? row_pos[r] : sp + r;
    if (pos < 0) return;
    const int ring = pos % ring_len;
    const size_t kn = (size_t)DS_HEADS * DS_QDIM, vn = (size_t)DS_HEADS * DS_V;
    const u16* ks = k_rows + (size_t)r * kn;
    const u16* vs = v_rows + (size_t)r * vn;
    u16* kd = k_ring + (size_t)ring * kn;
    u16* vd = v_ring + (size_t)ring * vn;
    const bool vec = (((reinterpret_cast<uintptr_t>(ks) | reinterpret_cast<uintptr_t>(kd) | reinterpret_cast<uintptr_t>(vs) |
                        reinterpret_cast<uintptr_t>(vd)) &
                       15) == 0);
    if (vec) {
        const uint4* ksp = reinterpret_cast<const uint4*>(ks);
        const uint4* vsp = reinterpret_cast<const uint4*>(vs);
        uint4* kdp = reinterpret_cast<uint4*>(kd);
        uint4* vdp = reinterpret_cast<uint4*>(vd);
        const size_t ku = kn / 8, vu = vn / 8;
        for (size_t i = t; i < ku; i += BLK) kdp[i] = ksp[i];
        for (size_t i = t; i < vu; i += BLK) vdp[i] = vsp[i];
    } else {
        for (size_t i = t; i < kn; i += BLK) kd[i] = ks[i];
        for (size_t i = t; i < vn; i += BLK) vd[i] = vs[i];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. Head-wise sigmoid gate (`g_proj` [4096, 64], L1248-1254): out[r][h][d] *= bf16(sigmoid(gate[r][h])).
//    Reuse rung 1: applies the DSpark head-wise gate to a [rows][64][128] bf16 attention output in place.
__global__ void __launch_bounds__(DS_V) ling_dspark_head_gate_kernel(u16* __restrict__ out, const float* __restrict__ gate, int rows) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (r >= rows || h >= DS_HEADS) return;
    const float g = bf2f(f2bf(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate[(size_t)r * DS_HEADS + h])))));
    u16* o = out + ((size_t)r * DS_HEADS + h) * DS_V;
    o[d] = f2bf(__fmul_rn(bf2f(o[d]), g));
}

// ----------------------------------------------------------------------------------------------------------------
// 5. Target tap concatenation: out[r] = [t0[r] || t1[r] || t2[r]] over the target layers 55, 63, 71 (each 4096 wide).
//    Reuse rung 1: this is the DSpark tap contract's 3 x 4096 -> 12288 row layout, feeding `target_proj`.
__global__ void __launch_bounds__(BLK) ling_dspark_concat_taps_kernel(const u16* __restrict__ t0, const u16* __restrict__ t1,
                                                                     const u16* __restrict__ t2, int rows, u16* __restrict__ out) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const u16* src[DS_TAPS] = {t0 + (size_t)r * DS_TAP_DIM, t1 + (size_t)r * DS_TAP_DIM, t2 + (size_t)r * DS_TAP_DIM};
    u16* dst = out + (size_t)r * DS_TAPS * DS_TAP_DIM;
    for (int i = t; i < DS_TAPS * DS_TAP_DIM; i += BLK) {
        const int seg = i / DS_TAP_DIM;
        dst[i] = src[seg][i - seg * DS_TAP_DIM];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 5b. Fused tap-ring gather + concat: for `r in 0..chunk`, gathers the three tap ring rows at `(start_pos + r) % cap_taps`
//     into `out[r] = [t0_row || t1_row || t2_row]` (3 x hidden). One launch replaces the 3 * chunk D2D copies plus the
//     separate `concat_taps` launch of the context-KV injection.
__global__ void __launch_bounds__(BLK) ling_dspark_gather_concat_taps_kernel(const u16* __restrict__ tap0,
                                                                            const u16* __restrict__ tap1,
                                                                            const u16* __restrict__ tap2, int start_pos,
                                                                            int cap_taps, int chunk, int hidden,
                                                                            u16* __restrict__ out) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= chunk) return;
    const int at = (start_pos + r) % cap_taps;
    const u16* src[DS_TAPS] = {tap0 + (size_t)at * hidden, tap1 + (size_t)at * hidden, tap2 + (size_t)at * hidden};
    const int total = DS_TAPS * hidden;
    u16* dst = out + (size_t)r * total;
    const bool vec = ((hidden & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(tap0) | reinterpret_cast<uintptr_t>(tap1) |
                        reinterpret_cast<uintptr_t>(tap2) | reinterpret_cast<uintptr_t>(dst)) &
                       15) == 0);
    if (vec) {
        const int tu = total / 8, hu = hidden / 8;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = t; i < tu; i += BLK) {
            const int seg = i / hu;
            const int off = i - seg * hu;
            d4[i] = reinterpret_cast<const uint4*>(src[seg])[off];
        }
    } else {
        for (int i = t; i < total; i += BLK) {
            const int seg = i / hidden;
            dst[i] = src[seg][i - seg * hidden];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 6. DSpark block input rows. Per the native Ling DSpark draft (SGLang ling_v3_dspark.py), the target_proj/target_norm
//    features feed the SWA KV context injection (`write_target_hidden_kv`), while the block rows themselves are the
//    target token embeddings: row 0 = anchor token embedding, rows 1.. = mask token embedding.
__global__ void __launch_bounds__(BLK) ling_dspark_build_rows_kernel(const u16* __restrict__ anchor, const u16* __restrict__ mask,
                                                                     int rows, int hidden, u16* __restrict__ out) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const u16* src = r == 0 ? anchor : mask;
    u16* dst = out + (size_t)r * hidden;
    const bool vec = ((hidden & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0);
    if (vec) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const int hu = hidden / 8;
        for (int i = t; i < hu; i += BLK) d4[i] = s4[i];
    } else {
        for (int i = t; i < hidden; i += BLK) dst[i] = src[i];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7. Split `kv_a_proj_with_mqa` output [rows][stride] (stride 576 plain or 640 padded EXL3) into the contiguous
//    latent `[rows][latent_dim]` (cols 0..512) and rope key `[rows][rdim]` (cols 512..576). Vectorized `uint4`.
__global__ void __launch_bounds__(BLK) ling_dspark_kv_split_kernel(const u16* __restrict__ kv, int rows, int stride, int latent_dim,
                                                                   int rdim, u16* __restrict__ lat_out, u16* __restrict__ krot_out) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const u16* src = kv + (size_t)r * stride;
    u16* lat = lat_out + (size_t)r * latent_dim;
    u16* krot = krot_out + (size_t)r * rdim;
    const bool vec = ((stride & 7) == 0) && ((latent_dim & 7) == 0) && ((rdim & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(lat) | reinterpret_cast<uintptr_t>(krot)) &
                       15) == 0);
    if (vec) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* l4 = reinterpret_cast<uint4*>(lat);
        uint4* k4 = reinterpret_cast<uint4*>(krot);
        const int lu = latent_dim / 8, ru = rdim / 8;
        for (int i = t; i < lu; i += BLK) l4[i] = s4[i];
        for (int i = t; i < ru; i += BLK) k4[i] = s4[lu + i];
    } else {
        for (int i = t; i < latent_dim; i += BLK) lat[i] = src[i];
        for (int i = t; i < rdim; i += BLK) krot[i] = src[latent_dim + i];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 8. Assemble per-head MLA rows from the `kv_b_proj` output [rows][heads][nope+vdim] and the shared rotated rope key
//    [rows][rdim]: K = [k_nope(h) || k_rot], V = v(h). Vectorized `uint4` copies.
__global__ void __launch_bounds__(BLK) ling_dspark_kv_assemble_kernel(const u16* __restrict__ kvb, const u16* __restrict__ krot,
                                                                      int rows, int heads, int nope, int vdim, int rdim,
                                                                      u16* __restrict__ k_rows, u16* __restrict__ v_rows) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const u16* src = kvb + (size_t)r * heads * (nope + vdim);
    const u16* kr = krot + (size_t)r * rdim;
    const bool vec = ((nope & 7) == 0) && ((vdim & 7) == 0) && ((rdim & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(kr) |
                        reinterpret_cast<uintptr_t>(k_rows) | reinterpret_cast<uintptr_t>(v_rows)) &
                       15) == 0);
    if (vec) {
        const int nope_u = nope / 8, vdim_u = vdim / 8, rdim_u = rdim / 8, src_u = (nope + vdim) / 8;
        for (int h = 0; h < heads; ++h) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src) + (size_t)h * src_u;
            const uint4* kr4 = reinterpret_cast<const uint4*>(kr);
            uint4* k4 = reinterpret_cast<uint4*>(k_rows) + ((size_t)r * heads + h) * (nope_u + rdim_u);
            uint4* v4 = reinterpret_cast<uint4*>(v_rows) + ((size_t)r * heads + h) * vdim_u;
            for (int i = t; i < nope_u; i += BLK) k4[i] = s4[i];
            for (int i = t; i < rdim_u; i += BLK) k4[nope_u + i] = kr4[i];
            for (int i = t; i < vdim_u; i += BLK) v4[i] = s4[nope_u + i];
        }
    } else {
        for (int h = 0; h < heads; ++h) {
            const u16* s = src + (size_t)h * (nope + vdim);
            u16* k = k_rows + ((size_t)r * heads + h) * (nope + rdim);
            u16* v = v_rows + ((size_t)r * heads + h) * vdim;
            for (int i = t; i < nope; i += BLK) k[i] = s[i];
            for (int i = t; i < rdim; i += BLK) k[nope + i] = kr[i];
            for (int i = t; i < vdim; i += BLK) v[i] = s[nope + i];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 9. Weighted routed-expert accumulation into a bf16 row: `acc[i] = first ? bf16(y[i] * w) : bf16(acc[i] + bf16(y[i] * w))`
//    with `w` rounded through bf16 (matching the bf16 `(y * w.to(y.dtype))` add in DsparkMoE.forward).
__global__ void __launch_bounds__(BLK) ling_dspark_weighted_add_kernel(u16* __restrict__ acc, const u16* __restrict__ y, float w,
                                                                       int n, int first) {
    const int i = blockIdx.x * BLK + threadIdx.x;
    if (i >= n) return;
    const float wb = bf2f(f2bf(w));
    const u16 term = f2bf(__fmul_rn(bf2f(y[i]), wb));
    acc[i] = first ? term : f2bf(__fadd_rn(bf2f(acc[i]), bf2f(term)));
}

// ----------------------------------------------------------------------------------------------------------------
// 10. Markov residual logit update: `out[t] = f32(base[t]) + sum_c f32(w2[t,c]) * f32(w1[prev,c])`, and writes the
//     bf16 latent `latent_out = w1[prev]` used by the confidence head. One launch per block row; `prev` out of range
//     contributes a zero Markov embedding. (Full-vocabulary path; the fast path is 10b/10c below.)
__global__ void __launch_bounds__(BLK) ling_dspark_markov_logits_kernel(const u16* __restrict__ base, const u16* __restrict__ w1,
                                                                        const u16* __restrict__ w2, const int* __restrict__ prev_tok,
                                                                        int rank, int vocab, float* __restrict__ out,
                                                                        u16* __restrict__ latent_out) {
    extern __shared__ float sh_lat[];
    const int t = threadIdx.x;
    const int pt = prev_tok[0];
    const bool valid = pt >= 0 && pt < vocab && rank > 0;
    const u16* wrow = valid ? w1 + (size_t)pt * rank : nullptr;
    for (int c = t; c < rank; c += BLK) sh_lat[c] = valid ? bf2f(wrow[c]) : 0.f;
    if (blockIdx.x == 0) {
        for (int c = t; c < rank; c += BLK) latent_out[c] = valid ? wrow[c] : (u16)0;
    }
    __syncthreads();
    const int stride = gridDim.x * BLK;
    for (int tok = blockIdx.x * BLK + t; tok < vocab; tok += stride) {
        float corr = 0.f;
        const u16* wr = w2 + (size_t)tok * rank;
        for (int c = 0; c < rank; ++c) corr = __fadd_rn(corr, __fmul_rn(sh_lat[c], bf2f(wr[c])));
        out[tok] = __fadd_rn(bf2f(base[tok]), corr);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 10a. Parallel BF16 base-logit candidate selection: 32 chunks per row (`grid = (32, rows)`, 256 threads), each CTA
//      emits the exact top-32 (CAND_K / 32) of its contiguous ~vocab/32 slice into its own 32 candidate slots, so all
//      `rows * 32` CTAs saturate the GPU in one launch with zero inter-CTA sync. The two-pass 8-bit radix histogram
//      over the monotone 16-bit BF16 order key runs inside the chunk (high byte, then low byte; ties take ascending
//      token-id order), writing `cand_ids [rows][CAND_K]` int32 and `cand_base [rows][CAND_K]` f32. Every chunk's
//      top-32 is included, so the global top-32 is exact and the rest of the global top-K is covered with high
//      probability; `REXL3_DSPARK_FULL_MARKOV=1` keeps the exact full-vocabulary path for A/B. Short chunks pad the
//      unused candidate slots with `(-1, -inf)` sentinels. `vocab <= CAND_K` keeps the identity candidate list.
__global__ void __launch_bounds__(BLK) ling_dspark_base_topk_kernel(const u16* __restrict__ base, int vocab, int rows,
                                                                    int* __restrict__ cand_ids, float* __restrict__ cand_base) {
    const int chunk = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    if (chunk >= DS_TOPK_CHUNKS || row >= rows) return;
    if (vocab <= 0) return;
    const u16* row_base = base + (size_t)row * vocab;
    if (vocab <= DS_CAND_K) {
        if (chunk != 0) return;
        int* out_ids = cand_ids + (size_t)row * DS_CAND_K;
        float* out_vals = cand_base + (size_t)row * DS_CAND_K;
        for (int i = t; i < vocab; i += BLK) {
            out_ids[i] = i;
            out_vals[i] = bf2f(row_base[i]);
        }
        return;
    }
    const int per = (vocab + DS_TOPK_CHUNKS - 1) / DS_TOPK_CHUNKS;
    const int lo = chunk * per;
    int hi = lo + per;
    if (hi > vocab) hi = vocab;
    const int n = hi > lo ? hi - lo : 0;
    int* out_ids = cand_ids + (size_t)row * DS_CAND_K + (size_t)chunk * DS_TOPK_PER_CHUNK;
    float* out_vals = cand_base + (size_t)row * DS_CAND_K + (size_t)chunk * DS_TOPK_PER_CHUNK;
    if (n <= 0) {
        for (int i = t; i < DS_TOPK_PER_CHUNK; i += BLK) {
            out_ids[i] = -1;
            out_vals[i] = -INFINITY;
        }
        return;
    }
    const int k_target = n < DS_TOPK_PER_CHUNK ? n : DS_TOPK_PER_CHUNK;
    __shared__ u32 hist[BLK / 32][256];
    __shared__ u32 hsum[256];
    __shared__ u32 s_seg_cnt[BLK];
    __shared__ u32 s_thr_hi, s_need_lo, s_thr_lo, s_above, s_tie_rem, s_count_at, s_n_emit;
    const int lane = t & 31, wid = t >> 5;
    const int nit = (n + BLK - 1) / BLK;

    // pass 1: high-byte histogram over the chunk (per-warp private, aggregated per warp with __match_any_sync)
    for (int i = t; i < (BLK / 32) * 256; i += BLK) (&hist[0][0])[i] = 0;
    __syncthreads();
    for (int it = 0; it < nit; ++it) {
        const int j = it * BLK + t;
        const bool in = j < n;
        u32 hb = 0;
        if (in) hb = bf16_order_key(row_base[lo + j]) >> 8;
        const unsigned active = __ballot_sync(0xffffffffu, in);
        if (in) {
            const unsigned m = __match_any_sync(active, hb);
            if (lane == __ffs(m) - 1) atomicAdd(&hist[wid][hb], (u32)__popc(m));
        }
    }
    __syncthreads();
    if (t < 256) {
        u32 s = 0;
#pragma unroll
        for (int w = 0; w < BLK / 32; ++w) s += hist[w][t];
        hsum[t] = s;
    }
    __syncthreads();
    if (t == 0) {
        u32 cum = 0;
        int hb = 0;
        for (int b = 255; b >= 0; --b) {
            const u32 c = hsum[b];
            if (cum + c >= (u32)k_target) {
                hb = b;
                break;
            }
            cum += c;
        }
        s_thr_hi = (u32)hb;
        s_need_lo = (u32)k_target - cum;
    }
    __syncthreads();
    const int hb = (int)s_thr_hi;
    const u32 need_lo = s_need_lo;

    // pass 2: low-byte histogram of the chunk tokens in the threshold high-byte bucket
    for (int i = t; i < (BLK / 32) * 256; i += BLK) (&hist[0][0])[i] = 0;
    __syncthreads();
    for (int it = 0; it < nit; ++it) {
        const int j = it * BLK + t;
        const bool in = j < n;
        u32 key = 0;
        if (in) key = bf16_order_key(row_base[lo + j]);
        const bool sel = in && ((key >> 8) == (u32)hb);
        const unsigned active = __ballot_sync(0xffffffffu, sel);
        if (sel) {
            const u32 lb = key & 0xFFu;
            const unsigned m = __match_any_sync(active, lb);
            if (lane == __ffs(m) - 1) atomicAdd(&hist[wid][lb], (u32)__popc(m));
        }
    }
    __syncthreads();
    if (t < 256) {
        u32 s = 0;
#pragma unroll
        for (int w = 0; w < BLK / 32; ++w) s += hist[w][t];
        hsum[t] = s;
    }
    __syncthreads();
    if (t == 0) {
        u32 cum = 0;
        int lb = 0;
        for (int b = 255; b >= 0; --b) {
            const u32 c = hsum[b];
            if (cum + c >= need_lo) {
                lb = b;
                break;
            }
            cum += c;
        }
        s_thr_lo = (u32)lb;
        s_above = (u32)(k_target - need_lo) + cum;
        s_tie_rem = need_lo - cum;
        s_count_at = hsum[lb];
        s_n_emit = 0;
    }
    __syncthreads();
    const u32 thr = ((u32)hb << 8) | s_thr_lo;
    const u32 tie_rem = s_tie_rem;
    const bool all_at = s_count_at == tie_rem;  // every token at the threshold key fits: emit `>= thr`
    const u32 emit_base = s_above;

    // pad the unused candidate slots of a short chunk with (-1, -inf)
    if (k_target < DS_TOPK_PER_CHUNK) {
        for (int i = k_target + t; i < DS_TOPK_PER_CHUNK; i += BLK) {
            out_ids[i] = -1;
            out_vals[i] = -INFINITY;
        }
    }

    // pass 3: emit every chunk token strictly above the threshold (or `>= thr` when no tie selection is needed)
    for (int j = t; j < n; j += BLK) {
        const u32 key = bf16_order_key(row_base[lo + j]);
        const bool take = all_at ? (key >= thr) : (key > thr);
        if (take) {
            const u32 slot = atomicAdd(&s_n_emit, 1u);
            if (slot < (u32)k_target) {
                out_ids[slot] = lo + j;
                out_vals[slot] = bf2f(row_base[lo + j]);
            }
        }
    }
    __syncthreads();
    if (!all_at) {
        // deterministic lowest-token-id selection among the ties at the threshold key within the chunk
        const int seg_n = (n + BLK - 1) / BLK;
        const int seg_lo = t * seg_n;
        const int seg_hi = seg_lo + seg_n < n ? seg_lo + seg_n : n;
        u32 cnt = 0;
        for (int j = seg_lo; j < seg_hi; ++j)
            if (bf16_order_key(row_base[lo + j]) == thr) ++cnt;
        s_seg_cnt[t] = cnt;
        __syncthreads();
        if (t == 0) {
            u32 acc = 0;
            for (int k = 0; k < BLK; ++k) {
                const u32 c = s_seg_cnt[k];
                s_seg_cnt[k] = acc;
                acc += c;
            }
        }
        __syncthreads();
        const u32 before = s_seg_cnt[t];
        if (before < tie_rem) {
            u32 slot = emit_base + before;
            u32 need = tie_rem - before;
            for (int j = seg_lo; j < seg_hi && need > 0; ++j) {
                if (bf16_order_key(row_base[lo + j]) == thr) {
                    if (slot < (u32)k_target) {
                        out_ids[slot] = lo + j;
                        out_vals[slot] = bf2f(row_base[lo + j]);
                    }
                    ++slot;
                    --need;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 10a-bis. Fused DSpark decode tap scatter: for each row `r` whose `row_slot[r] == target_slot` and non-negative
//          `row_pos[r]`, copies the three staged tap rows `stage0/1/2 [r][hidden]` into the slot's ring rows
//          `tap0/1/2 [(row_pos[r] % cap_taps)][hidden]` in one launch (`grid = (rows, 3)`, 256 threads, uint4).
//          Replaces the per-row, per-tap D2D copies of `model.rs::scatter_dspark_taps`.
__global__ void __launch_bounds__(BLK) ling_dspark_scatter_taps_slot_kernel(
    const u16* __restrict__ stage0, const u16* __restrict__ stage1, const u16* __restrict__ stage2,
    const int* __restrict__ row_slot, const int* __restrict__ row_pos, int rows, int target_slot, int cap_taps, int hidden,
    u16* __restrict__ tap0, u16* __restrict__ tap1, u16* __restrict__ tap2) {
    const int r = blockIdx.x, seg = blockIdx.y, t = threadIdx.x;
    if (r >= rows || seg >= DS_TAPS) return;
    if (row_slot[r] != target_slot) return;
    const int pos = row_pos[r];
    if (pos < 0) return;
    const int at = pos % cap_taps;
    const u16* srcs[DS_TAPS] = {stage0, stage1, stage2};
    u16* dsts[DS_TAPS] = {tap0, tap1, tap2};
    const u16* src = srcs[seg] + (size_t)r * hidden;
    u16* dst = dsts[seg] + (size_t)at * hidden;
    const bool vec = ((hidden & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0);
    if (vec) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const int hu = hidden / 8;
        for (int i = t; i < hu; i += BLK) d4[i] = s4[i];
    } else {
        for (int i = t; i < hidden; i += BLK) dst[i] = src[i];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 10a-ter. Initialize the Markov walk's predecessor token from `step_params[2]` (`anchor_token`) on device, so a
//          captured DSpark block forward has no per-round host-to-device copy.
__global__ void ling_dspark_init_prev_tok_kernel(const int* __restrict__ step_params, int* __restrict__ prev_tok) {
    prev_tok[0] = step_params[2];
}

// ----------------------------------------------------------------------------------------------------------------
// 10b. Candidate-restricted Markov residual score: for each of the `n_cand` candidate ids, evaluates
//      `cand_base[ci] + dot(sh_lat, w2[cand_ids[ci]])` where `sh_lat` is `w1[prev_tok]` (loaded once per CTA), using
//      `uint4` (8 bf16) loads and a warp-per-candidate dot. CTA 0 writes `latent_out = w1[prev_tok]` (bf16). Each CTA
//      writes its best `(value, token)` to `part_val[blockIdx.x]` / `part_tok[blockIdx.x]`, reduced by 10c.
__global__ void __launch_bounds__(BLK) ling_dspark_markov_cand_score_kernel(const int* __restrict__ cand_ids,
                                                                            const float* __restrict__ cand_base, int n_cand,
                                                                            const u16* __restrict__ w1,
                                                                            const u16* __restrict__ w2,
                                                                            const int* __restrict__ prev_tok, int rank,
                                                                            int vocab, float* __restrict__ part_val,
                                                                            int* __restrict__ part_tok,
                                                                            u16* __restrict__ latent_out) {
    extern __shared__ float sh_lat[];
    const int t = threadIdx.x;
    const int pt = prev_tok[0];
    const bool valid = pt >= 0 && pt < vocab && rank > 0;
    const u16* wrow = valid ? w1 + (size_t)pt * rank : nullptr;
    for (int c = t; c < rank; c += BLK) sh_lat[c] = valid ? bf2f(wrow[c]) : 0.f;
    if (blockIdx.x == 0) {
        for (int c = t; c < rank; c += BLK) latent_out[c] = valid ? wrow[c] : (u16)0;
    }
    __syncthreads();
    const int lane = t & 31, wid = t >> 5;
    const int nwarps = gridDim.x * (BLK / 32);
    const int gw = blockIdx.x * (BLK / 32) + wid;
    const bool vec = ((rank & 7) == 0) && (((reinterpret_cast<uintptr_t>(w2)) & 15) == 0);
    float best_v = -INFINITY;
    int best_i = -1;
    for (int ci = gw; ci < n_cand; ci += nwarps) {
        const int tok = cand_ids[ci];
        float acc = 0.f;
        if (tok >= 0 && tok < vocab) {
            const u16* wr = w2 + (size_t)tok * rank;
            if (vec) {
                const uint4* wv = reinterpret_cast<const uint4*>(wr);
                const int nv = rank >> 3;
                for (int v = lane; v < nv; v += 32) acc += dot8_u4_f32(wv[v], sh_lat + v * 8);
            } else {
                for (int c = lane; c < rank; c += 32) acc = fmaf(sh_lat[c], bf2f(wr[c]), acc);
            }
        }
        const float corr = warp_sum_f(acc);
        if (lane == 0) {
            const float val = __fadd_rn(cand_base[ci], corr);
            if (val > best_v || (val == best_v && tok >= 0 && (best_i < 0 || tok < best_i))) {
                best_v = val;
                best_i = tok;
            }
        }
    }
    __shared__ float s_val[BLK / 32];
    __shared__ int s_tok[BLK / 32];
    if (lane == 0) {
        s_val[wid] = best_v;
        s_tok[wid] = best_i;
    }
    __syncthreads();
    if (t == 0) {
        float bv = s_val[0];
        int bi = s_tok[0];
#pragma unroll
        for (int w = 1; w < BLK / 32; ++w) {
            const float v = s_val[w];
            const int ti = s_tok[w];
            if (v > bv || (v == bv && ti >= 0 && (bi < 0 || ti < bi))) {
                bv = v;
                bi = ti;
            }
        }
        part_val[blockIdx.x] = bv;
        part_tok[blockIdx.x] = bi;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 10c. Tail of the fast Markov step: reduces `part_val`/`part_tok` (ties to the lower token id) into `out_tok[0]`
//      (and `prev_tok[0]` when non-null) and runs the confidence head over `[hidden bf16 ; latent bf16]` with the exact
//      256-thread reduction order of `ling_dspark_confidence_kernel`.
__global__ void __launch_bounds__(BLK) ling_dspark_markov_reduce_conf_kernel(const float* __restrict__ part_val,
                                                                              const int* __restrict__ part_tok, int n_part,
                                                                              int* __restrict__ out_tok,
                                                                              int* __restrict__ prev_tok,
                                                                              const u16* __restrict__ hidden,
                                                                              const u16* __restrict__ latent,
                                                                              const float* __restrict__ proj,
                                                                              const float* __restrict__ bias, int hidden_dim,
                                                                              int rank, float* __restrict__ conf_out) {
    const int tid = threadIdx.x;
    float acc = 0.f;
    int k = tid;
    while (k < hidden_dim) {
        acc = __fadd_rn(acc, __fmul_rn(bf2f(hidden[k]), proj[k]));
        k += BLK;
    }
    k = tid;
    while (k < rank) {
        acc = __fadd_rn(acc, __fmul_rn(bf2f(latent[k]), proj[hidden_dim + k]));
        k += BLK;
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
    __shared__ float sm[BLK / 32];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float best_v = -INFINITY;
        int best_i = -1;
        for (int p = 0; p < n_part; ++p) {
            const float v = part_val[p];
            const int ti = part_tok[p];
            if (v > best_v || (v == best_v && ti >= 0 && (best_i < 0 || ti < best_i))) {
                best_v = v;
                best_i = ti;
            }
        }
        out_tok[0] = best_i;
        if (prev_tok != nullptr) prev_tok[0] = best_i;
        float s = sm[0];
#pragma unroll
        for (int w = 1; w < BLK / 32; ++w) s = __fadd_rn(s, sm[w]);
        const float v = __fadd_rn(s, bias[0]);
        conf_out[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 11. Exact argmax over f32 logits (ties to the lower token id), writing the pick to `out_tok[0]` and, when non-null,
//     to `prev_tok[0]` for the next Markov walk step.
__global__ void __launch_bounds__(BLK) ling_dspark_argmax_kernel(const float* __restrict__ logits, int vocab,
                                                                 int* __restrict__ out_tok, int* __restrict__ prev_tok) {
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int bi = -1;
    for (int t = tid; t < vocab; t += BLK) {
        const float v = logits[t];
        if (v > best || (v == best && (bi < 0 || t < bi))) {
            best = v;
            bi = t;
        }
    }
    __shared__ float sv[BLK / 32];
    __shared__ int sa[BLK / 32];
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, m);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (ov > best || (ov == best && oi >= 0 && (bi < 0 || oi < bi))) {
            best = ov;
            bi = oi;
        }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) {
        sv[wid] = best;
        sa[wid] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bidx = sa[0];
        for (int w = 1; w < BLK / 32; ++w) {
            const float v = sv[w];
            const int idx = sa[w];
            if (v > bv || (v == bv && idx >= 0 && (bidx < 0 || idx < bidx))) {
                bv = v;
                bidx = idx;
            }
        }
        out_tok[0] = bidx;
        if (prev_tok != nullptr) prev_tok[0] = bidx;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 12. Confidence head: `sigmoid(dot([h bf16 ; latent bf16], proj f32) + bias f32)` with the fixed 256-thread
//     strided reduction order of `gb_dspark_confidence` (warp butterfly 16..1, then warp sums in order).
__global__ void __launch_bounds__(BLK) ling_dspark_confidence_kernel(const u16* __restrict__ hidden, const u16* __restrict__ latent,
                                                                     const float* __restrict__ proj, const float* __restrict__ bias,
                                                                     int hidden_dim, int rank, float* __restrict__ out) {
    const int tid = threadIdx.x;
    float acc = 0.f;
    int k = tid;
    while (k < hidden_dim) {
        acc = __fadd_rn(acc, __fmul_rn(bf2f(hidden[k]), proj[k]));
        k += BLK;
    }
    k = tid;
    while (k < rank) {
        acc = __fadd_rn(acc, __fmul_rn(bf2f(latent[k]), proj[hidden_dim + k]));
        k += BLK;
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
    __shared__ float sm[BLK / 32];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = sm[0];
        for (int w = 1; w < BLK / 32; ++w) s = __fadd_rn(s, sm[w]);
        const float v = __fadd_rn(s, bias[0]);
        out[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
    }
}

}  // namespace

GB_EXPORT int gb_ling_dspark_rope(void* x, const float* cos_tbl, const float* sin_tbl, int rows, int heads, int head_stride,
                                  void* stream) {
    if (x == nullptr || cos_tbl == nullptr || sin_tbl == nullptr) return ERR_INVALID;
    if (rows <= 0 || heads <= 0) return 0;
    if (rows > DS_MAX_ROWS || head_stride < DS_RDIM) return ERR_INVALID;
    dim3 grid((unsigned)rows, (unsigned)heads);
    ling_dspark_rope_kernel<<<grid, DS_FREQ, 0, gb_stream(stream)>>>((u16*)x, cos_tbl, sin_tbl, rows, heads, head_stride);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_rope_pos(void* x, const float* inv_freq, int start_pos, int rows, int heads, int head_stride,
                                      void* stream) {
    if (x == nullptr || inv_freq == nullptr) return ERR_INVALID;
    if (rows <= 0 || heads <= 0) return 0;
    if (start_pos < 0 || rows > DS_MAX_ROWS || head_stride < DS_RDIM) return ERR_INVALID;
    ling_dspark_rope_pos_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((u16*)x, inv_freq, nullptr, start_pos, rows, heads, head_stride);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_rope_pos_dev(void* x, const float* inv_freq, const int* step_params, int rows, int heads,
                                          int head_stride, void* stream) {
    if (x == nullptr || inv_freq == nullptr || step_params == nullptr) return ERR_INVALID;
    if (rows <= 0 || heads <= 0) return 0;
    if (rows > DS_MAX_ROWS || head_stride < DS_RDIM) return ERR_INVALID;
    ling_dspark_rope_pos_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((u16*)x, inv_freq, step_params, 0, rows, heads, head_stride);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_attn(const void* q, const void* k_ring, const void* v_ring, int ring_len, const int* row_pos,
                                      int rows, int key_len, int window, int causal, float scale, void* out, void* stream) {
    if (q == nullptr || k_ring == nullptr || v_ring == nullptr || row_pos == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || ring_len <= 0 || window <= 0 || window > DS_WINDOW) return ERR_INVALID;
    dim3 grid((unsigned)rows, DS_HEADS);
    ling_dspark_swa_attn_kernel<<<grid, BLK, 0, gb_stream(stream)>>>((const u16*)q, (const u16*)k_ring, (const u16*)v_ring,
                                                                     ring_len, row_pos, nullptr, 0, rows, key_len, window, causal,
                                                                     scale, (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_attn_range(const void* q, const void* k_ring, const void* v_ring, int ring_len, int start_pos,
                                            int rows, int key_len, int window, int causal, float scale, void* out,
                                            void* stream) {
    if (q == nullptr || k_ring == nullptr || v_ring == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (start_pos < 0 || rows > DS_MAX_ROWS || ring_len <= 0 || window <= 0 || window > DS_WINDOW) return ERR_INVALID;
    dim3 grid((unsigned)rows, DS_HEADS);
    ling_dspark_swa_attn_kernel<<<grid, BLK, 0, gb_stream(stream)>>>((const u16*)q, (const u16*)k_ring, (const u16*)v_ring,
                                                                     ring_len, nullptr, nullptr, start_pos, rows, key_len, window,
                                                                     causal, scale, (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_attn_dev(const void* q, const void* k_ring, const void* v_ring, int ring_len, int window,
                                          const int* step_params, int rows, int causal, float scale, void* out, void* stream) {
    if (q == nullptr || k_ring == nullptr || v_ring == nullptr || step_params == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || ring_len <= 0 || window <= 0 || window > DS_WINDOW) return ERR_INVALID;
    dim3 grid((unsigned)rows, DS_HEADS);
    ling_dspark_swa_attn_kernel<<<grid, BLK, 0, gb_stream(stream)>>>((const u16*)q, (const u16*)k_ring, (const u16*)v_ring,
                                                                     ring_len, nullptr, step_params, 0, rows, 0, window, causal, scale,
                                                                     (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_kv_put(const void* k_rows, const void* v_rows, const int* row_pos, int rows, int ring_len,
                                        void* k_ring, void* v_ring, void* stream) {
    if (k_rows == nullptr || v_rows == nullptr || row_pos == nullptr || k_ring == nullptr || v_ring == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || ring_len <= 0) return ERR_INVALID;
    ling_dspark_swa_kv_put_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)k_rows, (const u16*)v_rows, row_pos, nullptr, 0,
                                                                       rows, ring_len, (u16*)k_ring, (u16*)v_ring);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_kv_put_range(const void* k_rows, const void* v_rows, int start_pos, int rows, int ring_len,
                                              void* k_ring, void* v_ring, void* stream) {
    if (k_rows == nullptr || v_rows == nullptr || k_ring == nullptr || v_ring == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (start_pos < 0 || rows > DS_MAX_ROWS || ring_len <= 0) return ERR_INVALID;
    ling_dspark_swa_kv_put_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)k_rows, (const u16*)v_rows, nullptr, nullptr,
                                                                       start_pos, rows, ring_len, (u16*)k_ring, (u16*)v_ring);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_swa_kv_put_dev(const void* k_rows, const void* v_rows, const int* step_params, int rows,
                                            int ring_len, void* k_ring, void* v_ring, void* stream) {
    if (k_rows == nullptr || v_rows == nullptr || step_params == nullptr || k_ring == nullptr || v_ring == nullptr)
        return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || ring_len <= 0) return ERR_INVALID;
    ling_dspark_swa_kv_put_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)k_rows, (const u16*)v_rows, nullptr,
                                                                       step_params, 0, rows, ring_len, (u16*)k_ring, (u16*)v_ring);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_init_prev_tok_dev(const int* step_params, void* prev_tok, void* stream) {
    if (step_params == nullptr || prev_tok == nullptr) return ERR_INVALID;
    ling_dspark_init_prev_tok_kernel<<<1, 1, 0, gb_stream(stream)>>>(step_params, (int*)prev_tok);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_head_gate(void* out, const float* gate, int rows, void* stream) {
    if (out == nullptr || gate == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS) return ERR_INVALID;
    dim3 grid((unsigned)rows, DS_HEADS);
    ling_dspark_head_gate_kernel<<<grid, DS_V, 0, gb_stream(stream)>>>((u16*)out, gate, rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_concat_taps(const void* t0, const void* t1, const void* t2, int rows, void* out, void* stream) {
    if (t0 == nullptr || t1 == nullptr || t2 == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS) return ERR_INVALID;
    ling_dspark_concat_taps_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)t0, (const u16*)t1, (const u16*)t2, rows,
                                                                       (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_gather_concat_taps(const void* tap0, const void* tap1, const void* tap2, int start_pos, int cap_taps,
                                                int chunk, int hidden, void* out, void* stream) {
    if (tap0 == nullptr || tap1 == nullptr || tap2 == nullptr || out == nullptr) return ERR_INVALID;
    if (chunk <= 0) return 0;
    if (start_pos < 0 || cap_taps <= 0 || chunk > DS_MAX_ROWS || hidden <= 0) return ERR_INVALID;
    ling_dspark_gather_concat_taps_kernel<<<chunk, BLK, 0, gb_stream(stream)>>>(
        (const u16*)tap0, (const u16*)tap1, (const u16*)tap2, start_pos, cap_taps, chunk, hidden, (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_build_rows(const void* anchor, const void* mask, int rows, int hidden, void* out, void* stream) {
    if (anchor == nullptr || mask == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || hidden <= 0) return ERR_INVALID;
    ling_dspark_build_rows_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)anchor, (const u16*)mask, rows, hidden, (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_kv_split(const void* kv, int rows, int stride, int latent_dim, int rdim, void* lat_out, void* krot_out,
                                      void* stream) {
    if (kv == nullptr || lat_out == nullptr || krot_out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || stride < latent_dim + rdim || latent_dim <= 0 || rdim <= 0) return ERR_INVALID;
    ling_dspark_kv_split_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)kv, rows, stride, latent_dim, rdim, (u16*)lat_out,
                                                                     (u16*)krot_out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_kv_assemble(const void* kvb, const void* krot, int rows, int heads, int nope, int vdim, int rdim,
                                         void* k_rows, void* v_rows, void* stream) {
    if (kvb == nullptr || krot == nullptr || k_rows == nullptr || v_rows == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || heads <= 0 || nope <= 0 || vdim <= 0 || rdim <= 0) return ERR_INVALID;
    ling_dspark_kv_assemble_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const u16*)kvb, (const u16*)krot, rows, heads, nope, vdim, rdim,
                                                                        (u16*)k_rows, (u16*)v_rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_weighted_add(void* acc, const void* y, float w, int n, int first, void* stream) {
    if (acc == nullptr || y == nullptr) return ERR_INVALID;
    if (n <= 0) return 0;
    const unsigned nb = (unsigned)((n + BLK - 1) / BLK);
    ling_dspark_weighted_add_kernel<<<nb, BLK, 0, gb_stream(stream)>>>((u16*)acc, (const u16*)y, w, n, first);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_markov_logits(const void* base, const void* w1, const void* w2, const void* prev_tok, int rank, int vocab,
                                           void* out, void* latent_out, void* stream) {
    if (base == nullptr || w1 == nullptr || w2 == nullptr || prev_tok == nullptr || out == nullptr || latent_out == nullptr)
        return ERR_INVALID;
    if (vocab <= 0) return 0;
    if (rank <= 0 || rank > 4096) return ERR_INVALID;
    const unsigned nb = (unsigned)((vocab + BLK - 1) / BLK);
    ling_dspark_markov_logits_kernel<<<nb, BLK, (size_t)rank * sizeof(float), gb_stream(stream)>>>(
        (const u16*)base, (const u16*)w1, (const u16*)w2, (const int*)prev_tok, rank, vocab, (float*)out, (u16*)latent_out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_scatter_taps_slot(const void* stage0, const void* stage1, const void* stage2,
                                               const int* row_slot, const int* row_pos, int rows, int target_slot,
                                               int cap_taps, int hidden, void* tap0, void* tap1, void* tap2,
                                               void* stream) {
    if (stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || row_slot == nullptr || row_pos == nullptr ||
        tap0 == nullptr || tap1 == nullptr || tap2 == nullptr)
        return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > DS_MAX_ROWS || target_slot < 0 || cap_taps <= 0 || hidden <= 0) return ERR_INVALID;
    dim3 grid((unsigned)rows, DS_TAPS);
    ling_dspark_scatter_taps_slot_kernel<<<grid, BLK, 0, gb_stream(stream)>>>(
        (const u16*)stage0, (const u16*)stage1, (const u16*)stage2, row_slot, row_pos, rows, target_slot, cap_taps, hidden,
        (u16*)tap0, (u16*)tap1, (u16*)tap2);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_base_topk(const void* base, int vocab, int rows, void* cand_ids, void* cand_base, void* stream) {
    if (base == nullptr || cand_ids == nullptr || cand_base == nullptr) return ERR_INVALID;
    if (rows <= 0 || vocab <= 0) return 0;
    if (rows > DS_MAX_ROWS || vocab < 0) return ERR_INVALID;
    dim3 grid(DS_TOPK_CHUNKS, (unsigned)rows);
    ling_dspark_base_topk_kernel<<<grid, BLK, 0, gb_stream(stream)>>>((const u16*)base, vocab, rows, (int*)cand_ids,
                                                                     (float*)cand_base);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_markov_cand_score(const void* cand_ids, const void* cand_base, int n_cand, const void* w1,
                                               const void* w2, const void* prev_tok, int rank, int vocab, void* part_val,
                                               void* part_tok, int n_part, void* latent_out, void* stream) {
    if (cand_ids == nullptr || cand_base == nullptr || w1 == nullptr || w2 == nullptr || prev_tok == nullptr || part_val == nullptr ||
        part_tok == nullptr || latent_out == nullptr)
        return ERR_INVALID;
    if (n_cand <= 0 || vocab <= 0) return 0;
    if (n_cand > DS_CAND_K || rank <= 0 || rank > 4096 || n_part <= 0 || n_part > DS_MAX_PART) return ERR_INVALID;
    ling_dspark_markov_cand_score_kernel<<<n_part, BLK, (size_t)rank * sizeof(float), gb_stream(stream)>>>(
        (const int*)cand_ids, (const float*)cand_base, n_cand, (const u16*)w1, (const u16*)w2, (const int*)prev_tok, rank, vocab,
        (float*)part_val, (int*)part_tok, (u16*)latent_out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_markov_reduce_conf(const void* part_val, const void* part_tok, int n_part, void* out_tok,
                                                void* prev_tok, const void* hidden, const void* latent, const void* proj,
                                                const void* bias, int hidden_dim, int rank, void* conf_out, void* stream) {
    if (part_val == nullptr || part_tok == nullptr || out_tok == nullptr || hidden == nullptr || latent == nullptr ||
        proj == nullptr || bias == nullptr || conf_out == nullptr)
        return ERR_INVALID;
    if (n_part <= 0 || n_part > DS_MAX_PART || hidden_dim <= 0 || rank < 0) return ERR_INVALID;
    ling_dspark_markov_reduce_conf_kernel<<<1, BLK, 0, gb_stream(stream)>>>(
        (const float*)part_val, (const int*)part_tok, n_part, (int*)out_tok, (int*)prev_tok, (const u16*)hidden,
        (const u16*)latent, (const float*)proj, (const float*)bias, hidden_dim, rank, (float*)conf_out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_argmax(const void* logits, int vocab, void* out_tok, void* prev_tok, void* stream) {
    if (logits == nullptr || out_tok == nullptr) return ERR_INVALID;
    if (vocab <= 0) return 0;
    ling_dspark_argmax_kernel<<<1, BLK, 0, gb_stream(stream)>>>((const float*)logits, vocab, (int*)out_tok, (int*)prev_tok);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_dspark_confidence(const void* hidden, const void* latent, const void* proj, const void* bias, int hidden_dim,
                                        int rank, void* out, void* stream) {
    if (hidden == nullptr || latent == nullptr || proj == nullptr || bias == nullptr || out == nullptr) return ERR_INVALID;
    if (hidden_dim <= 0 || rank < 0) return ERR_INVALID;
    ling_dspark_confidence_kernel<<<1, BLK, 0, gb_stream(stream)>>>(
        (const u16*)hidden, (const u16*)latent, (const float*)proj, (const float*)bias, hidden_dim, rank, (float*)out);
    return GB_CHECK_LAUNCH();
}
