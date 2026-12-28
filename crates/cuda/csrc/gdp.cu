// gb-nvcc: --fmad=false
// Gated DeltaProduct (GDP) mixer kernels: a gated delta rule with three Householder-style updates per token.
// Shape: H heads, key dim 128, value dim 64, 3 updates per token, causal conv kernel 4 over H * 704 channels laid out
// [q Hx128 | k Hx3x128 | v Hx3x64] (k and v head-major, then update). H is a template parameter: 24 (NemoChonk Nano), 40
// (NemoChonk Flash) and 20 (one of two ranks' heads of Flash). Nothing is reduced across heads, so a call over a subset of
// the heads gives those heads the bits of the call over all of them. The byte counts below are for 24 heads.
//
// Per token and head, on the state S [64 value rows][128 keys] (fp32):
//   S = S * g                                   (g = exp(log decay), once, folded into the first update; a model with a
//                                                lower bound on its log decay takes max(log decay, bound))
//   for j in 0..3:  e = (v_j - S k_j) * beta_j;  S = S + e k_j^T
//   o = S q                                     (read once, after the third update)
// q and each k_j are l2-normalised in fp32 (x / sqrt(sum x^2 + 1e-6)); q is then scaled by 128^-0.5. They stay fp32.
//
// The arithmetic was written from the model's published parameters and a reading of the model vendor's Apache-2.0 reference
// server (arithmetic only; no code is taken from it). The layout of this file (a `pre` kernel that writes a record, a
// window kernel that never writes the committed state, a commit that replays the accepted rows, a sequential prefill chain)
// follows crates/cuda/csrc/gdn.cu, which is in part a port of TensorFold (MIT). See THIRD_PARTY_NOTICES.md.
//
// ONE arithmetic, everywhere. The file is compiled with --fmad=false: the compiler fuses nothing, and the recurrence fuses
// exactly where it is written to (__fmaf_rn). For a value row s and a key k (or q), in every kernel:
//   decay        s[i] = s[i] * g                                           first update of a token only
//   lane sums    p[l] = fma(s[4l+3], k[4l+3], fma(s[4l+2], k[4l+2], fma(s[4l+1], k[4l+1], s[4l] * k[4l])))   l in 0..32
//   butterfly    for m in 16, 8, 4, 2, 1:  p[l] = p[l] + p[l ^ m]          (the dot product is p[0])
//   update       delta = (v - dot) * beta;   s[i] = fma(k[i], delta, s[i])
// The prep (conv, SiLU, l2norm, gates) and the output norm fuse nothing.
// The decode kernels hold a value row across a warp (lane l owns keys 4l..4l+3) and run the butterfly with shuffles. The
// prefill chain holds a value row in TPR threads (thread `part` owns lanes l with l % TPR == part), runs the levels
// m >= TPR inside the thread and the levels m < TPR with shuffles. Addition is commutative, so both give the same bits:
// a prefill of n rows, cut anywhere, leaves the outputs and the state that n serial decode steps leave, bit for bit.
// Nothing is reduced across value rows, heads, rows of the batch or sequences.
//
// State pools (per layer, indexed by slot):
//   S    f32  [slots][24 heads][64 value rows][128 keys]      786,432 bytes a slot
//   conv bf16 [slots][3][16896]                               101,376 bytes a slot (last 3 pre-conv rows, oldest first)
// Sequences: seq_start i32 [n_seq + 1] (row offsets), slot i32 [n_seq]. Slots within one launch that writes the pools
// (commit, prefill, a window with an owed commit) must be distinct.
#include <type_traits>

#include "common.cuh"

namespace {

constexpr int DK = 128;                       // key dim
constexpr int DV = 64;                        // value dim
constexpr int NS = 3;                         // updates per token
constexpr int KEEP = 3;                       // conv history rows
constexpr size_t S_HEAD = (size_t)DV * DK;    // floats of one head's state

// The widths that follow from the head count.
template <int HEADS>
struct Shape {
    static constexpr int H = HEADS;                     // heads (query/key heads == value heads)
    static constexpr int QD = H * DK;                   // 3072 | 5120 | 2560   (24 | 40 | 20 heads)
    static constexpr int KD = H * NS * DK;              // 9216 | 15360 | 7680
    static constexpr int VD = H * NS * DV;              // 4608 | 7680 | 3840
    static constexpr int OD = H * DV;                   // 1536 | 2560 | 1280: the core output and the gate
    static constexpr int CONV = QD + KD + VD;           // 16896 | 28160 | 14080
    static constexpr int NUNITS = CONV / 128;           // 132 | 220 | 110 units of 128 channels: H q, 3 H k, 1.5 H v
    static constexpr int Q_UNITS = QD / 128;
    static constexpr int K_UNITS = KD / 128;
    static constexpr size_t S_SLOT = (size_t)H * S_HEAD;
    static_assert(CONV % 256 == 0 && H % 4 == 0, "the conv commit takes 256 channels a block, the output norm 4 heads");
};
static_assert(Shape<24>::CONV == 16896 && Shape<40>::CONV == 28160 && Shape<20>::CONV == 14080, "the models' conv channels");
constexpr float Q_SCALE = 0.08838834764831845f;  // 128^-0.5
constexpr float L2_EPS = 1e-6f;
static_assert(DK == 128 && DV % 8 == 0, "a warp lane owns 4 keys; value rows tile by 2, 4 or 8 a warp");

__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&x)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
    x[0] = __low2float(a);
    x[1] = __high2float(a);
    x[2] = __low2float(b);
    x[3] = __high2float(b);
}

__device__ __forceinline__ void store4(__nv_bfloat16* p, const float (&x)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(x[0], x[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(x[2], x[3]);
    uint2 w;
    w.x = *reinterpret_cast<const unsigned*>(&a);
    w.y = *reinterpret_cast<const unsigned*>(&b);
    *reinterpret_cast<uint2*>(p) = w;
}

__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// A lane's part of a value row's dot product: four products, the last three fused into the running sum.
__device__ __forceinline__ float lane_dot(float s0, float s1, float s2, float s3, float k0, float k1, float k2, float k3) {
    return __fmaf_rn(s3, k3, __fmaf_rn(s2, k2, __fmaf_rn(s1, k1, s0 * k0)));
}

// The butterfly over the 32 lanes of a warp: every lane ends with the full sum.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x = x + __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

// The sequence a global row belongs to: the largest s with seq_start[s] <= row (empty sequences are skipped).
__device__ __forceinline__ int find_seq(const int* __restrict__ seq_start, int n_seq, int row) {
    int lo = 0, hi = n_seq - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (seq_start[mid] <= row) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// ---------------------------------------------------------------------------------------------------------------
// pre: depthwise causal conv over [3 stored rows; the sequence's rows] + silu (one rounding to bf16), then
//   q units: l2norm, scale, fp32 out; the unit's lane 0 also writes the head's decay g
//   k units: l2norm, fp32 out; the unit's lane 0 also writes beta of its (head, update)
//   v units: bf16 out
// One warp per (row, 128-channel unit), 4 channels a lane; a block of 4 units walks up to PRE_ROWS rows. A row reads only
// its own sequence's rows and pool slot.
// ---------------------------------------------------------------------------------------------------------------
// Rows a block of the prep walks. Measured on a GB10: 16 changes nothing for a 4,096-row prefill (the prep is bound by its
// reads and writes) and costs a 4-row window 50%, so a block takes one row.
constexpr int PRE_ROWS = 1;

// FLOORED: the log decay is bounded below by `floor`.
template <int HEADS, bool FLOORED>
__global__ void __launch_bounds__(128) pre_kernel(
        const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
        const __nv_bfloat16* __restrict__ conv_w, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start, const int* __restrict__ slot,
        int n_seq, float* __restrict__ q, float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g,
        float* __restrict__ beta, __nv_bfloat16* __restrict__ cqk, float* __restrict__ nrms, int rows, float floor) {
    using D = Shape<HEADS>;
    constexpr int H = D::H, QD = D::QD, KD = D::KD, VD = D::VD, CONV = D::CONV, Q_UNITS = D::Q_UNITS, K_UNITS = D::K_UNITS;
    const int unit = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if constexpr (D::NUNITS % 4 != 0) {
        if (unit >= D::NUNITS) return;  // the last block's warps past the last unit
    }
    // a block walks PRE_ROWS rows of its 4 units (each row is independent; the walk only saves block launches)
    for (int row = blockIdx.x * PRE_ROWS, end = min(rows, row + PRE_ROWS); row < end; ++row) {
        const int seq = find_seq(seq_start, n_seq, row);
        const int start = seq_start[seq], lt = row - start;
        const size_t pool = (size_t)slot[seq] * KEEP;
        const int ch0 = unit * 128 + lane * 4;

        // w[c][j] is tap j of channel ch0 + c; tap j multiplies x[t - 3 + j], accumulated oldest first.
        float w[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) load4(conv_w + (size_t)(ch0 + c) * 4, w[c]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x[4];
            const int idx = lt - 3 + j;
            if (idx >= 0) load4(qkv + (size_t)(start + idx) * CONV + ch0, x);
            else load4(conv_pool + (pool + 3 + idx) * CONV + ch0, x);
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = acc[c] + x[c] * w[c][j];
        }
        float c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = round_bf16(acc[i] / (1.0f + expf(-acc[i])));

        if (unit < Q_UNITS + K_UNITS) {
            const float ss = warp_sum(((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]) + c[3] * c[3]);
            const float nrm = sqrtf(ss + L2_EPS);
            const bool is_q = unit < Q_UNITS;
            if (cqk) {
                // the compact record of the prefill: the bf16 conv output and the unit's norm; the chain divides while staging
                store4(cqk + (size_t)row * (QD + KD) + ch0, c);
                if (lane == 0) nrms[(size_t)row * (Q_UNITS + K_UNITS) + unit] = nrm;
            }
            float4 out;
            out.x = c[0] / nrm; out.y = c[1] / nrm; out.z = c[2] / nrm; out.w = c[3] / nrm;
            if (is_q) {
                out.x = out.x * Q_SCALE; out.y = out.y * Q_SCALE; out.z = out.z * Q_SCALE; out.w = out.w * Q_SCALE;
                if (!cqk) *reinterpret_cast<float4*>(q + ((size_t)row * H + unit) * DK + lane * 4) = out;
                if (lane == 0) {
                    const float av = __bfloat162float(a[(size_t)row * H + unit]) + dt_bias[unit];
                    const float sp = av > 20.0f ? av : log1pf(expf(av));
                    float ld = -expf(a_log[unit]) * sp;
                    if constexpr (FLOORED) ld = ld < floor ? floor : ld;
                    g[(size_t)row * H + unit] = expf(ld);
                }
            } else {
                const int ku = unit - Q_UNITS;  // head * 3 + update
                if (!cqk) *reinterpret_cast<float4*>(k + ((size_t)row * H * NS + ku) * DK + lane * 4) = out;
                if (lane == 0) {
                    const float bv = __bfloat162float(b[(size_t)row * H * NS + ku]);
                    beta[(size_t)row * H * NS + ku] = 1.0f / (1.0f + expf(-bv));
                }
            }
        } else {
            store4(v + (size_t)row * VD + (size_t)(unit - Q_UNITS - K_UNITS) * 128 + lane * 4, c);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The decode-path token (window and commit replay): the routine that advances state. A warp holds R value rows, lane l
// the keys 4l..4l+3 of each.
// ---------------------------------------------------------------------------------------------------------------
template <int H, int R>
struct RowIn {
    float q[4], k[NS][4], v[NS][R], g, beta[NS];

    __device__ __forceinline__ void load(const float* qp, const float* kp, const __nv_bfloat16* vp, const float* gp,
                                         const float* bp, int row, int head, int value0, int lane) {
        const size_t rh = (size_t)row * H + head;
        if (qp) {
            const float4 t = *reinterpret_cast<const float4*>(qp + rh * DK + lane * 4);
            q[0] = t.x; q[1] = t.y; q[2] = t.z; q[3] = t.w;
        }
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            const float4 t = *reinterpret_cast<const float4*>(kp + (rh * NS + j) * DK + lane * 4);
            k[j][0] = t.x; k[j][1] = t.y; k[j][2] = t.z; k[j][3] = t.w;
#pragma unroll
            for (int r = 0; r < R; ++r) v[j][r] = __bfloat162float(vp[(rh * NS + j) * DV + value0 + r]);
            beta[j] = bp[rh * NS + j];
        }
        g = gp[rh];
    }
};

template <int H, int R>
__device__ __forceinline__ void token(float (&s)[R][4], const RowIn<H, R>& in) {
#pragma unroll
    for (int j = 0; j < NS; ++j) {
        float mem[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (j == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[r][i] = s[r][i] * in.g;
            }
            mem[r] = lane_dot(s[r][0], s[r][1], s[r][2], s[r][3], in.k[j][0], in.k[j][1], in.k[j][2], in.k[j][3]);
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
#pragma unroll
            for (int r = 0; r < R; ++r) mem[r] = mem[r] + __shfl_xor_sync(0xffffffffu, mem[r], m);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float delta = (in.v[j][r] - mem[r]) * in.beta[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) s[r][i] = __fmaf_rn(in.k[j][i], delta, s[r][i]);
        }
    }
}

// o[r] = S[r] . q on the state after the third update; every lane ends with the full sum.
template <int R>
__device__ __forceinline__ void readout(const float (&s)[R][4], const float (&q)[4], float (&out)[R]) {
#pragma unroll
    for (int r = 0; r < R; ++r) out[r] = lane_dot(s[r][0], s[r][1], s[r][2], s[r][3], q[0], q[1], q[2], q[3]);
#pragma unroll
    for (int m = 16; m; m >>= 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) out[r] = out[r] + __shfl_xor_sync(0xffffffffu, out[r], m);
    }
}

template <int R>
__device__ __forceinline__ void load_state(float (&s)[R][4], const float* base, int value0, int lane) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 t = *reinterpret_cast<const float4*>(base + (size_t)(value0 + r) * DK + lane * 4);
        s[r][0] = t.x; s[r][1] = t.y; s[r][2] = t.z; s[r][3] = t.w;
    }
}

template <int R>
__device__ __forceinline__ void store_state(float* base, const float (&s)[R][4], int value0, int lane) {
#pragma unroll
    for (int r = 0; r < R; ++r)
        *reinterpret_cast<float4*>(base + (size_t)(value0 + r) * DK + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
}

constexpr int W_STEP = 4;  // warps per block of the window and commit kernels

// The previous window's commit, still owed for the sequences of this launch: for sequence i, the first keep[i] rows of its
// previous window (rows row0[i].. of that window's record, which holds `rows` rows) have not yet been replayed into S.
// len[i] is the sequence's length in that window: keep[i] is clamped to it, as commit_kernel clamps it, and to the rows the
// record holds from row0[i] (a row0 outside the record owes nothing). The sequences of this launch need not be the previous
// window's, nor in its order: each entry describes its own sequence. keep == nullptr: nothing owed.
struct Owed {
    const float* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const int* row0;
    const int* len;
    const int* keep;
    int rows;
};

// window: the committed state is read into registers and never written, except for a commit the previous window still
// owes (`ow`): then the block first replays those rows with the same token() (the loop commit_kernel runs), stores the
// committed state back, and goes on with this window from it (a sequence with no rows this round still gets its owed
// rows replayed, so an empty window never drops a commit). Each thread stores exactly the floats it loaded and no two
// blocks share a (slot, head, value row), so the in-place store cannot race. R (value rows a warp) only changes occupancy.
template <int H, int R>
__global__ void __launch_bounds__(32 * W_STEP) window_kernel(
        const float* __restrict__ q, const float* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ S,
        const int* __restrict__ seq_start, const int* __restrict__ slot, __nv_bfloat16* __restrict__ o, Owed ow) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int value0 = (blockIdx.x * W_STEP + warp) * R;
    const int begin = seq_start[seq], end = seq_start[seq + 1];
    const int owed0 = ow.keep ? ow.row0[seq] : 0;
    const int n = ow.keep && owed0 >= 0 ? min(max(ow.keep[seq], 0), min(ow.len[seq], ow.rows - owed0)) : 0;
    if (end <= begin && n <= 0) return;
    float* base = S + (size_t)slot[seq] * Shape<H>::S_SLOT + (size_t)head * S_HEAD;
    float s[R][4];
    load_state<R>(s, base, value0, lane);
    if (n > 0) {
        RowIn<H, R> nx;
        nx.load(nullptr, ow.k, ow.v, ow.g, ow.beta, owed0, head, value0, lane);
        for (int j = 0; j < n; ++j) {
            const RowIn<H, R> in = nx;
            if (j + 1 < n) nx.load(nullptr, ow.k, ow.v, ow.g, ow.beta, owed0 + j + 1, head, value0, lane);
            token<H, R>(s, in);
        }
        store_state<R>(base, s, value0, lane);
    }
    if (end <= begin) return;
    RowIn<H, R> next;
    next.load(q, k, v, g, beta, begin, head, value0, lane);
    for (int row = begin; row < end; ++row) {
        const RowIn<H, R> in = next;
        if (row + 1 < end) next.load(q, k, v, g, beta, row + 1, head, value0, lane);
        token<H, R>(s, in);
        float out[R];
        readout<R>(s, in.q, out);
        if (lane < R) {
            float x = out[0];
#pragma unroll
            for (int r = 1; r < R; ++r) x = lane == r ? out[r] : x;
            o[((size_t)row * H + head) * DV + value0 + lane] = __float2bfloat16_rn(x);
        }
    }
}

// commit (state): replay the first keep rows of each sequence with the same token(), writing S back in place.
template <int H, int R>
__global__ void __launch_bounds__(32 * W_STEP) commit_kernel(
        const float* __restrict__ k, const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
        const float* __restrict__ beta, float* S, const int* __restrict__ seq_start, const int* __restrict__ slot,
        const int* __restrict__ keep) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int value0 = (blockIdx.x * W_STEP + warp) * R;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    const int n = min(max(keep[seq], 0), len);
    if (n <= 0) return;
    float* base = S + (size_t)slot[seq] * Shape<H>::S_SLOT + (size_t)head * S_HEAD;
    float s[R][4];
    load_state<R>(s, base, value0, lane);
    RowIn<H, R> next;
    next.load(nullptr, k, v, g, beta, begin, head, value0, lane);
    for (int j = 0; j < n; ++j) {
        const RowIn<H, R> in = next;
        if (j + 1 < n) next.load(nullptr, k, v, g, beta, begin + j + 1, head, value0, lane);
        token<H, R>(s, in);
    }
    store_state<R>(base, s, value0, lane);
}

// commit (conv): new history = last 3 rows of concat(old 3 rows, the sequence's first keep pre-conv rows). One thread owns
// one (sequence, channel): it reads every source value before writing. keep == nullptr: all rows of the sequence (prefill).
template <int HEADS>
__global__ void __launch_bounds__(256) conv_commit_kernel(
        const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep) {
    constexpr int CONV = Shape<HEADS>::CONV;
    const int seq = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    const int n = keep ? min(max(keep[seq], 0), len) : len;
    if (n <= 0 || ch >= CONV) return;
    __nv_bfloat16* pool = conv_pool + (size_t)slot[seq] * KEEP * CONV + ch;
    __nv_bfloat16 nw[KEEP];
#pragma unroll
    for (int i = 0; i < KEEP; ++i) {
        const int e = n + i;  // index into concat(old 3 rows, the kept rows)
        nw[i] = e < KEEP ? pool[(size_t)e * CONV] : qkv[(size_t)(begin + e - KEEP) * CONV + ch];
    }
#pragma unroll
    for (int i = 0; i < KEEP; ++i) pool[(size_t)i * CONV] = nw[i];
}

// ---------------------------------------------------------------------------------------------------------------
// prefill chain: the sequential recurrence with the state in registers, TPR threads a value row, each holding the
// 32 / TPR lanes l with l % TPR == part (128 / TPR keys); rows staged through shared memory STEPS at a time. The
// arithmetic is token()'s and readout()'s, op for op (see the header): levels m >= TPR of the butterfly run inside the
// thread, levels m < TPR with shuffles. ROWS, TPR and STEPS only trade shared memory, registers and occupancy.
// ---------------------------------------------------------------------------------------------------------------
template <int HEADS, int ROWS, int TPR, int STEPS>
__global__ void __launch_bounds__(TPR * ROWS) chain_kernel(
        const __nv_bfloat16* __restrict__ cqk, const float* __restrict__ nrms, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ S,
        const int* __restrict__ seq_start, const int* __restrict__ slot, __nv_bfloat16* __restrict__ o) {
    using D = Shape<HEADS>;
    constexpr int H = D::H, QD = D::QD, KD = D::KD, Q_UNITS = D::Q_UNITS, K_UNITS = D::K_UNITS;
    constexpr int NT = TPR * ROWS;   // threads a block
    constexpr int J = 32 / TPR;      // lanes (float4s of a key row) a thread owns: lane TPR * j + part
    static_assert(NT % 32 == 0 && (TPR & (TPR - 1)) == 0 && TPR <= 32 && DV % ROWS == 0, "whole warps; a power-of-two split of the lanes");
    __shared__ float4 ks[STEPS][NS][DK / 4], qs[STEPS][DK / 4];
    __shared__ float gs[STEPS], bs[STEPS][NS];
    __shared__ __nv_bfloat16 vs[STEPS][NS][ROWS];
    static_assert(sizeof(ks) + sizeof(qs) + sizeof(gs) + sizeof(bs) + sizeof(vs) <= 48 * 1024,
                  "prefill staging must stay within the static shared-memory limit");
    const int head = blockIdx.x, seq = blockIdx.z;
    const int begin = seq_start[seq], W = seq_start[seq + 1] - begin;
    if (W <= 0) return;
    const int row0 = blockIdx.y * ROWS, lrow = threadIdx.x / TPR, row = row0 + lrow, part = threadIdx.x % TPR;
    float s[4 * J];
    float* sp = S + (size_t)slot[seq] * Shape<H>::S_SLOT + ((size_t)head * DV + row) * DK;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float4 t = *reinterpret_cast<const float4*>(sp + 4 * (TPR * j + part));
        s[4 * j] = t.x; s[4 * j + 1] = t.y; s[4 * j + 2] = t.z; s[4 * j + 3] = t.w;
    }
    for (int t0 = 0; t0 < W; t0 += STEPS) {
        const int n = min(STEPS, W - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * (DK / 4); i += NT) {
            const int st = i / (DK / 4), c = i % (DK / 4);
            // pre's own operations on its bf16 conv output: x / nrm, and for q then * Q_SCALE
            const size_t r = (size_t)(begin + t0 + st);
            float x[4];
            load4(cqk + r * (QD + KD) + (size_t)head * DK + 4 * c, x);
            const float nq = nrms[r * (Q_UNITS + K_UNITS) + head];
            qs[st][c] = make_float4((x[0] / nq) * Q_SCALE, (x[1] / nq) * Q_SCALE, (x[2] / nq) * Q_SCALE, (x[3] / nq) * Q_SCALE);
#pragma unroll
            for (int j = 0; j < NS; ++j) {
                const int ku = head * NS + j;
                load4(cqk + r * (QD + KD) + QD + (size_t)ku * DK + 4 * c, x);
                const float nk = nrms[r * (Q_UNITS + K_UNITS) + Q_UNITS + ku];
                ks[st][j][c] = make_float4(x[0] / nk, x[1] / nk, x[2] / nk, x[3] / nk);
            }
        }
        for (int i = threadIdx.x; i < n; i += NT) {
            const size_t rh = (size_t)(begin + t0 + i) * H + head;
            gs[i] = g[rh];
#pragma unroll
            for (int j = 0; j < NS; ++j) bs[i][j] = beta[rh * NS + j];
        }
        for (int i = threadIdx.x; i < n * NS * ROWS; i += NT) {
            const int st = i / (NS * ROWS), j = (i / ROWS) % NS, rr = i % ROWS;
            vs[st][j][rr] = v[(((size_t)(begin + t0 + st) * H + head) * NS + j) * DV + row0 + rr];
        }
        __syncthreads();
        for (int tt = 0; tt < n; ++tt) {
            const float gt = gs[tt];
#pragma unroll
            for (int u = 0; u < NS; ++u) {
                float p[J];
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const float4 kk = ks[tt][u][TPR * j + part];
                    if (u == 0) {
                        s[4 * j] = s[4 * j] * gt;
                        s[4 * j + 1] = s[4 * j + 1] * gt;
                        s[4 * j + 2] = s[4 * j + 2] * gt;
                        s[4 * j + 3] = s[4 * j + 3] * gt;
                    }
                    p[j] = lane_dot(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3], kk.x, kk.y, kk.z, kk.w);
                }
#pragma unroll
                for (int m = J / 2; m; m >>= 1) {
#pragma unroll
                    for (int j = 0; j < m; ++j) p[j] = p[j] + p[j + m];
                }
                float mem = p[0];
#pragma unroll
                for (int d = TPR / 2; d; d >>= 1) mem = mem + __shfl_xor_sync(0xffffffffu, mem, d);
                const float delta = (__bfloat162float(vs[tt][u][lrow]) - mem) * bs[tt][u];
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const float4 kk = ks[tt][u][TPR * j + part];
                    s[4 * j] = __fmaf_rn(kk.x, delta, s[4 * j]);
                    s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
                    s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
                    s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
                }
            }
            float p[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const float4 qq = qs[tt][TPR * j + part];
                p[j] = lane_dot(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3], qq.x, qq.y, qq.z, qq.w);
            }
#pragma unroll
            for (int m = J / 2; m; m >>= 1) {
#pragma unroll
                for (int j = 0; j < m; ++j) p[j] = p[j] + p[j + m];
            }
            float out = p[0];
#pragma unroll
            for (int d = TPR / 2; d; d >>= 1) out = out + __shfl_xor_sync(0xffffffffu, out, d);
            if (part == 0) o[((size_t)(begin + t0 + tt) * H + head) * DV + row] = __float2bfloat16_rn(out);
        }
    }
#pragma unroll
    for (int j = 0; j < J; ++j)
        *reinterpret_cast<float4*>(sp + 4 * (TPR * j + part)) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
}

constexpr int PF_STEPS = 16;  // rows staged in shared memory a round

// ---------------------------------------------------------------------------------------------------------------
// output gate + group norm (the mamba2-style gate, norm after gate): per row and head, over the 64 values
//   t = o * (z * sigmoid(z));  y = (t / sqrt(mean(t^2) + eps)) * w        fp32, one rounding to bf16
// One warp per (row, head), 2 values a lane; the mean's sum is lane (t0^2 + t1^2) then the butterfly. Row-local.
// ---------------------------------------------------------------------------------------------------------------
template <int H>
__global__ void __launch_bounds__(128) out_norm_kernel(
        const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ gate, const float* __restrict__ w, float eps,
        __nv_bfloat16* __restrict__ y) {
    const int row = blockIdx.x, head = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t at = (size_t)row * Shape<H>::OD + head * DV + lane * 2;
    const __nv_bfloat162 o2 = *reinterpret_cast<const __nv_bfloat162*>(o + at);
    const __nv_bfloat162 z2 = *reinterpret_cast<const __nv_bfloat162*>(gate + at);
    const float z0 = __low2float(z2), z1 = __high2float(z2);
    const float t0 = __low2float(o2) * (z0 * (1.0f / (1.0f + expf(-z0))));
    const float t1 = __high2float(o2) * (z1 * (1.0f / (1.0f + expf(-z1))));
    const float ms = warp_sum(t0 * t0 + t1 * t1) * (1.0f / DV);
    const float nrm = sqrtf(ms + eps);
    const float w0 = w[head * DV + lane * 2], w1 = w[head * DV + lane * 2 + 1];
    *reinterpret_cast<__nv_bfloat162*>(y + at) = __floats2bfloat162_rn((t0 / nrm) * w0, (t1 / nrm) * w1);
}

constexpr size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

// The prefill workspace is one compact record: the bf16 conv output of q and k with a norm a unit, v bf16, g, beta fp32.
struct PrefillWs {
    size_t cqk, nrms, v, g, beta, total;
    template <int HEADS>
    static PrefillWs of(size_t rows) {
        using D = Shape<HEADS>;
        PrefillWs w;
        w.cqk = 0;
        w.nrms = w.cqk + align256(rows * (D::QD + D::KD) * 2);
        w.v = w.nrms + align256(rows * (D::Q_UNITS + D::K_UNITS) * 4);
        w.g = w.v + align256(rows * D::VD * 2);
        w.beta = w.g + align256(rows * D::H * 4);
        w.total = w.beta + align256(rows * D::H * NS * 4);
        return w;
    }
};

// `f` called with the head count as a constant, for the head counts the kernels are built for.
template <class F>
int with_heads(int heads, F&& f) {
    switch (heads) {
        case 24: return f(std::integral_constant<int, 24>{});
        case 40: return f(std::integral_constant<int, 40>{});
        case 20: return f(std::integral_constant<int, 20>{});
        default: return (int)cudaErrorInvalidValue;
    }
}

template <int H>
int launch_pre(const __nv_bfloat16* qkv, const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* conv_w,
               const float* a_log, const float* dt_bias, const __nv_bfloat16* conv_pool, const int* seq_start,
               const int* slot, int n_seq, int rows, float* q, float* k, __nv_bfloat16* v, float* g, float* beta,
               __nv_bfloat16* cqk, float* nrms, const float* floor, cudaStream_t st) {
    if (rows <= 0 || n_seq <= 0) return 0;
    const dim3 grid((rows + PRE_ROWS - 1) / PRE_ROWS, (Shape<H>::NUNITS + 3) / 4);
    if (floor)
        pre_kernel<H, true><<<grid, 128, 0, st>>>(
            qkv, a, b, conv_w, a_log, dt_bias, conv_pool, seq_start, slot, n_seq, q, k, v, g, beta, cqk, nrms, rows, *floor);
    else
        pre_kernel<H, false><<<grid, 128, 0, st>>>(
            qkv, a, b, conv_w, a_log, dt_bias, conv_pool, seq_start, slot, n_seq, q, k, v, g, beta, cqk, nrms, rows, 0.0f);
    return GB_CHECK_LAUNCH();
}

// `tile`: value rows a warp. 0 picks the default; 2, 4 and 8 are the built tiles. The tile never changes a bit.
template <int H>
int launch_window(const float* q, const float* k, const __nv_bfloat16* v, const float* g, const float* beta, float* S,
                  const int* seq_start, const int* slot, int n_seq, __nv_bfloat16* o, const Owed& ow, int tile,
                  cudaStream_t st) {
    switch (tile) {
        case 0:
        case 2:
            window_kernel<H, 2><<<dim3(DV / (2 * W_STEP), H, n_seq), 32 * W_STEP, 0, st>>>(q, k, v, g, beta, S, seq_start, slot, o, ow);
            break;
        case 4:
            window_kernel<H, 4><<<dim3(DV / (4 * W_STEP), H, n_seq), 32 * W_STEP, 0, st>>>(q, k, v, g, beta, S, seq_start, slot, o, ow);
            break;
        case 8:
            window_kernel<H, 8><<<dim3(DV / (8 * W_STEP), H, n_seq), 32 * W_STEP, 0, st>>>(q, k, v, g, beta, S, seq_start, slot, o, ow);
            break;
        default:
            return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

}  // namespace

// Every entry point takes the head count (24, 40 or 20). `floor`: the lower bound of the log decay, null for none.
GB_EXPORT int gb_gdp_pre(int heads, const float* floor, const void* qkv, const void* a, const void* b, const void* conv_w, const float* a_log,
                         const float* dt_bias, const void* conv_pool, const int* seq_start, const int* slot, int n_seq,
                         int rows, float* q, float* k, void* v, float* g, float* beta, void* stream) {
    return with_heads(heads, [&](auto h) {
        return launch_pre<decltype(h)::value>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (const __nv_bfloat16*)conv_w, a_log,
            dt_bias, (const __nv_bfloat16*)conv_pool, seq_start, slot, n_seq, rows, q, k, (__nv_bfloat16*)v, g, beta, nullptr,
            nullptr, floor, gb_stream(stream));
    });
}

GB_EXPORT int gb_gdp_window(int heads, const float* q, const float* k, const void* v, const float* g, const float* beta,
                            const float* S, const int* seq_start, const int* slot, int n_seq, void* o, int tile,
                            void* stream) {
    if (n_seq <= 0) return 0;
    const Owed none{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    return with_heads(heads, [&](auto h) {
        return launch_window<decltype(h)::value>(q, k, (const __nv_bfloat16*)v, g, beta, const_cast<float*>(S), seq_start,
                                                 slot, n_seq, (__nv_bfloat16*)o, none, tile, gb_stream(stream));
    });
}

// gb_gdp_window plus the commit the previous window still owes (see Owed): S is read and, for a sequence with owed rows,
// written. The owed record is the previous window's (k, v, g, beta, as gb_gdp_pre filled them).
GB_EXPORT int gb_gdp_window_owed(int heads, const float* q, const float* k, const void* v, const float* g, const float* beta,
                                 float* S, const int* seq_start, const int* slot, int n_seq, void* o,
                                 const float* owed_k, const void* owed_v, const float* owed_g, const float* owed_beta,
                                 const int* owed_row0, const int* owed_len, const int* owed_keep, int owed_rows, int tile,
                                 void* stream) {
    if (n_seq <= 0) return 0;
    const Owed ow{owed_k, (const __nv_bfloat16*)owed_v, owed_g, owed_beta, owed_row0, owed_len, owed_keep, owed_rows};
    return with_heads(heads, [&](auto h) {
        return launch_window<decltype(h)::value>(q, k, (const __nv_bfloat16*)v, g, beta, S, seq_start, slot, n_seq,
                                                 (__nv_bfloat16*)o, ow, tile, gb_stream(stream));
    });
}

GB_EXPORT int gb_gdp_commit_state(int heads, const float* k, const void* v, const float* g, const float* beta, float* S,
                                  const int* seq_start, const int* slot, const int* keep, int n_seq, void* stream) {
    if (n_seq <= 0) return 0;
    return with_heads(heads, [&](auto h) {
        constexpr int H = decltype(h)::value;
        commit_kernel<H, 2><<<dim3(DV / (2 * W_STEP), H, n_seq), 32 * W_STEP, 0, gb_stream(stream)>>>(
            k, (const __nv_bfloat16*)v, g, beta, S, seq_start, slot, keep);
        return GB_CHECK_LAUNCH();
    });
}

GB_EXPORT int gb_gdp_commit_conv(int heads, const void* qkv, void* conv_pool, const int* seq_start, const int* slot,
                                 const int* keep, int n_seq, void* stream) {
    if (n_seq <= 0) return 0;
    return with_heads(heads, [&](auto h) {
        constexpr int H = decltype(h)::value;
        conv_commit_kernel<H><<<dim3(Shape<H>::CONV / 256, n_seq), 256, 0, gb_stream(stream)>>>(
            (const __nv_bfloat16*)qkv, (__nv_bfloat16*)conv_pool, seq_start, slot, keep);
        return GB_CHECK_LAUNCH();
    });
}

// 0 for a head count no kernel is built for.
GB_EXPORT size_t gb_gdp_prefill_workspace_bytes(int heads, int rows) {
    size_t total = 0;
    with_heads(heads, [&](auto h) {
        total = PrefillWs::of<decltype(h)::value>((size_t)(rows > 0 ? rows : 0)).total;
        return 0;
    });
    return total;
}

namespace {

template <int H, int ROWS, int TPR>
int launch_chain(const __nv_bfloat16* q, const float* k, const __nv_bfloat16* v, const float* g, const float* beta, float* S,
                 const int* seq_start, const int* slot, int n_seq, __nv_bfloat16* o, cudaStream_t st) {
    chain_kernel<H, ROWS, TPR, PF_STEPS><<<dim3(H, DV / ROWS, n_seq), TPR * ROWS, 0, st>>>(q, k, v, g, beta, S, seq_start, slot, o);
    return GB_CHECK_LAUNCH();
}

template <int H>
int prefill_heads(const float* floor, const void* qkv, const void* a, const void* b, const void* conv_w, const float* a_log,
                             const float* dt_bias, float* S, void* conv_pool, const int* seq_start, const int* slot,
                             int n_seq, int rows, void* workspace, void* o, int tile, void* stream) {
    if (rows <= 0 || n_seq <= 0) return 0;
    if (tile == 0) tile = n_seq < 4 ? 3208 : 6404;
    cudaStream_t st = gb_stream(stream);
    const PrefillWs w = PrefillWs::of<H>((size_t)rows);
    char* ws = (char*)workspace;
    float *k = (float*)(ws + w.nrms), *g = (float*)(ws + w.g), *beta = (float*)(ws + w.beta);
    __nv_bfloat16 *q = (__nv_bfloat16*)(ws + w.cqk), *v = (__nv_bfloat16*)(ws + w.v), *oo = (__nv_bfloat16*)o;
    switch (tile) {
        case 1604: case 6404: case 1608: case 3208: break;
        default: return (int)cudaErrorInvalidValue;
    }
    int rc = launch_pre<H>((const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
                        (const __nv_bfloat16*)conv_w, a_log, dt_bias, (const __nv_bfloat16*)conv_pool, seq_start, slot,
                        n_seq, rows, nullptr, nullptr, v, g, beta, q, k, floor, st);
    if (rc) return rc;
    switch (tile) {
        case 1604: rc = launch_chain<H, 16, 4>(q, k, v, g, beta, S, seq_start, slot, n_seq, oo, st); break;
        case 6404: rc = launch_chain<H, 64, 4>(q, k, v, g, beta, S, seq_start, slot, n_seq, oo, st); break;
        case 1608: rc = launch_chain<H, 16, 8>(q, k, v, g, beta, S, seq_start, slot, n_seq, oo, st); break;
        default: rc = launch_chain<H, 32, 8>(q, k, v, g, beta, S, seq_start, slot, n_seq, oo, st); break;
    }
    if (rc) return rc;
    conv_commit_kernel<H><<<dim3(Shape<H>::CONV / 256, n_seq), 256, 0, st>>>(
        (const __nv_bfloat16*)qkv, (__nv_bfloat16*)conv_pool, seq_start, slot, nullptr);
    return GB_CHECK_LAUNCH();
}

}  // namespace

// pre + chain + conv commit over whole sequences: the state and the conv history advance by every row. `tile` picks the
// chain's block: 0 the default, else value rows a block * 100 + threads a value row (1604, 6404, 1608, 3208). The tile
// never changes a bit. A block stages its head's q and k from the compact record (the bf16 conv output divided by the
// unit's norm, pre's own operations), so a head's values are normalised once a block of the head: twice with 32-row
// blocks, which fill every SM for one sequence and measured fastest on a GB10; once with 64-row blocks (H a sequence).
GB_EXPORT int gb_gdp_prefill(int heads, const float* floor, const void* qkv, const void* a, const void* b, const void* conv_w, const float* a_log,
                             const float* dt_bias, float* S, void* conv_pool, const int* seq_start, const int* slot,
                             int n_seq, int rows, void* workspace, void* o, int tile, void* stream) {
    return with_heads(heads, [&](auto h) {
        return prefill_heads<decltype(h)::value>(floor, qkv, a, b, conv_w, a_log, dt_bias, S, conv_pool, seq_start, slot, n_seq,
                                                 rows, workspace, o, tile, stream);
    });
}

// y = group_rms(o * silu(gate)) * w, bf16 [rows, H * 64]; w f32 [H * 64]. `y` may not alias `o` or `gate`.
GB_EXPORT int gb_gdp_out_norm(int heads, const void* o, const void* gate, const float* w, float eps, void* y, int rows, void* stream) {
    if (rows <= 0) return 0;
    return with_heads(heads, [&](auto h) {
        constexpr int H = decltype(h)::value;
        out_norm_kernel<H><<<dim3(rows, H / 4), 128, 0, gb_stream(stream)>>>(
            (const __nv_bfloat16*)o, (const __nv_bfloat16*)gate, w, eps, (__nv_bfloat16*)y);
        return GB_CHECK_LAUNCH();
    });
}
