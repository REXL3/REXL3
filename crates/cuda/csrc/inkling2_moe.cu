// gb-nvcc: --fmad=false
// Inkling2-Mini routed MoE for decode-sized row counts, GPU-indexed: the expert ids (`sel`) and router weights (`rw`) are read
// from device memory, so one decode step issues its MoE with no host round trip (no stream sync, no router download, no
// host-planned expert groups).
//
// Mixed K: each expert's gate, up and down widths come from the device `ktab` (K2 = 2 * bits, the stored trellis width), and
// each expert's trellis / sign pointers from device pointer tables indexed by expert id, so one launch covers any mix of the
// 11 EXL3 widths. The decode tile MMA is the CoopMK one (`exl3_linear_decode.cuh`, mul1 codebook).
//
// The arithmetic is the reference path's, step for step:
//   gate, up: EXL3 matvec -> bf16 (the reference's gate / up tensors are bf16),
//   act     = bf16((4 tanh(g / 4)) * sigmoid(g) * (25 tanh(u / 25)))   (fp32 of the bf16 g, u; the sigmoid sees the raw gate),
//   down    = EXL3 matvec of act -> bf16,
//   out     = bf16(sum over the top-8 slots in slot order of rw[slot] * down[slot])   (fp32 accumulate, fixed order).
// Stage A (gate/up/act) is one CTA per (slot, 128-column block of I); stage B (down) one CTA per (slot, 128-column block of H),
// both write per-slot buffers; the combine adds the 8 slots of each row in slot order, so every output is deterministic.
#include "common.cuh"
#include "exl3_linear_decode.cuh"
#include "exl3_grouped.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

using namespace gbx;

namespace {

constexpr int IK_THREADS = 256;      // stage A: 8 warps, two of the reference's 16 K chains each
constexpr int IK_WARPS = IK_THREADS / 32;
constexpr int IK_CHAINS = 16;        // stage A's K chains: exl3_linear.cu::plan_for(2304, 1152) = {sk=4, wk=4}
constexpr int IK_B_THREADS = 256;    // stage B: 8 warps, one K chain each
constexpr int IK_B_WARPS = IK_B_THREADS / 32;
constexpr int IK_CHAIN_TILES = 9;    // K tiles per chain: 144 / 16 (stage A) = 72 / 8 (stage B)
constexpr int IK_TOPK = 8;
constexpr int IK_HIDDEN = 2304;
constexpr int IK_INTER = 1152;

__device__ __forceinline__ void ld4_bf16(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void ld4_f16(const half* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void st4_bf16(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ void st4_f16(half* p, const float (&v)[4]) {
    half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

// Same as the reference's softcap / sigmoid (inkling2_loop.cu): tanh(x / cap) * cap and 1 / (1 + exp(-x)).
__device__ __forceinline__ float ik_softcap(float x, float cap) { return tanhf(x / cap) * cap; }
__device__ __forceinline__ float ik_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float ik_rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }

// The output finish of an EXL3 matvec: Had_128 (per 128-block), HAD_SCALE, then the output sign vector.
__device__ __forceinline__ void ik_finish(float (&v)[4], int lane, const half* svh, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
}

__device__ __forceinline__ void ik_zero_store(__nv_bfloat16* dst, int lane) {
    const float z[4] = {0.f, 0.f, 0.f, 0.f};
    st4_bf16(dst + 4 * lane, z);
}

// One case per K2 of the EXL3 widths: `case K2: FN<K2> ARGS;`. ARGS is parenthesised, so the call's commas are safe.
#define IK_K2_CASE(K2_, FN_, ARGS_) \
    case K2_:                       \
        FN_<K2_> ARGS_;             \
        break;
#define IK_K2_CASES(FN_, ARGS_)                                                                                       \
    IK_K2_CASE(2, FN_, ARGS_) IK_K2_CASE(3, FN_, ARGS_) IK_K2_CASE(4, FN_, ARGS_) IK_K2_CASE(5, FN_, ARGS_)             \
    IK_K2_CASE(6, FN_, ARGS_) IK_K2_CASE(7, FN_, ARGS_) IK_K2_CASE(8, FN_, ARGS_) IK_K2_CASE(10, FN_, ARGS_)            \
    IK_K2_CASE(12, FN_, ARGS_) IK_K2_CASE(14, FN_, ARGS_) IK_K2_CASE(16, FN_, ARGS_)

// The matvec sweeps. A K tile is one mma k step (16 rows). A warp's K chain is a run of K tiles that each accumulator adds
// in order, exactly the chain linear_kernel (exl3_linear.cu) runs for the reference plan. The K2 of a matrix is dispatched
// once per CTA (IK_K2_CASES below), never inside a K loop. Within a chain the output tiles run in sweeps of JN (4 in
// stage A, 8 in stage B), so a sweep's accumulators are JN * 8 floats per matrix, and the words of a sweep's next k step are
// loaded while the current one is decoded. No sum is reordered: every accumulator still adds its chain's tiles in order.

// Two shapes of a k step's words (exl3_linear.cu's step_shuffled): at K2 2 and 4 the warp loads the step together and each
// lane takes its words by shuffle; otherwise a lane loads its own words.
template <int K2>
__host__ __device__ constexpr bool ik_shuffled() {
    return K2 == 2 || K2 == 4;
}

// Registers a lane holds for one k step of JN output tiles.
template <int K2, int JN>
__host__ __device__ constexpr int ik_step_regs() {
    return ik_shuffled<K2>() ? JN * tile_words<K2>() / 32 : JN * lane_words<K2>();
}

// A k step's raw words for this lane. `step` is the step's first tile (JN tiles, tile_words apart); `word` is the lane's
// first word (lane_start, hoisted by the caller).
template <int K2, int JN>
__device__ __forceinline__ void ik_load_step(const uint32_t* step, unsigned lane, int word,
                                             uint32_t (&raw)[ik_step_regs<K2, JN>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (ik_shuffled<K2>()) {
#pragma unroll
        for (int c = 0; c < ik_step_regs<K2, JN>(); ++c) raw[c] = __ldg(step + c * 32 + lane);
    } else {
#pragma unroll
        for (int j = 0; j < JN; ++j)
#pragma unroll
            for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + (word + q) % TW);
    }
}

// Output tile j's lane words from a loaded step (prev: the lane's first window starts in the word before its own; shuffled
// shapes only). The same words as ldg_lane_words_at reads from the tile.
template <int K2, int JN>
__device__ __forceinline__ void ik_lane_words(const uint32_t (&raw)[ik_step_regs<K2, JN>()], int j, unsigned lane, bool prev,
                                              uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (ik_shuffled<K2>()) {
        static_assert(LW == 2, "a lane's windows span two words at 2 and 4 K2");
        constexpr int LPW = 8 / K2;                  // lanes whose windows end in the same word
        const uint32_t r = raw[j * TW / 32];
        const int base = (j * TW) % 32;
        const uint32_t own = __shfl_sync(0xffffffffu, r, base + lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, base + (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;
    } else {
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = raw[j * LW + q];
    }
}

// One matrix's sweep over a K chain of KT tiles starting at tile row kt0: tile j of the sweep is at tiles + j * tile_words
// within each k step (k_stride words apart). acc[j][h] takes the mma of tile j's half h.
template <int K2, int JN, int KT>
__device__ __forceinline__ void ik_sweep(const uint32_t* tiles, size_t k_stride, int kt0, unsigned lane, const half* s_x,
                                         float (&acc)[JN][2][4]) {
    constexpr int SR = ik_step_regs<K2, JN>();
    const unsigned t = lane & 3;
    int word = 0, offset = 0;
    lane_start<K2>(static_cast<int>(lane), word, offset);
    bool prev = false;
    if constexpr (ik_shuffled<K2>()) prev = word != static_cast<int>(lane / (8 / K2));

    const uint32_t* step = tiles + (size_t)kt0 * k_stride;
    uint32_t cur[SR], nxt[SR];
    ik_load_step<K2, JN>(step, lane, word, cur);
#pragma unroll 1
    for (int i = 0; i < KT; ++i) {
        const uint32_t* xs = reinterpret_cast<const uint32_t*>(s_x + (kt0 + i) * 16);
        uint32_t a[4];
        a[0] = xs[t];
        a[1] = a[0];
        a[2] = xs[4 + t];
        a[3] = a[2];
        const bool more = i + 1 < KT;
        if (more) ik_load_step<K2, JN>(step + (size_t)(i + 1) * k_stride, lane, word, nxt);
#pragma unroll
        for (int j = 0; j < JN; ++j) {
            uint32_t w[lane_words<K2>()], b0[2], b1[2];
            ik_lane_words<K2, JN>(cur, j, lane, prev, w);
            decode_lane_at<K2, CB_MUL1>(w, offset, b0, b1);
            mma16816(acc[j][0], a, b0);
            mma16816(acc[j][1], a, b1);
        }
        if (more) {
#pragma unroll
            for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
        }
    }
}

// The gate and up sweeps of one K chain over the same k steps (k_gate == k_up): both matrices' next steps are in flight
// together. Each matrix's accumulators see exactly the sequence ik_sweep gives them.
template <int K2, int JN, int KT>
__device__ __forceinline__ void ik_sweep2(const uint32_t* tg, const uint32_t* tu, size_t k_stride, int kt0, unsigned lane,
                                          const half* s_xg, const half* s_xu, float (&acc_g)[JN][2][4],
                                          float (&acc_u)[JN][2][4]) {
    constexpr int SR = ik_step_regs<K2, JN>();
    const unsigned t = lane & 3;
    int word = 0, offset = 0;
    lane_start<K2>(static_cast<int>(lane), word, offset);
    bool prev = false;
    if constexpr (ik_shuffled<K2>()) prev = word != static_cast<int>(lane / (8 / K2));

    const uint32_t* sg = tg + (size_t)kt0 * k_stride;
    const uint32_t* su = tu + (size_t)kt0 * k_stride;
    uint32_t cg[SR], cu[SR], ng[SR], nu[SR];
    ik_load_step<K2, JN>(sg, lane, word, cg);
    ik_load_step<K2, JN>(su, lane, word, cu);
#pragma unroll 1
    for (int i = 0; i < KT; ++i) {
        const uint32_t* xg = reinterpret_cast<const uint32_t*>(s_xg + (kt0 + i) * 16);
        const uint32_t* xu = reinterpret_cast<const uint32_t*>(s_xu + (kt0 + i) * 16);
        uint32_t ag[4], au[4];
        ag[0] = xg[t];
        ag[1] = ag[0];
        ag[2] = xg[4 + t];
        ag[3] = ag[2];
        au[0] = xu[t];
        au[1] = au[0];
        au[2] = xu[4 + t];
        au[3] = au[2];
        const bool more = i + 1 < KT;
        if (more) {
            ik_load_step<K2, JN>(sg + (size_t)(i + 1) * k_stride, lane, word, ng);
            ik_load_step<K2, JN>(su + (size_t)(i + 1) * k_stride, lane, word, nu);
        }
#pragma unroll
        for (int j = 0; j < JN; ++j) {
            uint32_t w[lane_words<K2>()], b0[2], b1[2];
            ik_lane_words<K2, JN>(cg, j, lane, prev, w);
            decode_lane_at<K2, CB_MUL1>(w, offset, b0, b1);
            mma16816(acc_g[j][0], ag, b0);
            mma16816(acc_g[j][1], ag, b1);
            ik_lane_words<K2, JN>(cu, j, lane, prev, w);
            decode_lane_at<K2, CB_MUL1>(w, offset, b0, b1);
            mma16816(acc_u[j][0], au, b0);
            mma16816(acc_u[j][1], au, b1);
        }
        if (more) {
#pragma unroll
            for (int q = 0; q < SR; ++q) {
                cg[q] = ng[q];
                cu[q] = nu[q];
            }
        }
    }
}

// Stage B's sweep: one 8-tile sweep of the down matrix over the warp's K chain.
template <int K2>
__device__ __forceinline__ void ik_stage_b_kloop(const uint32_t* dt, size_t k_stride, int kt0, unsigned lane, const half* s_xd,
                                                 float (&acc)[8][2][4]) {
    ik_sweep<K2, 8, IK_CHAIN_TILES>(dt, k_stride, kt0, lane, s_xd, acc);
}

// A sweep's accumulators into the warp-chain slot `chain` of red (128 columns per chain; tiles hh * JN .. hh * JN + JN - 1).
template <int JN>
__device__ __forceinline__ void ik_store_chain(const float (&acc)[JN][2][4], float* red, unsigned chain, int hh, unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    if (g < 1) {
#pragma unroll
        for (int i = 0; i < JN; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (hh * JN + i) * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(red + chain * 128 + col) = make_float2(acc[i][h][0], acc[i][h][1]);
            }
    }
}

// An unknown K2 contributes zeros, as the decode's default case did.
__device__ __forceinline__ void ik_zero_red(float* red, unsigned tid) {
    for (unsigned i = tid; i < IK_CHAINS * 128; i += IK_THREADS) red[i] = 0.f;
}

// Stage A's chains of one matrix, all 16 of them (two per warp, run in turn), each in two 4-tile sweeps.
template <int K2>
__device__ __forceinline__ void ik_stage_a_one(const uint32_t* tiles, size_t k_stride, const half* s_x, unsigned warp,
                                               unsigned lane, float* s_red) {
    constexpr int JN = 4, TW = tile_words<K2>();
    for (unsigned q = 0; q < IK_CHAINS / IK_WARPS; ++q) {
        const unsigned chain = warp + q * IK_WARPS;
        for (int hh = 0; hh < 8 / JN; ++hh) {
            float acc[JN][2][4] = {0};
            ik_sweep<K2, JN, IK_CHAIN_TILES>(tiles + (size_t)hh * JN * TW, k_stride, static_cast<int>(chain) * IK_CHAIN_TILES,
                                             lane, s_x, acc);
            ik_store_chain<JN>(acc, s_red, chain, hh, lane);
        }
    }
}

// Stage A's chains with gate and up sharing one K2: the same chains, with both matrices' sweeps interleaved.
template <int K2>
__device__ __forceinline__ void ik_stage_a_same(const uint32_t* g_tiles, const uint32_t* u_tiles, size_t k_stride,
                                                const half* s_xg, const half* s_xu, unsigned warp, unsigned lane,
                                                float* s_red_g, float* s_red_u) {
    constexpr int JN = 4, TW = tile_words<K2>();
    for (unsigned q = 0; q < IK_CHAINS / IK_WARPS; ++q) {
        const unsigned chain = warp + q * IK_WARPS;
        for (int hh = 0; hh < 8 / JN; ++hh) {
            float acc_g[JN][2][4] = {0}, acc_u[JN][2][4] = {0};
            ik_sweep2<K2, JN, IK_CHAIN_TILES>(g_tiles + (size_t)hh * JN * TW, u_tiles + (size_t)hh * JN * TW, k_stride,
                                              static_cast<int>(chain) * IK_CHAIN_TILES, lane, s_xg, s_xu, acc_g, acc_u);
            ik_store_chain<JN>(acc_g, s_red_g, chain, hh, lane);
            ik_store_chain<JN>(acc_u, s_red_u, chain, hh, lane);
        }
    }
}

// Stage A: gate and up matvecs of x for one (slot, 128-column block of I), then the softcapped SwiGLU into act[slot, I].
// Grid (slots, I / 128), block IK_THREADS (8 warps): the reference's 16 K chains (plan {sk=4, wk=4}), two per warp.
template <int HB, int IB>
__global__ __launch_bounds__(IK_THREADS, 2) void ik_stage_a(
    const __nv_bfloat16* __restrict__ x,   // [rows, H]
    const int* __restrict__ sel,           // [slots]: expert id per slot
    const uint64_t* __restrict__ g_t, const uint64_t* __restrict__ g_su, const uint64_t* __restrict__ g_sv,
    const uint64_t* __restrict__ u_t, const uint64_t* __restrict__ u_su, const uint64_t* __restrict__ u_sv,
    const int* __restrict__ ktab,          // [experts * 3]: K2 of gate, up, down
    int num_experts,
    __nv_bfloat16* __restrict__ act,       // [slots, I]
    int top_k) {
    constexpr int H = HB, I = IB;
    constexpr int K_tiles = H >> 4;
    static_assert(K_tiles == IK_CHAINS * IK_CHAIN_TILES, "stage A: 16 K chains of 9 tiles");
    const unsigned slot = blockIdx.x;
    const unsigned col_blk = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;

    const int e = sel[slot];
    __nv_bfloat16* dst = act + (size_t)slot * I;
    if (e < 0 || e >= num_experts) {  // not a real pick: a zero activation (its down output is zeroed in stage B)
        if (warp == 0) ik_zero_store(dst + col_blk * 128, lane);
        return;
    }
    const int k_gate = ktab[e * 3 + 0];
    const int k_up = ktab[e * 3 + 1];
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(g_t[e]);
    const half* gsu = reinterpret_cast<const half*>(g_su[e]);
    const half* gsv = reinterpret_cast<const half*>(g_sv[e]);
    const uint32_t* ut = reinterpret_cast<const uint32_t*>(u_t[e]);
    const half* usu = reinterpret_cast<const half*>(u_su[e]);
    const half* usv = reinterpret_cast<const half*>(u_sv[e]);

    extern __shared__ char smem_a_raw[];
    half* s_xg = reinterpret_cast<half*>(smem_a_raw);
    half* s_xu = reinterpret_cast<half*>(smem_a_raw + H * 2);
    float* s_red_g = reinterpret_cast<float*>(smem_a_raw + H * 4);
    float* s_red_u = s_red_g + IK_CHAINS * 128;

    const __nv_bfloat16* x_tok = x + (size_t)(slot / top_k) * H;

    // 1. pre-rotation of x for gate and up (each has its own input sign vector)
    for (int b = warp; b < H / 128; b += IK_WARPS) {
        const int k_col = b * 128 + 4 * lane;
        float vg[4], vu[4], sg[4], su[4];
        ld4_bf16(x_tok + k_col, vg);
        ld4_bf16(x_tok + k_col, vu);
        ld4_f16(gsu + k_col, sg);
        ld4_f16(usu + k_col, su);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vg[j] *= sg[j];
            vu[j] *= su[j];
        }
        fwht128(vg, lane);
        fwht128(vu, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vg[j] *= HAD_SCALE;
            vu[j] *= HAD_SCALE;
        }
        st4_f16(s_xg + k_col, vg);
        st4_f16(s_xu + k_col, vu);
    }
    __syncthreads();

    // 2. the K chains, each matrix's K2 dispatched once per CTA
    const size_t g_wpt = (size_t)k_gate * 4;
    const size_t u_wpt = (size_t)k_up * 4;
    const size_t g_k_stride = (I >> 4) * g_wpt;
    const size_t u_k_stride = (I >> 4) * u_wpt;
    const uint32_t* g_tiles = gt + col_blk * (8 * g_wpt);
    const uint32_t* u_tiles = ut + col_blk * (8 * u_wpt);
    if (k_gate == k_up) {
        switch (k_gate) {
            IK_K2_CASES(ik_stage_a_same, (g_tiles, u_tiles, g_k_stride, s_xg, s_xu, warp, lane, s_red_g, s_red_u))
            default:
                ik_zero_red(s_red_g, tid);
                ik_zero_red(s_red_u, tid);
                break;
        }
    } else {
        switch (k_gate) {
            IK_K2_CASES(ik_stage_a_one, (g_tiles, g_k_stride, s_xg, warp, lane, s_red_g))
            default:
                ik_zero_red(s_red_g, tid);
                break;
        }
        switch (k_up) {
            IK_K2_CASES(ik_stage_a_one, (u_tiles, u_k_stride, s_xu, warp, lane, s_red_u))
            default:
                ik_zero_red(s_red_u, tid);
                break;
        }
    }
    __syncthreads();

    // 3. warp 0 finishes the 128 columns and applies the activation. Match exl3_linear.cu::plan_for(2304, 1152) = {sk=4, wk=4}:
    // sum 4 warps per split first, then sum the 4 splits.
    if (warp == 0) {
        float vg[4] = {0, 0, 0, 0}, vu[4] = {0, 0, 0, 0};
        const int col = col_blk * 128 + 4 * lane;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float sg[4] = {0, 0, 0, 0}, su[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 qg = *reinterpret_cast<const float4*>(s_red_g + (s * 4 + w) * 128 + 4 * lane);
                const float4 qu = *reinterpret_cast<const float4*>(s_red_u + (s * 4 + w) * 128 + 4 * lane);
                sg[0] += qg.x; sg[1] += qg.y; sg[2] += qg.z; sg[3] += qg.w;
                su[0] += qu.x; su[1] += qu.y; su[2] += qu.z; su[3] += qu.w;
            }
            vg[0] += sg[0]; vg[1] += sg[1]; vg[2] += sg[2]; vg[3] += sg[3];
            vu[0] += su[0]; vu[1] += su[1]; vu[2] += su[2]; vu[3] += su[3];
        }
        // Each projection's output is a bf16 tensor in the reference: round before the activation reads it.
        ik_finish(vg, lane, gsv, col);
        ik_finish(vu, lane, usv, col);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vg[j] = ik_rbf(vg[j]);
            vu[j] = ik_rbf(vu[j]);
        }
        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gg = vg[j];
            const float uu = vu[j];
            const float s = ik_softcap(gg, 4.0f) * ik_sigmoid(gg);
            a[j] = s * ik_softcap(uu, 25.0f);
        }
        st4_bf16(dst + col, a);
    }
}

// Stage B: down matvec of act[slot] for one (slot, 128-column block of H) -> down[slot, H] (bf16). Grid (slots, H / 128),
// block IK_B_THREADS (8 warps). Match exl3_linear.cu::plan_for(1152, 2304) = {sk=2, wk=4}: 8 warp chains of 9 K tiles
// each, summed 4 warps per split, then S0 + S1.
template <int HB, int IB>
__global__ __launch_bounds__(IK_B_THREADS, 2) void ik_stage_b(
    const __nv_bfloat16* __restrict__ act,  // [slots, I]
    const int* __restrict__ sel,            // [slots]
    const uint64_t* __restrict__ d_t, const uint64_t* __restrict__ d_su, const uint64_t* __restrict__ d_sv,
    const int* __restrict__ ktab,
    int num_experts,
    __nv_bfloat16* __restrict__ down) {     // [slots, H]
    constexpr int H = HB, I = IB;
    constexpr int B_SPLITS = 2;
    constexpr int B_WK = 4;
    constexpr int K_tiles = I >> 4;
    static_assert(K_tiles == IK_B_WARPS * IK_CHAIN_TILES, "stage B: one 9-tile K chain per warp");
    static_assert(B_SPLITS * B_WK == IK_B_WARPS, "stage B: the warps are the reference's 2 splits x 4 warps");
    const unsigned slot = blockIdx.x;
    const unsigned col_blk = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31;
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3;

    const int e = sel[slot];
    __nv_bfloat16* dst = down + (size_t)slot * H;
    if (e < 0 || e >= num_experts) {
        if (warp == 0) ik_zero_store(dst + col_blk * 128, lane);
        return;
    }
    const int k_down = ktab[e * 3 + 2];
    const size_t d_wpt = (size_t)k_down * 4;
    const size_t d_k_stride = (H >> 4) * d_wpt;
    const uint32_t* dt = reinterpret_cast<const uint32_t*>(d_t[e]) + col_blk * (8 * d_wpt);
    const half* dsu = reinterpret_cast<const half*>(d_su[e]);
    const half* dsv = reinterpret_cast<const half*>(d_sv[e]);
    const __nv_bfloat16* act_tok = act + (size_t)slot * I;

    extern __shared__ char smem_b_raw[];
    half* s_xd = reinterpret_cast<half*>(smem_b_raw);
    float* s_red_d = reinterpret_cast<float*>(smem_b_raw + I * 2);

    // 1. pre-rotation of act[slot]: I / 128 blocks, dealt across the warps
    for (int blk = warp; blk < I / 128; blk += IK_B_WARPS) {
        const int k_col = blk * 128 + 4 * lane;
        float vd[4], sd[4];
        ld4_bf16(act_tok + k_col, vd);
        ld4_f16(dsu + k_col, sd);
#pragma unroll
        for (int j = 0; j < 4; ++j) vd[j] *= sd[j];
        fwht128(vd, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) vd[j] *= HAD_SCALE;
        st4_f16(s_xd + k_col, vd);
    }
    __syncthreads();

    // 2. this warp's K chain, the K2 dispatched once
    float acc[8][2][4] = {0};
    const int kt0 = static_cast<int>(warp) * IK_CHAIN_TILES;
    switch (k_down) {
        IK_K2_CASES(ik_stage_b_kloop, (dt, d_k_stride, kt0, lane, s_xd, acc))
        default: break;  // an unknown K2 contributes zeros
    }

    __syncthreads();
    if (g < 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(s_red_d + warp * 128 + col) = make_float2(acc[i][h][0], acc[i][h][1]);
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        float vd[4] = {0, 0, 0, 0};
        const int col = col_blk * 128 + 4 * lane;
#pragma unroll
        for (int s = 0; s < B_SPLITS; ++s) {
            float sd[4] = {0, 0, 0, 0};
#pragma unroll
            for (int w = 0; w < B_WK; ++w) {
                const float4 qd = *reinterpret_cast<const float4*>(s_red_d + (s * B_WK + w) * 128 + 4 * lane);
                sd[0] += qd.x; sd[1] += qd.y; sd[2] += qd.z; sd[3] += qd.w;
            }
            vd[0] += sd[0]; vd[1] += sd[1]; vd[2] += sd[2]; vd[3] += sd[3];
        }
        ik_finish(vd, lane, dsv, col);
        st4_bf16(dst + col, vd);
    }
}

// Combine: out[row, j] = bf16(sum over the row's 8 slots in slot order of rw[slot] * down[slot, j]). Grid (rows), block 256.
__global__ void __launch_bounds__(256) ik_combine(const __nv_bfloat16* __restrict__ down, const float* __restrict__ rw,
                                                  __nv_bfloat16* __restrict__ out, int H, int top_k) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t s = (size_t)row * top_k + k;
            // Match inkling2_loop.cu::moe_combine_k (compiled with --fmad=false): separate mul + add rounding.
            a = __fadd_rn(a, __fmul_rn(rw[s], __bfloat162float(down[s * H + j])));
        }
        out[(size_t)row * H + j] = __float2bfloat16(a);
    }
}

}  // namespace

// C ABI. Pointer tables are device arrays of u64, one entry per expert id (num_experts entries each):
//   g_t, g_su, g_sv, u_t, u_su, u_sv, d_t, d_su, d_sv  (trellis / input sign / output sign of gate, up, down)
// ktab: i32 [num_experts * 3] (K2 = 2 * bits of gate, up, down). sel: i32 [rows * top_k] expert ids; rw: f32 [rows * top_k].
// act_ws: bf16 [rows * top_k * I]; down_ws: bf16 [rows * top_k * H]; out: bf16 [rows * H].
// Stage A = gate, up, softcapped SwiGLU -> act_ws. Stage B = down -> down_ws, then the ordered combine -> out.
// gb_inkling2_moe_decode = A then B (one stream, no host round trip). Stages are split for profiling only.
static int ik_check(int num_experts, int hidden, int inter, int top_k, int rows) {
    if (rows < 0 || num_experts <= 0) return (int)cudaErrorInvalidValue;
    if (hidden != IK_HIDDEN || inter != IK_INTER || top_k != IK_TOPK) return (int)cudaErrorInvalidValue;
    return 0;
}

GB_EXPORT int gb_inkling2_moe_stage_a(
    const void* x, const void* sel,
    const void* g_t, const void* g_su, const void* g_sv,
    const void* u_t, const void* u_su, const void* u_sv,
    const void* ktab, int num_experts, void* act_ws,
    int hidden, int inter, int top_k, int rows, void* stream) {
    int bad = ik_check(num_experts, hidden, inter, top_k, rows);
    if (bad) return bad;
    if (rows == 0) return 0;
    if (!x || !sel || !g_t || !g_su || !g_sv || !u_t || !u_su || !u_sv || !ktab || !act_ws) return (int)cudaErrorInvalidValue;
    const int slots = rows * top_k;
    const size_t smem_a = (size_t)IK_HIDDEN * 4 + (size_t)2 * 16 * 128 * sizeof(float);
    ik_stage_a<IK_HIDDEN, IK_INTER><<<dim3(slots, IK_INTER / 128), IK_THREADS, smem_a, gb_stream(stream)>>>(
        (const __nv_bfloat16*)x, (const int*)sel, (const uint64_t*)g_t, (const uint64_t*)g_su, (const uint64_t*)g_sv,
        (const uint64_t*)u_t, (const uint64_t*)u_su, (const uint64_t*)u_sv, (const int*)ktab, num_experts,
        (__nv_bfloat16*)act_ws, top_k);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_moe_stage_b(
    const void* act_ws, const void* sel,
    const void* d_t, const void* d_su, const void* d_sv,
    const void* ktab, int num_experts, void* down_ws, const void* rw, void* out,
    int hidden, int inter, int top_k, int rows, void* stream) {
    int bad = ik_check(num_experts, hidden, inter, top_k, rows);
    if (bad) return bad;
    if (rows == 0) return 0;
    if (!act_ws || !sel || !d_t || !d_su || !d_sv || !ktab || !down_ws || !rw || !out) return (int)cudaErrorInvalidValue;
    const int slots = rows * top_k;
    const size_t smem_b = (size_t)IK_INTER * 2 + (size_t)IK_B_WARPS * 128 * sizeof(float);
    cudaStream_t st = gb_stream(stream);
    ik_stage_b<IK_HIDDEN, IK_INTER><<<dim3(slots, IK_HIDDEN / 128), IK_B_THREADS, smem_b, st>>>(
        (const __nv_bfloat16*)act_ws, (const int*)sel, (const uint64_t*)d_t, (const uint64_t*)d_su, (const uint64_t*)d_sv,
        (const int*)ktab, num_experts, (__nv_bfloat16*)down_ws);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    ik_combine<<<rows, 256, 0, st>>>((const __nv_bfloat16*)down_ws, (const float*)rw, (__nv_bfloat16*)out, IK_HIDDEN, top_k);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_moe_decode(
    const void* x, const void* sel, const void* rw,
    const void* g_t, const void* g_su, const void* g_sv,
    const void* u_t, const void* u_su, const void* u_sv,
    const void* d_t, const void* d_su, const void* d_sv,
    const void* ktab, int num_experts,
    void* act_ws, void* down_ws, void* out,
    int hidden, int inter, int top_k, int rows, void* stream) {
    int rc = gb_inkling2_moe_stage_a(x, sel, g_t, g_su, g_sv, u_t, u_su, u_sv, ktab, num_experts, act_ws, hidden, inter, top_k, rows, stream);
    if (rc != 0) return rc;
    return gb_inkling2_moe_stage_b(act_ws, sel, d_t, d_su, d_sv, ktab, num_experts, down_ws, rw, out, hidden, inter, top_k, rows, stream);
}

// =====================================================================================================================================
// THE GROUPED PREFILL PATH (rows > 8): the same arithmetic as the decode path above, bit for bit, with every expert's rows sharing
// each trellis-tile decode. The structure is hy4_moe.cu's (plan in three launches, per-pair rotation into A fragments, gate+up with
// the epilogue fused, down with its epilogue, all on exl3_grouped.cuh's `ksweep`); the epilogues and the reduction are this file's.
//
// Per (pair p = row * 8 + slot, expert e = sel[p]), exactly the decode's steps:
//   xg = fp16(H(float(x bf16) * suh_g) * HAD_SCALE), xu likewise           = ik_stage_a step 1 (rot_in_k here)
//   G, U: 16 K chains (4 splits x 4 warps, 9 tiles each), each one fresh m16n8k16 chain from zero; sum = 0; per split s:
//         sg = 0, sg += chain(s, w) for w = 0..3; sum += sg                 = ik_stage_a steps 2, 3 (ikp_group_sums / ikp_reduce)
//   g = bf16(H(G) * HAD_SCALE * svh_g), u likewise; a = bf16((softcap(g, 4) * sigmoid(g)) * softcap(u, 25))
//   xd = fp16(H(float(a) * suh_d) * HAD_SCALE)                              = ik_stage_b step 1, fused into the gate/up epilogue
//   D: 8 K chains (2 splits x 4 warps, 9 tiles), the same reduction; y = bf16(H(D) * HAD_SCALE * svh_d)   = ik_stage_b
//   out = ik_combine over the pair slots (sentinel picks: a zero slot, as stage A/B write one)
// mma keeps rows apart, so neither the tile a pair sits in nor the other rows of the tile nor NT nor the column sweeps (H) change a
// bit (exl3_grouped.cuh's header). The reduction is NOT exl3_grouped.cuh's reduce_sweep (that one starts from warp 0's sum, the
// decode here from 0.0f): ikp_reduce adds from zero, as ik_stage_a does. This file is compiled with --fmad=false (line 1).
// No host synchronisation: grids are sized from the rows; a block past the device-side item count returns.
// Gate and up of an expert must share one K2 (the two teams of a gate/up block run the same loops, barriers included).

namespace {

using namespace gbp;

constexpr int IKP_WK = 4;                  // warps a team: plan_for's wk = 4 for both shapes
constexpr int IKP_GU_SK = 4;               // plan_for(2304, 1152).sk
constexpr int IKP_D_SK = 2;                // plan_for(1152, 2304).sk
constexpr int IKP_PER_WARP = IK_CHAIN_TILES;
constexpr int IKP_PLAN_THREADS = 1024;
constexpr int IKP_CHUNK = 256;             // picks a block of the plan
constexpr int IKP_MAX_TILES = 4;           // 16-row tiles of a many-class item
constexpr int IKP_SEL_ONE = 1, IKP_SEL_MANY = 2;
static_assert(IKP_GU_SK * IKP_WK == IK_CHAINS, "gate/up: the decode's 16 chains");
static_assert(IKP_GU_SK * IKP_WK * IKP_PER_WARP == IK_HIDDEN / 16, "gate/up chains tile K");
static_assert(IKP_D_SK * IKP_WK == IK_B_WARPS, "down: the decode's 8 chains");
static_assert(IKP_D_SK * IKP_WK * IKP_PER_WARP == IK_INTER / 16, "down chains tile K");

// 4 values (columns n .. n+3 of sorted row s) as fp16 into the A-fragment buffer [tile][K/16][32 lanes][4 words] (hy4_moe.cu's).
__device__ __forceinline__ void ikp_store_frag4(uint32_t* xf, int s, int n, int K, const float (&v)[4]) {
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = s >> 4, g = s & 7, rh = (s >> 3) & 1, KT = K >> 4;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = n + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] = *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

// Exclusive prefix sum over a block of 1024 threads (hy4_moe.cu's); *total = the sum. ws: 33 ints of shared memory.
__device__ __forceinline__ int ikp_scan(int v, int* total, int* ws) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += x;
    }
    if (lane == 31) ws[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int w = ws[lane];
        int s = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        ws[lane] = s - w;
        if (lane == 31) ws[32] = s;
    }
    __syncthreads();
    const int r = ws[warp] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

// plan 1/3: per chunk of 256 picks, a histogram over the experts.
__global__ void __launch_bounds__(IKP_PLAN_THREADS) ikp_hist_k(const int* __restrict__ sel, int* __restrict__ hist, int P, int E) {
    __shared__ int sh[IKP_PLAN_THREADS];
    const int b = blockIdx.x, tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const int base = b * IKP_CHUNK;
    if (tid < IKP_CHUNK && base + tid < P) {
        const int e = sel[base + tid];
        if (e >= 0 && e < E) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    if (tid < E) hist[(size_t)b * E + tid] = sh[tid];
}

// plan 2/3: hist becomes the exclusive prefix over the chunks (in place); toff [E] = each expert's first tile; the items of both
// classes ({expert, first tile, tiles, rows}; one-tile items at items[0..], items of 2..4 tiles at items[cap_one..]); nitems = {one,
// many, sorted rows}; the padding rows of spair = -1.
__global__ void __launch_bounds__(IKP_PLAN_THREADS) ikp_prefix_k(int* __restrict__ hist, int* __restrict__ toff, int* __restrict__ spair,
                                                                 int4* __restrict__ items, int* __restrict__ nitems, int B, int E,
                                                                 int cap_one) {
    __shared__ int ws[33];
    const int tid = threadIdx.x;
    int c = 0;
    if (tid < E) {
        for (int b = 0; b < B; ++b) {
            const int h = hist[(size_t)b * E + tid];
            hist[(size_t)b * E + tid] = c;
            c += h;
        }
    }
    const int tiles = (c + 15) >> 4;
    const int n_one = (tiles % IKP_MAX_TILES) == 1 ? 1 : 0;
    const int n_many = tiles / IKP_MAX_TILES + ((tiles % IKP_MAX_TILES) >= 2 ? 1 : 0);
    int total_tiles, tot_one, tot_many;
    const int t0 = ikp_scan(tiles, &total_tiles, ws);
    const int o1 = ikp_scan(n_one, &tot_one, ws);
    const int om = ikp_scan(n_many, &tot_many, ws);
    if (tid < E) {
        toff[tid] = t0;
        int m = om;
        for (int j = 0; j < tiles; j += IKP_MAX_TILES) {
            const int nt = min(IKP_MAX_TILES, tiles - j), rws = min(16 * IKP_MAX_TILES, c - 16 * j);
            const int4 it = make_int4(tid, t0 + j, nt, rws);
            if (nt == 1) items[o1] = it;
            else items[cap_one + m++] = it;
        }
        for (int j = c; j < tiles * 16; ++j) spair[(size_t)t0 * 16 + j] = -1;
    }
    if (tid == 0) {
        nitems[0] = tot_one;
        nitems[1] = tot_many;
        nitems[2] = total_tiles * 16;
        nitems[3] = 0;
    }
}

// plan 3/3: the sorted row of every live pair (its rank among its expert's pairs in pair order; a sum of counts, so independent of the
// order the shared atomics land): spair [sorted row] = pair, spos [pair] = sorted row.
__global__ void __launch_bounds__(IKP_CHUNK) ikp_scatter_k(const int* __restrict__ sel, const int* __restrict__ off,
                                                           const int* __restrict__ toff, int* __restrict__ spair, int* __restrict__ spos,
                                                           int P, int E) {
    __shared__ int cn[IKP_CHUNK / 32][IKP_PLAN_THREADS];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int base = b * IKP_CHUNK;
    const int e = base + tid < P ? sel[base + tid] : -1;
    const bool live = e >= 0 && e < E;
    for (int ev = lane; ev < E; ev += 32) cn[warp][ev] = 0;
    __syncthreads();
    if (live) atomicAdd(&cn[warp][e], 1);
    __syncthreads();
    const unsigned same = __match_any_sync(0xffffffffu, live ? e : -1);
    const int wrank = __popc(same & ((1u << lane) - 1u));
    if (live) {
        int wp = 0;
        for (int w = 0; w < warp; ++w) wp += cn[w][e];
        const int s = toff[e] * 16 + off[(size_t)b * E + e] + wp + wrank;
        spair[s] = base + tid;
        spos[base + tid] = s;
    }
}

// One warp a (pair, 128-column block of H): the decode's pre-rotation of x for gate and up into A fragments at the pair's sorted row.
// A sentinel pick zero-stores the pair's down slot instead (the slot ik_combine reads), as stage B does.
__global__ void __launch_bounds__(128) ikp_rot_in_k(const __nv_bfloat16* __restrict__ x, const int* __restrict__ sel,
                                                    const int* __restrict__ spos, const uint64_t* __restrict__ g_su,
                                                    const uint64_t* __restrict__ u_su, uint32_t* __restrict__ xs0, uint32_t* __restrict__ xs1,
                                                    __nv_bfloat16* __restrict__ down, int E) {
    constexpr int H = IK_HIDDEN;
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= H) return;
    const int e = sel[p];
    if (e < 0 || e >= E) {
        ik_zero_store(down + (size_t)p * H + blk * 128, lane);
        return;
    }
    const half* gsu = reinterpret_cast<const half*>(g_su[e]);
    const half* usu = reinterpret_cast<const half*>(u_su[e]);
    const int s = spos[p];
    const int k_col = blk * 128 + 4 * lane;
    const __nv_bfloat16* x_tok = x + (size_t)(p / IK_TOPK) * H;
    float vg[4], vu[4], sg[4], su[4];
    ld4_bf16(x_tok + k_col, vg);
    ld4_bf16(x_tok + k_col, vu);
    ld4_f16(gsu + k_col, sg);
    ld4_f16(usu + k_col, su);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vg[j] *= sg[j];
        vu[j] *= su[j];
    }
    fwht128(vg, lane);
    fwht128(vu, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vg[j] *= HAD_SCALE;
        vu[j] *= HAD_SCALE;
    }
    ikp_store_frag4(xs0, s, k_col, H, vg);
    ikp_store_frag4(xs1, s, k_col, H, vu);
}

// The warps' sums of one sweep, one 16-row tile at a time, added from ZERO in warp order (ik_stage_a's `sg = 0; sg += red[s*4+w]`), and
// into the running split sum in `stage` from zero (`v = 0; v += sg`). red: WK * 8 * RC floats; stage [NT * 16][128].
template <int WK, int NT, int JN>
__device__ __forceinline__ void ikp_reduce(const float (&acc)[NT][JN][2][4], float* red, float* stage, int hh, bool first_split, int nt,
                                           int warp, int g, int t, int tt) {
    constexpr int RC = JN * 16;
#pragma unroll
    for (int p = 0; p < NT; ++p) {
        if (p >= nt) break;
#pragma unroll
        for (int rlo = 0; rlo < 16; rlo += 8) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < JN; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(red + (warp * 8 + g) * RC + col) =
                        rlo ? make_float2(acc[p][i][h][2], acc[p][i][h][3]) : make_float2(acc[p][i][h][0], acc[p][i][h][1]);
                }
            __syncthreads();
            for (int idx = tt; idx < 8 * (RC / 4); idx += WK * 32) {
                const int r = idx / (RC / 4), c = 4 * (idx % (RC / 4));
                float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w = 0; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * 8 + r) * RC + c);
                    s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                }
                float4* dst = reinterpret_cast<float4*>(stage + (16 * p + rlo + r) * 128 + hh * RC + c);
                float4 d = first_split ? make_float4(0.f, 0.f, 0.f, 0.f) : *dst;
                d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
                *dst = d;
            }
        }
    }
}

// One block team's merged sums for a group of NT tiles over all SK splits and the column sweeps (group_sums with ikp_reduce); the
// chain of (split, warp) covers k tiles split * 36 + warp * 9 .. + 8, as the decode's chain s * 4 + w.
template <int K2, int NT, int H, int AP>
__device__ __forceinline__ void ikp_group_sums(const uint32_t* tiles, long long stride_k, const uint32_t* const (&xp)[NT], int SK, int nt,
                                               float* red, float* stage, int tt) {
    constexpr int TW = tile_words<K2>();
    constexpr int JN = 8 / H;
    const int warp = tt >> 5, lane = tt & 31;
    const int g = lane >> 2, t = lane & 3;
    const bool prev = lane_prev<K2>(lane);
    for (int split = 0; split < SK; ++split) {
        const int kt0 = split * (IKP_PER_WARP * IKP_WK) + warp * IKP_PER_WARP;
#pragma unroll 1
        for (int hh = 0; hh < H; ++hh) {
            float acc[NT][JN][2][4];
#pragma unroll
            for (int p = 0; p < NT; ++p)
#pragma unroll
                for (int i = 0; i < JN; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
            ksweep<K2, CB_MUL1, NT, JN, 1, AP>(acc, tiles + (size_t)kt0 * stride_k + (size_t)(hh * JN) * TW, stride_k, xp, kt0, IKP_PER_WARP,
                                               nt, lane, prev);
            ikp_reduce<IKP_WK, NT, JN>(acc, red, stage, hh, split == 0, nt, warp, g, t, tt);
        }
    }
    __syncthreads();
}

template <int K2>
__host__ __device__ constexpr int ikp_ap() { return (K2 == 4 || K2 == 6 || K2 == 8) ? 1 : 0; }
template <int NT, int H>
__host__ __device__ constexpr int ikp_red() { return IKP_WK * 8 * (8 / H) * 16; }
template <int NT>
__host__ __device__ constexpr int ikp_stage() { return NT * 16 * 128; }
template <int K2, int NT>
__host__ __device__ constexpr int ikp_gu_blocks() { return 1; }
template <int K2, int NT>
__host__ __device__ constexpr int ikp_d_blocks() { return 1; }

// Gate+up for one item and one 128-column block of I: team 0 the gate, team 1 the up matrix, then one warp a row: the decode's
// stage A step 3 epilogue and stage B's pre-rotation, fp16 into the down GEMM's fragments at the row's sorted position.
template <int K2, int NT, int H, int SEL>
__global__ void __launch_bounds__(2 * IKP_WK * 32, ikp_gu_blocks<K2, NT>()) ikp_gateup_k(
    const uint32_t* __restrict__ xs0, const uint32_t* __restrict__ xs1, const uint64_t* __restrict__ g_t, const uint64_t* __restrict__ g_sv,
    const uint64_t* __restrict__ u_t, const uint64_t* __restrict__ u_sv, const uint64_t* __restrict__ d_su, const int* __restrict__ ktab,
    const int4* __restrict__ items, const int* __restrict__ nitems, uint32_t* __restrict__ xd, int cap_one) {
    constexpr int I = IK_INTER, KT = IK_HIDDEN / 16, TW = tile_words<K2>();
    constexpr int RED = ikp_red<NT, H>(), STAGE = ikp_stage<NT>();
    const int it = blockIdx.y;
    if (it >= nitems[SEL - 1]) return;
    const int4 item = items[(SEL == IKP_SEL_MANY ? cap_one : 0) + it];
    const int e = item.x, tile0 = item.y, nt = item.z, rws = item.w;
    if (ktab[e * 3 + 0] != K2 || ktab[e * 3 + 1] != K2) return;
    extern __shared__ __align__(16) float smem[];               // [red g][red u][stage g][stage u]
    const int team = threadIdx.x >> 7, tt = threadIdx.x & 127, lane = threadIdx.x & 31;
    const int nb = blockIdx.x;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(team ? u_t[e] : g_t[e]) + (size_t)nb * 8 * TW;
    const uint32_t* XS = team ? xs1 : xs0;
    const uint32_t* xp[NT];
#pragma unroll
    for (int p = 0; p < NT; ++p) xp[p] = XS + (size_t)(tile0 + (p < nt ? p : 0)) * KT * 128 + lane * 4;
    ikp_group_sums<K2, NT, H, ikp_ap<K2>()>(T, (long long)(I >> 4) * TW, xp, IKP_GU_SK, nt, smem + team * RED,
                                             smem + 2 * RED + team * STAGE, tt);
    const float* stage_g = smem + 2 * RED;
    const float* stage_u = stage_g + STAGE;
    const half* gsv = reinterpret_cast<const half*>(g_sv[e]);
    const half* usv = reinterpret_cast<const half*>(u_sv[e]);
    const half* dsu = reinterpret_cast<const half*>(d_su[e]);
    const int col = nb * 128 + 4 * lane;
    for (int r = threadIdx.x >> 5; r < rws; r += 2 * IKP_WK) {
        const float4 g4 = *reinterpret_cast<const float4*>(stage_g + r * 128 + 4 * lane);
        const float4 u4 = *reinterpret_cast<const float4*>(stage_u + r * 128 + 4 * lane);
        float vg[4] = {g4.x, g4.y, g4.z, g4.w}, vu[4] = {u4.x, u4.y, u4.z, u4.w};
        ik_finish(vg, lane, gsv, col);
        ik_finish(vu, lane, usv, col);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vg[j] = ik_rbf(vg[j]);
            vu[j] = ik_rbf(vu[j]);
        }
        float vd[4], sd[4];
        ld4_f16(dsu + col, sd);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gg = vg[j];
            const float uu = vu[j];
            const float s = ik_softcap(gg, 4.0f) * ik_sigmoid(gg);
            const float a = ik_rbf(s * ik_softcap(uu, 25.0f));   // the bf16 act of stage A
            vd[j] = a * sd[j];                                    // stage B step 1 from here on
        }
        fwht128(vd, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) vd[j] *= HAD_SCALE;
        ikp_store_frag4(xd, tile0 * 16 + r, col, I, vd);
    }
}

// Down for one item and one 128-column block of H: stage B's chains and finish, bf16 into the pair's slot of `down`.
template <int K2, int NT, int H, int SEL>
__global__ void __launch_bounds__(IKP_WK * 32, ikp_d_blocks<K2, NT>()) ikp_down_k(
    const uint32_t* __restrict__ xd, const uint64_t* __restrict__ d_t, const uint64_t* __restrict__ d_sv, const int* __restrict__ ktab,
    const int4* __restrict__ items, const int* __restrict__ nitems, const int* __restrict__ spair, __nv_bfloat16* __restrict__ down,
    int cap_one) {
    constexpr int HD = IK_HIDDEN, KT = IK_INTER / 16, TW = tile_words<K2>();
    constexpr int RED = ikp_red<NT, H>();
    const int it = blockIdx.y;
    if (it >= nitems[SEL - 1]) return;
    const int4 item = items[(SEL == IKP_SEL_MANY ? cap_one : 0) + it];
    const int e = item.x, tile0 = item.y, nt = item.z, rws = item.w;
    if (ktab[e * 3 + 2] != K2) return;
    extern __shared__ __align__(16) float smem[];               // [red][stage]
    const int lane = threadIdx.x & 31;
    const int nb = blockIdx.x;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(d_t[e]) + (size_t)nb * 8 * TW;
    const uint32_t* xp[NT];
#pragma unroll
    for (int p = 0; p < NT; ++p) xp[p] = xd + (size_t)(tile0 + (p < nt ? p : 0)) * KT * 128 + lane * 4;
    ikp_group_sums<K2, NT, H, ikp_ap<K2>()>(T, (long long)(HD >> 4) * TW, xp, IKP_D_SK, nt, smem, smem + RED, threadIdx.x);
    const float* stage = smem + RED;
    const half* dsv = reinterpret_cast<const half*>(d_sv[e]);
    const int col = nb * 128 + 4 * lane;
    for (int r = threadIdx.x >> 5; r < rws; r += IKP_WK) {
        const float4 q = *reinterpret_cast<const float4*>(stage + r * 128 + 4 * lane);
        float v[4] = {q.x, q.y, q.z, q.w};
        ik_finish(v, lane, dsv, col);
        st4_bf16(down + (size_t)spair[tile0 * 16 + r] * HD + col, v);
    }
}

template <typename F>
int ikp_want_smem(F kernel, size_t bytes) {
    if (bytes > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

// The workspace of a prefill call, carved from one buffer (every part 256-byte aligned). Mirrors `prefill_ws_bytes` in
// src/inkling2_moe.rs.
struct IkpWs {
    int* spair; int* spos; int4* items; int* nitems; int* hist; int* toff;
    uint32_t* xs0; uint32_t* xs1; uint32_t* xd; __nv_bfloat16* down;
    int P, padded, cap_one, cap_many, B;
    size_t bytes;
};

inline size_t ikp_al(size_t b) { return (b + 255) / 256 * 256; }

IkpWs ikp_layout(char* base, int rows, int E) {
    IkpWs w{};
    w.P = rows * IK_TOPK;
    const int m = E < w.P ? E : w.P;
    w.padded = (w.P + 15 * m + 15) / 16 * 16;
    w.cap_one = m;
    w.cap_many = w.padded / 16 / IKP_MAX_TILES + m + 1;
    w.B = (w.P + IKP_CHUNK - 1) / IKP_CHUNK;
    size_t o = 0;
    auto take = [&](size_t b) { char* p = base ? base + o : nullptr; o += ikp_al(b); return p; };
    w.spair = (int*)take((size_t)w.padded * 4);
    w.spos = (int*)take((size_t)w.P * 4);
    w.items = (int4*)take((size_t)(w.cap_one + w.cap_many) * 16);
    w.nitems = (int*)take(16);
    w.hist = (int*)take((size_t)w.B * E * 4);
    w.toff = (int*)take((size_t)E * 4);
    w.xs0 = (uint32_t*)take((size_t)w.padded * IK_HIDDEN * 2);
    w.xs1 = (uint32_t*)take((size_t)w.padded * IK_HIDDEN * 2);
    w.xd = (uint32_t*)take((size_t)w.padded * IK_INTER * 2);
    w.down = (__nv_bfloat16*)take((size_t)w.P * IK_HIDDEN * 2);
    w.bytes = o;
    return w;
}

// The K2 widths the grouped path is built for: every width the decode path takes.
constexpr unsigned IKP_WIDTHS = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 10) |
                                (1u << 12) | (1u << 14) | (1u << 16);

template <int K2>
int ikp_launch_gu(const IkpWs& w, const uint32_t* xs0, const uint32_t* xs1, const uint64_t* g_t, const uint64_t* g_sv, const uint64_t* u_t,
                  const uint64_t* u_sv, const uint64_t* d_su, const int* ktab, cudaStream_t st) {
    constexpr int HM = sweeps_of<K2, CB_MUL1>(IKP_MAX_TILES);
    const size_t sm_many = (size_t)2 * (ikp_red<IKP_MAX_TILES, HM>() + ikp_stage<IKP_MAX_TILES>()) * sizeof(float);
    const size_t sm_one = (size_t)2 * (ikp_red<1, 1>() + ikp_stage<1>()) * sizeof(float);
    auto km = ikp_gateup_k<K2, IKP_MAX_TILES, HM, IKP_SEL_MANY>;
    auto k1 = ikp_gateup_k<K2, 1, 1, IKP_SEL_ONE>;
    int rc = ikp_want_smem(km, sm_many);
    if (!rc) rc = ikp_want_smem(k1, sm_one);
    if (rc) return rc;
    km<<<dim3(IK_INTER / 128, w.cap_many), 2 * IKP_WK * 32, sm_many, st>>>(xs0, xs1, g_t, g_sv, u_t, u_sv, d_su, ktab, w.items, w.nitems,
                                                                            w.xd, w.cap_one);
    k1<<<dim3(IK_INTER / 128, w.cap_one), 2 * IKP_WK * 32, sm_one, st>>>(xs0, xs1, g_t, g_sv, u_t, u_sv, d_su, ktab, w.items, w.nitems,
                                                                          w.xd, w.cap_one);
    return GB_CHECK_LAUNCH();
}

template <int K2>
int ikp_launch_d(const IkpWs& w, const uint64_t* d_t, const uint64_t* d_sv, const int* ktab, cudaStream_t st) {
    constexpr int HM = sweeps_of<K2, CB_MUL1>(IKP_MAX_TILES);
    const size_t sm_many = (size_t)(ikp_red<IKP_MAX_TILES, HM>() + ikp_stage<IKP_MAX_TILES>()) * sizeof(float);
    const size_t sm_one = (size_t)(ikp_red<1, 1>() + ikp_stage<1>()) * sizeof(float);
    auto km = ikp_down_k<K2, IKP_MAX_TILES, HM, IKP_SEL_MANY>;
    auto k1 = ikp_down_k<K2, 1, 1, IKP_SEL_ONE>;
    int rc = ikp_want_smem(km, sm_many);
    if (!rc) rc = ikp_want_smem(k1, sm_one);
    if (rc) return rc;
    km<<<dim3(IK_HIDDEN / 128, w.cap_many), IKP_WK * 32, sm_many, st>>>(w.xd, d_t, d_sv, ktab, w.items, w.nitems, w.spair, w.down, w.cap_one);
    k1<<<dim3(IK_HIDDEN / 128, w.cap_one), IKP_WK * 32, sm_one, st>>>(w.xd, d_t, d_sv, ktab, w.items, w.nitems, w.spair, w.down, w.cap_one);
    return GB_CHECK_LAUNCH();
}

}  // namespace

// Workspace bytes of a prefill call of `rows` rows over `num_experts` experts (0 on a bad argument).
GB_EXPORT long long gb_inkling2_moe_prefill_ws_bytes(int rows, int num_experts) {
    if (rows < 1 || num_experts < 1 || num_experts > IKP_PLAN_THREADS) return 0;
    return (long long)ikp_layout(nullptr, rows, num_experts).bytes;
}

// The grouped routed MoE for any row count: the decode's bits per row (see above). Tables as gb_inkling2_moe_decode. widths_gu /
// widths_d: bit K2 set = some expert's gate/up (down) has that width (the host's ktab); every expert's gate and up must share a K2.
// ws: gb_inkling2_moe_prefill_ws_bytes(rows, num_experts) bytes. 6 + 2 x (gate/up widths) + 2 x (down widths) launches.
GB_EXPORT int gb_inkling2_moe_prefill(
    const void* x, const void* sel, const void* rw,
    const void* g_t, const void* g_su, const void* g_sv,
    const void* u_t, const void* u_su, const void* u_sv,
    const void* d_t, const void* d_su, const void* d_sv,
    const void* ktab, int num_experts, unsigned widths_gu, unsigned widths_d,
    void* ws, long long ws_bytes, void* out,
    int hidden, int inter, int top_k, int rows, void* stream) {
    int bad = ik_check(num_experts, hidden, inter, top_k, rows);
    if (bad) return bad;
    if (rows == 0) return 0;
    if (num_experts > IKP_PLAN_THREADS || (widths_gu & ~IKP_WIDTHS) || (widths_d & ~IKP_WIDTHS)) return (int)cudaErrorInvalidValue;
    if (!x || !sel || !rw || !g_t || !g_su || !g_sv || !u_t || !u_su || !u_sv || !d_t || !d_su || !d_sv || !ktab || !ws || !out)
        return (int)cudaErrorInvalidValue;
    const IkpWs w = ikp_layout(static_cast<char*>(ws), rows, num_experts);
    if (ws_bytes < (long long)w.bytes) return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(stream);
    const int E = num_experts;
    const int* sl = static_cast<const int*>(sel);
    const int* kt = static_cast<const int*>(ktab);
    ikp_hist_k<<<w.B, IKP_PLAN_THREADS, 0, st>>>(sl, w.hist, w.P, E);
    ikp_prefix_k<<<1, IKP_PLAN_THREADS, 0, st>>>(w.hist, w.toff, w.spair, w.items, w.nitems, w.B, E, w.cap_one);
    ikp_scatter_k<<<w.B, IKP_CHUNK, 0, st>>>(sl, w.hist, w.toff, w.spair, w.spos, w.P, E);
    ikp_rot_in_k<<<dim3((unsigned)w.P, (IK_HIDDEN / 128 + 3) / 4), 128, 0, st>>>(
        static_cast<const __nv_bfloat16*>(x), sl, w.spos, static_cast<const uint64_t*>(g_su), static_cast<const uint64_t*>(u_su), w.xs0,
        w.xs1, w.down, E);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    const uint64_t *gt = (const uint64_t*)g_t, *gsv = (const uint64_t*)g_sv, *ut = (const uint64_t*)u_t, *usv = (const uint64_t*)u_sv,
                   *dsu = (const uint64_t*)d_su, *dt = (const uint64_t*)d_t, *dsv = (const uint64_t*)d_sv;
#define IKP_GU(K2_) \
    if (!rc && (widths_gu & (1u << K2_))) rc = ikp_launch_gu<K2_>(w, w.xs0, w.xs1, gt, gsv, ut, usv, dsu, kt, st);
    IKP_GU(2) IKP_GU(3) IKP_GU(4) IKP_GU(5) IKP_GU(6) IKP_GU(7) IKP_GU(8) IKP_GU(10) IKP_GU(12) IKP_GU(14) IKP_GU(16)
#undef IKP_GU
#define IKP_D(K2_) \
    if (!rc && (widths_d & (1u << K2_))) rc = ikp_launch_d<K2_>(w, dt, dsv, kt, st);
    IKP_D(2) IKP_D(3) IKP_D(4) IKP_D(5) IKP_D(6) IKP_D(7) IKP_D(8) IKP_D(10) IKP_D(12) IKP_D(14) IKP_D(16)
#undef IKP_D
    if (rc) return rc;
    ik_combine<<<rows, 256, 0, st>>>(w.down, static_cast<const float*>(rw), static_cast<__nv_bfloat16*>(out), IK_HIDDEN, top_k);
    return GB_CHECK_LAUNCH();
}
