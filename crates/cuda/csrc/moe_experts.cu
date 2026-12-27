// gb-nvcc: --expt-relaxed-constexpr --fmad=false
// Grouped EXL3 routed experts for a MoE layer (GLM-5.3-Flash: 288 experts, top-8, gate/up 4096 -> 2048, down 2048 -> 4096,
// one width per layer and projection, mul1 codebook), as one pipeline of launches:
//
//   group           (row, slot) pairs -> distinct experts in id order, each with its member pairs in pair order
//   rot_in          per pair p = row * topk + slot: xg = fp16(H(x * suh_gate[e])), xu = fp16(H(x * suh_up[e]))      (H = FWHT/sqrt(128))
//   gemv (gate+up)  per (expert, 128 columns, K split, matrix): the expert's trellis times the member rows' xg / xu, fp32 partials
//   gateup epilogue per pair: sum the K splits in order, H, * svh, silu(gate) clamped to <= limit, up clamped to +-limit,
//                   product, * suh_down, H, fp16 -> xd
//   gemv (down)     the same kernel on xd
//   down + combine  per row: each slot's partials summed in split order, H, * svh_down -> y_k (fp32); then
//                   out = fmaf chain over the slots IN SLOT ORDER of w_k * y_k, then the shared expert's output added LAST
//
// The kernel design follows TensorFold's grouped expert GEMV (cuda/exl3/experts_grouped.cuh, experts.cu; MIT, pinned 9cd52ab; see
// THIRD_PARTY_NOTICES.md) over ExLlamaV3's decode (MIT, Copyright (c) 2025 Turboderp); the tile decode is REXL3's
// exl3_linear_decode.cuh, the step prefetch and warp reduction are exl3_linear.cu's decode kernel, here with the weight tile
// pointer taken per expert.
//
// ROW INVARIANCE BY CONSTRUCTION. Every number a pair p produces is a function of (x[row of p], expert of p, the layer's
// weights) alone:
//   * a pair is one row of a 16-row mma.m16n8k16 tile; mma keeps rows apart (row i of D depends on row i of A only), whatever the
//     other 15 rows hold and whichever of the 16 positions the pair takes, so the tile position and the other members do not matter;
//   * the K split SK, the warps per block WK, the columns per block and the tile order are functions of (K, N, bits) alone
//     (gb_moe_default_plan), never of the row count or of how many experts the window touches; every sum (over k tiles in a warp,
//     over warps in warp order, over splits in split order, over slots in slot order) has a fixed order; there are no atomics;
//   * the grouping only decides WHICH block computes a pair, never how.
// This file is compiled --fmad=false and every fused multiply-add in it is an explicit fmaf.

#include <stdint.h>

#include "common.cuh"
#include "cuda_caps.cuh"
#include "exl3_linear_decode.cuh"
#include "pdl.cuh"

using gbp_pdl::pdl_trigger;
using gbp_pdl::pdl_wait;

using namespace gbx;

namespace {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

constexpr int kGroupThreads = 1024;          // one expert a thread: E <= 1024
constexpr int kMaxTopK = 16;

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
    half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

// ---------------------------------------------------------------------------------------------------------------
// grouping

// One block: for every expert e < E (thread e) the pairs that picked it; distinct experts in id order, members in pair order.
// uids[u] / mcount[u] / members[u * maxm + j] (maxm = rows * topk, so no expert can overflow its list); *ucount = distinct count.
// Picks outside [0, E) belong to no expert.
__global__ void __launch_bounds__(kGroupThreads) group_kernel(const int* __restrict__ pick, int* __restrict__ uids,
                                                              int* __restrict__ ucount, int* __restrict__ mcount,
                                                              int* __restrict__ members, int P, int E) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[kGroupThreads / 32];
    pdl_wait();                                  // pick is the predecessor's output
    for (int i = threadIdx.x; i < P; i += kGroupThreads) sh_pick[i] = pick[i];
    __syncthreads();
    pdl_trigger();
    const int e = threadIdx.x;
    int cnt = 0;
    if (e < E)
        for (int i = 0; i < P; ++i) cnt += sh_pick[i] == e;
    const int used = cnt > 0;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) ucount[0] = s;
    }
    __syncthreads();
    if (!used) return;
    const int place = warp_tot[warp] + inc - used;
    uids[place] = e;
    mcount[place] = cnt;
    int j = 0;
    for (int i = 0; i < P; ++i)
        if (sh_pick[i] == e) members[(size_t)place * P + j++] = i;
}

// ---------------------------------------------------------------------------------------------------------------
// input rotation: out_mat[p] = fp16(H(x[row] * suh_mat[e])) for both matrices of a pair. One warp a 128-wide block.

__global__ void __launch_bounds__(128) rot_in_kernel(const void* __restrict__ x, int x_dtype, const int* __restrict__ pick,
                                                     const half* __restrict__ suh0, const half* __restrict__ suh1,
                                                     half* __restrict__ out0, half* __restrict__ out1, int K, int topk, int E) {
    pdl_wait();                                  // x and pick are the predecessors' outputs; first, early exits included
    pdl_trigger();
    const int p = blockIdx.x, mat = blockIdx.z;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int row = p / topk;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, (size_t)row * K + k, v);
    load4h((mat ? suh1 : suh0) + (size_t)e * K + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4h((mat ? out1 : out0) + (size_t)p * K + k, v);
}

// ---------------------------------------------------------------------------------------------------------------
// the grouped GEMV: Z[mat][split][pair][n] (fp32 partials) = rows of X[mat] (the member pairs) times the expert's W_q over the split's K range

// A lane's words of one k step: at 1 and 2 bits and at 5 and 6 bits (K2 = 10, 12) the warp loads the step together and
// each lane takes its words by shuffle (the same scheme as exl3_linear.cu's decode kernel). At 5 and 6 bits 8 * TW =
// 320 / 384 words divides 32 lanes exactly (10 / 12 words a lane).
template <int K2>
__host__ __device__ constexpr bool step_shuffled() {
    return K2 == 2 || K2 == 4 || K2 == 10 || K2 == 12;
}

template <int K2, int NJ = 8>
__host__ __device__ constexpr int step_regs() {
    return step_shuffled<K2>() ? NJ * tile_words<K2>() / 32 : NJ * lane_words<K2>();
}

// `wstart[q]` = `(lane's first word + q) % TW`, hoisted out of the k loop so no modulo runs per tile.
template <int K2, int NJ = 8>
__device__ __forceinline__ void load_step_at(const uint32_t* step, int lane, const int (&wstart)[lane_words<K2>()],
                                             uint32_t (&raw)[step_regs<K2, NJ>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    (void)lane;
    (void)wstart;
    if constexpr (step_shuffled<K2>()) {
#pragma unroll
        for (int c = 0; c < step_regs<K2, NJ>(); ++c) raw[c] = __ldg(step + c * 32 + lane);
    } else {
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + wstart[q]);
    }
}

// One j of a shuffled step whose tile spans at most two 32-lane rows (K2 = 10, 12): the lane's words of tile j out of the
// step's 8 * TW words, two shuffles a word. `lane` fixes the lane's first word (`lane_start`), so the requested word is
// j * TW + (word + q) % TW — the words `step_lane_words`' inline form loads. A tile starts in 32-lane row W0 (compile time
// from j) and spans at most the next one (TW <= 48), so the source register is the compile-time pair W0 / W0 + 1.
template <int K2, int J, int SR, int LW>
__device__ __forceinline__ void step_lane_words_half(const uint32_t (&raw)[SR], const int (&wstart)[LW],
                                                     uint32_t (&w)[LW]) {
    constexpr int TW = tile_words<K2>();
    constexpr int W0 = (J * TW) / 32;
#pragma unroll
    for (int q = 0; q < LW; ++q) {
        const int idx = J * TW + wstart[q];
        const uint32_t a = __shfl_sync(0xffffffffu, raw[W0], idx & 31);
        if constexpr (W0 + 1 < SR) {
            const uint32_t b = __shfl_sync(0xffffffffu, raw[W0 + 1], idx & 31);
            w[q] = (idx < (W0 + 1) * 32) ? a : b;
        } else {
            w[q] = a;
        }
    }
}

template <int K2, int NJ = 8>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[step_regs<K2, NJ>()], int j, int lane, bool prev,
                                                const int (&wstart)[lane_words<K2>()],
                                                uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    (void)wstart;
    if constexpr (K2 == 2 || K2 == 4) {
        static_assert(LW == 2, "a lane's windows span two words at 1 and 2 bits");
        constexpr int LPW = 8 / K2;
        const uint32_t r = raw[j * TW / 32];
        const int base = (j * TW) % 32;
        const uint32_t own = __shfl_sync(0xffffffffu, r, base + lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, base + (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;
    } else if constexpr (K2 == 10 || K2 == 12) {
        (void)prev;
        constexpr int SR = step_regs<K2, NJ>();
        if constexpr (NJ == 4) {
            switch (j) {
                case 0: step_lane_words_half<K2, 0, SR, LW>(raw, wstart, w); break;
                case 1: step_lane_words_half<K2, 1, SR, LW>(raw, wstart, w); break;
                case 2: step_lane_words_half<K2, 2, SR, LW>(raw, wstart, w); break;
                default: step_lane_words_half<K2, 3, SR, LW>(raw, wstart, w); break;
            }
        } else {
            switch (j) {
                case 0: step_lane_words_half<K2, 0, SR, LW>(raw, wstart, w); break;
                case 1: step_lane_words_half<K2, 1, SR, LW>(raw, wstart, w); break;
                case 2: step_lane_words_half<K2, 2, SR, LW>(raw, wstart, w); break;
                case 3: step_lane_words_half<K2, 3, SR, LW>(raw, wstart, w); break;
                case 4: step_lane_words_half<K2, 4, SR, LW>(raw, wstart, w); break;
                case 5: step_lane_words_half<K2, 5, SR, LW>(raw, wstart, w); break;
                case 6: step_lane_words_half<K2, 6, SR, LW>(raw, wstart, w); break;
                default: step_lane_words_half<K2, 7, SR, LW>(raw, wstart, w); break;
            }
        }
    } else {
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = raw[j * LW + q];
    }
}

// Block (n block of 128 columns, matrix * SK + split, distinct expert u): WK warps split the K range, the members go through in
// 16-row passes (an expert hit by more than 16 pairs repeats the pass; each pass is self-contained, so a pair's bits are the same
// in any pass at any tile position). GB10 decode: blockIdx.z strides over the distinct experts
// (`for (u = blockIdx.z; u < ucount[0]; u += gridDim.z)`, grid.z = min(umax, 64)) so a launch no longer carries empty no-op
// CTAs, and a block with no expert exits before pdl_wait(). ucount is group_kernel's output; group_kernel precedes rot_in,
// whose pdl_wait() returns (group complete, writes visible) before its pdl_trigger() admits this grid, so ucount is final and
// nothing this grid waits for writes it.
template <int K2, int CB, int WK, int NJ = 8>
__global__ void __launch_bounds__(WK * 32,
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
    (K2 == 10 && NJ == 4 && WK == 4) ? 6 : (NJ == 4 ? (WK <= 4 ? 4 : 2) : (WK <= 4 ? 3 : 2))
#else
    NJ == 4 ? (WK <= 4 ? 4 : 2) : (WK <= 4 ? 3 : 2)
#endif
) moe_gemv_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ TP0,
    const uint64_t* __restrict__ TP1, const int* __restrict__ uids, const int* __restrict__ ucount,
    const int* __restrict__ mcount, const int* __restrict__ members, float* __restrict__ Z, int K, int N, int P, int SK) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const int nu = ucount[0];                      // group_kernel's count: the predecessor chain has completed it (see above)
    if ((int)blockIdx.z >= nu) return;
    pdl_wait();                                  // uids, ucount, members and the rotated inputs are the predecessors' outputs
    pdl_trigger();
    __shared__ __align__(16) float red[WK * 4 * (NJ * 16)];   // 4 rows a warp: 4 KiB at WK = 4, NJ = 4 (8 KiB at NJ = 8)
    __shared__ int rows_sh[16];

    const int nb = blockIdx.x, split = blockIdx.y % SK, mat = blockIdx.y / SK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const long long stride_k = (long long)(N >> 4) * TW;
    // The lane's first word, bit offset and (first word + q) % TW depend on `lane` and K2 alone: hoist them out of the
    // k loop so no modulo runs per tile, and decode with the hoisted bit offset (`decode_lane_at`).
    int lword, boff;
    lane_start<K2>(lane, lword, boff);
    int wstart[LW];
#pragma unroll
    for (int q = 0; q < LW; ++q) wstart[q] = (lword + q) % TW;
    bool prev = false;
    if constexpr (K2 == 2 || K2 == 4) prev = lword != lane / (8 / K2);

    for (int u = (int)blockIdx.z; u < nu; u += (int)gridDim.z) {
        const int e = uids[u], cnt = mcount[u];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
        const half* X = mat ? X1 : X0;
        const uint32_t* tiles = T + (size_t)nb * NJ * TW;
        const int* mem = members + (size_t)u * P;

        for (int m0 = 0; m0 < cnt; m0 += 16) {
            if (threadIdx.x < 16) {
                const int m = m0 + threadIdx.x;
                rows_sh[threadIdx.x] = m < cnt ? mem[m] : -1;
            }
            __syncthreads();
            const int first = rows_sh[0];                      // a pass has at least one member
            const int ra = rows_sh[g] >= 0 ? rows_sh[g] : first;
            const int rb = rows_sh[g + 8] >= 0 ? rows_sh[g + 8] : first;   // padded rows repeat a member and are never stored
            const half* x0 = X + (size_t)ra * K;
            const half* x1 = X + (size_t)rb * K;

            float acc[NJ][2][4];
#pragma unroll
            for (int i = 0; i < NJ; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

            const uint32_t* tile = tiles + (size_t)kt0 * stride_k;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
            if constexpr (K2 == 10 && NJ == 4) {
                // B300 (sm_10x) 0-ULP 4-tile __ldg MLP path: drops SHFL.IDX + prefetch regs (116 -> <=80 regs, 24 warps/SM).
                const int w0 = wstart[0], w1 = wstart[1], w2 = wstart[2];
#pragma unroll 1
                for (int i = 0; i < per_warp; ++i) {
                    const int kt = kt0 + i;
                    uint32_t a[4];
                    a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
                    a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
                    a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
                    a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
                    const uint32_t* row_t = tile + (size_t)i * stride_k;
                    uint32_t ws[NJ][3];
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const uint32_t* tj = row_t + j * TW;
                        ws[j][0] = __ldg(tj + w0);
                        ws[j][1] = __ldg(tj + w1);
                        ws[j][2] = __ldg(tj + w2);
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        uint32_t b0[2], b1[2];
                        decode_lane_at<K2, CB>(ws[j], boff, b0, b1);
                        mma16816(acc[j][0], a, b0);
                        mma16816(acc[j][1], a, b1);
                    }
                }
            } else
#endif
            {
                constexpr bool PF = K2 <= 12;
                constexpr int SR = step_regs<K2, NJ>();
                uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
                if constexpr (PF) load_step_at<K2, NJ>(tile, lane, wstart, cur);
#pragma unroll 1
                for (int i = 0; i < per_warp; ++i) {
                    const int kt = kt0 + i;
                    uint32_t a[4];
                    a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
                    a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
                    a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
                    a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
                    if constexpr (PF) {
                        if (i + 1 < per_warp) load_step_at<K2, NJ>(tile + (size_t)(i + 1) * stride_k, lane, wstart, nxt);
                    }
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        uint32_t w[LW];
                        if constexpr (PF) step_lane_words<K2, NJ>(cur, j, lane, prev, wstart, w);
                        else ldg_lane_words_at<K2>(tile + (size_t)i * stride_k + j * TW, lword, w);
                        uint32_t b0[2], b1[2];
                        decode_lane_at<K2, CB>(w, boff, b0, b1);
                        mma16816(acc[j][0], a, b0);
                        mma16816(acc[j][1], a, b1);
                    }
                    if constexpr (PF) {
#pragma unroll
                        for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                    }
                }
            }

            // the warps' sums in warp order, one 4-row chunk at a time (red holds WK * 4 rows): rows 0-7 then 8-15 of
            // the pass, each split into its two 4-row halves with __syncthreads() between them. A row's sum still runs
            // over the warps in the same order, so the bits are unchanged.
            constexpr int C4 = NJ * 4;                         // float4 chunks in one row of red (NJ * 16 columns)
            for (int base = 0; base < 16 && m0 + base < cnt; base += 4) {
                const int rn = min(cnt - m0 - base, 4);
                const int rlo = base & 8;                      // accumulator pair: rows 0-7 (d0,d1) or 8-15 (d2,d3)
                const int rhi = base & 7;                      // g offset within that 8-row half
                __syncthreads();                               // red is reused by every chunk; rows_sh is final
#pragma unroll
                for (int i = 0; i < NJ; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        if (g >= rhi && g < rhi + 4)
                            *reinterpret_cast<float2*>(red + (warp * 4 + (g - rhi)) * (NJ * 16) + col) =
                                rlo ? make_float2(acc[i][h][2], acc[i][h][3]) : make_float2(acc[i][h][0], acc[i][h][1]);
                    }
                __syncthreads();
                for (int idx = threadIdx.x; idx < rn * C4; idx += WK * 32) {
                    const int r = idx / C4, c = 4 * (idx % C4);
                    float4 s = *reinterpret_cast<const float4*>(red + r * (NJ * 16) + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * 4 + r) * (NJ * 16) + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    const int p = rows_sh[base + r];
                    *reinterpret_cast<float4*>(Z + (((size_t)mat * SK + split) * P + p) * N + (size_t)nb * (NJ * 16) + c) = s;
                }
            }
            __syncthreads();                                   // rows_sh and red are reused by the next pass
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// epilogues. One warp a 128-wide block of one pair (or one row for the combine).

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// Per pair: gate and up partials -> activation -> xd = fp16(H((act * suh_down[e]))). limit > 0 clamps silu(gate) from above and
// up to +-limit (the oracle's act_gate: the activated gate is clamped, not the pre-activation).
__global__ void __launch_bounds__(128) gateup_epilogue_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                                              const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                                                              const half* __restrict__ suh_d, half* __restrict__ xd, int P, int N,
                                                              int SK, int E, float limit) {
    pdl_wait();                                  // Z (the gate / up partials) and pick are the predecessors' outputs
    pdl_trigger();
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= N) return;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    {
        const float* zg = Z + (size_t)p * N + n;
        const float* zu = Z + ((size_t)SK * P + p) * N + n;
        float4 sg = *reinterpret_cast<const float4*>(zg), su = *reinterpret_cast<const float4*>(zu);
        for (int s = 1; s < SK; ++s) {
            const float4 a = *reinterpret_cast<const float4*>(zg + (size_t)s * P * N);
            const float4 b = *reinterpret_cast<const float4*>(zu + (size_t)s * P * N);
            sg.x += a.x; sg.y += a.y; sg.z += a.z; sg.w += a.w;
            su.x += b.x; su.y += b.y; su.z += b.z; su.w += b.w;
        }
        gv[0] = sg.x; gv[1] = sg.y; gv[2] = sg.z; gv[3] = sg.w;
        uv[0] = su.x; uv[1] = su.y; uv[2] = su.z; uv[3] = su.w;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float sg4[4], su4[4], sd4[4], v[4];
    load4h(svh_g + (size_t)e * N + n, sg4);
    load4h(svh_u + (size_t)e * N + n, su4);
    load4h(suh_d + (size_t)e * N + n, sd4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * HAD_SCALE * sg4[j];
        float u = uv[j] * HAD_SCALE * su4[j];
        float x = silu_f(g);
        if (limit > 0.0f) {
            x = fminf(x, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        v[j] = (x * u) * sd4[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4h(xd + (size_t)p * N + n, v);
}

// Block (row, 128 columns of the model width), warp k = slot k: y_k = H(sum of the K splits) * svh_down[e_k] (fp32); warp 0 then
// adds the slots in slot order, acc = fmaf(w_k, y_k, acc) from 0, and the shared expert's output last.
__global__ void __launch_bounds__(32 * kMaxTopK) down_combine_kernel(
    const float* __restrict__ Z, const int* __restrict__ pick, const half* __restrict__ svh_d, const half* __restrict__ wts,
    const float* __restrict__ shared, float* __restrict__ y_pairs, float* __restrict__ out, int P, int D, int SK, int E,
    int topk) {
    __shared__ float4 part[kMaxTopK][32];
    __shared__ int ok_sh[kMaxTopK];
    pdl_wait();                                  // Z, pick, the weights and the shared output are the predecessors' outputs
    pdl_trigger();
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    if (k < topk) {
        const int p = r * topk + k;
        const int e = pick[p];
        const bool ok = e >= 0 && e < E;
        float o[4] = {0.f, 0.f, 0.f, 0.f};
        if (ok) {
            float4 s = *reinterpret_cast<const float4*>(Z + (size_t)p * D + n);
            for (int q = 1; q < SK; ++q) {
                const float4 a = *reinterpret_cast<const float4*>(Z + ((size_t)q * P + p) * D + n);
                s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w;
            }
            float v[4] = {s.x, s.y, s.z, s.w}, sv[4];
            fwht128(v, lane);
            load4h(svh_d + (size_t)e * D + n, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * sv[j];
            if (y_pairs) *reinterpret_cast<float4*>(y_pairs + (size_t)p * D + n) = make_float4(o[0], o[1], o[2], o[3]);
        }
        part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
        if (lane == 0) ok_sh[k] = ok;
    }
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < topk; ++q) {
        if (!ok_sh[q]) continue;
        const float w = __half2float(wts[(size_t)r * topk + q]);
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
    if (shared) {
        const float4 sh = *reinterpret_cast<const float4*>(shared + (size_t)r * D + n);
        acc[0] += sh.x; acc[1] += sh.y; acc[2] += sh.z; acc[3] += sh.w;
    }
    *reinterpret_cast<float4*>(out + (size_t)r * D + n) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// ---------------------------------------------------------------------------------------------------------------
// Fused Hy4 decode chain: gateup_fused + down_fused + combine_rows (shape 1536 -> 1536, plans (2, 4) for both).
//
// One CTA owns one 128-column Hadamard block of one expert and both matrices of a projection (gate and up, or down).
// WK = 8 warps emulate the old (SK = 2, WK = 4) plan exactly: warps 0..3 run the first 48 K tiles of the old split 0
// (per_warp = 12 tiles), warps 4..7 run the old split 1's 48 tiles, the warp sums are combined as
//   s0 = ((w0 + w1) + w2) + w3,  s1 = ((w4 + w5) + w6) + w7,  total = s0 + s1
// — the old Z[0] + Z[1] split sum, bit for bit — and the epilogue runs in the same CTA on shared memory, so no Z
// partials are ever written or read. Every operation order (tile order in the warp, warp sum, split sum, FWHT,
// scales, SiLU / clamps, slot sum + shared last) is the old chain's.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void moe_cp_async16(void* smem_ptr, const void* glob_ptr) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob_ptr));
}
#endif

// One warp's K-slice of a 16-row pass: acc[NJ][2][4] += x @ tile over this warp's `per_warp` tiles, with the old
// moe_gemv_kernel's exact load, prefetch, decode and mma order (--fmad=false, one mma per tile and column pair).
// For 5-bit (K2 == 10, NJ == 4) on sm_80+, stages 4 contiguous 40-word tiles (640 B = 40 x 16 B) via a 2-stage
// cp.async.cg SMEM double-buffer, eliminating 24 SHFL.IDX instructions/step and dropping register pressure (0-ULP).
template <int K2, int CB, int NJ>
__device__ __forceinline__ void gemv_fused_acc(const half* __restrict__ x0, const half* __restrict__ x1,
                                               const uint32_t* __restrict__ tiles, int per_warp, int kt0,
                                               long long stride_k, int lane, int t, int lword, int boff,
                                               const int (&wstart)[lane_words<K2>()], bool prev,
                                               float (&acc)[NJ][2][4], uint32_t* k10_smem_warp = nullptr) {
    constexpr int TW = tile_words<K2>();
#pragma unroll
    for (int i = 0; i < NJ; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;
    const uint32_t* tile = tiles + (size_t)kt0 * stride_k;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (K2 == 10 && NJ == 4) {
        if (k10_smem_warp != nullptr && per_warp > 0) {
            auto issue = [&](int buf, const uint32_t* src) {
                uint32_t* dst = k10_smem_warp + buf * 160;
                moe_cp_async16(dst + lane * 4, src + lane * 4);
                if (lane < 8) moe_cp_async16(dst + 128 + lane * 4, src + 128 + lane * 4);
                asm volatile("cp.async.commit_group;\n" ::);
            };
            issue(0, tile);
            int buf = 0;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i) {
                if (i + 1 < per_warp) issue(buf ^ 1, tile + (size_t)(i + 1) * stride_k);
                if (i + 1 < per_warp) asm volatile("cp.async.wait_group 1;\n" ::);
                else                  asm volatile("cp.async.wait_group 0;\n" ::);
                __syncwarp();
                const int kt = kt0 + i;
                uint32_t a[4];
                a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
                a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
                a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
                a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
                const uint32_t* sb = k10_smem_warp + buf * 160;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w[3] = {sb[j * TW + wstart[0]], sb[j * TW + wstart[1]], sb[j * TW + wstart[2]]};
                    uint32_t b0[2], b1[2];
                    decode_lane_at<10, CB>(w, boff, b0, b1);
                    mma16816(acc[j][0], a, b0);
                    mma16816(acc[j][1], a, b1);
                }
                buf ^= 1;
            }
            return;
        }
    }
#endif
    constexpr bool PF = K2 <= 12;
    constexpr int SR = step_regs<K2, NJ>();
    uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
    if constexpr (PF) load_step_at<K2, NJ>(tile, lane, wstart, cur);
#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        const int kt = kt0 + i;
        uint32_t a[4];
        a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
        a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
        if constexpr (PF) {
            if (i + 1 < per_warp) load_step_at<K2, NJ>(tile + (size_t)(i + 1) * stride_k, lane, wstart, nxt);
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            uint32_t w[lane_words<K2>()];
            if constexpr (PF) step_lane_words<K2, NJ>(cur, j, lane, prev, wstart, w);
            else ldg_lane_words_at<K2>(tile + (size_t)i * stride_k + j * TW, lword, w);
            uint32_t b0[2], b1[2];
            decode_lane_at<K2, CB>(w, boff, b0, b1);
            mma16816(acc[j][0], a, b0);
            mma16816(acc[j][1], a, b1);
        }
        if constexpr (PF) {
#pragma unroll
            for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
        }
    }
}

// Reduce WK = 8 warps' accumulators for a 16-row pass (in 4-row chunks) into `stage[16][128]` at columns
// [col0, col0 + 64). The warp order is two-stage, ((w0+w1)+w2)+w3 then ((w4+w5)+w6)+w7, then s0 + s1: the old
// (SK = 2, WK = 4) split-0 + split-1 sum, bit for bit.
template <int WK, int NJ>
__device__ __forceinline__ void reduce_pass_to_stage(const float (&acc)[NJ][2][4], float* __restrict__ red,
                                                     float* __restrict__ stage, int col0, int rem,
                                                     int warp, int g, int t) {
    static_assert(WK == 8, "two stages of four warps emulate the old SK = 2, WK = 4 plan");
    constexpr int C4 = NJ * 4;
    constexpr int HALF = WK / 2;
    for (int base = 0; base < 16 && base < rem; base += 4) {
        const int rn = min(rem - base, 4);
        const int rlo = base & 8;
        const int rhi = base & 7;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NJ; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                if (g >= rhi && g < rhi + 4)
                    *reinterpret_cast<float2*>(red + (warp * 4 + (g - rhi)) * (NJ * 16) + col) =
                        rlo ? make_float2(acc[i][h][2], acc[i][h][3]) : make_float2(acc[i][h][0], acc[i][h][1]);
            }
        __syncthreads();
        for (int idx = threadIdx.x; idx < rn * C4; idx += WK * 32) {
            const int r = idx / C4, c = 4 * (idx % C4);
            float4 s0 = *reinterpret_cast<const float4*>(red + r * (NJ * 16) + c);
#pragma unroll
            for (int w = 1; w < HALF; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(red + (w * 4 + r) * (NJ * 16) + c);
                s0.x += q.x; s0.y += q.y; s0.z += q.z; s0.w += q.w;
            }
            float4 s1 = *reinterpret_cast<const float4*>(red + (HALF * 4 + r) * (NJ * 16) + c);
#pragma unroll
            for (int w = HALF + 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(red + (w * 4 + r) * (NJ * 16) + c);
                s1.x += q.x; s1.y += q.y; s1.z += q.z; s1.w += q.w;
            }
            s0.x += s1.x; s0.y += s1.y; s0.z += s1.z; s0.w += s1.w;
            *reinterpret_cast<float4*>(stage + (base + r) * 128 + col0 + c) = s0;
        }
    }
    __syncthreads();
}

// Fused gate/up decode: xd [P, N] fp16 from the rotated inputs X0/X1 (per pair), the expert trellises TP0/TP1, and the
// expert's scales, with the gateup_epilogue_kernel math in the same CTA. act: 0 = silu with the oracle's clamp
// (gateup_epilogue_kernel), 1 = silu(min(g, limit)) * clamp(u), 2 = relu2(max(g, 0)^2) * clamp(u). limit <= 0: no clamp.
template <int K2, int CB, int WK = 8, int NJ = 4>
__global__ void __launch_bounds__(WK * 32, 2) moe_gateup_fused_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ TP0,
    const uint64_t* __restrict__ TP1, const int* __restrict__ uids, const int* __restrict__ ucount,
    const int* __restrict__ mcount, const int* __restrict__ members, const half* __restrict__ svh_g,
    const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int P,
    int act, float limit) {
    const int nu = ucount[0];
    if ((int)blockIdx.z >= nu) return;
    pdl_wait();                                  // uids, ucount, members, xg and xu are the predecessors' outputs
    pdl_trigger();
    __shared__ __align__(16) float red[WK * 4 * (NJ * 16)];          // 8 KiB at WK = 8, NJ = 4
    __shared__ __align__(16) float gstage[16 * 128];                 // 8 KiB
    __shared__ __align__(16) float ustage[16 * 128];                 // 8 KiB
    __shared__ __align__(16) uint32_t k10_smem[K2 == 10 && NJ == 4 ? WK : 1][K2 == 10 && NJ == 4 ? 320 : 1];
    __shared__ int rows_sh[16];

    const int nb = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / WK;
    const int kt0 = warp * per_warp;
    const long long stride_k = (long long)(N >> 4) * tile_words<K2>();
    int lword, boff;
    lane_start<K2>(lane, lword, boff);
    int wstart[lane_words<K2>()];
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) wstart[q] = (lword + q) % tile_words<K2>();
    bool prev = false;
    if constexpr (K2 == 2 || K2 == 4) prev = lword != lane / (8 / K2);

    const int u = blockIdx.z;
    const int e = uids[u], cnt = mcount[u];
    const int* mem = members + (size_t)u * P;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(TP0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(TP1[e]);
    const int n = nb * 128 + 4 * lane;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        if (threadIdx.x < 16) {
            const int m = m0 + threadIdx.x;
            rows_sh[threadIdx.x] = m < cnt ? mem[m] : -1;
        }
        __syncthreads();
        const int first = rows_sh[0];
        const int ra = rows_sh[g] >= 0 ? rows_sh[g] : first;
        const int rb = rows_sh[g + 8] >= 0 ? rows_sh[g + 8] : first;
        const int rem = min(cnt - m0, 16);
        for (int mat = 0; mat < 2; ++mat) {
            const half* X = mat ? X1 : X0;
            const uint32_t* T = mat ? T1 : T0;
            float* stage = mat ? ustage : gstage;
            const half* x0 = X + (size_t)ra * K;
            const half* x1 = X + (size_t)rb * K;
            const uint32_t* tiles = T + (size_t)nb * 2 * NJ * tile_words<K2>();
            for (int half = 0; half < 2; ++half) {
                float acc[NJ][2][4];
                gemv_fused_acc<K2, CB, NJ>(x0, x1, tiles + (size_t)half * NJ * tile_words<K2>(), per_warp, kt0,
                                           stride_k, lane, t, lword, boff, wstart, prev, acc,
                                           (K2 == 10 && NJ == 4) ? k10_smem[warp] : nullptr);
                reduce_pass_to_stage<WK, NJ>(acc, red, stage, half * 64, rem, warp, g, t);
            }
        }
        // gateup_epilogue_kernel's arithmetic: 8 warps x 2 rows of the pass
        float sg4[4], su4[4], sd4[4];
        load4h(svh_g + (size_t)e * N + n, sg4);
        load4h(svh_u + (size_t)e * N + n, su4);
        load4h(suh_d + (size_t)e * N + n, sd4);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + warp;
            const int p = rows_sh[r];
            if (p < 0) continue;
            const float4 g4 = *reinterpret_cast<const float4*>(gstage + r * 128 + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(ustage + r * 128 + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w}, uv[4] = {u4.x, u4.y, u4.z, u4.w}, v[4];
            fwht128(gv, lane);
            fwht128(uv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gv[j] * HAD_SCALE * sg4[j];
                float u = uv[j] * HAD_SCALE * su4[j];
                float x;
                if (act == 2) {
                    x = fmaxf(g, 0.0f);
                    x = x * x;
                    if (limit > 0.0f) u = fminf(fmaxf(u, -limit), limit);
                } else if (act == 1) {
                    if (limit > 0.0f) {
                        x = fminf(g, limit);
                        u = fminf(fmaxf(u, -limit), limit);
                    } else {
                        x = g;
                    }
                    x = silu_f(x);
                } else {
                    x = silu_f(g);
                    if (limit > 0.0f) {
                        x = fminf(x, limit);
                        u = fminf(fmaxf(u, -limit), limit);
                    }
                }
                v[j] = (x * u) * sd4[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4h(xd + (size_t)p * N + n, v);
        }
        __syncthreads();                                   // rows_sh, stages and red are reused by the next pass
    }
}

// Fused down decode: y_pairs [P, N] fp32 = fwht128(sum of the emulated K splits) * HAD_SCALE * svh_d[e] per pair,
// exactly down_combine_kernel's per-slot arithmetic, in the same CTA as the GEMV.
template <int K2, int CB, int WK = 8, int NJ = 4>
__global__ void __launch_bounds__(WK * 32, 2) moe_down_fused_kernel(
    const half* __restrict__ X, const uint64_t* __restrict__ TP, const int* __restrict__ uids,
    const int* __restrict__ ucount, const int* __restrict__ mcount, const int* __restrict__ members,
    const half* __restrict__ svh_d, float* __restrict__ y_pairs, int K, int N, int P) {
    const int nu = ucount[0];
    if ((int)blockIdx.z >= nu) return;
    pdl_wait();                                  // uids, ucount, members, xd and svh_d are the predecessors' outputs
    pdl_trigger();
    __shared__ __align__(16) float red[WK * 4 * (NJ * 16)];          // 8 KiB at WK = 8, NJ = 4
    __shared__ __align__(16) float ostage[16 * 128];                 // 8 KiB
    __shared__ __align__(16) uint32_t k10_smem[K2 == 10 && NJ == 4 ? WK : 1][K2 == 10 && NJ == 4 ? 320 : 1];
    __shared__ int rows_sh[16];

    const int nb = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / WK;
    const int kt0 = warp * per_warp;
    const long long stride_k = (long long)(N >> 4) * tile_words<K2>();
    int lword, boff;
    lane_start<K2>(lane, lword, boff);
    int wstart[lane_words<K2>()];
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) wstart[q] = (lword + q) % tile_words<K2>();
    bool prev = false;
    if constexpr (K2 == 2 || K2 == 4) prev = lword != lane / (8 / K2);

    const int u = blockIdx.z;
    const int e = uids[u], cnt = mcount[u];
    const int* mem = members + (size_t)u * P;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(TP[e]);
    const uint32_t* tiles = T + (size_t)nb * 2 * NJ * tile_words<K2>();
    const int n = nb * 128 + 4 * lane;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        if (threadIdx.x < 16) {
            const int m = m0 + threadIdx.x;
            rows_sh[threadIdx.x] = m < cnt ? mem[m] : -1;
        }
        __syncthreads();
        const int first = rows_sh[0];
        const int ra = rows_sh[g] >= 0 ? rows_sh[g] : first;
        const int rb = rows_sh[g + 8] >= 0 ? rows_sh[g + 8] : first;
        const int rem = min(cnt - m0, 16);
        const half* x0 = X + (size_t)ra * K;
        const half* x1 = X + (size_t)rb * K;
        for (int half = 0; half < 2; ++half) {
            float acc[NJ][2][4];
            gemv_fused_acc<K2, CB, NJ>(x0, x1, tiles + (size_t)half * NJ * tile_words<K2>(), per_warp, kt0,
                                       stride_k, lane, t, lword, boff, wstart, prev, acc,
                                       (K2 == 10 && NJ == 4) ? k10_smem[warp] : nullptr);
            reduce_pass_to_stage<WK, NJ>(acc, red, ostage, half * 64, rem, warp, g, t);
        }
        float sv[4];
        load4h(svh_d + (size_t)e * N + n, sv);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + warp;
            const int p = rows_sh[r];
            if (p < 0) continue;
            const float4 o4 = *reinterpret_cast<const float4*>(ostage + r * 128 + 4 * lane);
            float ov[4] = {o4.x, o4.y, o4.z, o4.w}, o[4];
            fwht128(ov, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = ov[j] * HAD_SCALE * sv[j];
            *reinterpret_cast<float4*>(y_pairs + (size_t)p * N + n) = make_float4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }
}

// Full-machine slot combine: out [rows, D] fp32 = fmaf chain over the slots IN SLOT ORDER of w_k * y_pairs[p], then the
// shared expert's output added LAST, exactly down_combine_kernel's warp-0 arithmetic. Grid (rows, D / 32) uses all 48
// GB10 SMs even at one row; one thread a column.
__global__ void __launch_bounds__(32) moe_combine_rows_kernel(
    const int* __restrict__ pick, const half* __restrict__ wts, const float* __restrict__ y_pairs,
    const float* __restrict__ shared, float* __restrict__ out, int rows, int D, int E, int topk) {
    pdl_wait();                                  // pick, wts, y_pairs and the shared output are the predecessors' outputs
    pdl_trigger();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n = blockIdx.y * 32 + threadIdx.x;
    if (n >= D) return;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int p = r * topk + k;
        const int e = pick[p];
        if (e < 0 || e >= E) continue;
        acc = fmaf(__half2float(wts[p]), y_pairs[(size_t)p * D + n], acc);
    }
    if (shared) acc += shared[(size_t)r * D + n];
    out[(size_t)r * D + n] = acc;
}

// The shared expert's activation between its dense EXL3 linears (the oracle's act_mul with act_limit): a = fp16(min(silu(g), L) * clamp(u, -L, L)).
__global__ void __launch_bounds__(256) swiglu_limit_kernel(const float* __restrict__ g, const float* __restrict__ u, half* __restrict__ a,
                                                           long long n, float limit) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = silu_f(g[i]), y = u[i];
    if (limit > 0.0f) {
        x = fminf(x, limit);
        y = fminf(fmaxf(y, -limit), limit);
    }
    a[i] = __float2half_rn(x * y);
}

// The BailingMoeV3 (Ling-3.1-flash-1019) clamp: the GATE is clamped BEFORE silu and up to +-limit, then silu(gate) * up:
// a = fp16(silu(min(g, L)) * clamp(u, -L, L)). limit <= 0: no clamp (plain silu(g) * u).
__global__ void __launch_bounds__(256) swiglu_clamped_kernel(const float* __restrict__ g, const float* __restrict__ u, half* __restrict__ a,
                                                             long long n, float limit) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i], y = u[i];
    if (limit > 0.0f) {
        x = fminf(x, limit);
        y = fminf(fmaxf(y, -limit), limit);
    }
    a[i] = __float2half_rn(silu_f(x) * y);
}

// ---------------------------------------------------------------------------------------------------------------
// launch plumbing

bool dtype_ok(int d) { return d >= 0 && d <= 2; }

template <int K2, int CB, int WK, int NJ>
int launch_gemv(const half* X0, const half* X1, const uint64_t* TP0, const uint64_t* TP1, const int* uids, const int* ucount,
                const int* mcount, const int* members, float* Z, int mats, int K, int N, int P, int SK, int umax,
                cudaStream_t st) {
    // Persistent expert dimension: grid.z = min(umax, 64); each block strides `u += gridDim.z` over ucount[0] distinct
    // experts, so the launch no longer carries ~umax - ucount no-op CTAs (bit-identical: the grouping only decides which
    // block runs which expert, never how).
    const int gz = gbx_cuda::is_sm_10x() ? umax : (umax < 64 ? umax : 64);
    const dim3 grid((unsigned)(N / (NJ * 16)), (unsigned)(mats * SK), (unsigned)gz);
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), moe_gemv_kernel<K2, CB, WK, NJ>, grid, dim3(WK * 32), 0, st, X0, X1, TP0, TP1,
                               uids, ucount, mcount, members, Z, K, N, P, SK);
}

#define GB_MOE_FOR_CB(X, K2, WK) X(K2, 0, WK) X(K2, 1, WK) X(K2, 2, WK)
#define GB_MOE_FOR_ALL(X, WK)                                                                                          \
    GB_MOE_FOR_CB(X, 2, WK) GB_MOE_FOR_CB(X, 4, WK) GB_MOE_FOR_CB(X, 6, WK) GB_MOE_FOR_CB(X, 8, WK)                    \
    GB_MOE_FOR_CB(X, 10, WK) GB_MOE_FOR_CB(X, 12, WK) GB_MOE_FOR_CB(X, 14, WK) GB_MOE_FOR_CB(X, 16, WK)

#define GB_MOE_FUSED_FOR_CB(X, K2) X(K2, 0) X(K2, 1) X(K2, 2)
#define GB_MOE_FUSED_FOR_ALL(X)                                                                                        \
    GB_MOE_FUSED_FOR_CB(X, 2) GB_MOE_FUSED_FOR_CB(X, 4) GB_MOE_FUSED_FOR_CB(X, 6) GB_MOE_FUSED_FOR_CB(X, 8)            \
    GB_MOE_FUSED_FOR_CB(X, 10) GB_MOE_FUSED_FOR_CB(X, 12) GB_MOE_FUSED_FOR_CB(X, 14) GB_MOE_FUSED_FOR_CB(X, 16)

template <int K2, int CB>
int launch_gateup_fused(const half* X0, const half* X1, const uint64_t* TP0, const uint64_t* TP1, const int* uids,
                        const int* ucount, const int* mcount, const int* members, const half* svh_g, const half* svh_u,
                        const half* suh_d, half* xd, int K, int N, int P, int umax, int act, float limit,
                        cudaStream_t st) {
    const dim3 grid((unsigned)(N / 128), 1u, (unsigned)umax);
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), moe_gateup_fused_kernel<K2, CB, 8, 4>, grid, dim3(256), 0, st,
                               X0, X1, TP0, TP1, uids, ucount, mcount, members, svh_g, svh_u, suh_d, xd, K, N, P, act,
                               limit);
}

template <int K2, int CB>
int launch_down_fused(const half* X, const uint64_t* TP, const int* uids, const int* ucount, const int* mcount,
                      const int* members, const half* svh_d, float* y_pairs, int K, int N, int P, int umax,
                      cudaStream_t st) {
    const dim3 grid((unsigned)(N / 128), 1u, (unsigned)umax);
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), moe_down_fused_kernel<K2, CB, 8, 4>, grid, dim3(256), 0, st,
                               X, TP, uids, ucount, mcount, members, svh_d, y_pairs, K, N, P);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// C ABI

// The plan of a K x N layer: K splits and warps a block, from the SHAPE alone (never from the row count, which would change the reduction
// order). `mats` is the number of matrices one launch runs (2 for gate and up, 1 for down). The rule aims at 64 blocks of 128 columns a
// distinct expert (`nb * mats * sk`), the best of the measured K splits for the GLM shapes (gate/up 4096 -> 2048: 2 splits, down 2048 ->
// 4096: 2 splits; head-to-head at 1..16 rows within 3.6% of each other, see testdata/gpu/moe_tverify.txt), keeps at least 8 k tiles a warp
// and a split that divides. out[0] = SK, out[1] = WK. Returns 0, or cudaErrorInvalidValue for a shape the kernels do not take.
GB_EXPORT int gb_moe_default_plan(int k, int n, int bits, int mats, int* out) {
    if (k <= 0 || n <= 0 || k % 128 || n % 128 || bits < 1 || bits > 8 || mats < 1 || mats > 2 || !out) return (int)cudaErrorInvalidValue;
    const int wk = 4, kt = k / 16, nb = n / 128;
    int sk = 64 / (nb * mats);
    if (sk < 1) sk = 1;
    while (sk > 1 && (kt % (sk * wk) || kt / (sk * wk) < 8)) sk /= 2;
    out[0] = sk;
    out[1] = wk;
    return kt % (sk * wk) ? (int)cudaErrorInvalidValue : 0;
}

// Groups the P = rows * topk picks. uids [min(P, E)], mcount [min(P, E)], members [min(P, E) * P], ucount [1]. E <= 1024.
GB_EXPORT int gb_moe_group(const void* pick, void* uids, void* ucount, void* mcount, void* members, int rows, int topk, int E,
                           void* stream) {
    const int P = rows * topk;
    if (rows < 1 || topk < 1 || topk > kMaxTopK || E < 1 || E > kGroupThreads || !pick || !uids || !ucount || !mcount || !members)
        return (int)cudaErrorInvalidValue;
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), group_kernel, dim3(1), dim3(kGroupThreads), (size_t)P * sizeof(int),
                               gb_stream(stream), static_cast<const int*>(pick), static_cast<int*>(uids), static_cast<int*>(ucount),
                               static_cast<int*>(mcount), static_cast<int*>(members), P, E);
}

// out0/out1 [rows * topk, K] fp16: the rotated inputs of gate and up per pair (pairs with a pick outside [0, E) are skipped).
GB_EXPORT int gb_moe_rot_in(const void* x, int x_dtype, const void* pick, const void* suh0, const void* suh1, void* out0,
                            void* out1, int rows, int topk, int K, int E, void* stream) {
    if (rows < 1 || topk < 1 || topk > kMaxTopK || K <= 0 || K % 128 || E < 1 || !dtype_ok(x_dtype) || !x || !pick || !suh0 ||
        !suh1 || !out0 || !out1)
        return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)(rows * topk), (unsigned)((K / 128 + 3) / 4), 2);
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), rot_in_kernel, grid, dim3(128), 0, gb_stream(stream), x, x_dtype,
                               static_cast<const int*>(pick), static_cast<const half*>(suh0), static_cast<const half*>(suh1),
                               static_cast<half*>(out0), static_cast<half*>(out1), K, topk, E);
}

// The grouped GEMV of `mats` (1 or 2) matrices: Z [mats][sk][P][n] fp32 partials. tp0/tp1: per-expert trellis device addresses
// (uint64 [E]), each a [K/16, N/16, 16 * bits] int16 trellis. x0/x1 [P, K] fp16. umax = min(P, E).
GB_EXPORT int gb_moe_gemv(const void* x0, const void* x1, const void* tp0, const void* tp1, const void* uids, const void* ucount,
                          const void* mcount, const void* members, void* z, int mats, int K, int N, int P, int bits,
                          int codebook, int sk, int wk, int umax, void* stream) {
    if (mats < 1 || mats > 2 || K <= 0 || N <= 0 || K % 128 || N % 128 || P < 1 || bits < 1 || bits > 8 || codebook < 0 ||
        codebook > 2 || sk < 1 || (wk != 4) || (K / 16) % (sk * wk) || umax < 1 || !x0 || !tp0 || !uids || !ucount || !mcount ||
        !members || !z || (mats == 2 && (!x1 || !tp1)))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const half* X0 = static_cast<const half*>(x0);
    const half* X1 = static_cast<const half*>(mats == 2 ? x1 : x0);
    const uint64_t* T0 = static_cast<const uint64_t*>(tp0);
    const uint64_t* T1 = static_cast<const uint64_t*>(mats == 2 ? tp1 : tp0);
#define GB_G(K2_, CB_, WK_)                                                                                            \
    if (2 * bits == K2_ && codebook == CB_ && wk == WK_)                                                               \
        return launch_gemv<K2_, CB_, WK_, 4>(                                                                          \
            X0, X1, T0, T1, static_cast<const int*>(uids), static_cast<const int*>(ucount),                              \
            static_cast<const int*>(mcount), static_cast<const int*>(members),                                           \
                                          static_cast<float*>(z), mats, K, N, P, sk, umax, st);
    GB_MOE_FOR_ALL(GB_G, 4)
#undef GB_G
    return (int)cudaErrorInvalidValue;
}

// Fused gate/up decode for the Hy4 1536 -> 1536 shape with plans (2, 4): no Z partials. x0/x1 [P, K] fp16; tp0/tp1 per-expert
// trellis pointer tables; writes xd [P, N] fp16 through the gate/up activation in the same CTA (act 0 silu with clamps,
// 1 silu_clamped, 2 relu2; limit <= 0: no clamp). umax = min(P, E).
GB_EXPORT int gb_moe_gateup_fused(const void* x0, const void* x1, const void* tp0, const void* tp1, const void* uids,
                                  const void* ucount, const void* mcount, const void* members, const void* svh_g,
                                  const void* svh_u, const void* suh_d, void* xd, int K, int N, int P, int bits,
                                  int codebook, int umax, int act, float limit, void* stream) {
    if (K <= 0 || N <= 0 || K % 128 || N % 128 || P < 1 || bits < 1 || bits > 8 || codebook < 0 || codebook > 2 ||
        umax < 1 || act < 0 || act > 2 || !x0 || !x1 || !tp0 || !tp1 || !uids || !ucount || !mcount || !members ||
        !svh_g || !svh_u || !suh_d || !xd)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
#define GB_GF(K2_, CB_)                                                                                                \
    if (2 * bits == K2_ && codebook == CB_)                                                                            \
        return launch_gateup_fused<K2_, CB_>(                                                                          \
            static_cast<const half*>(x0), static_cast<const half*>(x1), static_cast<const uint64_t*>(tp0),             \
            static_cast<const uint64_t*>(tp1), static_cast<const int*>(uids), static_cast<const int*>(ucount),         \
            static_cast<const int*>(mcount), static_cast<const int*>(members), static_cast<const half*>(svh_g),        \
            static_cast<const half*>(svh_u), static_cast<const half*>(suh_d), static_cast<half*>(xd), K, N, P, umax,   \
            act, limit, st);
    GB_MOE_FUSED_FOR_ALL(GB_GF)
#undef GB_GF
    return (int)cudaErrorInvalidValue;
}

// Fused down decode for the Hy4 shape with plans (2, 4): no Z partials. xd [P, K] fp16; writes y_pairs [P, N] fp32
// = fwht128(split sum) * HAD_SCALE * svh_d[e], exactly down_combine_kernel's per-slot arithmetic.
GB_EXPORT int gb_moe_down_fused(const void* x, const void* tp, const void* uids, const void* ucount,
                                const void* mcount, const void* members, const void* svh_d, void* y_pairs, int K,
                                int N, int P, int bits, int codebook, int umax, void* stream) {
    if (K <= 0 || N <= 0 || K % 128 || N % 128 || P < 1 || bits < 1 || bits > 8 || codebook < 0 || codebook > 2 ||
        umax < 1 || !x || !tp || !uids || !ucount || !mcount || !members || !svh_d || !y_pairs)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
#define GB_DF(K2_, CB_)                                                                                                \
    if (2 * bits == K2_ && codebook == CB_)                                                                            \
        return launch_down_fused<K2_, CB_>(                                                                            \
            static_cast<const half*>(x), static_cast<const uint64_t*>(tp), static_cast<const int*>(uids),              \
            static_cast<const int*>(ucount), static_cast<const int*>(mcount), static_cast<const int*>(members),        \
            static_cast<const half*>(svh_d), static_cast<float*>(y_pairs), K, N, P, umax, st);
    GB_MOE_FUSED_FOR_ALL(GB_DF)
#undef GB_DF
    return (int)cudaErrorInvalidValue;
}

// out [rows, D] fp32 = fmaf chain over the slots in slot order of w * y_pairs, then + shared [rows, D] fp32 (null: nothing
// added), exactly down_combine_kernel's warp-0 arithmetic. Grid (rows, D / 32), block 32: one thread a column.
GB_EXPORT int gb_moe_combine_rows(const void* pick, const void* wts, const void* y_pairs, const void* shared,
                                  void* out, int rows, int topk, int D, int E, void* stream) {
    if (rows < 1 || topk < 1 || topk > kMaxTopK || D <= 0 || D % 32 || E < 1 || !pick || !wts || !y_pairs || !out)
        return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)rows, (unsigned)(D / 32));
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), moe_combine_rows_kernel, grid, dim3(32), 0, gb_stream(stream),
                               static_cast<const int*>(pick), static_cast<const half*>(wts),
                               static_cast<const float*>(y_pairs), static_cast<const float*>(shared),
                               static_cast<float*>(out), rows, D, E, topk);
}

// xd [P, N] fp16 from the gate/up partials Z [2][sk][P][N] (N = the expert width I). limit <= 0: no clamp.
GB_EXPORT int gb_moe_gateup_epilogue(const void* z, const void* pick, const void* svh_g, const void* svh_u, const void* suh_d,
                                     void* xd, int rows, int topk, int N, int sk, int E, float limit, void* stream) {
    const int P = rows * topk;
    if (rows < 1 || topk < 1 || topk > kMaxTopK || N <= 0 || N % 128 || sk < 1 || E < 1 || !z || !pick || !svh_g || !svh_u ||
        !suh_d || !xd)
        return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)P, (unsigned)((N / 128 + 3) / 4));
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), gateup_epilogue_kernel, grid, dim3(128), 0, gb_stream(stream),
                               static_cast<const float*>(z), static_cast<const int*>(pick), static_cast<const half*>(svh_g),
                               static_cast<const half*>(svh_u), static_cast<const half*>(suh_d), static_cast<half*>(xd), P, N, sk, E,
                               limit);
}

// out [rows, D] fp32 = sum over slots in order of w * y, then + shared [rows, D] fp32 (null: nothing added). y_pairs [P, D] fp32
// receives each slot's y when not null.
GB_EXPORT int gb_moe_down_combine(const void* z, const void* pick, const void* svh_d, const void* wts, const void* shared,
                                  void* y_pairs, void* out, int rows, int topk, int D, int sk, int E, void* stream) {
    const int P = rows * topk;
    if (rows < 1 || topk < 1 || topk > kMaxTopK || D <= 0 || D % 128 || sk < 1 || E < 1 || !z || !pick || !svh_d || !wts || !out)
        return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)rows, (unsigned)(D / 128));
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), down_combine_kernel, grid, dim3(32 * topk), 0, gb_stream(stream),
                               static_cast<const float*>(z), static_cast<const int*>(pick), static_cast<const half*>(svh_d),
                               static_cast<const half*>(wts), static_cast<const float*>(shared), static_cast<float*>(y_pairs),
                               static_cast<float*>(out), P, D, sk, E, topk);
}

// a [n] fp16 = swiglu with the limit of g [n] fp32 and u [n] fp32 (limit <= 0: no clamp).
GB_EXPORT int gb_moe_swiglu_limit(const void* g, const void* u, void* a, long long n, float limit, void* stream) {
    if (n < 0 || (n > 0 && (!g || !u || !a))) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    swiglu_limit_kernel<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(static_cast<const float*>(g), static_cast<const float*>(u),
                                                                                    static_cast<half*>(a), n, limit);
    return GB_CHECK_LAUNCH();
}

// a [n] fp16 = silu(min(g, L)) * clamp(u, -L, L) of g [n] fp32 and u [n] fp32 (the Ling-3.1-flash-1019 clamp;
// limit <= 0: no clamp).
GB_EXPORT int gb_moe_swiglu_clamped(const void* g, const void* u, void* a, long long n, float limit, void* stream) {
    if (n < 0 || (n > 0 && (!g || !u || !a))) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    swiglu_clamped_kernel<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(static_cast<const float*>(g), static_cast<const float*>(u),
                                                                                      static_cast<half*>(a), n, limit);
    return GB_CHECK_LAUNCH();
}

