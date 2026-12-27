// gb-nvcc: --expt-relaxed-constexpr --fmad=false
// Qwen3.8-Flash-Next prefill: the routed experts' two grouped GEMMs (gate/up with the SwiGLU epilogue, down) for a prompt chunk, with
// the ARITHMETIC of csrc/moe_prefill.cu (so of the decode path, csrc/moe_experts.cu) and the SCHEDULE of csrc/glm_p2_moe.cu: warps
// that own output columns, fed by a cp.async ring. The Rust side is crates/cuda/src/fn_moe_prefill.rs.
//
// The arithmetic of a (row, expert) pair, every rounding point and every sum order csrc/moe_prefill.cu's:
//   input      A_g, A_u [sorted pair][K] fp16 = fp16((x[row] * suh[e]) H_128 / sqrt 128): rot_in's values, stored row-major;
//   gate / up  per output, K in SK splits of 4 consecutive ranges of PW = K / 16 / (4 SK) k tiles (the decode plan's four warps
//              at each of its SK K splits): range c's sum is one fresh fp32 m16n8k16 chain from +0.0 over its k tiles in order,
//              a split's sum is ((c0 + c1) + c2) + c3, fp32 round to nearest (`reduce_sweep`'s `s = red[0]; s += red[w]`), and
//              the output is the splits' sums added in split order, (S0 + S1) + ... (`reduce_sweep`'s `*dst = s` for the first
//              split and `d += s` for the rest); at SK = 1 (Flash-Next's plan) the output is the one split's sum;
//              then H_128 / sqrt 128 * svh, silu(gate) clamped from above and up clamped to +-limit (limit > 0), the product,
//              * suh_down, H_128 / sqrt 128, fp16: the down projection's A row (gateup_kernel's epilogue, expression for expression);
//   down       the K sum in the same order, H_128 / sqrt 128 * svh_down: the pair's fp32 y (down_kernel's epilogue).
// What differs is who holds an accumulator and when: in csrc/moe_prefill.cu a warp owns a K range and every column, and the four
// ranges meet in shared memory; here a warp owns columns and walks all of K, closing a chain at each range's last k tile and adding
// it to its running sum in the same order. mma keeps rows apart, padding rows are zero-filled and never stored, and nothing is
// atomic, so a pair's bits depend on its row and its expert's weights only (tests/fn_moe_prefill.rs: bit for bit against
// csrc/moe_prefill.cu at every row count and routing style).
//
// Schedule. The plan is csrc/moe_prefill.cu's (gb_moe_pf_plan_parallel: the pairs sorted by expert, each expert's pairs padded to
// 16-row tiles; its per-expert tile offsets and pair counts), cut into SLICES of at most kGroups * kMT tiles of one expert, in expert
// order (gb_fn_pf_slices). One block per (128 output columns, slice) walks the slice in groups of at most four tiles. With kGroups = 1
// a slice is one group (at most four tiles), so the ~N/128 blocks of one expert launch consecutively and keep its weight stripe L2-hot
// instead of scattering it across experts (each expert's stripe was re-read 2.48x from DRAM with kGroups = 4). Gate and up run in one
// block at NW = 16 warps (warps 0-7 gate, 8-15 up, 16 columns a warp: TPW = 1, so each decoded B tile feeds all four m16 tiles of the
// group); down runs at NW = 8 warps with 16 columns a warp. A 3-stage cp.async ring of 64 k streams the A rows (16-byte chunks
// XOR-swizzled by row for conflict-free ldmatrix) and the raw trellis tiles (the CHAIN path stages both in a 2-stage ring). Each warp decodes
// its own tiles once per k tile and group into B fragments (exl3_linear_decode.cuh) and multiplies the group's m16 tiles by
// them. An expert's stripe of packed weights comes from memory for its first group and from the cache for the rest.
//
// Derived from csrc/glm_p2_moe.cu (the ring, the swizzle, the column-owning warps: REXL3's own) and csrc/moe_prefill.cu (the
// arithmetic); their headers carry the upstream notices (TensorFold and ExLlamaV3, MIT; see THIRD_PARTY_NOTICES.md).
//
// Single-chain mode (CHAIN = true, the `chain` flag from the Rust side: Hy4.1's 1536 -> 1536 routed experts at >= 9 rows, so
// every prefill chunk tail takes the same K order as a full chunk): one continuous fp32 m16n8k16 chain per output from +0.0
// over all of K (no K splits, no `tot`/`spl`: a single accumulator of MT * TPW = 8 = 64 floats a thread, so it stays at 128
// registers with STACK: 0). Both GEMMs run BM = 128 (MT = 8 tiles, 64-k stages, a 2-stage ring staging both A and B, two
// 64-row epilogue halves,
// EPI_MT = 4): gate/up at 16 warps a block (8 warps a matrix, TPW = 1, 16 columns a warp), down at 8 warps a block at two
// CTAs an SM. A CHAIN slice holds 24 tiles (three 8-tile groups), so fn_moe_prefill.rs's slice capacity and layout are
// unchanged. Every row's chain is the same ascending K order whatever the chunk width, so outputs are row- and
// chunk-invariant. The legacy exact SPLIT / one-split kernels below are unchanged and run whenever `chain == 0`.

#include <math.h>
#include <stdint.h>

#include <type_traits>

#include <cublasLt.h>
#include <algorithm>
#include <cstdlib>
#include "common.cuh"
#include "cuda_caps.cuh"
#include "exl3_linear_decode.cuh"

using namespace gbx;

namespace {

constexpr int kBK = 64;      // k of one ring stage (4 k tiles, legacy path)
constexpr int kMT = 4;       // max 16-row tiles a group holds (legacy path)
constexpr int kGroups = 1;   // groups a slice holds at most: one group (<= 4 tiles) per slice keeps each expert's stripe L2-resident
constexpr int kChainBK = 64; // single-chain k of one ring stage (4 k tiles): halves 512-thread barriers vs 32 while R1 keeps STACK:0
constexpr int kChainMT = 8;  // single-chain BM = 128: 8 tiles a group (gate/up and down)
constexpr int kChainGroups = 3;  // single-chain groups a slice holds: 3 * 8 = 24 tiles (keeps ~99% of 8K-chunk experts in 1 slice!)
constexpr int kChainST = 2;  // single-chain ring stages: smem-staged A and B fit 2 stages of 64-k in 1 CTA/SM (gate/up) and 2 CTAs/SM (down)
constexpr int kSliceThreads = 1024;  // one expert a thread: E <= 1024
constexpr int kLds = 128 + 4;  // floats a row of the epilogue staging
constexpr int kStaticSmem = 1152;  // static shared memory of gemm_kernel (s_sl + reserved), as reported by cuobjdump SHARED

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&a)[4], const void* smem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(s));
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
    const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

// Streaming store (evict-first in L2) with identical rounding to store4h: keeps the 394 MB xd
// write stream from evicting L2-resident expert weight stripes across chained groups.
__device__ __forceinline__ void store4h_cs(half* p, const float (&v)[4]) {
    const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    __stcs(reinterpret_cast<uint2*>(p), u);
}

// Streaming float4 store (evict-first in L2) with identical IEEE FP32 bits: keeps the y_pairs
// write stream from evicting L2-resident expert weight stripes across chained groups.
__device__ __forceinline__ void store4f_cs(float* p, const float (&v)[4]) {
    __stcs(reinterpret_cast<float4*>(p), make_float4(v[0], v[1], v[2], v[3]));
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// The half offset of 16-byte chunk c of row r in an A stage. KBK = 64 (8 chunks a row): chunk c of row r lands at c ^ (r & 7), so
// the 8 rows an ldmatrix phase reads hit 8 distinct chunks. KBK = 32 (4 chunks a row): rows are padded to 40 halves (80 B, 16-byte
// aligned) with no XOR, so the row stride's bank index 20*r mod 32 = {0,20,8,28,16,4,24,12} is conflict-free for ldmatrix.x4.
template <int KBK>
__device__ __forceinline__ int a_off(int r, int c) {
    if constexpr (KBK == 32) {
        return r * 40 + (c << 3);
    } else {
        return r * KBK + ((c ^ (r & 7)) << 3);
    }
}

// The epilogue staging height: CHAIN stages its 128 rows in two 64-row halves (EPI_MT = 4: 67,584 B at gate/up, 33,792 B at
// down), the legacy path the group's MT tiles.
template <int MATS, int MT, bool CHAIN>
constexpr int epi_mt_of() {
    return CHAIN ? 4 : MT;
}

// A stage of the ring: per matrix the group's A rows (16 MT rows of KBK fp16; KBK = 32 pads each row to 40 halves) then (KBK / 16)
// k tiles x 8 column tiles of raw trellis words. Both CHAIN and legacy stage A and B in shared memory; at 64-k a 2-stage ring fits
// gate/up (86,016 B at 10 bits, one CTA/SM) and down (45,056 B at 12 bits, two CTAs/SM), and all seven widths fit at ST = 2.
template <int K2, int MT, int KBK = 64, bool CHAIN = false>
constexpr int mstage_bytes() {
    constexpr int AROW = (KBK == 32) ? 40 : KBK;
    return 16 * MT * AROW * 2 + (KBK / 16) * 8 * tile_words<K2>() * 4;
}
template <int K2, int MATS, int MT, int ST, bool CHAIN = false, int KBK = 64>
constexpr int smem_bytes() {
    constexpr int epi_mt = epi_mt_of<MATS, MT, CHAIN>();
    constexpr int ring = ST * MATS * mstage_bytes<K2, MT, KBK, CHAIN>();
    constexpr int epi = MATS * 16 * epi_mt * kLds * 4;
    return ring > epi ? ring : epi;
}

// load_lane_words with the lane's tile-word indices hoisted out of the k loop (W8-4: no runtime % TW per tile): reads the same
// words from shared memory as load_lane_words<K2>(tile, lane, w).
template <int K2>
__device__ __forceinline__ void load_lane_words_at(const uint32_t* tile, const int (&w_idx)[lane_words<K2>()],
                                                   uint32_t (&w)[lane_words<K2>()]) {
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) w[i] = tile[w_idx[i]];
}

struct Args {
    const half* a0;          // A rows of matrix 0 [S][K] fp16 (sorted rows)
    const half* a1;          // matrix 1 (MATS = 2)
    const uint64_t* t0;      // per-expert trellis device addresses of matrix 0 [E]
    const uint64_t* t1;      // matrix 1
    const int4* slices;      // [0].x = the number of slices; then {expert, first sorted row, tiles, rows of pairs} a slice
    const half* svh0;        // [E][N] output scales of matrix 0
    const half* svh1;        // matrix 1
    const half* suh_next;    // [E][N] the down projection's input scales (MATS = 2)
    half* out16;             // MATS = 2: the down projection's A rows [S][N] fp16
    float* y;                // MATS = 1: y [P][N] fp32 at the pair of each sorted row
    const int* spair;
    int K, N;
    int PW;                  // k tiles of one K range (a chain); four ranges make a K split
    float limit;
};

// One group: `tiles` (1..MT) 16-row tiles of expert e from sorted row `row0`, `vrows` of them pairs. Leaves the group's outputs in
// global memory. MATS = 2: gate and up with the SwiGLU epilogue; MATS = 1: down. SPLIT: the plan has more than one K split (a second
// level of sums; the one-split build keeps its own code, instruction for instruction). NW: warps a block, NW / MATS per matrix,
// each owning TPW 16-column tiles of the block's 128 columns (legacy gate/up MATS=2 NW=16, CHAIN gate/up MATS=2 NW=16 and
// down MATS=1 NW=8: TPW = 1; the shape decides only which warp computes an output, never its arithmetic).
template <int K2, int MATS, bool SPLIT, int MT, int ST, int NW, bool CHAIN, int KBK>
__device__ __forceinline__ void run_group(const Args& g, unsigned char* smem, const volatile int4* slp, int e, int row0,
                                          int tiles, int vrows) {
    static_assert(!CHAIN || !SPLIT, "the single-chain mode has no K splits");
    constexpr int WPM = NW / MATS;                      // warps a matrix
    constexpr int TPW = 8 / WPM;                        // 16-column tiles a warp
    static_assert(WPM * TPW == 8, "a matrix's warps cover its 8 column tiles");
    constexpr int kThreads = NW * 32;
    constexpr int TW = tile_words<K2>();
    constexpr int AROW = (KBK == 32) ? 40 : KBK;        // halves a staged A row (KBK = 32: padded to 40)
    constexpr int CPR = KBK / 8;                        // 16-byte chunks a staged A row (KBK = 32: 4)
    constexpr int A_BYTES = 16 * MT * AROW * 2;         // one matrix's A stage
    constexpr int MSTAGE = mstage_bytes<K2, MT, KBK, CHAIN>();
    constexpr int STAGE = MATS * MSTAGE;
    constexpr int EPI_MT = epi_mt_of<MATS, MT, CHAIN>();
    static_assert(MT % EPI_MT == 0, "the epilogue stages the group's tiles in whole halves");
    static_assert(!CHAIN || TPW == 1, "the CHAIN path's warp owns one 16-column tile");

    const int nb = blockIdx.x;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int mat = warp / WPM, wm = warp % WPM;        // this warp's matrix and its index among the matrix's warps
    const int K = g.K, N = g.N;
    const int KC = K / KBK;
    const int tiles_n = N / 16;
    // One trellis pointer per warp: the B-copy bijection below maps every warp of matrix `mat` to its own
    // matrix's tiles (m == mat), so only the selected matrix's base stays live across the k loop.
    const uint32_t* T = reinterpret_cast<const uint32_t*>((MATS == 2 && mat) ? g.t1[e] : g.t0[e]) + (size_t)nb * 8 * TW;

    auto stage_a = [&](int s, int m) { return reinterpret_cast<half*>(smem + s * STAGE + m * MSTAGE); };
    auto stage_b = [&](int s, int m) { return reinterpret_cast<uint32_t*>(smem + s * STAGE + m * MSTAGE + A_BYTES); };

    // a stage's copies: the A rows (16 MT rows x 8 chunks a matrix; rows past `vrows` zero-filled) and the trellis tiles (the 8
    // column tiles of a k tile are contiguous in memory)
    auto load_stage = [&](int s, int kc) {
        constexpr int ACH = 16 * MT * CPR;                // A chunks a matrix
        constexpr int KTS = KBK / 16;                     // k-tiles a stage (2 @ KBK=32, 4 @ KBK=64)
#pragma unroll
        for (int i = 0; i < (MATS * ACH + kThreads - 1) / kThreads; ++i) {
            const int idx = i * kThreads + t;
            if (idx < MATS * ACH) {
                const int m = idx / ACH, rem = idx % ACH, r = rem / CPR, c = rem % CPR;
                const bool ok = r < vrows;
                const half* src = (m ? g.a1 : g.a0) + (size_t)(row0 + (ok ? r : 0)) * K + kc * KBK + c * 8;
                cp_async16(stage_a(s, m) + a_off<KBK>(r, c), src, ok);
            }
        }
        // Shift-only warp-pair bijection over (m, kl, w): all divisors (WPP, KTS) are powers of two
        // for every CHAIN/legacy shape, eliminating non-pow2 divisions at K2=6,10,12,14 (STACK:0).
        {
            constexpr int PAIRS = MATS * KTS;
            constexpr int WPP = NW / PAIRS;               // warps per (matrix, k-tile): pow2 in {2, 4}
            constexpr int CH = 8 * TW / 4;                // 16-byte chunks per k-tile (2*TW)
            const int pair = warp / WPP;
            const int m = pair / KTS, kl = pair % KTS;
            const int tt = (warp % WPP) * 32 + lane;
            const uint32_t* gb = T + (size_t)(kc * KTS + kl) * tiles_n * TW;
            uint32_t* sb = stage_b(s, m) + kl * 8 * TW;
#pragma unroll
            for (int w = tt; w < CH; w += WPP * 32) {
                cp_async16(sb + w * 4, gb + w * 4, true);
            }
        }
    };

    // The open chain, and the closed chains' sum in range order. The sum starts at -0.0: under IEEE round to nearest -0.0 + c is c
    // itself for every c (either zero keeps its sign, anything else is exact), so adding range 0's chain to it IS the assignment
    // `s = red[0]` of csrc/moe_prefill.cu, with no first-range case in the loop (a select there spills registers).
    float acc[MT][TPW][2][4];
    // CHAIN: one accumulator alone, so `tot` is a dead placeholder; SPLIT's `spl` exists only in the exact split kernels.
    float tot[CHAIN ? 1 : MT][TPW][2][4];
    // SPLIT: the open split's closed chains, summed in range order; a closed split joins `tot` in split order. Both start at -0.0
    // for the same reason: the first addition is then the assignment of the reference.
    float spl[SPLIT ? MT : 1][TPW][2][4];
#pragma unroll
    for (int p = 0; p < MT; ++p)
#pragma unroll
        for (int j = 0; j < TPW; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[p][j][h][c] = 0.f;
                    if constexpr (!CHAIN) {
                        tot[p][j][h][c] = -0.f;
                        if constexpr (SPLIT) spl[p][j][h][c] = -0.f;
                    }
                }

    __syncthreads();  // nobody still reads the previous group's epilogue staging, which the ring overwrites
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < KC) load_stage(s, s);
        cp_async_commit();
    }

    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lc = lane >> 4;
    const int PW = g.PW;
    // This lane's tile word indices and bit offset depend only on `lane` and the compile-time K2: hoist them out of the k loop so no
    // runtime `% TW` runs per tile (W8-4, bit-identical to load_lane_words / decode_lane).
    constexpr int LW = lane_words<K2>();
    int l_word, l_offset;
    lane_start<K2>(lane, l_word, l_offset);
    int w_idx[LW];
#pragma unroll
    for (int i = 0; i < LW; ++i) w_idx[i] = (l_word + i) % TW;

    auto kloop = [&](auto ma_c) {
        constexpr int MA = decltype(ma_c)::value;
        int left = PW;       // k tiles until the open chain closes (unused in CHAIN: one chain over all of K)
        int ranges = 4;      // SPLIT: chains until the open split closes
        if constexpr (CHAIN) { (void)left; (void)ranges; }
#pragma unroll 1
        for (int kc = 0; kc < KC; ++kc) {
            cp_async_wait<ST - 2>();
            __syncthreads();  // stage kc has landed for every thread; nobody reads the slot the next load overwrites
            {
                const int nk = kc + ST - 1;
                if (nk < KC) load_stage(nk % ST, nk);
                cp_async_commit();
            }
            const half* sa = stage_a(kc % ST, mat);
            const uint32_t* sb = stage_b(kc % ST, mat);
#pragma unroll
            for (int kk = 0; kk < KBK / 16; ++kk) {
                uint32_t b[TPW][2][2];
#pragma unroll
                for (int j = 0; j < TPW; ++j) {
                    uint32_t w[LW];
                    load_lane_words_at<K2>(sb + (kk * 8 + wm * TPW + j) * TW, w_idx, w);
                    decode_lane_at<K2, CB_MUL1>(w, l_offset, b[j][0], b[j][1]);
                }
#pragma unroll
                for (int p = 0; p < MA; ++p) {
                    uint32_t a[4];
                    ldsm_x4(a, sa + a_off<KBK>(p * 16 + lr, kk * 2 + lc));
#pragma unroll
                    for (int j = 0; j < TPW; ++j) {
                        mma16816(acc[p][j][0], a, b[j][0]);
                        mma16816(acc[p][j][1], a, b[j][1]);
                    }
                }
                if constexpr (!CHAIN) {
                    if (--left == 0) {  // the range's last k tile: its chain joins the running sum, in range order
                        if constexpr (SPLIT) {
                            const bool closes = --ranges == 0;  // and the split's last range: the split joins the output's sum
#pragma unroll
                            for (int p = 0; p < MA; ++p)
#pragma unroll
                                for (int j = 0; j < TPW; ++j)
#pragma unroll
                                    for (int h = 0; h < 2; ++h)
#pragma unroll
                                        for (int c = 0; c < 4; ++c) {
                                            const float sp = __fadd_rn(spl[p][j][h][c], acc[p][j][h][c]);
                                            acc[p][j][h][c] = 0.f;
                                            if (closes) tot[p][j][h][c] = __fadd_rn(tot[p][j][h][c], sp);
                                            spl[p][j][h][c] = closes ? -0.f : sp;
                                        }
                            if (closes) ranges = 4;
                        } else {
#pragma unroll
                            for (int p = 0; p < MA; ++p)
#pragma unroll
                                for (int j = 0; j < TPW; ++j)
#pragma unroll
                                    for (int h = 0; h < 2; ++h)
#pragma unroll
                                        for (int c = 0; c < 4; ++c) {
                                            tot[p][j][h][c] = __fadd_rn(tot[p][j][h][c], acc[p][j][h][c]);
                                            acc[p][j][h][c] = 0.f;
                                        }
                        }
                        left = PW;
                    }
                }
            }
        }
    };
    switch (tiles) {
        case 1: kloop(std::integral_constant<int, 1>{}); break;
        case 2: kloop(std::integral_constant<int, 2>{}); break;
        case 3:
            if constexpr (MT >= 3) kloop(std::integral_constant<int, 3>{});
            break;
        default: kloop(std::integral_constant<int, MT>{}); break;
    }
    cp_async_wait<0>();
    __syncthreads();  // the ring's bytes become the epilogue staging

    // CHAIN: the slice descriptor lives in shared memory, so re-read the expert index (volatile) now that the k loop is
    // over: it is not kept live across the group's 64-float accumulator and the k loop keeps its register headroom.
    int ep_e = e;
    if constexpr (CHAIN) ep_e = slp->x;
    // The sums of the group's rows through shared memory: matrix m's [16 EPI_MT][kLds] f32 at E + m * 16 EPI_MT * kLds. BM = 128
    // (CHAIN, MT = 8) stages 64 rows at a time (two halves; a row's epilogue is independent, so its bits are unchanged) to keep the
    // staging inside the ring: 2 * 16 * 4 * 132 * 4 = 67,584 B at gate/up (ring 81,920 B at 8 bits) and 33,792 B at down (ring
    // 40,960 B at 8 bits, two CTAs an SM).
    constexpr int NHALF = MT / EPI_MT;
    float* E = reinterpret_cast<float*>(smem);
    const int g8 = lane >> 2, t4 = lane & 3;
    const int n = nb * 128 + 4 * lane;
    float sg4[4], su4[4], sd4[4], sv[4];
    if constexpr (MATS == 2) {
        load4h(g.svh0 + (size_t)ep_e * N + n, sg4);
        load4h(g.svh1 + (size_t)ep_e * N + n, su4);
        load4h(g.suh_next + (size_t)ep_e * N + n, sd4);
    } else {
        load4h(g.svh0 + (size_t)ep_e * N + n, sv);
    }
#pragma unroll
    for (int half = 0; half < NHALF; ++half) {
        const int p0 = half * EPI_MT;
        __syncthreads();  // nobody still reads the previous half's staging (or the ring)
        float* Em = E + mat * 16 * EPI_MT * kLds;
#pragma unroll
        for (int p = 0; p < EPI_MT; ++p) {
            const int gp = p0 + p;
            if (gp < tiles) {
#pragma unroll
                for (int j = 0; j < TPW; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (wm * TPW + j) * 16 + h * 8 + 2 * t4;
                        const int r = p * 16 + g8;
                        float v[4];
                        if constexpr (CHAIN) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) v[c] = acc[gp][j][h][c];
                        } else {
#pragma unroll
                            for (int c = 0; c < 4; ++c) v[c] = tot[gp][j][h][c];
                        }
                        *reinterpret_cast<float2*>(Em + r * kLds + col) = make_float2(v[0], v[1]);
                        *reinterpret_cast<float2*>(Em + (r + 8) * kLds + col) = make_float2(v[2], v[3]);
                    }
            }
        }
        __syncthreads();
        const int r0 = p0 * 16;
        const int chunk = min(16 * EPI_MT, max(0, vrows - r0));
        if constexpr (MATS == 2) {
            // csrc/moe_prefill.cu's gateup epilogue, expression for expression, on these sums
            const float* Eg = E;
            const float* Eu = E + 16 * EPI_MT * kLds;
            const float limit = g.limit;
            for (int r = warp; r < chunk; r += NW) {
                const float4 g4 = *reinterpret_cast<const float4*>(Eg + r * kLds + 4 * lane);
                const float4 u4 = *reinterpret_cast<const float4*>(Eu + r * kLds + 4 * lane);
                float gv[4] = {g4.x, g4.y, g4.z, g4.w}, uv[4] = {u4.x, u4.y, u4.z, u4.w}, v[4];
                fwht128(gv, lane);
                fwht128(uv, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = gv[j] * HAD_SCALE * sg4[j];
                    float u = uv[j] * HAD_SCALE * su4[j];
                    float xx = silu_f(gg);
                    if (limit > 0.0f) {
                        xx = fminf(xx, limit);
                        u = fminf(fmaxf(u, -limit), limit);
                    }
                    v[j] = (xx * u) * sd4[j];
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                store4h_cs(g.out16 + (size_t)(row0 + r0 + r) * N + n, v);
            }
        } else {
            // csrc/moe_prefill.cu's down epilogue: H, * svh_down, the pair's fp32 y
            for (int r = warp; r < chunk; r += NW) {
                const float4 u = *reinterpret_cast<const float4*>(E + r * kLds + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                store4f_cs(g.y + (size_t)g.spair[row0 + r0 + r] * N + n, v);
            }
        }
    }
}

// Block (x = 128-column block, y = slice): the slice's groups one after another. The slice is uniform over the block's threads, so
// every barrier inside a group is reached by all of them.
template <int K2, int MATS, bool SPLIT, int MT, int ST, int NW, bool CHAIN, int KBK>
__global__ void __launch_bounds__(NW * 32, MATS == 1 ? 2 : 1) gemm_kernel(const Args g) {
    extern __shared__ __align__(128) unsigned char smem[];
    if ((int)blockIdx.y >= g.slices[0].x) return;
    __shared__ volatile int4 s_sl;  // CHAIN only (16 B static shared)
    if constexpr (CHAIN) {
        // CHAIN: the slice descriptor lives in shared memory and every field is read from it (volatile) at the
        // top of each group, so no slice field stays in registers across the inlined run_group. The 64-float
        // CHAIN accumulator then fits the 128-register cap with STACK: 0 on both MATS = 1 and MATS = 2.
        if (threadIdx.x == 0) {
            const int4 sl0 = g.slices[1 + (int)blockIdx.y];
            s_sl.x = sl0.x; s_sl.y = sl0.y; s_sl.z = sl0.z; s_sl.w = sl0.w;
        }
        __syncthreads();
#pragma unroll 1
        for (int g0 = 0; g0 < s_sl.z; g0 += MT)
            run_group<K2, MATS, SPLIT, MT, ST, NW, CHAIN, KBK>(g, smem, &s_sl, s_sl.x, s_sl.y + 16 * g0,
                                                               min(MT, s_sl.z - g0), min(16 * MT, s_sl.w - 16 * g0));
    } else {
        const int4 sl = g.slices[1 + blockIdx.y];
#pragma unroll 1
        for (int g0 = 0; g0 < sl.z; g0 += MT)
            run_group<K2, MATS, SPLIT, MT, ST, NW, CHAIN, KBK>(g, smem, nullptr, sl.x, sl.y + 16 * g0, min(MT, sl.z - g0),
                                                               min(16 * MT, sl.w - 16 * g0));
    }
}

// One block, one expert a thread: the expert's tiles cut into slices of at most TILES (kGroups * kMT, or
// kChainGroups * kChainMT when CHAIN), the slices of all experts listed in expert order behind their count. A function of the
// per-expert counts alone.
template <int TILES>
__global__ void __launch_bounds__(kSliceThreads) slices_kernel(const int* __restrict__ toff, const int* __restrict__ cnt,
                                                               int4* __restrict__ slices, int E) {
    __shared__ int ws[33];
    constexpr int ST = TILES;
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int c = e < E ? cnt[e] : 0;
    const int tiles = (c + 15) >> 4, ns = (tiles + ST - 1) / ST;
    // exclusive prefix sum of ns over the block (csrc/moe_prefill.cu's block_excl_scan)
    int inc = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += x;
    }
    if (lane == 31) ws[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int w = ws[lane];
        int sum = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, sum, o);
            if (lane >= o) sum += x;
        }
        ws[lane] = sum - w;
        if (lane == 31) ws[32] = sum;
    }
    __syncthreads();
    const int off = ws[warp] + inc - ns;
    if (e == 0) slices[0] = make_int4(ws[32], 0, 0, 0);
    for (int z = 0; z < ns; ++z)
        slices[1 + off + z] = make_int4(e, (toff[e] + z * ST) * 16, min(ST, tiles - z * ST), min(16 * ST, c - 16 * ST * z));
}

// Slices at most for `sorted_rows` padded sorted rows over E experts (one partial slice an expert). CHAIN slices hold
// kChainGroups * kChainMT tiles (24 tiles: three BM = 128 groups), the legacy path kGroups * kMT (BM = 64).
long long slice_cap(long long sorted_rows, int E, bool chain) {
    const int grps = (chain && gbx_cuda::is_sm_10x()) ? 1 : (chain ? kChainGroups : kGroups);
    return sorted_rows / (16 * grps * (chain ? kChainMT : kMT)) + E;
}

template <int K2, int MATS, bool SPLIT, int MT, int ST, int NW, bool CHAIN, int KBK = 64>
int launch(const Args& a, long long cap, cudaStream_t st) {
    constexpr int sm = smem_bytes<K2, MATS, MT, ST, CHAIN, KBK>();
    static_assert(sm <= 101376 - kStaticSmem, "a block's dynamic shared memory must fit an SM's usable shared memory with static smem");
    static_assert(MATS != 1 || 2 * (sm + kStaticSmem) <= 101376,
                  "a 2-CTA/SM block must fit an SM's usable shared memory (100,608 <= 101,376 at worst)");
    static bool attr = false;  // idempotent; a race between host threads sets the same value twice
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(gemm_kernel<K2, MATS, SPLIT, MT, ST, NW, CHAIN, KBK>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        if (e != cudaSuccess) return (int)e;
        attr = true;
    }
    gemm_kernel<K2, MATS, SPLIT, MT, ST, NW, CHAIN, KBK><<<dim3((unsigned)(a.N / 128), (unsigned)cap), NW * 32, sm, st>>>(a);
    return GB_CHECK_LAUNCH();
}

// `split`: the plan has more than one K split (legacy exact path). `chain`: the single-chain BM = 128 path (CHAIN): MT = 8,
// ST = 2, one accumulator only (no tot/spl: 64 floats a thread at TPW = 1, STACK: 0), three 8-tile groups a slice. Both GEMMs
// hold four 16-row tiles a group at three ring stages in the legacy path; gate/up (MATS=2) runs 16 warps a block (8 per
// matrix, 16 columns a warp: TPW = 1) and down (MATS=1) 8 warps a block at two CTAs/SM. Either way acc + tot is
// MT * TPW * 2 * 4 = 32 floats each, which fits 128 registers; in CHAIN acc alone is 8 * 1 * 2 * 4 = 64 floats, at 16
// warps (gate/up, 128 registers) or 8 warps (down, 2 CTAs/SM, 128 registers).
template <int MATS>
int dispatch(int bits, bool split, bool chain, const Args& a, long long cap, cudaStream_t st) {
    constexpr int MT = kMT;
    constexpr int ST = 3;
    constexpr int NW = (MATS == 2) ? 16 : 8;
    if (chain) {
        // CHAIN gate/up: 16 warps (8 a matrix, TPW = 1), BM = 128 groups (MT = 8), 64-k stages, ST = 2, one CTA/SM;
        // CHAIN down: 8 warps (TPW = 1), BM = 128 (MT = 8, ST = 2, 64-k stages), 2 CTAs/SM. Each warp walks all of K
        // in ascending k-tile order.
        constexpr int MTC = kChainMT;
        constexpr int NWC = (MATS == 2) ? 16 : 8;
        switch (bits) {
            case 2: return launch<4, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 3: return launch<6, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 4: return launch<8, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 5: return launch<10, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 6: return launch<12, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 7: return launch<14, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            case 8: return launch<16, MATS, false, MTC, kChainST, NWC, true, kChainBK>(a, cap, st);
            default: return (int)cudaErrorInvalidValue;
        }
    }
    if (split) {
        switch (bits) {
            case 2: return launch<4, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 3: return launch<6, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 4: return launch<8, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 5: return launch<10, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 6: return launch<12, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 7: return launch<14, MATS, true, MT, ST, NW, false>(a, cap, st);
            case 8: return launch<16, MATS, true, MT, ST, NW, false>(a, cap, st);
            default: return (int)cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 2: return launch<4, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 3: return launch<6, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 4: return launch<8, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 5: return launch<10, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 6: return launch<12, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 7: return launch<14, MATS, false, MT, ST, NW, false>(a, cap, st);
        case 8: return launch<16, MATS, false, MT, ST, NW, false>(a, cap, st);
        default: return (int)cudaErrorInvalidValue;
    }
}

// K in SK splits of four ranges of whole k tiles (gb_moe_default_plan's sk at wk = 4).
bool plan_ok(int K, int sk, int wk) { return sk >= 1 && sk <= 8 && wk == 4 && (K / 16) % (sk * 4) == 0; }
bool gemm_args_ok(int K, int N, int sk, int wk, int E, long long sorted_rows) {
    return sorted_rows >= 16 && K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0 && plan_ok(K, sk, wk) && E >= 1 && E <= kSliceThreads;
}

}  // namespace

// Whether these GEMMs take a bank: the Mul1 codebook at 2 to 8 bits, widths multiples of 128, and the decode plan's K order one
// they reproduce (four warps at each of 1 to 8 K splits, for gate/up and for down). Any other bank keeps csrc/moe_prefill.cu's
// launches.
GB_EXPORT int gb_fn_pf_supported(int hidden, int inter, int bits_gu, int bits_d, int codebook, int sk_gu, int wk_gu, int sk_d, int wk_d) {
    return hidden > 0 && inter > 0 && hidden % 128 == 0 && inter % 128 == 0 && bits_gu >= 2 && bits_gu <= 8 && bits_d >= 2 && bits_d <= 8 &&
           codebook == CB_MUL1 && plan_ok(hidden, sk_gu, wk_gu) && plan_ok(inter, sk_d, wk_d);
}

// int4 entries the slice list needs for `sorted_rows` padded sorted rows (the plan's capacity) over E experts: its count, then the
// slices. `chain` != 0: the single-chain BM = 128 slices (16 tiles a slice, two groups).
GB_EXPORT long long gb_fn_pf_slice_entries(long long sorted_rows, int E, int chain) {
    return 1 + slice_cap(sorted_rows, E, chain != 0);
}

// The slice list of a plan: toff / cnt = gb_moe_pf_plan_parallel's per-expert tile offsets and pair counts [E]; slices
// [gb_fn_pf_slice_entries] int4. `chain` != 0: 24-tile slices for the single-chain BM = 128 kernels.
GB_EXPORT int gb_fn_pf_slices(const void* toff, const void* cnt, void* slices, int E, int chain, void* stream) {
    if (E < 1 || E > kSliceThreads || !toff || !cnt || !slices) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    if (chain) {
        if (gbx_cuda::is_sm_10x())
            slices_kernel<kChainMT><<<1, kSliceThreads, 0, st>>>(static_cast<const int*>(toff), static_cast<const int*>(cnt),
                                                                 static_cast<int4*>(slices), E);
        else
            slices_kernel<kChainGroups * kChainMT><<<1, kSliceThreads, 0, st>>>(static_cast<const int*>(toff), static_cast<const int*>(cnt),
                                                                                 static_cast<int4*>(slices), E);
    }
    else
        slices_kernel<kGroups * kMT><<<1, kSliceThreads, 0, st>>>(static_cast<const int*>(toff), static_cast<const int*>(cnt),
                                                                  static_cast<int4*>(slices), E);
    return GB_CHECK_LAUNCH();
}

// Gate and up with the SwiGLU epilogue (K = the model width, N = the expert width): ad [padded rows][N] fp16 row-major, the down
// projection's A rows. a0 / a1: the rotated inputs [padded rows][K] fp16 row-major (gb_glm_p2m_rotate: rot_in's values). tg / tu:
// per-expert trellis device addresses (uint64 [E]). slices: gb_fn_pf_slices's list. sk / wk: the layer's decode plan for two
// matrices (refused unless wk is 4 and sk at most 8). sorted_rows: the most padded sorted rows the chunk can have (it sizes the grid; blocks past the
// list's count return). limit <= 0: no clamp.
GB_EXPORT int gb_fn_pf_gateup(const void* a0, const void* a1, const void* tg, const void* tu, const void* slices, const void* svh_g,
                              const void* svh_u, const void* suh_d, void* ad, int K, int N, int bits, int codebook, int sk, int wk, int E,
                              long long sorted_rows, float limit, int chain, void* stream) {
    if (!gemm_args_ok(K, N, sk, wk, E, sorted_rows) || codebook != CB_MUL1 || !a0 || !a1 || !tg || !tu || !slices || !svh_g || !svh_u ||
        !suh_d || !ad)
        return (int)cudaErrorInvalidValue;
    const Args a{static_cast<const half*>(a0), static_cast<const half*>(a1), static_cast<const uint64_t*>(tg),
                 static_cast<const uint64_t*>(tu), static_cast<const int4*>(slices), static_cast<const half*>(svh_g),
                 static_cast<const half*>(svh_u), static_cast<const half*>(suh_d), static_cast<half*>(ad), nullptr, nullptr, K, N,
                 K / 16 / (4 * sk), limit};
    const bool ch = chain != 0;
    return dispatch<2>(bits, sk > 1, ch, a, slice_cap(sorted_rows, E, ch), gb_stream(stream));
}

// Down with its epilogue (K = the expert width, N = the model width): y [P][N] fp32 at the pair of each sorted row (`spair`).
// sk / wk: the layer's decode plan for one matrix (refused unless wk is 4 and sk at most 8).
GB_EXPORT int gb_fn_pf_down(const void* ad, const void* td, const void* slices, const void* svh_d, const void* spair, void* y, int K, int N,
                            int bits, int codebook, int sk, int wk, int E, long long sorted_rows, int chain, void* stream) {
    if (!gemm_args_ok(K, N, sk, wk, E, sorted_rows) || codebook != CB_MUL1 || !ad || !td || !slices || !svh_d || !spair || !y)
        return (int)cudaErrorInvalidValue;
    const Args a{static_cast<const half*>(ad), nullptr, static_cast<const uint64_t*>(td), nullptr, static_cast<const int4*>(slices),
                 static_cast<const half*>(svh_d), nullptr, nullptr, nullptr, static_cast<float*>(y), static_cast<const int*>(spair), K, N,
                 K / 16 / (4 * sk), 0.f};
    const bool ch = chain != 0;
    return dispatch<1>(bits, sk > 1, ch, a, slice_cap(sorted_rows, E, ch), gb_stream(stream));
}


// ==============================================================================
// B300 (sm_10x) High-Throughput Prefill MoE via Coalesced EXL3 Unpack + Fused rot_in
// + cublasLt Strided-Batched tcgen05 (algo 66, F16xF16 -> F32, splitK=1, ws=0).
// ==============================================================================
namespace b300_moe_pf {

template <int K2, int CB>
__global__ void unpack_exl3_fast_kernel(
    const uint64_t* __restrict__ t_ptrs, const int* __restrict__ active_eids,
    half* __restrict__ W_out, int num_e, int K, int N) {
    constexpr int TW = tile_words<K2>();
    const int tiles_n = N >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e_local = blockIdx.z, kt = blockIdx.y;
    const int nt0 = blockIdx.x * 16 + warp * 4;
    if (e_local >= num_e || nt0 >= tiles_n) return;
    const int e = active_eids[e_local];
    const uint32_t* Tbase = reinterpret_cast<const uint32_t*>(t_ptrs[e]) + ((size_t)kt * tiles_n + nt0) * TW;
    int lword, boff;
    lane_start<K2>(lane, lword, boff);
    const int w0 = lword, w1 = (lword + 1) % TW, w2 = (lword + 2) % TW;
    __shared__ __align__(16) uint32_t s_raw[4][160];
    __shared__ __align__(16) uint32_t s_out[4][16][8];
    *reinterpret_cast<uint4*>(&s_raw[warp][lane * 4]) = __ldg(reinterpret_cast<const uint4*>(Tbase) + lane);
    if (lane < 8) *reinterpret_cast<uint4*>(&s_raw[warp][128 + lane * 4]) = __ldg(reinterpret_cast<const uint4*>(Tbase) + 32 + lane);
    __syncwarp();
    const int c0 = lane >> 2, r2 = lane & 3, c = lane >> 1, half_k = lane & 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t* tb = &s_raw[warp][j * TW];
        uint32_t w[3] = {tb[w0], tb[w1], tb[w2]};
        uint32_t b0[2], b1[2];
        decode_lane_at<K2, CB>(w, boff, b0, b1);
        s_out[warp][c0][r2] = b0[0];
        s_out[warp][c0][r2 + 4] = b0[1];
        s_out[warp][c0 + 8][r2] = b1[0];
        s_out[warp][c0 + 8][r2 + 4] = b1[1];
        __syncwarp();
        half* dst = W_out + ((size_t)e_local * N + (nt0 + j) * 16 + c) * K + kt * 16 + half_k * 8;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&s_out[warp][c][half_k * 4]);
        __syncwarp();
    }
}

__global__ void rot_gather_chunk_kernel(
    const void* __restrict__ x, int x_dtype, const int* __restrict__ spair,
    const half* __restrict__ suh, const int* __restrict__ eids,
    const int* __restrict__ row0_arr, const int* __restrict__ cnt_arr,
    half* __restrict__ a_pad, int num_e, int n_pad, int K, int topk) {
    const int e_local = blockIdx.z;
    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y * 8 + warp;
    if (e_local >= num_e || r >= n_pad) return;
    const int col0 = nb * 128;
    half* dst = a_pad + ((size_t)e_local * n_pad + r) * K + col0 + lane * 4;
    if (r >= cnt_arr[e_local]) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
        return;
    }
    const int srow = row0_arr[e_local] + r;
    const int p = spair[srow];
    if (p < 0) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
        return;
    }
    const int tok = p / topk;
    const int e = eids[e_local];
    float xv[4];
    if (x_dtype == 0) {
        const uint2 xu = __ldg(reinterpret_cast<const uint2*>(static_cast<const half*>(x) + (size_t)tok * K + col0 + lane * 4));
        const half* xh = reinterpret_cast<const half*>(&xu);
        xv[0] = __half2float(xh[0]); xv[1] = __half2float(xh[1]);
        xv[2] = __half2float(xh[2]); xv[3] = __half2float(xh[3]);
    } else if (x_dtype == 2) {
        const float4 xf = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(x) + (size_t)tok * K + col0 + lane * 4));
        xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
    } else {
        const uint2 xu = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x) + (size_t)tok * K + col0 + lane * 4));
        const uint16_t* xb = reinterpret_cast<const uint16_t*>(&xu);
        for (int j = 0; j < 4; ++j) { uint32_t u = (uint32_t)xb[j] << 16; xv[j] = *reinterpret_cast<const float*>(&u); }
    }
    const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + (size_t)e * K + col0 + lane * 4));
    const half* sh = reinterpret_cast<const half*>(&su);
    xv[0] *= __half2float(sh[0]); xv[1] *= __half2float(sh[1]);
    xv[2] *= __half2float(sh[2]); xv[3] *= __half2float(sh[3]);
    fwht128(xv, lane);
    half out_h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) out_h[j] = __float2half_rn(xv[j] * HAD_SCALE);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2*>(out_h);
}

__global__ void epilogue_gu_chunk_kernel(
    const float* __restrict__ yg, const float* __restrict__ yu,
    const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
    const int* __restrict__ eids, const int* __restrict__ cnt_arr,
    half* __restrict__ ad_pad, int num_e, int n_pad, int N, float limit) {
    const int e_local = blockIdx.z, nb = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y * 8 + warp;
    if (e_local >= num_e || r >= n_pad) return;
    const int col0 = nb * 128;
    const size_t y_off = ((size_t)e_local * n_pad + r) * N + col0 + lane * 4;
    if (r >= cnt_arr[e_local]) {
        *reinterpret_cast<uint2*>(ad_pad + y_off) = make_uint2(0, 0);
        return;
    }
    const int e = eids[e_local];
    const float4 g4 = *reinterpret_cast<const float4*>(yg + y_off);
    const float4 u4 = *reinterpret_cast<const float4*>(yu + y_off);
    float vg[4] = {g4.x, g4.y, g4.z, g4.w}, vu[4] = {u4.x, u4.y, u4.z, u4.w};
    fwht128(vg, lane);
    fwht128(vu, lane);
    const uint2 sg_u = __ldg(reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + col0 + lane * 4));
    const uint2 su_u = __ldg(reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + col0 + lane * 4));
    const uint2 sd_u = __ldg(reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + col0 + lane * 4));
    const half* sg = reinterpret_cast<const half*>(&sg_u);
    const half* su = reinterpret_cast<const half*>(&su_u);
    const half* sd = reinterpret_cast<const half*>(&sd_u);
    float vd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gg = vg[j] * HAD_SCALE * __half2float(sg[j]);
        float u = vu[j] * HAD_SCALE * __half2float(su[j]);
        float xx = silu_f(gg);
        if (limit > 0.0f) { xx = fminf(xx, limit); u = fminf(fmaxf(u, -limit), limit); }
        vd[j] = (xx * u) * __half2float(sd[j]);
    }
    fwht128(vd, lane);
    half out_h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) out_h[j] = __float2half_rn(vd[j] * HAD_SCALE);
    *reinterpret_cast<uint2*>(ad_pad + y_off) = *reinterpret_cast<uint2*>(out_h);
}

__global__ void epilogue_down_chunk_kernel(
    const float* __restrict__ yd, const half* __restrict__ svh_d,
    const int* __restrict__ eids, const int* __restrict__ row0_arr, const int* __restrict__ cnt_arr,
    const int* __restrict__ spair, float* __restrict__ y, int num_e, int n_pad, int K) {
    const int e_local = blockIdx.z, nb = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y * 8 + warp;
    if (e_local >= num_e || r >= cnt_arr[e_local]) return;
    const int p = spair[row0_arr[e_local] + r];
    if (p < 0) return;
    const int e = eids[e_local], col0 = nb * 128;
    const float4 d4 = *reinterpret_cast<const float4*>(yd + ((size_t)e_local * n_pad + r) * K + col0 + lane * 4);
    float v[4] = {d4.x, d4.y, d4.z, d4.w};
    fwht128(v, lane);
    const uint2 sd_u = __ldg(reinterpret_cast<const uint2*>(svh_d + (size_t)e * K + col0 + lane * 4));
    const half* sd = reinterpret_cast<const half*>(&sd_u);
    float4 out4 = make_float4(
        v[0] * HAD_SCALE * __half2float(sd[0]),
        v[1] * HAD_SCALE * __half2float(sd[1]),
        v[2] * HAD_SCALE * __half2float(sd[2]),
        v[3] * HAD_SCALE * __half2float(sd[3]));
    __stcs(reinterpret_cast<float4*>(y + (size_t)p * K + col0 + lane * 4), out4);
}

struct MoeLtState {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    int* d_meta = nullptr;
    int* h_meta_pin = nullptr;
    int cur_k = 0, cur_n = 0;
    bool ready = false;
};

MoeLtState& lt_state() {
    static thread_local MoeLtState s;
    return s;
}

bool ensure_lt(MoeLtState& s, int K, int N) {
    if (s.ready && s.cur_k == K && s.cur_n == N) return true;
    if (!s.lt && cublasLtCreate(&s.lt) != CUBLAS_STATUS_SUCCESS) return false;
    if (s.desc) cublasLtMatmulDescDestroy(s.desc);
    if (s.la) cublasLtMatrixLayoutDestroy(s.la);
    if (s.lb) cublasLtMatrixLayoutDestroy(s.lb);
    if (s.lc) cublasLtMatrixLayoutDestroy(s.lc);
    s.desc = nullptr; s.la = s.lb = s.lc = nullptr; s.ready = false;
    if (cublasLtMatmulDescCreate(&s.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(s.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (cublasLtMatrixLayoutCreate(&s.la, CUDA_R_16F, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&s.lb, CUDA_R_16F, K, 256, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&s.lc, CUDA_R_32F, N, 256, N) != CUBLAS_STATUS_SUCCESS) return false;
    int b0 = 32;
    int64_t sa = (int64_t)N * K, sb = (int64_t)K * 256, sc = (int64_t)N * 256;
    cublasLtMatrixLayoutSetAttribute(s.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b0, sizeof(b0));
    cublasLtMatrixLayoutSetAttribute(s.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b0, sizeof(b0));
    cublasLtMatrixLayoutSetAttribute(s.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b0, sizeof(b0));
    cublasLtMatrixLayoutSetAttribute(s.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
    cublasLtMatrixLayoutSetAttribute(s.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
    cublasLtMatrixLayoutSetAttribute(s.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    size_t zero_ws = 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero_ws, sizeof(zero_ws));
    cublasLtMatmulHeuristicResult_t hres[8]; int found = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(s.lt, s.desc, s.la, s.lb, s.lc, s.lc, pref, 8, hres, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || found == 0) return false;
    int pick = -1;
    for (int i = 0; i < found; ++i) {
        uint32_t id = 0, sk = 0, red = 0; size_t sz = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&hres[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&hres[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&hres[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
        if (sk == 1 && red == CUBLASLT_REDUCTION_SCHEME_NONE && hres[i].workspaceSize == 0) {
            if (id == 66) { pick = i; break; }
            if (pick < 0) pick = i;
        }
    }
    if (pick < 0) return false;
    s.algo = hres[pick].algo;
    if (!s.d_meta && cudaMalloc(&s.d_meta, 3 * 512 * sizeof(int)) != cudaSuccess) return false;
    if (!s.h_meta_pin && cudaHostAlloc(&s.h_meta_pin, 5 * 512 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return false;
    s.cur_k = K; s.cur_n = N; s.ready = true;
    return true;
}

bool run_lt_batch(MoeLtState& s, int n_e, int n_pad, int K, int N, const half* A, const half* B, float* C, cudaStream_t st) {
    uint64_t n64 = (uint64_t)n_pad;
    int64_t sb = (int64_t)K * n_pad, sc = (int64_t)N * n_pad;
    if (cublasLtMatrixLayoutSetAttribute(s.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &n_e, sizeof(n_e)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &n_e, sizeof(n_e)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &n_e, sizeof(n_e)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lb, CUBLASLT_MATRIX_LAYOUT_COLS, &n64, sizeof(n64)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lc, CUBLASLT_MATRIX_LAYOUT_COLS, &n64, sizeof(n64)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(s.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)) != CUBLAS_STATUS_SUCCESS)
        return false;
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(s.lt, s.desc, &alpha, A, s.la, B, s.lb, &beta, C, s.lc, C, s.lc, &s.algo, nullptr, 0, st) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace b300_moe_pf

GB_EXPORT int gb_b300_moe_pf_tcgen05(
    const void* x, int x_dtype, const void* toff, const void* cnt, const void* spair,
    const void* tg, const void* tu, const void* td,
    const void* suh_g, const void* suh_u, const void* svh_g, const void* svh_u,
    const void* suh_d, const void* svh_d,
    void* xs_g_ws, size_t xs_g_bytes, void* xs_u_ws, size_t xs_u_bytes, void* xd_ws, size_t xd_bytes,
    void* y, int rows, int topk, int K, int N, int bits_gu, int bits_d, int codebook, int E, float limit, void* stream) {
    if (!gbx_cuda::is_sm_10x()) return -1;
    if ((long long)rows * topk < 180LL * E || K != 1536 || N != 1536 || bits_gu != 5 || bits_d != 5 || codebook != CB_MUL1 || E < 1 || E > 512)
        return -1;
    static int env_on = -1;
    if (env_on < 0) {
        const char* v = getenv("REXL3_B300_MOE_PF");
        env_on = (v && (v[0] == '0' || v[0] == 'f' || v[0] == 'F')) ? 0 : 1;
    }
    if (!env_on) return -1;

    constexpr int CH = 32;
    const size_t w_bytes = ((size_t)CH * N * K * sizeof(half) + 255) & ~size_t(255);
    if (xs_g_bytes <= w_bytes) return -1;
    const size_t apad_avail = xs_g_bytes - w_bytes;
    const size_t max_npad_a = apad_avail / ((size_t)CH * K * sizeof(half));
    const size_t max_npad_y = std::min(xs_u_bytes, xd_bytes) / ((size_t)CH * N * sizeof(float));
    const int max_npad = (int)std::min(max_npad_a, max_npad_y);
    if (max_npad < 64) return -1;

    b300_moe_pf::MoeLtState& s = b300_moe_pf::lt_state();
    if (!b300_moe_pf::ensure_lt(s, K, N)) return -1;
    cudaStream_t st = gb_stream(stream);

    int* h_toff = s.h_meta_pin;
    int* h_cnt = s.h_meta_pin + 512;
    cudaError_t ce = cudaMemcpyAsync(h_toff, toff, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(h_cnt, cnt, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) return (int)ce;

    int act[512]; int n_act = 0;
    for (int e = 0; e < E; ++e) if (h_cnt[e] > 0) act[n_act++] = e;
    if (n_act == 0) return 0;
    std::sort(act, act + n_act, [&](int a, int b) { return h_cnt[a] > h_cnt[b]; });
    const int max_c = (h_cnt[act[0]] + 15) & ~15;
    if (max_c > max_npad) return -1;

    int* h_eids = s.h_meta_pin + 2 * 512;
    int* h_row0 = s.h_meta_pin + 3 * 512;
    int* h_ecnt = s.h_meta_pin + 4 * 512;
    for (int i = 0; i < n_act; ++i) {
        const int e = act[i];
        h_eids[i] = e;
        h_row0[i] = h_toff[e] * 16;
        h_ecnt[i] = h_cnt[e];
    }
    int* d_eids = s.d_meta;
    int* d_row0 = s.d_meta + 512;
    int* d_ecnt = s.d_meta + 2 * 512;
    ce = cudaMemcpyAsync(d_eids, h_eids, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(d_row0, h_row0, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemcpyAsync(d_ecnt, h_ecnt, (size_t)n_act * sizeof(int), cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) return (int)ce;

    half* d_w = static_cast<half*>(xs_g_ws);
    half* d_apad = reinterpret_cast<half*>(static_cast<unsigned char*>(xs_g_ws) + w_bytes);
    float* d_y0 = static_cast<float*>(xs_u_ws);
    float* d_y1 = static_cast<float*>(xd_ws);

    for (int base = 0; base < n_act; base += CH) {
        const int n_e = (n_act - base < CH) ? (n_act - base) : CH;
        const int n_pad = (h_ecnt[base] + 15) & ~15;
        const int* ce_p = d_eids + base;
        const int* cr_p = d_row0 + base;
        const int* cc_p = d_ecnt + base;
        b300_moe_pf::unpack_exl3_fast_kernel<10, CB_MUL1><<<dim3(N / 256, K / 16, n_e), 128, 0, st>>>(
            static_cast<const uint64_t*>(tg), ce_p, d_w, n_e, K, N);
        b300_moe_pf::rot_gather_chunk_kernel<<<dim3(K / 128, (n_pad + 7) / 8, n_e), 256, 0, st>>>(
            x, x_dtype, static_cast<const int*>(spair), static_cast<const half*>(suh_g),
            ce_p, cr_p, cc_p, d_apad, n_e, n_pad, K, topk);
        if (!b300_moe_pf::run_lt_batch(s, n_e, n_pad, K, N, d_w, d_apad, d_y0, st)) return -1;

        b300_moe_pf::unpack_exl3_fast_kernel<10, CB_MUL1><<<dim3(N / 256, K / 16, n_e), 128, 0, st>>>(
            static_cast<const uint64_t*>(tu), ce_p, d_w, n_e, K, N);
        b300_moe_pf::rot_gather_chunk_kernel<<<dim3(K / 128, (n_pad + 7) / 8, n_e), 256, 0, st>>>(
            x, x_dtype, static_cast<const int*>(spair), static_cast<const half*>(suh_u),
            ce_p, cr_p, cc_p, d_apad, n_e, n_pad, K, topk);
        if (!b300_moe_pf::run_lt_batch(s, n_e, n_pad, K, N, d_w, d_apad, d_y1, st)) return -1;

        b300_moe_pf::epilogue_gu_chunk_kernel<<<dim3(N / 128, (n_pad + 7) / 8, n_e), 256, 0, st>>>(
            d_y0, d_y1, static_cast<const half*>(svh_g), static_cast<const half*>(svh_u), static_cast<const half*>(suh_d),
            ce_p, cc_p, d_apad, n_e, n_pad, N, limit);

        b300_moe_pf::unpack_exl3_fast_kernel<10, CB_MUL1><<<dim3(K / 256, N / 16, n_e), 128, 0, st>>>(
            static_cast<const uint64_t*>(td), ce_p, d_w, n_e, N, K);
        if (!b300_moe_pf::run_lt_batch(s, n_e, n_pad, N, K, d_w, d_apad, d_y0, st)) return -1;

        b300_moe_pf::epilogue_down_chunk_kernel<<<dim3(K / 128, (n_pad + 7) / 8, n_e), 256, 0, st>>>(
            d_y0, static_cast<const half*>(svh_d), ce_p, cr_p, cc_p,
            static_cast<const int*>(spair), static_cast<float*>(y), n_e, n_pad, K);
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_b300_moe_pf_prewarm(void* stream) {
    if (!gbx_cuda::is_sm_10x()) return 0;
    cudaFuncAttributes attr = {};
    (void)cudaFuncGetAttributes(&attr, slices_kernel<kChainMT>);
    (void)cudaFuncGetAttributes(&attr, gemm_kernel<10, 2, false, kChainMT, kChainST, 16, true, kChainBK>);
    (void)cudaFuncGetAttributes(&attr, gemm_kernel<10, 1, false, kChainMT, kChainST, 8, true, kChainBK>);
    (void)cudaFuncGetAttributes(&attr, b300_moe_pf::unpack_exl3_fast_kernel<10, CB_MUL1>);
    (void)cudaFuncGetAttributes(&attr, b300_moe_pf::rot_gather_chunk_kernel);
    (void)cudaFuncGetAttributes(&attr, b300_moe_pf::epilogue_gu_chunk_kernel);
    (void)cudaFuncGetAttributes(&attr, b300_moe_pf::epilogue_down_chunk_kernel);
    b300_moe_pf::MoeLtState& s = b300_moe_pf::lt_state();
    if (b300_moe_pf::ensure_lt(s, 1536, 1536)) {
        void* tmp = nullptr;
        const size_t w_sz = 1536ULL * 1536ULL * sizeof(half);
        const size_t a_sz = 1536ULL * 16ULL * sizeof(half);
        const size_t y_sz = 1536ULL * 16ULL * sizeof(float);
        const size_t tot = w_sz + a_sz + y_sz + 1024;
        if (cudaMalloc(&tmp, tot) == cudaSuccess) {
            cudaStream_t st = gb_stream(stream);
            (void)cudaMemsetAsync(tmp, 0, tot, st);
            half* d_w = static_cast<half*>(tmp);
            half* d_a = reinterpret_cast<half*>(static_cast<unsigned char*>(tmp) + ((w_sz + 255) & ~size_t(255)));
            float* d_y = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(d_a) + ((a_sz + 255) & ~size_t(255)));
            (void)b300_moe_pf::run_lt_batch(s, 1, 16, 1536, 1536, d_w, d_a, d_y, st);
            (void)cudaStreamSynchronize(st);
            (void)cudaFree(tmp);
        }
    }
    return 0;
}
