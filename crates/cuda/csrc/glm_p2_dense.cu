// gb-nvcc: --expt-relaxed-constexpr
// GLM-5.3-Flash prefill under contract P2 (Lane P; crates/model/src/families/glm/contract.rs): the dense EXL3 linears of a prompt chunk on
// tensor cores, any chunk width. The Rust side is crates/cuda/src/glm_p2.rs.
//
// y [M, N] = ((x * suh) H_K . W_q . H_N) * svh (+ bias), H = 128-block Sylvester Hadamard / sqrt(128).
//
// GLM's own copy of the tensor-core GEMM REXL3 wrote for Nemotron's dense prefill linears (csrc/nemotron_dense_mma.cu, lane S3: the tile,
// the cp.async ring, the swizzled A, the per-warp trellis decode into B fragments, the grouped raster, the fp32 epilogue), so that GLM's P2
// bits are a function of this file and of GLM's arithmetic id alone (a change to Nemotron's kernel cannot move them). Two K orders, one
// template switch (FOLD), both P2:
//   chain   (FOLD = false): each output's K sum is ONE chain of m16n8k16 MMAs over the k tiles kt = 0, 1, .., K/16 - 1 in order from +0.0
//           (fp32 accumulate): bit for bit what gb_ndm_gemm gives (gated in crates/cuda/tests/glm_p2_dense.rs);
//   fold128 (FOLD = true):  per 128-k block b = 0, 1, .. in order, the chain of its 8 k tiles from +0.0, then tot = tot + part_b (one fp32
//           add, IEEE round to nearest). A long single chain on GB10 accumulates a systematic shrink that grows with K (measured in the
//           test above: about -1e-5 of the output rms at K = 16,384 against the decode path's none); the per-block partials avoid it at
//           the price of a second set of accumulators.
// In both, nothing depends on M, the tile shape, the grid or the rank (no split K, no stream K, no atomics), so a row's bits depend on that
// row and the weights only (P2 (a), (b)); activations enter the MMA as fp16, the trellis decoded by the decode path's decoder
// (exl3_linear_decode.cuh, bit for bit), fp32 accumulation (P2 (c)); deterministic (P2 (d)).

#include <math.h>
#include <stdint.h>

#include "common.cuh"
#include "cuda_caps.cuh"
#include "exl3_linear_decode.cuh"

using namespace gbx;

namespace {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

constexpr int kThreads = 256;  // 8 warps, warp w owns columns 16 w .. 16 w + 15 of the block's 128 (a strip)
constexpr int kBK = 64;        // k of one pipeline stage (4 k tiles); a 128-k fold block is two stages
constexpr int kStages = 3;

__device__ __forceinline__ float load_scale(const void* p, int f32, int i) {
    return f32 ? __ldg(static_cast<const float*>(p) + i) : __half2float(__ldg(static_cast<const half*>(p) + i));
}

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p) + i));
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i));
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        __stcs(reinterpret_cast<float4*>(static_cast<float*>(p) + i), make_float4(v[0], v[1], v[2], v[3]));
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        __stcs(reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i), u);
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        __stcs(reinterpret_cast<uint2*>(static_cast<half*>(p) + i), u);
    }
}

// 16 bytes global -> shared, zero-filled when !valid (src must still be a readable address).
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

// a [M, K] fp16 = (x * suh) H / sqrt(128), fp32 inside, rounded to fp16 once. One warp a 128-wide block of one row.
// Each block handles 4 consecutive rows: the suh scales are loaded once per k block and reused across the 4 rows.
__global__ void __launch_bounds__(128) rotate_kernel(const void* __restrict__ x, int x_dtype, long long ldx, const void* __restrict__ suh,
                                                     int suh_f32, half* __restrict__ a, int M, int K) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), r0 = blockIdx.x * 4, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float su[4];
    load4(suh, suh_f32 ? F32 : F16, k, su);
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = r0 + rr;
        if (row >= M) break;
        float v[4];
        load4(x, x_dtype, (size_t)row * ldx + k, v);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= su[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        store4(a, F16, (size_t)row * K + k, v);
    }
}

struct GemmArgs {
    const half* a;      // [M, K] fp16, rotated
    const uint32_t* T;  // trellis [K/16][N/16][TW words]
    const void* svh;    // [N]
    const void* bias;   // [N] or null
    int scale_f32;      // svh / bias are f32 (1) or fp16 (0)
    void* y;            // [M, ldy] of y_dtype at column 0
    int y_dtype;
    long long ldy;
    int M, K, N;
};

// The block's tile: blockIdx.x walks kGroupM M tiles fastest inside a group, then the column blocks, then the groups (the threadblock
// swizzle): the CTAs resident at once share a few column blocks' trellis and a group's A rows, so both stay in L2.
constexpr int kGroupM = 8;
__device__ __forceinline__ void tile_of(int bid, int num_m, int num_n, int& mt, int& nt) {
    const int group_m = (num_m >= 16 && num_n >= 64) ? 24 : kGroupM;
    const int group = group_m * num_n;
    const int gid = bid / group, first = gid * group_m;
    const int gsz = min(num_m - first, group_m);
    const int in = bid % group;
    mt = first + in % gsz;
    nt = in / gsz;
}

// One BM x (128 SN) output tile through the whole K: SN 128-column strips (the output Hadamard's unit) a block; warp w owns the SN
// 16-column tiles w SN .. w SN + SN - 1 (strip w SN / 8) and all BM rows. A strip past N (an odd strip count) is skipped whole.
template <int K2, int CB, int BM, int SN, bool FOLD, int ST>
__global__ void __launch_bounds__(kThreads, (BM == 64 && !(FOLD && SN == 2)) || (BM == 128 && SN == 1 && !FOLD) ? 2 : 1) gemm_kernel(const GemmArgs g) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr int MT = BM / 16;
    constexpr int A_BYTES = BM * kBK * 2;
    constexpr int TN = 8 * SN;
    constexpr int B_WORDS = (kBK / 16) * TN * TW;
    constexpr int STAGE = A_BYTES + B_WORDS * 4;
    extern __shared__ __align__(128) unsigned char smem[];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int M = g.M, K = g.K, N = g.N;
    const int strips = N / 128;
    int mt, nt;
    tile_of(blockIdx.x, (M + BM - 1) / BM, (strips + SN - 1) / SN, mt, nt);
    const int m0 = mt * BM, s0 = nt * SN;
    const int my_strips = min(SN, strips - s0);
    const bool active = (warp * SN) / 8 < my_strips;
    const int KC = K / kBK;
    const int tiles_n = N / 16;

    auto stage_a = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE); };
    auto stage_b = [&](int s) { return reinterpret_cast<uint32_t*>(smem + s * STAGE + A_BYTES); };

    auto load_stage = [&](int s, int kc) {
        half* sa = stage_a(s);
        constexpr int CPR = kBK / 8;
#pragma unroll
        for (int i = 0; i < BM * CPR / kThreads; ++i) {
            const int idx = i * kThreads + t, r = idx / CPR, c = idx % CPR;
            const int gr = m0 + r;
            const bool ok = gr < M;
            const half* src = g.a + (size_t)(ok ? gr : 0) * K + kc * kBK + c * 8;
            cp_async16(sa + r * kBK + ((c ^ (r & 7)) * 8), src, ok);
        }
        uint32_t* sb = stage_b(s);
        // Shift-only warp-pair mapping over (k-tile kl, 16-byte chunk w): kBK/16 = 4 k-tiles and 8 warps ->
        // WPP = 2 warps per kl (pow2), so kl = warp >> 1 and tt = (warp & 1) * 32 + lane with no integer divisions.
        constexpr int KTS = kBK / 16;
        constexpr int WPP = (kThreads / 32) / KTS;
        static_assert(WPP * KTS * 32 == kThreads && (WPP & (WPP - 1)) == 0, "warp-pair B copy needs a pow2 warp split");
        const int ch_valid = my_strips * 8 * TW / 4;
        const int kl = warp / WPP;
        const int tt = (warp % WPP) * 32 + lane;
#pragma unroll
        for (int w = tt; w < ch_valid; w += WPP * 32) {
            const uint32_t* src = g.T + ((size_t)(kc * KTS + kl) * tiles_n + s0 * 8) * TW + w * 4;
            cp_async16(sb + kl * TN * TW + w * 4, src, true);
        }
    };

    float acc[MT][SN][2][4];
    float tot[FOLD ? MT : 1][FOLD ? SN : 1][2][4];
#pragma unroll
    for (int p = 0; p < MT; ++p)
#pragma unroll
        for (int j = 0; j < SN; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[p][j][h][c] = 0.f;
    if constexpr (FOLD) {
#pragma unroll
        for (int p = 0; p < MT; ++p)
#pragma unroll
            for (int j = 0; j < SN; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tot[p][j][h][c] = 0.f;
    }

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < KC) load_stage(s, s);
        cp_async_commit();
    }

    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lc = lane >> 4;
    int l_word, l_offset;
    lane_start<K2>(lane, l_word, l_offset);
    int w_idx[LW];
#pragma unroll
    for (int i = 0; i < LW; ++i) w_idx[i] = (l_word + i) % TW;

    int stg_r = 0, stg_w = (ST - 1) % ST;
#pragma unroll 1
    for (int kc = 0; kc < KC; ++kc) {
        cp_async_wait<ST - 2>();
        __syncthreads();
        {
            const int nk = kc + ST - 1;
            if (nk < KC) load_stage(stg_w, nk);
            cp_async_commit();
        }
        const int cur_s = stg_r;
        stg_r = (stg_r == ST - 1) ? 0 : (stg_r + 1);
        stg_w = (stg_w == ST - 1) ? 0 : (stg_w + 1);
        if (!active) continue;
        const half* sa = stage_a(cur_s);
        const uint32_t* sb = stage_b(cur_s);
#pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {
            uint32_t b[SN][2][2];
#pragma unroll
            for (int j = 0; j < SN; ++j) {
                const uint32_t* tile_ptr = sb + (kk * TN + warp * SN + j) * TW;
                uint32_t w[LW];
#pragma unroll
                for (int i = 0; i < LW; ++i) w[i] = tile_ptr[w_idx[i]];
                const uint32_t c_w = LW > 2 ? w[LW > 2 ? 2 : 0] : 0u;
                const uint32_t hi = __funnelshift_l(w[1], w[0], l_offset);
                const uint32_t mid = __funnelshift_l(c_w, w[1], l_offset);
                const uint32_t lo = c_w << l_offset;
                uint32_t s[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) s[q] = window16(hi, mid, lo, stream_end<K2>(q) - stream_end<K2>(0));
                b[j][0][0] = decode2<CB>(s[0], s[1]);
                b[j][0][1] = decode2<CB>(s[2], s[3]);
                b[j][1][0] = decode2<CB>(s[4], s[5]);
                b[j][1][1] = decode2<CB>(s[6], s[7]);
            }
#pragma unroll
            for (int p = 0; p < MT; ++p) {
                uint32_t a[4];
                const int r = p * 16 + lr, c = kk * 2 + lc;
                ldsm_x4(a, sa + r * kBK + ((c ^ (r & 7)) * 8));
#pragma unroll
                for (int j = 0; j < SN; ++j) {
                    mma16816(acc[p][j][0], a, b[j][0]);
                    mma16816(acc[p][j][1], a, b[j][1]);
                }
            }
        }
        if constexpr (FOLD) {
            // the end of 128-k block kc / 2: its partials join the running sums in block order, the chains restart from +0.0
            if (kc & 1) {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int j = 0; j < SN; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                tot[p][j][h][c] = __fadd_rn(tot[p][j][h][c], acc[p][j][h][c]);
                                acc[p][j][h][c] = 0.f;
                            }
            }
        }
    }
    cp_async_wait<0>();

    // Epilogue, one strip at a time: the fp32 sums of the BM x 128 strip through shared memory, then per row (one warp, 4 columns a
    // lane): H_128, * 1/sqrt 128, * svh, + bias. BM = 128 stages 64 rows at a time (two halves; a row's epilogue is independent, so
    // the bits are unchanged) to keep the staging at 64 * 132 * 4 B and the block at 49,152 B for two CTAs an SM.
    constexpr int LDS = 128 + 4;
    constexpr int kEpiRows = 64;
    float* stg = reinterpret_cast<float*>(smem);
    const int rows = min(BM, M - m0);
#pragma unroll 1
    for (int s = 0; s < my_strips; ++s) {
        const int n = (s0 + s) * 128 + 4 * lane;
        float sv[4], bv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j] = load_scale(g.svh, g.scale_f32, n + j);
            if (g.bias) bv[j] = load_scale(g.bias, g.scale_f32, n + j);
        }
#pragma unroll
        for (int rb = 0; rb < BM; rb += kEpiRows) {
            __syncthreads();
            const int chunk = min(kEpiRows, rows - rb);
            if (chunk > 0 && (warp * SN) / 8 == s) {
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    if (p * 16 < rb || p * 16 >= rb + kEpiRows) continue;
#pragma unroll
                    for (int j = 0; j < SN; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int col = ((warp * SN + j) % 8) * 16 + h * 8 + 2 * t4;
                            const int r = p * 16 + g8 - rb;
                            float v[4];
                            if constexpr (FOLD) {
#pragma unroll
                                for (int c = 0; c < 4; ++c) v[c] = tot[p][j][h][c];
                            } else {
#pragma unroll
                                for (int c = 0; c < 4; ++c) v[c] = acc[p][j][h][c];
                            }
                            *reinterpret_cast<float2*>(stg + r * LDS + col) = make_float2(v[0], v[1]);
                            *reinterpret_cast<float2*>(stg + (r + 8) * LDS + col) = make_float2(v[2], v[3]);
                        }
                }
            }
            __syncthreads();
            for (int r = warp; r < chunk; r += kThreads / 32) {
                const float4 u = *reinterpret_cast<const float4*>(stg + r * LDS + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float x = (v[j] * HAD_SCALE) * sv[j];
                    if (g.bias) x = x + bv[j];
                    v[j] = x;
                }
                store4(g.y, g.y_dtype, (size_t)(m0 + rb + r) * g.ldy + n, v);
            }
        }
    }
}

template <int K2, int BM, int SN, int ST>
constexpr size_t smem_bytes() {
    constexpr size_t stage = (size_t)BM * kBK * 2 + (size_t)(kBK / 16) * 8 * SN * tile_words<K2>() * 4;
    constexpr size_t pipe = (size_t)ST * stage;
    constexpr int epi_rows = BM < 64 ? BM : 64;
    constexpr size_t epi = (size_t)epi_rows * (128 + 4) * 4;
    return pipe > epi ? pipe : epi;
}

// BM = 128, SN = 1, chain (W8-2): two stages keep a block at 49,152 B for K2 = 16 (2 * (16,384 + 8 * 1 * 64 * 4 * 4 / 4)), so two
// blocks share an SM's 100 KiB (2 * (49,152 + 1 KiB reserved) = 100,352 <= 101,376) at __launch_bounds__(256, 2): 16 warps/SM. The
// fold128 K order keeps its 3-stage pipe (its extra 64 accumulator floats would spill under the 128-register cap).
template <int K2, int CB, int BM, int SN, bool FOLD>
int launch_gemm(const GemmArgs& g, cudaStream_t st) {
    constexpr int ST = (BM == 128 && SN == 1 && !FOLD) ? 2 : kStages;
    constexpr size_t sm = smem_bytes<K2, BM, SN, ST>();
    static_assert(sm <= 101376, "a block's shared memory must fit the 99 KB an SM gives one");
    static_assert(ST != 2 || 2 * (sm + 1024) <= 101376, "two blocks' shared memory must fit an SM at 2 CTAs/SM");
    static_assert(ST != 2 || sm <= 49152, "BM=128 SN=1 ST=2 must stay within 48 KiB per block");
    static bool attr = false;  // idempotent; a race between host threads sets the same value twice
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(gemm_kernel<K2, CB, BM, SN, FOLD, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        if (e != cudaSuccess) return (int)e;
        attr = true;
    }
    const int strips = g.N / 128;
    const unsigned blocks = (unsigned)(((g.M + BM - 1) / BM) * ((strips + SN - 1) / SN));
    gemm_kernel<K2, CB, BM, SN, FOLD, ST><<<blocks, kThreads, sm, st>>>(g);
    return GB_CHECK_LAUNCH();
}

// The tile shape (never changes a bit). 0: pick; else BM * 10 + SN (641, 642, 1281, 1282). The chain's pick is nemotron_dense_mma.cu's
// (MEASURED there): 64 rows by 2 strips whenever that gives at least two waves of resident blocks, else 64 by 1. The fold's (MEASURED on
// node 4 over the 18 GLM shapes at 512 and 2,048 rows, crates/cuda/tests/glm_p2_dense.rs bench): 128 rows by 1 strip for a big layer
// (K x N of 32 Mi or more) at 1,024 rows or more (2-5 % over 64 x 1 there: the decoded tile feeds twice the rows), else 64 by 1 (two
// blocks an SM; the narrow and the short-K layers: 128 x 1 lost up to 12 % on q_b). Its 64 x 2 tile holds twice the accumulators.
int pick_tile(int m, int k, int n, int fold, int force, int& bm, int& sn, int k2 = 0) {
    if (force) {
        bm = force / 10;
        sn = force % 10;
        return (bm == 64 || bm == 128) && (sn == 1 || sn == 2) ? 0 : (int)cudaErrorInvalidValue;
    }
    const int strips = n / 128, sms = 48;
    bm = 64;
    if (fold) {
        bm = (m >= 1024 && (long long)k * n >= (32LL << 20)) ? 128 : 64;
        sn = 1;
        return 0;
    }
    // sm_121 (GB10): the chain's 128 x 1 tile at two stages fits two CTAs/SM (49,152 B a block, 16 warps/SM at 4 warps a scheduler,
    // 64 accumulator floats under the 128-register cap); measured on Hy4.1 8K prefill (w21_prefill8k.sqlite) 128 x 1 is 2x faster
    // on o_proj (5.32 vs 11.32 ms) and 1.6x faster on linear_gate (7.51 vs 12.01 ms) than 128 x 2 (1 CTA/SM, 230 regs, 98 KiB).
    if (gbx_cuda::compute_capability() == 1201 && m >= 128) {
        bm = 128;
        sn = 1;
        return 0;
    }
    // Direct chain at prefill scale (non-sm_121): 128 rows by two strips (ST = 3) shares each decoded A tile across 256
    // columns, for the big layers only (2-5 % over 64 x 1 there).
    if (m >= 1024 && ((long long)k * n >= (32LL << 20) || (k2 >= 9 && (long long)k * n >= (16LL << 20)))) {
        bm = 128;
        sn = 2;
        return 0;
    }
    const long long blocks2 = (long long)((m + 63) / 64) * ((strips + 1) / 2);
    sn = blocks2 >= 2 * (2 * sms) ? 2 : 1;
    return 0;
}

template <bool FOLD>
int dispatch(int bits, int cb, int bm, int sn, const GemmArgs& g, cudaStream_t st) {
    // fold128 at 128 x 2 would hold 256 fp32 accumulators a thread (more than the 255 registers): not instantiated
    if (FOLD && bm == 128 && sn == 2) return (int)cudaErrorInvalidValue;
#define GP2_T(K2_, CB_)                                                                                                          \
    if (bm == 64) return sn == 1 ? launch_gemm<K2_, CB_, 64, 1, FOLD>(g, st) : launch_gemm<K2_, CB_, 64, 2, FOLD>(g, st); \
    if constexpr (FOLD) return launch_gemm<K2_, CB_, 128, 1, FOLD>(g, st);                                                   \
    else return sn == 1 ? launch_gemm<K2_, CB_, 128, 1, FOLD>(g, st) : launch_gemm<K2_, CB_, 128, 2, FOLD>(g, st);
    if (cb != CB_MUL1) return (int)cudaErrorInvalidValue;  // GLM's and Ling's dense packs are Mul1 throughout
    switch (bits) {
        case 1: { GP2_T(2, CB_MUL1) }
        case 2: { GP2_T(4, CB_MUL1) }
        case 3: { GP2_T(6, CB_MUL1) }
        case 4: { GP2_T(8, CB_MUL1) }
        case 5: { GP2_T(10, CB_MUL1) }
        case 6: { GP2_T(12, CB_MUL1) }
        case 7: { GP2_T(14, CB_MUL1) }
        case 8: { GP2_T(16, CB_MUL1) }
        // odd K2 (Ling-3.1's half-integer widths: K2 = 3 is 1.5 bits, 5 is 2.5, 7 is 3.5, 9 is 4.5), named directly so no
        // integer bit count can alias them. load_lane_words / lane_start / lane_states in exl3_linear_decode.cuh handle the
        // odd-K2 bit-stream (two values packed into three bits) exactly as gb_exl3_linear_k2 and fmoe's unpack do.
        case 102: { GP2_T(3, CB_MUL1) }
        case 103: { GP2_T(5, CB_MUL1) }
        case 104: { GP2_T(7, CB_MUL1) }
        case 105: { GP2_T(9, CB_MUL1) }
        default: return (int)cudaErrorInvalidValue;
    }
#undef GP2_T
}

bool dtype_ok(int d) { return d >= 0 && d <= 2; }

// maps a Ling K2 (twice the bits) to the dispatch argument of dispatch(): even K2 -> the integer bits; odd K2 -> the 100+case
// encoding above (101 + bits). GLM callers pass the integer bits themselves (gb_glm_p2_gemm), so their switch is unchanged.
int bits_code(int k2) {
    return (k2 & 1) ? 100 + (k2 + 1) / 2 : k2 / 2;
}

}  // namespace

// Whether GLM's P2 GEMM takes a layer: K and N multiples of 128, the Mul1 codebook at 2 to 8 bits.
GB_EXPORT int gb_glm_p2_supported(int k, int n, int bits, int codebook) {
    const bool shape = k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0;
    return shape && bits >= 2 && bits <= 8 && codebook == CB_MUL1;
}

// The Ling variant: K and N multiples of 128, the Mul1 codebook at any K2 the pack holds, even or odd (1.0 through 8.0 bits,
// the half-integer widths included; the EXL3 widths 4.5..7.5 bits are accepted by the same stream geometry, only 1.5..3.5
// appear in Ling's dense packs).
GB_EXPORT int gb_ling_p2_supported(int k, int n, int k2, int codebook) {
    const bool shape = k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0;
    return shape && k2 >= 2 && k2 <= 16 && codebook == CB_MUL1;
}

// y [m, ldy] = the EXL3 layer of a Ling-3.1 Lin (its trellis/suh/svh parts), any k2, fold128 K order. `ldy` is in elements;
// `bias` may be null (Ling's dense projections have none). Workspace: the caller runs gb_glm_p2_rotate on its x into an
// fp16 [m, k] buffer, then calls this (two launches, no W_q reconstruction anywhere).
GB_EXPORT int gb_ling_p2_gemm(const void* a, const void* trellis, const void* svh, const void* bias, int scale_f32, void* y,
                              int y_dtype, long long ldy, int m, int k, int n, int k2, int codebook, int fold, int tile_force,
                              void* stream) {
    if (m < 1 || !gb_ling_p2_supported(k, n, k2, codebook) || !dtype_ok(y_dtype) || !a || !trellis || !svh || !y || ldy < n)
        return (int)cudaErrorInvalidValue;
    GemmArgs g{static_cast<const half*>(a), static_cast<const uint32_t*>(trellis), svh, bias, scale_f32, y, y_dtype, ldy, m, k, n};
    int bm = 0, sn = 0;
    const int rc = pick_tile(m, k, n, fold, tile_force, bm, sn, k2);
    if (rc) return rc;
    const int bits = bits_code(k2);
    return fold ? dispatch<true>(bits, codebook, bm, sn, g, gb_stream(stream))
                : dispatch<false>(bits, codebook, bm, sn, g, gb_stream(stream));
}

// a [m, k] fp16 = (x * suh) H / sqrt(128); x [m, ldx] of x_dtype (F16 0, BF16 1, F32 2), suh [k] f32 (suh_f32) or fp16.
GB_EXPORT int gb_glm_p2_rotate(const void* x, int x_dtype, long long ldx, const void* suh, int suh_f32, void* a, int m, int k,
                               void* stream) {
    if (m < 1 || k <= 0 || k % 128 || ldx < k || !dtype_ok(x_dtype) || !x || !suh || !a) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)((m + 3) / 4), (unsigned)((k / 128 + 3) / 4));
    rotate_kernel<<<grid, 128, 0, gb_stream(stream)>>>(x, x_dtype, ldx, suh, suh_f32, static_cast<half*>(a), m, k);
    return GB_CHECK_LAUNCH();
}

// y [m, ldy] (y_dtype, from column 0) = the EXL3 layer applied to the rotated rows a [m, k] fp16 (gb_glm_p2_rotate's output). svh and
// bias f32 (scale_f32) or fp16; bias may be null. fold: the K order (0 chain, 1 fold128: see the file comment). tile_force 0 (pick) or
// BM * 10 + SN (641, 642, 1281, 1282; fold128 not 1282), which never changes a bit. Returns 0 or a cudaError_t; never allocates or
// synchronizes.
GB_EXPORT int gb_glm_p2_gemm(const void* a, const void* trellis, const void* svh, const void* bias, int scale_f32, void* y, int y_dtype,
                             long long ldy, int m, int k, int n, int bits, int codebook, int fold, int tile_force, void* stream) {
    if (m < 1 || !gb_glm_p2_supported(k, n, bits, codebook) || !dtype_ok(y_dtype) || !a || !trellis || !svh || !y || ldy < n)
        return (int)cudaErrorInvalidValue;
    GemmArgs g{static_cast<const half*>(a), static_cast<const uint32_t*>(trellis), svh, bias, scale_f32, y, y_dtype, ldy, m, k, n};
    int bm = 0, sn = 0;
    const int rc = pick_tile(m, k, n, fold, tile_force, bm, sn);
    if (rc) return rc;
    return fold ? dispatch<true>(bits, codebook, bm, sn, g, gb_stream(stream)) : dispatch<false>(bits, codebook, bm, sn, g, gb_stream(stream));
}

// The tile gb_glm_p2_gemm picks for (m, k, n) and a K order when not forced, as BM * 10 + SN (for the tables).
GB_EXPORT int gb_glm_p2_pick_tile(int m, int k, int n, int fold) {
    int bm = 0, sn = 0;
    pick_tile(m, k, n, fold, 0, bm, sn);
    return bm * 10 + sn;
}
