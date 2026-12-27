// gb-nvcc: --fmad=false
// MoE router for the sigmoid-with-bias family (GLM-5.3-Flash: 288 routed experts, top-8, scale 2.5), in two kernels:
//
//   1. router_logits_kernel: logits [rows, E] fp16 = x [rows, K] . gate [E, K]^T. ONE arithmetic for every row count: the
//      per-(row, expert) dot product is ExLlamaV3's single-row router GEMV (MIT, Copyright (c) 2025 Turboderp, `routing.cu`
//      `routing_gemv_kernel`): lane j of a warp runs two explicit fmaf per half2 pair over pairs j, j + 32, ..., then a
//      shfl_down tree 16 -> 1, then one rounding to fp16. The oracle uses that kernel for one row and cuBLAS hgemm for more
//      (so its logits depend on the row count); here a warp may carry several rows (RB) but every row keeps its own identical
//      chain, so a row's logits are the same bits at 1 row and at 128, and equal the oracle's one-row logits.
//   2. router_select_kernel: one warp per row. key[e] = sigmoid(logit[e]) + bias[e] in fp32 (sigmoid from a 65,536-entry
//      table indexed by the fp16 logit bits, built on the host in float64 with one rounding, so the host mirror is exact);
//      top-K by key, ties to the LOWER expert id, in rank order; weights = half(act * scale / (tree_sum(act of the K) + 1e-20)).
//
// Everything is IEEE (no fast-math, no FMA contraction: this file is built with --fmad=false and every fused multiply-add
// is an explicit fmaf), no atomics, and a row's output depends on that row alone. docs: crates/cuda/src/moe.rs has the
// host mirror these kernels are tested against bit for bit.
//
// Where this differs from the oracle (routing.cu warp_topk_shared): the oracle breaks an exact key tie towards the lowest
// LANE (id % 32) and then the lowest id within the lane; this file breaks it towards the lowest id (expert 1 beats expert 32,
// where the oracle picks 32). Exact fp32 key ties are rare and both choices are equally good experts.

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

using gbp_pdl::pdl_trigger;
using gbp_pdl::pdl_wait;
using gbp_pdl::prefetch_l2;

namespace {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

// Two consecutive elements of x as fp32, the element type a template parameter (no per-load branch).
template <int DT>
__device__ __forceinline__ float2 load_pair(const void* p, size_t i) {
    if constexpr (DT == F32) return *reinterpret_cast<const float2*>(static_cast<const float*>(p) + i);
    else if constexpr (DT == BF16) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(static_cast<const __nv_bfloat16*>(p) + i));
    else return __half22float2(*reinterpret_cast<const half2*>(static_cast<const half*>(p) + i));
}

// Block (e, r): warp w computes expert e * WARPS + w for the RB rows r * RB .. r * RB + RB - 1. Each lane's chain visits the pairs
// j = lane, lane + 32, ... in this order whatever UN (the pairs a lane loads before it consumes them) and WARPS: UN loads are issued
// together, the fmaf chain is consumed in pair order.
template <int RB, int WARPS, int UN, int DT>
__global__ void __launch_bounds__(WARPS * 32)
    router_logits_kernel(const void* __restrict__ x, const half* __restrict__ gate, half* __restrict__ logits, int rows, int K, int E) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * WARPS + warp;
    // the expert's gate row is a weight: bring it into L2 while the predecessor runs; then wait (first, early exits included)
    if (e < E)
        for (int off = lane * 128; off < K * 2; off += 32 * 128) prefetch_l2(reinterpret_cast<const char*>(gate + (size_t)e * K) + off);
    pdl_wait();
    if (e >= E) return;
    const int row0 = blockIdx.y * RB;
    const half2* w2 = reinterpret_cast<const half2*>(gate + (size_t)e * K);
    const int pairs = K / 2;
    float sum[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) sum[r] = 0.0f;
    // Load and accumulate fused (identical fmaf order, no wv[]/xv[] arrays): buffering both arrays for the whole UN
    // tile spilled on the BF16 instantiations (STL/LDL on the stack).
    for (int t0 = 0; t0 * 32 < pairs; t0 += UN) {
#pragma unroll
        for (int u = 0; u < UN; ++u) {
            const int j = lane + 32 * (t0 + u);
            if (j < pairs) {
                const float2 wf = __half22float2(w2[j]);
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    if (row0 + r < rows) {
                        const float2 xv = load_pair<DT>(x, (size_t)(row0 + r) * K + 2 * (size_t)j);
                        sum[r] = fmaf(xv.x, wf.x, sum[r]);
                        sum[r] = fmaf(xv.y, wf.y, sum[r]);
                    }
                }
            }
        }
    }
    pdl_trigger();                               // x is read: the successor (the selection) may launch
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum[r] += __shfl_down_sync(0xffffffffu, sum[r], off);
        if (lane == 0 && row0 + r < rows) logits[(size_t)(row0 + r) * E + e] = __float2half_rn(sum[r]);
    }
}

// The prefill tiling of the same GEMV (a chunk's rows, the router and the DSA indexer's fp16 GEMVs): warp w of block (b, r) computes
// the EB experts (b * WARPS + w) * EB .. + EB - 1 for the RB rows r * RB .. r * RB + RB - 1, so a lane's x pair feeds EB experts and its
// gate pair RB rows (router_logits_kernel above feeds one expert per x load: at 2,048-4,096 rows it is bound on the loads, not the fmaf).
// THE SAME ARITHMETIC PER (row, expert) as router_logits_kernel: lane j's chain visits the pairs j, j + 32, ... in this order, two
// explicit fmaf per pair (x.x * w.x, then x.y * w.y) from 0, then the shfl_down tree 16 -> 1, one rounding to fp16. EB, RB, WARPS and UN
// only decide which warp holds which (row, expert) accumulator and how many loads are in flight; every accumulator is its own chain.
template <int RB, int EB, int WARPS, int UN, int DT>
__global__ void __launch_bounds__(WARPS * 32)
    router_logits_eb_kernel(const void* __restrict__ x, const half* __restrict__ gate, half* __restrict__ logits, int rows, int K, int E) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e0 = (blockIdx.x * WARPS + warp) * EB;
    if (e0 >= E) return;
    const int row0 = blockIdx.y * RB;
    const int pairs = K / 2;
    const half2* w2 = reinterpret_cast<const half2*>(gate + (size_t)e0 * K);
    float sum[RB][EB];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int i = 0; i < EB; ++i) sum[r][i] = 0.0f;
    for (int t0 = 0; t0 * 32 < pairs; t0 += UN) {
        half2 wv[UN][EB];
        float2 xv[RB][UN];
#pragma unroll
        for (int u = 0; u < UN; ++u) {
            const int j = lane + 32 * (t0 + u);
            if (j < pairs) {
#pragma unroll
                for (int i = 0; i < EB; ++i)
                    if (e0 + i < E) wv[u][i] = w2[(size_t)i * pairs + j];
#pragma unroll
                for (int r = 0; r < RB; ++r)
                    if (row0 + r < rows) xv[r][u] = load_pair<DT>(x, (size_t)(row0 + r) * K + 2 * (size_t)j);
            }
        }
#pragma unroll
        for (int u = 0; u < UN; ++u) {
            const int j = lane + 32 * (t0 + u);
            if (j < pairs) {
#pragma unroll
                for (int i = 0; i < EB; ++i) {
                    if (e0 + i < E) {
                        const float2 wf = __half22float2(wv[u][i]);
#pragma unroll
                        for (int r = 0; r < RB; ++r) {
                            if (row0 + r < rows) {
                                sum[r][i] = fmaf(xv[r][u].x, wf.x, sum[r][i]);
                                sum[r][i] = fmaf(xv[r][u].y, wf.y, sum[r][i]);
                            }
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int i = 0; i < EB; ++i) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum[r][i] += __shfl_down_sync(0xffffffffu, sum[r][i], off);
            if (lane == 0 && row0 + r < rows && e0 + i < E) logits[(size_t)(row0 + r) * E + e0 + i] = __float2half_rn(sum[r][i]);
        }
    }
}

// Hy4 decode fast router GEMV (F16 x, K = 3072, E = 512, rows <= 8): row-invariant vectorized kernel. Block = 64 threads =
// 2 warps, one block per expert (512 blocks): warp `ks` (0 or 1) owns the expert's K half, each lane walks uint4 chunks
// (8 halves) c = lane + ks * 32, c += 64 over the 384 chunks, so the whole 6 KiB gate row is read as 16-byte loads and
// split in two fixed halves whose partial sums are added once as part[r][0] + part[r][1]. Every row's accumulator has its
// own ascending fmaf chain with a fixed xor butterfly, independent of how many rows run, so m = 1 and m = 8 (and every
// window between, and a serial step vs a drafted verify) give the identical bits. 512 blocks of 64 threads balance the
// 48-SM GB10 (10-11 blocks/SM) where 128 blocks x 256 threads left an 11% tail. The expert's gate row is prefetched into L2
// before pdl_wait() (weight, allowed before the predecessor completes); pdl_wait() always precedes the first read of x.
__device__ __forceinline__ void hy4_half8_to_f32(const uint4& u, float (&f)[8]) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    const float2 c = __half22float2(*reinterpret_cast<const half2*>(&u.z));
    const float2 d = __half22float2(*reinterpret_cast<const half2*>(&u.w));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

template <int MR>
__global__ void __launch_bounds__(64) hy4_router_logits_fast_kernel(const __half* __restrict__ x,
                                                                    const half* __restrict__ gate,
                                                                    half* __restrict__ logits,
                                                                    int rows) {
    constexpr int K = 3072;
    constexpr int CHUNKS = K / 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ks = warp;                           // exact 2-warp K split: ks 0 -> lane, 64, ...; ks 1 -> lane + 32, ...
    const int e = blockIdx.x;
    if (e < 512 && warp == 0)                      // the expert's 6 KiB gate row is a weight: prefetch into L2 before the wait
        for (int off = lane * 128; off < K * 2; off += 32 * 128)
            prefetch_l2(reinterpret_cast<const char*>(gate + (size_t)e * K) + off);
    pdl_wait();                                    // x is the predecessor's output: always waited before any read of x
    if (e >= 512) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(gate + (size_t)e * K);
    const uint4* xrow = reinterpret_cast<const uint4*>(x);
    int xoff[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) xoff[r] = (r < rows ? r : 0) * CHUNKS;
    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
    int c0 = lane + ks * 32;
    if (c0 < CHUNKS) {
        // Two-deep rolling prefetch: the next chunk's weight and x words are issued before the current chunk is consumed.
        // Every lane still accumulates its c = c0, c0 + 64, ... chunk in ascending order with the same fmaf chain.
        uint4 w_cur = __ldg(wrow + c0);
        uint4 x_cur[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r)
            if (r < rows) x_cur[r] = __ldg(xrow + (size_t)xoff[r] + c0);
        for (int c = c0; c < CHUNKS; c += 64) {
            const int cn = c + 64;
            uint4 w_nxt;
            uint4 x_nxt[MR];
            if (cn < CHUNKS) {
                w_nxt = __ldg(wrow + cn);
#pragma unroll
                for (int r = 0; r < MR; ++r)
                    if (r < rows) x_nxt[r] = __ldg(xrow + (size_t)xoff[r] + cn);
            }
            float wf[8];
            hy4_half8_to_f32(w_cur, wf);
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < rows) {
                    float xf[8];
                    hy4_half8_to_f32(x_cur[r], xf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
                }
            }
            if (cn < CHUNKS) {
                w_cur = w_nxt;
#pragma unroll
                for (int r = 0; r < MR; ++r)
                    if (r < rows) x_cur[r] = x_nxt[r];
            }
        }
    }
    pdl_trigger();                                 // x is read: the successor (the selection) may launch
    __shared__ float part[MR][2];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        float v = acc[r];
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
        if (lane == 0) part[r][ks] = v;
    }
    __syncthreads();
    if (ks == 0 && lane == 0) {
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < rows) {
                const float v = part[r][0] + part[r][1];
                logits[(size_t)r * 512 + e] = __float2half_rn(v);
            }
        }
    }
}

// ---- tensor-core router GEMM (large prefill batches) ----
// logits [rows, E] fp16 = x [rows, K] fp16 . gate [E, K]^T fp16, tiled BM = 64, BN = 64, BK = 32 with 256 threads
// (8 warps). Each warp owns one m16 tile (warp >> 1) and 32 columns (warp & 1), as four m16n8 MMAs per k16 step.
// Static smem: double-buffered sA [2][64][32] + sB [2][64][32] fp16 = 16 KiB, filled with cp.async.cg.
// Row-invariant: every output depends only on its row of x and the gate row, and its K sum runs in tile order
// 0..K/32 with two m16n8k16 MMA steps per tile, independent of rows, row order or grid shape. The arithmetic is
// a tensor-core K chain (different bits from the scalar GEMV chain), so the launcher gates it to prefill chunks
// (rows >= 9) only; decode, verify (rows <= 8) and the narrow DSA indexer GEMVs stay on the scalar chain.
constexpr int RTC_BM = 64;
constexpr int RTC_BN = 64;
constexpr int RTC_BK = 32;

__device__ __forceinline__ unsigned rtc_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void rtc_cp16(unsigned dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void rtc_stage_tile(half (*sA)[RTC_BK], half (*sB)[RTC_BK], const half* x, const half* gate,
                                               int arow, int acol, int brow, int bcol, size_t a_off, size_t b_off,
                                               int a_ok, int b_ok, int k0) {
    rtc_cp16(rtc_smem_u32(&sA[arow][acol]), x + a_off + k0, a_ok ? 16 : 0);
    rtc_cp16(rtc_smem_u32(&sB[brow][bcol]), gate + b_off + k0, b_ok ? 16 : 0);
}

__global__ void __launch_bounds__(256) router_logits_tc_kernel(const void* __restrict__ x_in, const half* __restrict__ gate,
                                                               half* __restrict__ logits, int rows, int K, int E) {
    __shared__ __align__(16) half sA[2][RTC_BM][RTC_BK];
    __shared__ __align__(16) half sB[2][RTC_BN][RTC_BK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * RTC_BM;
    const int n0 = blockIdx.x * RTC_BN;
    if (m0 >= rows || n0 >= E) return;
    const half* x = static_cast<const half*>(x_in);
    const int nk = K / RTC_BK;
    // One 16-byte chunk (8 halves) of A and of B per thread per stage: 64 rows x 4 chunks = 256.
    const int arow = tid >> 2, acol = (tid & 3) * 8;
    const int brow = tid >> 2, bcol = (tid & 3) * 8;
    const int a_ok = (m0 + arow) < rows;
    const int b_ok = (n0 + brow) < E;
    const size_t a_off = (size_t)(a_ok ? m0 + arow : 0) * K + acol;
    const size_t b_off = (size_t)(b_ok ? n0 + brow : 0) * K + bcol;

    rtc_stage_tile(sA[0], sB[0], x, gate, arow, acol, brow, bcol, a_off, b_off, a_ok, b_ok, 0);
    asm volatile("cp.async.commit_group;\n");

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    for (int kt = 0; kt < nk; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < nk) {
            rtc_stage_tile(sA[cur ^ 1], sB[cur ^ 1], x, gate, arow, acol, brow, bcol, a_off, b_off, a_ok, b_ok,
                           (kt + 1) * RTC_BK);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ks = kk * 16;
            uint32_t a[4];
            const unsigned a_addr = rtc_smem_u32(&sA[cur][warp_m * 16 + (lane & 15)][ks + ((lane >> 4) & 1) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(a_addr));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b[2];
                const unsigned b_addr =
                    rtc_smem_u32(&sB[cur][warp_n * 32 + nt * 8 + (lane & 7)][ks + (((lane >> 3) & 1) * 8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(b_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            }
        }
        __syncthreads();
    }

    // Epilogue: m16n8 accumulators -> fp16 logits [rows, E] (one rounding per element).
    const int lr0 = m0 + warp_m * 16 + (lane >> 2);
    const int lr1 = lr0 + 8;
    const int lc = n0 + warp_n * 32 + (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = lc + nt * 8;
        if (lr0 < rows)
            *reinterpret_cast<half2*>(&logits[(size_t)lr0 * E + col]) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
        if (lr1 < rows)
            *reinterpret_cast<half2*>(&logits[(size_t)lr1 * E + col]) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
}

constexpr int kMaxExperts = 512;
constexpr int kMaxPerLane = kMaxExperts / 32;
constexpr int kMaxTopK = 16;

// Order-preserving map of a float key to uint32 (larger float, larger code); NaN gets the smallest code.
__device__ __forceinline__ uint32_t key_code(float k) {
    if (k != k) return 0u;
    const uint32_t u = __float_as_uint(k);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One warp per row.
__global__ void __launch_bounds__(32)
    router_select_kernel(const half* __restrict__ logits, const float* __restrict__ sig, const float* __restrict__ bias,
                         int* __restrict__ pick, half* __restrict__ wts, float scale, int E, int K) {
    pdl_wait();                                  // the logits are the predecessor's
    const int row = blockIdx.x, lane = threadIdx.x;
    const half* lg = logits + (size_t)row * E;
    // candidate j of this lane is expert lane + 32 j; comp = key code in the high word, (~id) in the low word, so the largest
    // comp is the largest key and, among equal keys, the lowest id. 0 marks a taken or absent candidate.
    uint64_t comp[kMaxPerLane];
#pragma unroll
    for (int j = 0; j < kMaxPerLane; ++j) {
        const int id = lane + 32 * j;
        comp[j] = 0;
        if (id < E) {
            const float act = __ldg(sig + __half_as_ushort(lg[id]));
            const float key = act + __ldg(bias + id);
            comp[j] = ((uint64_t)key_code(key) << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)id);
        }
    }
    pdl_trigger();                               // the logits are read
    int my_id = -1;
    float my_act = 0.0f;
    for (int k = 0; k < K; ++k) {
        uint64_t best = 0;
#pragma unroll
        for (int j = 0; j < kMaxPerLane; ++j) best = comp[j] > best ? comp[j] : best;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const uint64_t o = ((uint64_t)__shfl_xor_sync(0xffffffffu, (uint32_t)(best >> 32), m) << 32) |
                               (uint64_t)__shfl_xor_sync(0xffffffffu, (uint32_t)best, m);
            best = o > best ? o : best;
        }
        const int id = (int)(0xFFFFFFFFu - (uint32_t)best);          // best is never 0 while K <= E
#pragma unroll
        for (int j = 0; j < kMaxPerLane; ++j)
            if (comp[j] == best) comp[j] = 0;
        if (lane == k) {
            my_id = id;
            my_act = __ldg(sig + __half_as_ushort(lg[id]));
        }
    }
    // The oracle's reduction: lanes >= K contribute 0, a shfl_down tree 16 -> 1 (an out-of-range source returns the lane's own
    // value, which only ever reaches lanes that lane 0 does not read), broadcast from lane 0.
    float s = lane < K ? my_act : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    s = __shfl_sync(0xffffffffu, s, 0);
    s = s + 1e-20f;
    if (lane < K) {
        pick[(size_t)row * K + lane] = my_id;
        wts[(size_t)row * K + lane] = __float2half_rn(__fdiv_rn(__fmul_rn(my_act, scale), s));
    }
}

// Hy4 fused selection for decode: the exact arithmetic of `hy4_route_select_fast_kernel` (hy4_decode_fast.cu) over the fp16
// logits [rows, 512] plus the fp32->fp16 weight conversion of `wts_f32_f16_kernel` (moe_prefill.cu), in ONE launch. 256
// threads fill the 512 sigmoid/choice entries two each (the same `1.0f / (1.0f + expf(-l))` and `sg + bias[e]` per expert,
// so every value is the same bits), then warp 0 reproduces the fast selector's scan (lane t visits e = tid + 32 t in
// ascending order; strict `>` keeps the lower expert id on ties), shfl_down tree 16 -> 1, `s_choice[best] = -1e30f` reuse
// rule, and the same `inv = 1/(sum + 1e-20f)`, `(sig * inv) * scale` and `__float2half_rn` weight. It is only valid for the
// ungrouped geometry (topk_group == n_group) the fast selector skips, E == 512 and topk <= 16; the launcher checks that.
__global__ void __launch_bounds__(256)
    hy4_router_select_fused_kernel(const half* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ pick,
                                   float* __restrict__ wts, half* __restrict__ wts16, float scale, int rows, int topk) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float s_sig[512];
    __shared__ float s_choice[512];
    __shared__ float s_lv[8][32];
    __shared__ int s_li[8][32];
    for (int e = tid; e < 512; e += 256) {
        const float l = __half2float(logits[(size_t)r * 512 + e]);
        const float sg = 1.0f / (1.0f + expf(-l));
        s_sig[e] = sg;
        s_choice[e] = sg + bias[e];
    }
    __syncthreads();
    // All 256 threads scan the 512 candidates two each: thread (warp w, lane l) scans t = 2w and t = 2w + 1 for
    // expert e = l + 32 t in ascending t. Warp 0 then merges the 8 two-t segments per lane in ascending t order and
    // runs the identical shfl_down tree as the one-warp selector, so the strict-`>` tie handling (lower t within a
    // lane), the sentinel -1e30f and the slot-order weight sum are bit-identical.
    int* prow = pick + (size_t)r * topk;
    const int w = tid >> 5;
    const int lane = tid & 31;
    for (int k = 0; k < topk; k++) {
        float lbv = -1e30f;
        int lbi = -1;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = 2 * w + q;
            const int e = lane + 32 * t;
            const float v = s_choice[e];
            if (lbi < 0 || v > lbv) {
                lbi = e;
                lbv = v;
            }
        }
        s_lv[w][lane] = lbv;
        s_li[w][lane] = lbi;
        __syncthreads();
        if (w == 0) {
            lbv = s_lv[0][lane];
            lbi = s_li[0][lane];
#pragma unroll
            for (int ww = 1; ww < 8; ++ww) {
                const float ov = s_lv[ww][lane];
                const int oi = s_li[ww][lane];
                if (oi >= 0 && (lbi < 0 || ov > lbv)) {
                    lbv = ov;
                    lbi = oi;
                }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, lbv, d);
                const int oi = __shfl_down_sync(0xffffffffu, lbi, d);
                if (oi >= 0 && (lbi < 0 || ov > lbv)) {
                    lbv = ov;
                    lbi = oi;
                }
            }
            if (lane == 0) {
                prow[k] = lbi;
                if (lbi >= 0) s_choice[lbi] = -1e30f;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; k++) {
            const int e = prow[k];
            if (e >= 0) sum += s_sig[e];
        }
        const float inv = 1.0f / (sum + 1e-20f);
        for (int k = 0; k < topk; k++) {
            const int e = prow[k];
            float wgt = 0.0f;
            if (e >= 0) wgt = (s_sig[e] * inv) * scale;
            wts[(size_t)r * topk + k] = wgt;
            if (wts16) wts16[(size_t)r * topk + k] = __float2half_rn(wgt);
        }
    }
}

bool dtype_ok(int d) { return d >= 0 && d <= 2; }

template <int RB, int WARPS, int UN, int DT>
int launch_logits(const void* x, const half* gate, half* logits, int rows, int K, int E, cudaStream_t st) {
    const dim3 grid((unsigned)((E + WARPS - 1) / WARPS), (unsigned)((rows + RB - 1) / RB));
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), router_logits_kernel<RB, WARPS, UN, DT>, grid, dim3(WARPS * 32), 0, st, x, gate,
                               logits, rows, K, E);
}

template <int RB, int WARPS, int UN>
int launch_logits_dt(const void* x, int dt, const half* gate, half* logits, int rows, int K, int E, cudaStream_t st) {
    if (dt == F32) return launch_logits<RB, WARPS, UN, F32>(x, gate, logits, rows, K, E, st);
    if (dt == BF16) return launch_logits<RB, WARPS, UN, BF16>(x, gate, logits, rows, K, E, st);
    return launch_logits<RB, WARPS, UN, F16>(x, gate, logits, rows, K, E, st);
}

template <int RB>
int launch_logits_shape(const void* x, int dt, const half* gate, half* logits, int rows, int K, int E, int warps, int un, cudaStream_t st) {
    if (warps == 4 && un == 1) return launch_logits_dt<RB, 4, 1>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 1) return launch_logits_dt<RB, 8, 1>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 4 && un == 4) return launch_logits_dt<RB, 4, 4>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 4) return launch_logits_dt<RB, 8, 4>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 4 && un == 8) return launch_logits_dt<RB, 4, 8>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 8) return launch_logits_dt<RB, 8, 8>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 2 && un == 8) return launch_logits_dt<RB, 2, 8>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 2 && un == 4) return launch_logits_dt<RB, 2, 4>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 1 && un == 8) return launch_logits_dt<RB, 1, 8>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 1 && un == 16) return launch_logits_dt<RB, 1, 16>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 2 && un == 16) return launch_logits_dt<RB, 2, 16>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 4 && un == 16) return launch_logits_dt<RB, 4, 16>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 16) return launch_logits_dt<RB, 8, 16>(x, dt, gate, logits, rows, K, E, st);
    return (int)cudaErrorInvalidValue;
}

template <int RB, int EB, int WARPS, int UN>
int launch_eb_dt(const void* x, int dt, const half* gate, half* logits, int rows, int K, int E, cudaStream_t st) {
    const dim3 grid((unsigned)((E + WARPS * EB - 1) / (WARPS * EB)), (unsigned)((rows + RB - 1) / RB));
    if (dt == F32) router_logits_eb_kernel<RB, EB, WARPS, UN, F32><<<grid, WARPS * 32, 0, st>>>(x, gate, logits, rows, K, E);
    else if (dt == BF16) router_logits_eb_kernel<RB, EB, WARPS, UN, BF16><<<grid, WARPS * 32, 0, st>>>(x, gate, logits, rows, K, E);
    else router_logits_eb_kernel<RB, EB, WARPS, UN, F16><<<grid, WARPS * 32, 0, st>>>(x, gate, logits, rows, K, E);
    return GB_CHECK_LAUNCH();
}

template <int RB, int EB>
int launch_eb_shape(const void* x, int dt, const half* gate, half* logits, int rows, int K, int E, int warps, int un, cudaStream_t st) {
    if (warps == 4 && un == 1) return launch_eb_dt<RB, EB, 4, 1>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 1) return launch_eb_dt<RB, EB, 8, 1>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 4 && un == 2) return launch_eb_dt<RB, EB, 4, 2>(x, dt, gate, logits, rows, K, E, st);
    if (warps == 8 && un == 2) return launch_eb_dt<RB, EB, 8, 2>(x, dt, gate, logits, rows, K, E, st);
    return (int)cudaErrorInvalidValue;
}

template <int MR>
static int launch_hy4_router_logits_fast(const __half* x, const half* gate, half* logits, int rows, cudaStream_t st) {
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kExl3 | gbp_pdl::kMoe), hy4_router_logits_fast_kernel<MR>, dim3(512), dim3(64), 0, st,
                               x, gate, logits, rows);
}

}  // namespace

GB_EXPORT int gb_moe_router_logits_ex(const void* x, int x_dtype, const void* gate, void* logits, int rows, int K, int E, int rb,
                                      int warps, int un, void* stream);

// The prefill tiling (router_logits_eb_kernel) with the blocking spelled out: rb rows a warp (2, 4, 8), eb experts a warp (4, 8), warps a
// block (4, 8), loads in flight a lane (1, 2). eb == 1 is router_logits_kernel's blocking (gb_moe_router_logits_ex). Every shape gives the
// same bits (the tests compare them with the host mirror).
GB_EXPORT int gb_moe_router_logits_ex2(const void* x, int x_dtype, const void* gate, void* logits, int rows, int K, int E, int rb, int eb,
                                       int warps, int un, void* stream) {
    if (rows < 1 || K < 2 || (K & 1) || E < 1 || !dtype_ok(x_dtype) || !x || !gate || !logits) return (int)cudaErrorInvalidValue;
    if (eb == 1) return gb_moe_router_logits_ex(x, x_dtype, gate, logits, rows, K, E, rb, warps, un, stream);
    cudaStream_t st = gb_stream(stream);
    const half* g = static_cast<const half*>(gate);
    half* l = static_cast<half*>(logits);
    if (rb == 2 && eb == 4) return launch_eb_shape<2, 4>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 2 && eb == 8) return launch_eb_shape<2, 8>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 4 && eb == 4) return launch_eb_shape<4, 4>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 4 && eb == 8) return launch_eb_shape<4, 8>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 8 && eb == 4) return launch_eb_shape<8, 4>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 8 && eb == 8) return launch_eb_shape<8, 8>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    return (int)cudaErrorInvalidValue;
}

// The same with the blocking spelled out: rb rows a warp (1, 2, 4), warps a block (2, 4, 8), loads in flight a lane (1, 4, 8). Every
// shape gives the same bits (a test compares them); the default below is the one measured fastest.
GB_EXPORT int gb_moe_router_logits_ex(const void* x, int x_dtype, const void* gate, void* logits, int rows, int K, int E, int rb,
                                      int warps, int un, void* stream) {
    if (rows < 1 || K < 2 || (K & 1) || E < 1 || !dtype_ok(x_dtype) || !x || !gate || !logits) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const half* g = static_cast<const half*>(gate);
    half* l = static_cast<half*>(logits);
    if (rb == 1) return launch_logits_shape<1>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 2) return launch_logits_shape<2>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    if (rb == 4) return launch_logits_shape<4>(x, x_dtype, g, l, rows, K, E, warps, un, st);
    return (int)cudaErrorInvalidValue;
}

// logits [rows, E] fp16 from x [rows, K] (dtype x_dtype) and the fp16 gate [E, K]. K even. The blocking changes the speed, never the bits.
GB_EXPORT int gb_moe_router_logits(const void* x, int x_dtype, const void* gate, void* logits, int rows, int K, int E,
                                   void* stream) {
    // All fp16 prefill chunks (rows >= 9, including chunk tails like 225 as well as 1024/2273/4096) take the
    // row-invariant tensor-core GEMM (`router_logits_tc_kernel`) so every chunk of the same prompt uses the same
    // arithmetic and the same logits bits whatever the chunking. Decode and speculative verify windows (rows <= 8),
    // non-fp16 inputs, shapes outside the 64x64x32 tiles and the DSA indexer's narrow GEMVs (E < 256) keep the scalar
    // GEMV chain bit for bit. The tc kernel is safe for any rows: rows past `rows` are zero-filled by cp.async
    // (a_ok -> src-size 0, a_off clamps to row 0) and the epilogue stores only lr0/lr1 < rows.
    if (rows >= 9 && x_dtype == F16 && K == 3072 && E == 512 && x && gate && logits) {
        const dim3 grid((unsigned)(E / RTC_BN), (unsigned)((rows + RTC_BM - 1) / RTC_BM));
        router_logits_tc_kernel<<<grid, 256, 0, gb_stream(stream)>>>(x, static_cast<const half*>(gate), static_cast<half*>(logits),
                                                                     rows, K, E);
        return GB_CHECK_LAUNCH();
    }
    // Prefill chunks (32 rows and more: the router and the DSA indexer's fp16 GEMVs of a prompt chunk) take the prefill tiling, four rows and
    // four experts a warp, four warps a block, one load in flight (router_logits_eb_kernel; the same chain per (row, expert), the tests compare
    // the bits with the host mirror): GLM 4096 x 288 at 2,048 / 4,096 rows 767 / 1,569 us, against 1,859 / 4,488 us one expert a warp
    // (bench_router_big, N3, L2 warm).
    if (rows >= 32) return gb_moe_router_logits_ex2(x, x_dtype, gate, logits, rows, K, E, 4, 4, 4, 1, stream);
    const int rb = rows >= 8 ? 2 : 1;
    // Decode and verify windows (under 32 rows) keep four loads in flight a lane: the gate of a layer is cold (a layer's 2.4 MB is read once a step,
    // in the middle of 3.7 GB of other weights), and one load in flight made every warp a chain of 64 round trips to DRAM (33 us for a read that
    // takes 10 at the bandwidth); the order of the fmaf chain does not change with the number of loads in flight (the shape sweep test compares bits)
    return gb_moe_router_logits_ex(x, x_dtype, gate, logits, rows, K, E, rb, 8, 4, stream);
}

// Top-K per row from fp16 logits: pick [rows, K] int32 expert ids in rank order, wts [rows, K] fp16. sig: the 65,536-entry fp32
// sigmoid table, bias: fp32 [E] selection bias (added to the activation for selection only). K <= 16, E <= 512, K <= E.
GB_EXPORT int gb_moe_router_select(const void* logits, const void* sig, const void* bias, void* pick, void* wts, float scale,
                                   int rows, int E, int K, void* stream) {
    if (rows < 1 || E < 1 || E > kMaxExperts || K < 1 || K > kMaxTopK || K > E || !logits || !sig || !bias || !pick || !wts)
        return (int)cudaErrorInvalidValue;
    return gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kMoe), router_select_kernel, dim3((unsigned)rows), dim3(32), 0, gb_stream(stream),
                               static_cast<const half*>(logits), static_cast<const float*>(sig), static_cast<const float*>(bias),
                               static_cast<int*>(pick), static_cast<half*>(wts), scale, E, K);
}

// Hy4 decode fast router logits (F16 x, K = 3072, E = 512, rows <= 8): vectorized row-invariant kernel
// `hy4_router_logits_fast_kernel` (2-warp K-split, 128 blocks on every row count).
GB_EXPORT int gb_hy4_router_logits_fast(const void* x, const void* gate, void* logits, int rows, void* stream) {
    if (rows < 1 || rows > 64 || !x || !gate || !logits) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const __half* xh = static_cast<const __half*>(x);
    const half* g = static_cast<const half*>(gate);
    half* l = static_cast<half*>(logits);
    for (int off = 0; off < rows; off += 8) {
        const int r = (rows - off < 8) ? (rows - off) : 8;
        const __half* xr = xh + (size_t)off * 3072;
        half* lr = l + (size_t)off * 512;
        int rc = 0;
        if (r == 1) rc = launch_hy4_router_logits_fast<1>(xr, g, lr, r, st);
        else if (r == 2) rc = launch_hy4_router_logits_fast<2>(xr, g, lr, r, st);
        else if (r <= 4) rc = launch_hy4_router_logits_fast<4>(xr, g, lr, r, st);
        else rc = launch_hy4_router_logits_fast<8>(xr, g, lr, r, st);
        if (rc != 0) return rc;
    }
    return 0;
}

// Hy4 decode fused selection (`hy4_route_select_fast_kernel` arithmetic + fp32/fp16 weights in one launch): ungrouped only
// (topk_group == n_group), E == 512, topk <= 16, fp16 logits, fp32 bias. `wts16` may be null.
GB_EXPORT int gb_hy4_router_select_fused(const void* logits, const void* bias, void* pick, void* wts, void* wts16, float scale,
                                         int rows, int n_group, int topk_group, int topk, void* stream) {
    if (rows < 1 || rows > 8192 || topk < 1 || topk > 16 || n_group < 1 || n_group != topk_group || !logits || !bias || !pick || !wts)
        return (int)cudaErrorInvalidValue;
    hy4_router_select_fused_kernel<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const half*>(logits), static_cast<const float*>(bias), static_cast<int*>(pick), static_cast<float*>(wts),
        static_cast<half*>(wts16), scale, rows, topk);
    return GB_CHECK_LAUNCH();
}
