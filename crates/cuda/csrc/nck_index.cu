// gb-nvcc: --fmad=false
// NemoChonk DSA lightning indexer: the FP8 key cache write, the FP8 query quantisation, the scores of every visible key, and the
// exact top-2048 selection. Geometry and the FP8 rule: nck_dsa.cuh. Host mirror: crates/cuda/src/nck_dsa.rs, bit for bit.
//
// Per row r at position pos (slot s), with k = indexer.wk(x), w = indexer.weights_proj(x), q = indexer.wq_b(LayerNorm_q(x)):
//   q norm LayerNorm_q(x) = bf16(((x - mean) * (1 / sqrt(var + eps))) * w + b) over D (3072 or 5632), fp32; a thread adds its 8 values left to
//          right, then the warp butterfly, then the D / 256 warp sums in order (the input of the wq_b linear)
//   key    y = bf16(((k - mean) * (1 / sqrt(var + eps))) * ln_w + ln_b)   LayerNorm over 128, fp32, sums below; then the FP8 rule
//          over the token's 128 values: 128 e4m3 codes + one f32 power-of-two scale ks at position pos of the indexer cache
//   query  per head h: q8_h = FP8 rule over its 128 values (scale qs_h); w'_h = (w_h * qs_h) * fl32(128^-1/2 * IH^-1/2)
//   score  for every key j in 0..pos, in the reference kernel's form (nck_dsa.cuh): d_h = four chained 32-wide FP8 mma.sync
//          k-steps from 0, run on tensor cores as the reference does; p01 = fma(relu(d_0), w'_0, relu(d_1) * w'_1), p23 likewise;
//          S = (p01 * ks_j) + (p23 * ks_j) (+ p45 * ks_j + p67 * ks_j with 8 heads), -0 read as +0
//   select the 2048 largest S; ties go to the LOWEST position; the positions are written ascending. A row with pos + 1 <= 2048
//          gets 0..pos without scoring.
// Sums of the LayerNorm: lane l of a warp owns values 4l..4l+3, t = ((v0 + v1) + v2) + v3, then the butterfly t += shfl_xor(t, m)
// for m = 16, 8, 4, 2, 1 (every lane ends with the same total).
//
// Selection is a pure function of the row's scores, so its algorithm is free; this one is a three-level radix select over the
// 32-bit order keys (11 + 11 + 10 bits) with integer histograms (shared and global atomic adds of counts: exact in any order),
// then an index-ordered emission: per 4,096-key tile the counts of keys above and equal to the threshold, an exclusive prefix
// over tiles, and a block scan inside the tile. Nothing depends on which other rows share a call.
//
// The arithmetic follows a reading of the model vendor's Apache-2.0 reference server (a specification only; no code is taken
// from it; its scoring kernel is external and the formula above is the documented lightning-indexer form). See
// THIRD_PARTY_NOTICES.md.

#include "nck_dsa.cuh"

namespace {

__device__ __forceinline__ float warp_sum(float t) {
#pragma unroll
    for (int m = 16; m; m >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, m));
    return t;
}
__device__ __forceinline__ float warp_max(float t) {
#pragma unroll
    for (int m = 16; m; m >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, m));
    return t;
}
__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float (&x)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
    x[0] = __low2float(a); x[1] = __high2float(a); x[2] = __low2float(b); x[3] = __high2float(b);
}
__device__ __forceinline__ uint32_t pack4(const float (&x)[4], float inv) {
    return nck_e4m3(x[0], inv) | (nck_e4m3(x[1], inv) << 8) | (nck_e4m3(x[2], inv) << 16) | (nck_e4m3(x[3], inv) << 24);
}

// ---- query input norm: LayerNorm over D with bias (q_input_norm), one block of D / 8 threads a row, 8 values a thread
template <int NW>
__device__ __forceinline__ float block_sum_warps(float t, float* red) {
    t = warp_sum(t);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = t;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) s = __fadd_rn(s, red[i]);
    return s;
}

template <int D>
__global__ __launch_bounds__(D / 8) void nck_q_norm_kernel(const __nv_bfloat16* __restrict__ x, int x_stride, const float* __restrict__ w,
                                                         const float* __restrict__ b, float eps, __nv_bfloat16* __restrict__ y,
                                                         int y_stride) {
    __shared__ float red[D / 256];
    const int r = blockIdx.x, t = threadIdx.x;
    float v[8];
    load4_bf16(x + (size_t)r * x_stride + 8 * t, *reinterpret_cast<float(*)[4]>(v));
    load4_bf16(x + (size_t)r * x_stride + 8 * t + 4, *reinterpret_cast<float(*)[4]>(v + 4));
    float s = v[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = __fadd_rn(s, v[i]);
    const float mean = __fdiv_rn(block_sum_warps<D / 256>(s, red), (float)D);
    float d[8], q = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] = __fsub_rn(v[i], mean);
        q = i ? __fadd_rn(q, __fmul_rn(d[i], d[i])) : __fmul_rn(d[0], d[0]);
    }
    const float var = __fdiv_rn(block_sum_warps<D / 256>(q, red), (float)D);
    const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = 8 * t + 2 * i;
        const __nv_bfloat162 p = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(__fmul_rn(d[2 * i], rstd), w[c]), b[c]),
                                                       __fadd_rn(__fmul_rn(__fmul_rn(d[2 * i + 1], rstd), w[c + 1]), b[c + 1]));
        o[i] = *reinterpret_cast<const uint32_t*>(&p);
    }
    *reinterpret_cast<uint4*>(y + (size_t)r * y_stride + 8 * t) = make_uint4(o[0], o[1], o[2], o[3]);
}

// ---- key write: one warp per row
__global__ __launch_bounds__(128) void nck_ik_write_kernel(const __nv_bfloat16* __restrict__ kw, int kw_stride,
                                                           const float* __restrict__ ln_w, const float* __restrict__ ln_b, float eps,
                                                           uint8_t* __restrict__ pages, const int* __restrict__ block_table,
                                                           int max_blocks, const int* __restrict__ row_slot,
                                                           const int* __restrict__ row_pos, int rows) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const int pos = row_pos[r], slot = row_slot[r];
    float x[4];
    load4_bf16(kw + (size_t)r * kw_stride + 4 * l, x);
    const float mean = __fdiv_rn(warp_sum(__fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3])), 128.0f);
    float d[4], sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        d[i] = __fsub_rn(x[i], mean);
        sq = i ? __fadd_rn(sq, __fmul_rn(d[i], d[i])) : __fmul_rn(d[0], d[0]);
    }
    const float var = __fdiv_rn(warp_sum(sq), 128.0f);
    const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    float y[4], am = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = __fadd_rn(__fmul_rn(__fmul_rn(d[i], rstd), ln_w[4 * l + i]), ln_b[4 * l + i]);
        y[i] = __bfloat162float(__float2bfloat16_rn(v));
        am = fmaxf(am, fabsf(y[i]));
    }
    const float s = nck_pow2_scale(warp_max(am));
    const uint32_t code = pack4(y, nck_inv_scale(s));
    const int blk = block_table[(size_t)slot * max_blocks + pos / NCK_PAGE], off = pos % NCK_PAGE;
    uint8_t* page = pages + (size_t)blk * NCK_IK_PAGE_BYTES;
    reinterpret_cast<uint32_t*>(page + (size_t)off * NCK_ID)[l] = code;
    if (l == 0) reinterpret_cast<float*>(page + NCK_PAGE * NCK_ID)[off] = s;
}

// ---- query quantisation: one warp per (row, head)
template <int IH>
__global__ __launch_bounds__(32 * IH) void nck_iq_quant_kernel(const __nv_bfloat16* __restrict__ q, int q_stride,
                                                           const __nv_bfloat16* __restrict__ w, int w_stride, float wscale,
                                                           uint8_t* __restrict__ q8, float* __restrict__ wq, int rows) {
    const int r = blockIdx.x, h = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (r >= rows) return;
    float x[4];
    load4_bf16(q + (size_t)r * q_stride + h * NCK_ID + 4 * l, x);
    const float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float s = nck_pow2_scale(warp_max(am));
    reinterpret_cast<uint32_t*>(q8 + ((size_t)r * IH + h) * NCK_ID)[l] = pack4(x, nck_inv_scale(s));
    if (l == 0) wq[(size_t)r * IH + h] = __fmul_rn(__fmul_rn(__bfloat162float(w[(size_t)r * w_stride + h]), s), wscale);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

// ---- scores: a block owns one page (256 keys, a thread a key) for a group of up to SG rows
constexpr int SG = 4;  // rows a block (not part of the arithmetic)
constexpr int HB1 = 2048;  // level-1 histogram: key bits 31..21
constexpr int HB2 = 2048;  // level 2: bits 20..10
constexpr int HB3 = 1024;  // level 3: bits 9..0
template <int IH>
constexpr int SCORE_SMEM = SG * IH * NCK_ID + NCK_PAGE * 128 + HB1 * 4 + NCK_PAGE * 4 + SG * IH * 4 + IH * NCK_PAGE * 4;

template <int IH>
__global__ __launch_bounds__(256) void nck_score_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                        const uint8_t* __restrict__ pages, const int* __restrict__ block_table,
                                                        int max_blocks, const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                        int rows, uint32_t* __restrict__ keys, int s_stride, uint32_t* __restrict__ hist1) {
    // dynamic shared memory (47 KB with 4 heads, 53 KB with 8, past the static limit): [SG][IH][128] query codes, [256][8] uint4 key tile,
    // [2048] histogram, [256] key scales, [SG][IH] head weights, [IH][256] head dots of the current row
    extern __shared__ __align__(16) uint8_t sm[];
    auto qraw = reinterpret_cast<uint8_t(*)[IH * NCK_ID]>(sm);
    auto tile = reinterpret_cast<uint4(*)[8]>(sm + SG * IH * NCK_ID);
    uint32_t* hist = reinterpret_cast<uint32_t*>(sm + SG * IH * NCK_ID + NCK_PAGE * 128);
    float* kscale = reinterpret_cast<float*>(sm + SG * IH * NCK_ID + NCK_PAGE * 128 + HB1 * 4);
    auto ws = reinterpret_cast<float(*)[IH]>(sm + SG * IH * NCK_ID + NCK_PAGE * 128 + HB1 * 4 + NCK_PAGE * 4);
    auto dots = reinterpret_cast<float(*)[NCK_PAGE]>(sm + SG * IH * NCK_ID + NCK_PAGE * 128 + HB1 * 4 + NCK_PAGE * 4 +
                                                     SG * IH * 4);
    const int t = threadIdx.x, page = blockIdx.x, r0 = blockIdx.y * SG;
    const int nr = min(SG, rows - r0);
    // the group's query codes (rows that skip this page are staged too: harmless)
    for (int i = t; i < nr * IH * NCK_ID / 4; i += 256) {
        const int rr = i / (IH * NCK_ID / 4), rem = i % (IH * NCK_ID / 4);
        reinterpret_cast<uint32_t*>(qraw[rr])[rem] = reinterpret_cast<const uint32_t*>(q8 + (size_t)(r0 + rr) * IH * NCK_ID)[rem];
    }
    if (t < nr * IH) ws[t / IH][t % IH] = wq[(size_t)(r0 + t / IH) * IH + t % IH];
    // tile: the page's keys, 16-byte chunk c of key k at [k][c ^ (k & 7)]
    int cur_slot = -1;
    for (int rr = 0; rr < nr; ++rr) {
        const int r = r0 + rr, pos = row_pos[r];
        if (!nck_row_sparse(pos) || page * NCK_PAGE > pos) continue;  // uniform over the block
        const int slot = row_slot[r];
        const int j = page * NCK_PAGE + t;
        if (slot != cur_slot) {
            if (cur_slot >= 0) __syncthreads();  // the previous slot's tile is no longer read
            cur_slot = slot;
            const uint8_t* pg = pages + (size_t)block_table[(size_t)slot * max_blocks + page] * NCK_IK_PAGE_BYTES;
            const uint4* src = reinterpret_cast<const uint4*>(pg);
#pragma unroll
            for (int it = 0; it < 8; ++it) {  // coalesced: chunk L = it * 256 + t of the page's 2,048
                const int L = it * 256 + t, k = L >> 3, c = L & 7;
                cp_async16(&tile[k][c ^ (k & 7)], src + L);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            kscale[t] = reinterpret_cast<const float*>(pg + NCK_PAGE * NCK_ID)[t];
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        for (int i = t; i < HB1; i += 256) hist[i] = 0;
        __syncthreads();  // also orders the query staging above and the tile before the first use
        // The head dots of every key of the page, on tensor cores: a warp owns 32 keys (four 8-key tiles); A holds the row's
        // heads in its rows 0..IH-1 (the rows after them zero), B a tile's keys, and the four 32-dim k-steps chain from 0 through C:
        // the reference's own instruction sequence, so its bits by construction (the rule: nck_dsa.cuh; held to the host by
        // `mma_step_matches_the_instruction`). Every thread takes part, whatever its own key's position.
        {
            const int warp = t >> 5, lane = t & 31, g = lane >> 2, tq = lane & 3;
            uint32_t a0[4], a2[4];
#pragma unroll
            for (int sp = 0; sp < 4; ++sp) {
                a0[sp] = g < IH ? *reinterpret_cast<const uint32_t*>(&qraw[rr][g * NCK_ID + sp * 32 + tq * 4]) : 0u;
                a2[sp] = g < IH ? *reinterpret_cast<const uint32_t*>(&qraw[rr][g * NCK_ID + sp * 32 + 16 + tq * 4]) : 0u;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int key = warp * 32 + nt * 8 + g;  // B column g
                const uint32_t* kw = reinterpret_cast<const uint32_t*>(tile[key]);
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int sp = 0; sp < 4; ++sp) {
                    const uint32_t b0 = kw[((2 * sp) ^ (key & 7)) * 4 + tq], b1 = kw[((2 * sp + 1) ^ (key & 7)) * 4 + tq];
                    nck_mma_e4m3(c, a0[sp], 0u, a2[sp], 0u, b0, b1);
                }
                if (g < IH) {  // D row g = head g, columns tq * 2 and tq * 2 + 1 of the tile
                    dots[g][warp * 32 + nt * 8 + tq * 2] = c[0];
                    dots[g][warp * 32 + nt * 8 + tq * 2 + 1] = c[1];
                }
            }
            __syncwarp();
        }
        const float ks = kscale[t];
        if (j <= pos) {
            float d[IH], hw[IH];
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                d[h] = dots[h][t];
                hw[h] = ws[rr][h];
            }
            const uint32_t key = nck_order_key(nck_score(d, hw, ks));
            keys[(size_t)r * s_stride + j] = key;
            atomicAdd(&hist[key >> 21], 1u);
        }
        __syncthreads();
        uint32_t* gh = hist1 + (size_t)r * HB1;
        for (int i = t; i < HB1; i += 256)
            if (hist[i]) atomicAdd(gh + i, hist[i]);
        __syncthreads();
    }
}

// ---- selection
constexpr int ST = 256;          // threads
constexpr int SPT = 16;          // keys a thread per tile
constexpr int TILE = ST * SPT;   // 4,096 keys a tile

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v, uint32_t* red) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    v = __reduce_add_sync(0xffffffffu, v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    uint32_t s = 0;
#pragma unroll
    for (int i = 0; i < ST / 32; ++i) s += red[i];
    return s;
}

// Exclusive scan of v over the block in thread order; returns this thread's prefix, *total = the sum.
__device__ __forceinline__ uint32_t block_excl_scan(uint32_t v, uint32_t* red, uint32_t* total) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += n;
    }
    __syncthreads();
    if (lane == 31) red[w] = x;
    __syncthreads();
    uint32_t before = 0, all = 0;
#pragma unroll
    for (int i = 0; i < ST / 32; ++i) {
        if (i < w) before += red[i];
        all += red[i];
    }
    *total = all;
    return before + x - v;
}

// The bin b of an NB-bin histogram (counts of keys under the current prefix) that holds the need-th largest key, and the count
// strictly above it. NB / ST bins a thread, highest bins in the highest thread.
template <int NB>
__device__ void find_bin(const uint32_t* __restrict__ h, uint32_t need, uint32_t* red, int* out_bin, uint32_t* out_above) {
    constexpr int BPT = NB / ST;
    const int t = threadIdx.x;
    uint32_t c[BPT], mine = 0;
#pragma unroll
    for (int i = 0; i < BPT; ++i) mine += (c[i] = h[t * BPT + i]);
    // suffix: sum of the bins of the threads above t = total - inclusive prefix
    uint32_t total;
    const uint32_t excl = block_excl_scan(mine, red, &total);
    uint32_t above = total - excl - mine;
#pragma unroll
    for (int i = BPT - 1; i >= 0; --i) {
        if (above < need && above + c[i] >= need) {
            *out_bin = t * BPT + i;
            *out_above = above;
        }
        above += c[i];
    }
    __syncthreads();
}

// ---- scores for many rows (prefill chunks, verify windows): the same instruction sequence as nck_score_kernel (four chained FP8
// mma.sync m16n8k32 k-steps a key and head from 0, then nck_score), so a key's score is bit-identical whichever kernel computed it
// (the dispatch is by row count only). A block owns MR rows and a chunk of `halves` 128-key halves of pages (at most one
// 4,096-key selection tile; fewer at shallow depth, so that the grid fills the GPU), which it walks in order: the (row, head) pairs are 16-row A tiles, two for every four heads (row 4m + i / 4, head 4u + i % 4 at A row i of tile (m, u)), a half's 128 keys
// sixteen 8-key B tiles (two a warp). The next half's key codes are read into registers while the current one is scored. The four
// head dots of a (row, key) sit in four lanes of the mma's C fragment; three shuffles give each lane the four of one (row, key), so
// the head combine and the key write need no shared-memory round trip. The level-1 counts (bits 31..21 of every scored key, what
// nck_hist_kernel<1> counts) are kept per row in shared memory over the chunk and added to the row's global histogram once. The
// row groups of a chunk are neighbouring blocks (blockIdx.x), so the chunk's key codes are read from DRAM about once and served
// to the other row groups from the L2.
// v[i] for a lane-dependent i, by selects (no local-memory array)
__device__ __forceinline__ float pick4(const float (&v)[4], int i) { return i == 0 ? v[0] : i == 1 ? v[1] : i == 2 ? v[2] : v[3]; }

// rows a block (not part of the arithmetic). Eight heads take two A tiles for every four rows: with eight rows the kernel needs 153
// registers a thread and one block fits an SM, with four rows two do
template <int IH>
constexpr int MR_ROWS = IH == 8 ? 4 : 8;
constexpr int MR_KEYS = 128;  // keys a half
constexpr int MR_KPAD = MR_KEYS + 8;  // a tile row's stride in words: the B-fragment loads hit 32 different banks
constexpr int MR_HALVES = TILE / MR_KEYS;  // the most halves a block walks (one selection tile: 16-bit counts suffice)
constexpr int MR_MIN_ROWS = 16;
// dynamic shared memory: [MR][IH * 128] query codes | [32][MR_KPAD] key codes | [MR][HB1 / 2] level-1 counts, two 16-bit counts a word
// (at most 4,096 keys a row a tile) | [128] key scales | [MR][IH] head weights | [MR] slots | [MR] positions
template <int IH, int MR = MR_ROWS<IH>>
constexpr int MR_SMEM = MR * IH * NCK_ID + (NCK_ID / 4) * MR_KPAD * 4 + MR * (HB1 / 2) * 4 + MR_KEYS * 4 + MR * IH * 4 + 2 * MR * 4;

template <int IH>
__global__ __launch_bounds__(256, 1) void nck_score_mr_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                           const uint8_t* __restrict__ pages, const int* __restrict__ block_table,
                                                           int max_blocks, const int* __restrict__ row_slot,
                                                           const int* __restrict__ row_pos, int rows, uint32_t* __restrict__ keys,
                                                           int s_stride, uint32_t* __restrict__ hist1, int chunk_halves) {
    static_assert(IH % 4 == 0, "an A tile holds four heads of four rows");
    constexpr int MR = MR_ROWS<IH>, MT = MR / 4;
    constexpr int HT = IH / 4;  // A tiles that hold the heads of the same four rows
    extern __shared__ __align__(16) uint8_t sm[];
    auto qraw = reinterpret_cast<uint8_t(*)[IH * NCK_ID]>(sm);
    auto kt = reinterpret_cast<uint32_t(*)[MR_KPAD]>(sm + MR * IH * NCK_ID);
    auto hist = reinterpret_cast<uint32_t(*)[HB1 / 2]>(sm + MR * IH * NCK_ID + (NCK_ID / 4) * MR_KPAD * 4);
    float* kscale = reinterpret_cast<float*>(sm + MR * IH * NCK_ID + (NCK_ID / 4) * MR_KPAD * 4 + MR * (HB1 / 2) * 4);
    auto ws = reinterpret_cast<float(*)[IH]>(kscale + MR_KEYS);
    int* rslot = reinterpret_cast<int*>(ws + MR);
    int* rpos = rslot + MR;
    const int t = threadIdx.x, r0 = blockIdx.x * MR;
    const int jt = blockIdx.y * chunk_halves * MR_KEYS;  // the chunk's first key
    const int nr = min(MR, rows - r0);
    if (t < MR) {
        const bool live = t < nr && nck_row_sparse(row_pos[r0 + t]) && jt <= row_pos[r0 + t];
        rslot[t] = live ? row_slot[r0 + t] : -1;
        rpos[t] = live ? row_pos[r0 + t] : -1;
    }
    for (int i = t; i < MR * IH * NCK_ID / 4; i += 256) {
        const int rr = i / (IH * NCK_ID / 4), rem = i % (IH * NCK_ID / 4);
        reinterpret_cast<uint32_t*>(qraw[rr])[rem] =
            rr < nr ? reinterpret_cast<const uint32_t*>(q8 + (size_t)(r0 + rr) * IH * NCK_ID)[rem] : 0u;
    }
    if (t < MR * IH) ws[t / IH][t % IH] = (t / IH) < nr ? wq[(size_t)(r0 + t / IH) * IH + t % IH] : 0.0f;
    for (int i = t; i < MR * (HB1 / 2); i += 256) hist[i / (HB1 / 2)][i % (HB1 / 2)] = 0u;
    __syncthreads();
    const int warp = t >> 5, lane = t & 31, g = lane >> 2, tq = lane & 3;
    const int head = g & 3;  // this lane's head in the C fragment; the (row, key) it combines is its `head`-th of four
    uint32_t af[MT][HT][4][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int u = 0; u < HT; ++u)
#pragma unroll
            for (int sp = 0; sp < 4; ++sp) {
                const uint8_t* lo = &qraw[4 * m + (g >> 2)][(4 * u + (g & 3)) * NCK_ID + sp * 32 + tq * 4];
                const uint8_t* hi = &qraw[4 * m + 2 + (g >> 2)][(4 * u + (g & 3)) * NCK_ID + sp * 32 + tq * 4];
                af[m][u][sp][0] = *reinterpret_cast<const uint32_t*>(lo);
                af[m][u][sp][1] = *reinterpret_cast<const uint32_t*>(hi);
                af[m][u][sp][2] = *reinterpret_cast<const uint32_t*>(lo + 16);
                af[m][u][sp][3] = *reinterpret_cast<const uint32_t*>(hi + 16);
            }
    // the half h of the tile: keys jt + h * 128 .., page (jt + h * 128) / 256 at offset k0
    auto half_page = [&](int slot, int h, int& k0) -> const uint8_t* {
        const int j0 = jt + h * MR_KEYS;
        k0 = j0 % NCK_PAGE;
        return pages + (size_t)block_table[(size_t)slot * max_blocks + j0 / NCK_PAGE] * NCK_IK_PAGE_BYTES;
    };
    uint32_t done = 0;  // rows handled (bit rr), uniform over the block
    for (;;) {
        // the next slot to serve: the first live row not done (rows of other slots are computed and not written)
        int cur = -1;
        for (int rr = 0; rr < MR; ++rr)
            if (!(done >> rr & 1) && rslot[rr] >= 0) {
                cur = rslot[rr];
                break;
            }
        if (cur < 0) break;
        int cur_last = -1;  // the slot's highest live position: its pages past it are not in the table
        for (int rr = 0; rr < MR; ++rr)
            if (rslot[rr] == cur) cur_last = max(cur_last, rpos[rr]);
        const int halves = min(chunk_halves, (cur_last - jt) / MR_KEYS + 1);
        uint4 nx[4];
        float nks = 0.0f;
        {
            int k0;
            const uint8_t* pg = half_page(cur, 0, k0);
#pragma unroll
            for (int it = 0; it < 4; ++it) {  // 1,024 16-byte pieces: key L & 127, piece L >> 7
                const int L = it * 256 + t;
                nx[it] = __ldg(reinterpret_cast<const uint4*>(pg + (size_t)(k0 + (L & (MR_KEYS - 1))) * NCK_ID) + (L >> 7));
            }
            if (t < MR_KEYS) nks = reinterpret_cast<const float*>(pg + NCK_PAGE * NCK_ID)[k0 + t];
        }
        for (int h = 0; h < halves; ++h) {
            __syncthreads();  // the previous half's codes are no longer read
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int L = it * 256 + t, kk = L & (MR_KEYS - 1), gp = L >> 7;
                kt[4 * gp][kk] = nx[it].x;
                kt[4 * gp + 1][kk] = nx[it].y;
                kt[4 * gp + 2][kk] = nx[it].z;
                kt[4 * gp + 3][kk] = nx[it].w;
            }
            if (t < MR_KEYS) kscale[t] = nks;
            __syncthreads();
            if (h + 1 < halves) {  // the next half, in flight while this one is scored
                int k0;
                const uint8_t* pg = half_page(cur, h + 1, k0);
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int L = it * 256 + t;
                    nx[it] = __ldg(reinterpret_cast<const uint4*>(pg + (size_t)(k0 + (L & (MR_KEYS - 1))) * NCK_ID) + (L >> 7));
                }
                if (t < MR_KEYS) nks = reinterpret_cast<const float*>(pg + NCK_PAGE * NCK_ID)[k0 + t];
            }
            const int j0 = jt + h * MR_KEYS;
#pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                const int nb = (warp * 2 + n2) * 8;  // the B tile's first key
                uint32_t bf[4][2];
#pragma unroll
                for (int sp = 0; sp < 4; ++sp) {
                    bf[sp][0] = kt[sp * 8 + tq][nb + g];
                    bf[sp][1] = kt[sp * 8 + 4 + tq][nb + g];
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    float d[IH];
#pragma unroll
                    for (int u = 0; u < HT; ++u) {
                        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int sp = 0; sp < 4; ++sp)
                            nck_mma_e4m3(c, af[m][u][sp][0], af[m][u][sp][1], af[m][u][sp][2], af[m][u][sp][3], bf[sp][0], bf[sp][1]);
                        // The lanes 16a + 4hh + tq (hh = 0..3) hold the tile's four heads' C entries c[q] of the same keys and rows: q =
                        // 2 * upper + column (A row g or g + 8, key column tq * 2 or tq * 2 + 1). The lane of head `head` combines entry
                        // q = head: in round s every lane sends its c[head ^ s] to the lane of head head ^ s (xor 4s), which so receives
                        // its own entry from head head ^ s. Every tile of the same rows gives a lane the same (row, key).
                        float got[4];
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float v = pick4(c, head ^ s);
                            got[s] = s ? __shfl_xor_sync(0xffffffffu, v, 4 * s) : v;
                        }
                        // written out: as a loop over q the compiler emits 80 more instructions, and the 4-head scan of 128 rows took
                        // 10 to 19 % longer
                        d[4 * u] = pick4(got, head);
                        d[4 * u + 1] = pick4(got, head ^ 1);
                        d[4 * u + 2] = pick4(got, head ^ 2);
                        d[4 * u + 3] = pick4(got, head ^ 3);
                    }
                    const int rr = 4 * m + 2 * (head >> 1) + (g >> 2), kc = nb + tq * 2 + (head & 1), j = j0 + kc;
                    if (rslot[rr] == cur && !(done >> rr & 1) && j <= rpos[rr]) {
                        float w[IH];
#pragma unroll
                        for (int q = 0; q < IH; ++q) w[q] = ws[rr][q];
                        const uint32_t key = nck_order_key(nck_score(d, w, kscale[kc]));
                        keys[(size_t)(r0 + rr) * s_stride + j] = key;
                        atomicAdd(&hist[rr][key >> 22], 1u << ((key >> 17) & 16u));
                    }
                }
            }
        }
        for (int rr = 0; rr < MR; ++rr)
            if (rslot[rr] == cur) done |= 1u << rr;
    }
    __syncthreads();
    for (int i = t; i < MR * HB1; i += 256) {
        const int rr = i / HB1, b = i % HB1;
        const uint32_t n = (hist[rr][b >> 1] >> ((b & 1) * 16)) & 0xffffu;
        if (n) atomicAdd(hist1 + (size_t)(r0 + rr) * HB1 + b, n);
    }
}

struct Thresh {
    uint32_t prefix;  // the fixed high bits so far
    uint32_t need;    // keys still to take at and below the prefix
};

// Levels: 1 -> bits 31..21 from hist1; 2 -> 20..10 from hist2; 3 -> 9..0 from hist3. Returns the threshold after `levels`.
__device__ Thresh resolve(const uint32_t* h1, const uint32_t* h2, const uint32_t* h3, int levels, uint32_t* red) {
    __shared__ int bin;
    __shared__ uint32_t above;
    Thresh th{0, NCK_TOPK};
    find_bin<HB1>(h1, th.need, red, &bin, &above);
    th.prefix = (uint32_t)bin;
    th.need -= above;
    if (levels < 2) return th;
    find_bin<HB2>(h2, th.need, red, &bin, &above);
    th.prefix = (th.prefix << 11) | (uint32_t)bin;
    th.need -= above;
    if (levels < 3) return th;
    find_bin<HB3>(h3, th.need, red, &bin, &above);
    th.prefix = (th.prefix << 10) | (uint32_t)bin;
    th.need -= above;
    return th;
}

// Levels 2 and 3: the histogram of the next bits among the keys under the prefix.
template <int LEVEL>
__global__ __launch_bounds__(ST) void nck_hist_kernel(const uint32_t* __restrict__ keys, int s_stride, const int* __restrict__ row_pos,
                                                      uint32_t* __restrict__ hist1, uint32_t* __restrict__ hist2,
                                                      uint32_t* __restrict__ hist3, const uint32_t* __restrict__ fallback) {
    __shared__ uint32_t red[ST / 32];
    __shared__ uint32_t hist[HB2];
    const int r = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const int pos = row_pos[r];
    if (!nck_row_sparse(pos)) return;
    if (LEVEL > 1 && !fallback[r]) return;  // levels 2 and 3 only for rows whose candidates did not fit (heavy ties)
    const int n = pos + 1;
    if (tile * TILE >= n) return;
    const uint32_t* h1 = hist1 + (size_t)r * HB1;
    const uint32_t* h2 = hist2 + (size_t)r * HB2;
    // levels 2 and 3 count the keys under the prefix (both score kernels count level 1 themselves; LEVEL 1 is not launched)
    Thresh th{0u, 0u};
    if (LEVEL > 1) th = resolve(h1, h2, nullptr, LEVEL - 1, red);
    constexpr int NB = LEVEL == 1 ? HB1 : LEVEL == 2 ? HB2 : HB3;
    constexpr int SHIFT = LEVEL == 1 ? 32 : LEVEL == 2 ? 21 : 10;
    constexpr int SUB = LEVEL == 1 ? 21 : LEVEL == 2 ? 10 : 0;
    for (int i = t; i < NB; i += ST) hist[i] = 0;
    __syncthreads();
    const uint32_t* row = keys + (size_t)r * s_stride;
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + e * ST + t;
        if (j < n) {
            const uint32_t k = row[j];
            if (LEVEL == 1 || (k >> (SHIFT & 31)) == th.prefix) atomicAdd(&hist[(k >> SUB) & (NB - 1)], 1u);
        }
    }
    __syncthreads();
    uint32_t* gh = LEVEL == 1 ? hist1 + (size_t)r * HB1 : LEVEL == 2 ? hist2 + (size_t)r * HB2 : hist3 + (size_t)r * HB3;
    for (int i = t; i < NB; i += ST)
        if (hist[i]) atomicAdd(gh + i, hist[i]);
}

// Per tile: keys above the threshold key (low 16 bits) and equal to it (high 16 bits).
__global__ __launch_bounds__(ST) void nck_tile_count_kernel(const uint32_t* __restrict__ keys, int s_stride, const int* __restrict__ row_pos,
                                                            const uint32_t* __restrict__ hist1, const uint32_t* __restrict__ hist2,
                                                            const uint32_t* __restrict__ hist3, uint32_t* __restrict__ tile_cnt,
                                                            int tiles_stride, const uint32_t* __restrict__ fallback) {
    __shared__ uint32_t red[ST / 32];
    const int r = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const int pos = row_pos[r];
    if (!nck_row_sparse(pos)) return;
    if (!fallback[r]) return;  // the row's selection is finished from its compacted candidates
    const int n = pos + 1;
    if (tile * TILE >= n) return;
    const Thresh th = resolve(hist1 + (size_t)r * HB1, hist2 + (size_t)r * HB2, hist3 + (size_t)r * HB3, 3, red);
    const uint32_t* row = keys + (size_t)r * s_stride;
    uint32_t c = 0;
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + t * SPT + e;
        if (j < n) {
            const uint32_t k = row[j];
            c += (k > th.prefix) ? 1u : (k == th.prefix ? 0x10000u : 0u);
        }
    }
    const uint32_t s = block_sum_u32(c, red);
    if (t == 0) tile_cnt[(size_t)r * tiles_stride + tile] = s;
}

// Emission in position order; also writes dense rows (pos + 1 <= 2048) as 0..pos from their tile 0.
__global__ __launch_bounds__(ST) void nck_emit_kernel(const uint32_t* __restrict__ keys, int s_stride, const int* __restrict__ row_pos,
                                                      const uint32_t* __restrict__ hist1, const uint32_t* __restrict__ hist2,
                                                      const uint32_t* __restrict__ hist3, const uint32_t* __restrict__ tile_cnt,
                                                      int tiles_stride, int* __restrict__ out, int* __restrict__ count,
                                                      const uint32_t* __restrict__ fallback) {
    __shared__ uint32_t red[ST / 32];
    const int r = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const int pos = row_pos[r];
    int* orow = out + (size_t)r * NCK_TOPK;
    if (!nck_row_sparse(pos)) {
        if (tile == 0) {
            for (int i = t; i < NCK_TOPK; i += ST) orow[i] = i <= pos ? i : -1;
            if (t == 0) count[r] = pos + 1;
        }
        return;
    }
    const int n = pos + 1;
    if (tile * TILE >= n || !fallback[r]) return;
    const Thresh th = resolve(hist1 + (size_t)r * HB1, hist2 + (size_t)r * HB2, hist3 + (size_t)r * HB3, 3, red);
    // keys above and equal to the threshold in the tiles before this one (integer sums: exact in any order); a tile's count packs
    // both parts in 16 bits each (at most 4,096), the running totals are kept apart
    uint32_t pgt = 0, peq = 0;
    for (int i = t; i < tile; i += ST) {
        const uint32_t v = tile_cnt[(size_t)r * tiles_stride + i];
        pgt += v & 0xffffu;
        peq += v >> 16;
    }
    pgt = block_sum_u32(pgt, red);
    peq = block_sum_u32(peq, red);
    const uint32_t* row = keys + (size_t)r * s_stride;
    uint32_t k[SPT], c = 0;
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + t * SPT + e;
        k[e] = j < n ? row[j] : 0u;
        if (j < n) c += (k[e] > th.prefix) ? 1u : (k[e] == th.prefix ? 0x10000u : 0u);
    }
    uint32_t total;
    const uint32_t excl = block_excl_scan(c, red, &total);
    uint32_t gt = pgt + (excl & 0xffffu), eq = peq + (excl >> 16);
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + t * SPT + e;
        if (j >= n) break;
        if (k[e] > th.prefix) {
            orow[gt + min(eq, th.need)] = j;
            ++gt;
        } else if (k[e] == th.prefix) {
            if (eq < th.need) orow[gt + eq] = j;
            ++eq;
        }
    }
    if (tile == 0 && t == 0) count[r] = NCK_TOPK;
}

}  // namespace

// The instruction the score's arithmetic follows, for the test that pins the host rule (`reference::mma_step`) to it: case i is
// one FP8 mma.sync m16n8k32, A = a[i] (16 x 32 codes, row major), B = bt[i] (8 x 32 codes, a column a row), C = c[i] (16 x 8 f32)
// -> d[i]. A warp a case.
__global__ __launch_bounds__(128) void nck_mma_probe_kernel(const uint8_t* __restrict__ a, const uint8_t* __restrict__ bt,
                                                             const float* __restrict__ c, float* __restrict__ d, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= n) return;
    const uint8_t* A = a + (size_t)w * 512;
    const uint8_t* B = bt + (size_t)w * 256;
    const float* C = c + (size_t)w * 128;
    const int g = lane >> 2, t = lane & 3;
    auto ld4 = [](const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
    const uint32_t a0 = ld4(A + g * 32 + t * 4), a1 = ld4(A + (g + 8) * 32 + t * 4);
    const uint32_t a2 = ld4(A + g * 32 + t * 4 + 16), a3 = ld4(A + (g + 8) * 32 + t * 4 + 16);
    const uint32_t b0 = ld4(B + g * 32 + t * 4), b1 = ld4(B + g * 32 + t * 4 + 16);
    float r0 = C[g * 8 + t * 2], r1 = C[g * 8 + t * 2 + 1], r2 = C[(g + 8) * 8 + t * 2], r3 = C[(g + 8) * 8 + t * 2 + 1];
    float r[4] = {r0, r1, r2, r3};
    nck_mma_e4m3(r, a0, a1, a2, a3, b0, b1);
    float* D = d + (size_t)w * 128;
    D[g * 8 + t * 2] = r[0]; D[g * 8 + t * 2 + 1] = r[1]; D[(g + 8) * 8 + t * 2] = r[2]; D[(g + 8) * 8 + t * 2 + 1] = r[3];
}

GB_EXPORT int gb_nck_mma_probe(const void* a, const void* bt, const float* c, float* d, int n, void* stream) {
    if (n <= 0) return 0;
    if (!nck_have_fp8_mma()) return (int)cudaErrorNotSupported;
    nck_mma_probe_kernel<<<(n + 3) / 4, 128, 0, gb_stream(stream)>>>((const uint8_t*)a, (const uint8_t*)bt, c, d, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nck_ik_write(const void* kw, int kw_stride, const float* ln_w, const float* ln_b, float eps, void* pages,
                              const int* block_table, int max_blocks, const int* row_slot, const int* row_pos, int rows, void* stream) {
    if (rows <= 0) return 0;
    if (kw_stride < NCK_ID || kw_stride % 4) return (int)cudaErrorInvalidValue;
    nck_ik_write_kernel<<<(rows + 3) / 4, 128, 0, gb_stream(stream)>>>((const __nv_bfloat16*)kw, kw_stride, ln_w, ln_b, eps,
                                                                       (uint8_t*)pages, block_table, max_blocks, row_slot, row_pos, rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nck_q_norm(int dim, const void* x, int x_stride, const float* w, const float* b, float eps, void* y, int y_stride, int rows,
                             void* stream) {
    if (rows <= 0) return 0;
    if (x_stride < dim || y_stride < dim || x_stride % 8 || y_stride % 8) return (int)cudaErrorInvalidValue;
    const __nv_bfloat16* in = (const __nv_bfloat16*)x;
    __nv_bfloat16* out = (__nv_bfloat16*)y;
    switch (dim) {
        case 3072: nck_q_norm_kernel<3072><<<rows, 3072 / 8, 0, gb_stream(stream)>>>(in, x_stride, w, b, eps, out, y_stride); break;
        case 5632: nck_q_norm_kernel<5632><<<rows, 5632 / 8, 0, gb_stream(stream)>>>(in, x_stride, w, b, eps, out, y_stride); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_nck_iq_quant(int heads, const void* q, int q_stride, const void* w, int w_stride, float wscale, void* q8, float* wq, int rows,
                              void* stream) {
    if (rows <= 0) return 0;
    if (q_stride < heads * NCK_ID || q_stride % 4 || w_stride < heads) return (int)cudaErrorInvalidValue;
    const __nv_bfloat16 *qq = (const __nv_bfloat16*)q, *ww = (const __nv_bfloat16*)w;
    uint8_t* o = (uint8_t*)q8;
    switch (heads) {
        case 4: nck_iq_quant_kernel<4><<<rows, 32 * 4, 0, gb_stream(stream)>>>(qq, q_stride, ww, w_stride, wscale, o, wq, rows); break;
        case 8: nck_iq_quant_kernel<8><<<rows, 32 * 8, 0, gb_stream(stream)>>>(qq, q_stride, ww, w_stride, wscale, o, wq, rows); break;
        default: return (int)cudaErrorInvalidValue;
    }
    return GB_CHECK_LAUNCH();
}

// Workspace per row: keys u32 [s_stride], hist1 [2048], hist2 [2048], hist3 [1024], tile counts [s_stride / 4096].
// ---- compacted selection (two full passes over the keys instead of five). After the level-1 histogram, the 2,048 selected keys
// all lie in the threshold bin b1 (bits 31..21) or above it. nck_compact_kernel copies, a tile at a time, each key in or above b1
// with its position into the tile's slab, in position order (a block scan); a tile with more than PTC such keys marks its row for
// the five-pass path (heavy ties: many keys in one bin). nck_finish_kernel (a block a row) then resolves bits 20..10 and 9..0 on
// the candidates and emits in position order with the five-pass emit's rule, so the set and the order are the same.
constexpr int PTC = 1024;  // candidates a tile's slab holds
constexpr int FIN_MAX_TILES = 1024;  // tiles a row the finish indexes (4M positions); past it, the five-pass path

__global__ __launch_bounds__(ST) void nck_compact_kernel(const uint32_t* __restrict__ keys, int s_stride, const int* __restrict__ row_pos,
                                                         const uint32_t* __restrict__ hist1, uint32_t* __restrict__ tile_cnt,
                                                         int tiles_stride, uint2* __restrict__ cand, uint32_t* __restrict__ fallback) {
    __shared__ uint32_t red[ST / 32];
    const int r = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const int pos = row_pos[r];
    if (!nck_row_sparse(pos)) return;
    const int n = pos + 1;
    if (tile * TILE >= n) return;
    const Thresh th = resolve(hist1 + (size_t)r * HB1, nullptr, nullptr, 1, red);
    const uint32_t* row = keys + (size_t)r * s_stride;
    uint32_t k[SPT], c = 0;
#pragma unroll
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + t * SPT + e;
        k[e] = j < n ? row[j] : 0u;
        if (j < n && (k[e] >> 21) >= th.prefix) ++c;
    }
    uint32_t total;
    uint32_t idx = block_excl_scan(c, red, &total);
    if (total > PTC || tiles_stride > FIN_MAX_TILES) {
        if (t == 0) fallback[r] = 1u;  // any tile overflowing sends the whole row down the five-pass path
        return;
    }
    uint2* slab = cand + ((size_t)r * tiles_stride + tile) * PTC;
#pragma unroll
    for (int e = 0; e < SPT; ++e) {
        const int j = tile * TILE + t * SPT + e;
        if (j < n && (k[e] >> 21) >= th.prefix) slab[idx++] = make_uint2(k[e], (uint32_t)j);
    }
    if (t == 0) tile_cnt[(size_t)r * tiles_stride + tile] = total;
}

__global__ __launch_bounds__(ST) void nck_finish_kernel(const int* __restrict__ row_pos, const uint32_t* __restrict__ hist1,
                                                        const uint32_t* __restrict__ tile_cnt, int tiles_stride,
                                                        const uint2* __restrict__ cand, const uint32_t* __restrict__ fallback,
                                                        int* __restrict__ out, int* __restrict__ count) {
    __shared__ uint32_t red[ST / 32];
    __shared__ uint32_t hist[HB2];
    __shared__ uint32_t off[FIN_MAX_TILES + 1];  // candidates before tile i (the slabs read as one list in position order)
    __shared__ int bin;
    __shared__ uint32_t above;
    const int r = blockIdx.x, t = threadIdx.x;
    const int pos = row_pos[r];
    if (!nck_row_sparse(pos) || fallback[r]) return;
    const int tiles = (pos + 1 + TILE - 1) / TILE;
    const Thresh th1 = resolve(hist1 + (size_t)r * HB1, nullptr, nullptr, 1, red);
    const uint2* slabs = cand + (size_t)r * tiles_stride * PTC;
    const uint32_t* cnt = tile_cnt + (size_t)r * tiles_stride;
    uint32_t run = 0;
    for (int b0 = 0; b0 < tiles; b0 += ST) {
        const uint32_t v = b0 + t < tiles ? cnt[b0 + t] : 0u;
        uint32_t total;
        const uint32_t ex = block_excl_scan(v, red, &total);
        if (b0 + t < tiles) off[b0 + t] = run + ex;
        run += total;
    }
    const uint32_t C = run;
    if (t == 0) off[tiles] = C;
    __syncthreads();
    // candidate i of the list: the tile by binary search on off, then its slab entry
    auto at = [&](uint32_t i, int& tl) -> uint2 {
        int lo = 0, hi = tiles - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (off[mid] <= i) lo = mid; else hi = mid - 1;
        }
        tl = lo;
        return slabs[(size_t)lo * PTC + (i - off[lo])];
    };
    // bits 20..10, then 9..0, among the candidates under the prefix (integer counts: any order)
    uint32_t prefix = th1.prefix, need = th1.need;
    for (int level = 0; level < 2; ++level) {
        const int nb = level == 0 ? HB2 : HB3, shift = level == 0 ? 21 : 10, sub = level == 0 ? 10 : 0;
        for (int i = t; i < HB2; i += ST) hist[i] = 0;
        __syncthreads();
        for (uint32_t i = t; i < C; i += ST) {
            int tl;
            const uint32_t k = at(i, tl).x;
            if ((k >> shift) == prefix) atomicAdd(&hist[(k >> sub) & (nb - 1)], 1u);
        }
        __syncthreads();
        if (level == 0) {
            find_bin<HB2>(hist, need, red, &bin, &above);
            prefix = (prefix << 11) | (uint32_t)bin;
        } else {
            find_bin<HB3>(hist, need, red, &bin, &above);
            prefix = (prefix << 10) | (uint32_t)bin;
        }
        need -= above;
        __syncthreads();
    }
    // emit in position order with the five-pass emit's rule (keys above the threshold, then the lowest-position `need` equal
    // ones); a thread owns a contiguous run of the list, the counts before it come from two block scans
    int* orow = out + (size_t)r * NCK_TOPK;
    const uint32_t per = (C + ST - 1) / ST, i0 = min(C, t * per), i1 = min(C, i0 + per);
    uint32_t cg = 0, ce = 0;
    for (uint32_t i = i0; i < i1; ++i) {
        int tl;
        const uint32_t k = at(i, tl).x;
        cg += k > prefix;
        ce += k == prefix;
    }
    uint32_t tot;
    uint32_t gt = block_excl_scan(cg, red, &tot);
    uint32_t eq = block_excl_scan(ce, red, &tot);
    for (uint32_t i = i0; i < i1; ++i) {
        int tl;
        const uint2 v = at(i, tl);
        if (v.x > prefix) {
            orow[gt + min(eq, need)] = (int)v.y;
            ++gt;
        } else if (v.x == prefix) {
            if (eq < need) orow[gt + eq] = (int)v.y;
            ++eq;
        }
    }
    if (t == 0) count[r] = NCK_TOPK;
}

GB_EXPORT size_t gb_nck_select_ws_bytes(int rows, int s_stride) {
    const size_t tiles = ((size_t)s_stride + TILE - 1) / TILE;
    // keys | hist1 | hist2 | hist3 | tile counts | fallback flag | candidate slabs (8 bytes a candidate)
    return (size_t)rows * (((size_t)s_stride + HB1 + HB2 + HB3 + tiles + 1) * 4 + tiles * PTC * 8) + 8;  // + 8: slab alignment
}

namespace {

template <int IH>
int index_heads(const void* q8, const float* wq, const void* pages, const int* block_table, int max_blocks, const int* row_slot,
                           const int* row_pos, int rows, int n_max, int s_stride, void* ws, int* out, int* count, void* stream) {
    if (rows <= 0) return 0;
    if (rows > NCK_MAX_ROWS || n_max <= 0 || s_stride < n_max || s_stride % TILE) return (int)cudaErrorInvalidValue;
    if (n_max > NCK_TOPK && !nck_have_fp8_mma()) return (int)cudaErrorNotSupported;  // the scan needs FP8 mma.sync
    cudaStream_t st = gb_stream(stream);
    const int tiles = s_stride / TILE;
    uint32_t* keys = (uint32_t*)ws;
    uint32_t* h1 = keys + (size_t)rows * s_stride;
    uint32_t* h2 = h1 + (size_t)rows * HB1;
    uint32_t* h3 = h2 + (size_t)rows * HB2;
    uint32_t* tc = h3 + (size_t)rows * HB3;
    uint32_t* fb = tc + (size_t)rows * tiles;
    uint2* cand = reinterpret_cast<uint2*>(((uintptr_t)(fb + rows) + 7) & ~(uintptr_t)7);
    // compaction pays from 16 rows a call (prefill); fewer rows (decode, verify windows) take the five-pass path, which the flag
    // word selects (any nonzero byte). Both give the same set and order.
    const bool compact = rows >= MR_MIN_ROWS;
    cudaError_t e = cudaMemsetAsync(h1, 0, (size_t)rows * (HB1 + HB2 + HB3 + tiles) * 4, st);
    if (e != cudaSuccess) return (int)e;
    e = cudaMemsetAsync(fb, compact ? 0 : 1, (size_t)rows * 4, st);
    if (e != cudaSuccess) return (int)e;
    const int pages_n = (n_max + NCK_PAGE - 1) / NCK_PAGE;
    const int tiles_n = (n_max + TILE - 1) / TILE;
    // the opt-in is per function and device: set it on every call (a per-process flag would miss a second device)
    e = cudaFuncSetAttribute(nck_score_kernel<IH>, cudaFuncAttributeMaxDynamicSharedMemorySize, SCORE_SMEM<IH>);
    if (e != cudaSuccess) return (int)e;
    if (n_max > NCK_TOPK) {
        if (rows >= MR_MIN_ROWS) {  // same bits as the one-row path; only the speed differs
            e = cudaFuncSetAttribute(nck_score_mr_kernel<IH>, cudaFuncAttributeMaxDynamicSharedMemorySize, MR_SMEM<IH>);
            if (e != cudaSuccess) return (int)e;
            // halves a block: a whole tile, halved while the grid would hold fewer than 4 blocks an SM's worth of 48 SMs (not part
            // of the arithmetic: a key's bits and a row's counts do not depend on the chunking)
            constexpr int MR = MR_ROWS<IH>;
            const int groups = (rows + MR - 1) / MR, halves_n = (n_max + MR_KEYS - 1) / MR_KEYS;
            int ch = MR_HALVES;
            while (ch > 1 && groups * ((halves_n + ch - 1) / ch) < 192) ch >>= 1;
            nck_score_mr_kernel<IH><<<dim3(groups, (halves_n + ch - 1) / ch), 256, MR_SMEM<IH>, st>>>(
                (const uint8_t*)q8, wq, (const uint8_t*)pages, block_table, max_blocks, row_slot, row_pos, rows, keys, s_stride, h1, ch);
        } else {
            nck_score_kernel<IH><<<dim3(pages_n, (rows + SG - 1) / SG), 256, SCORE_SMEM<IH>, st>>>(
                (const uint8_t*)q8, wq, (const uint8_t*)pages, block_table, max_blocks, row_slot, row_pos, rows, keys, s_stride, h1);
        }
        // compacted: two full passes (level 1, compaction) and the finish on the candidates; rows whose candidates overflow a slab
        // take the five-pass path below (its kernels return at once for the other rows)
        if (compact) {
            nck_compact_kernel<<<dim3(tiles_n, rows), ST, 0, st>>>(keys, s_stride, row_pos, h1, tc, tiles, cand, fb);
            nck_finish_kernel<<<rows, ST, 0, st>>>(row_pos, h1, tc, tiles, cand, fb, out, count);
        }
        nck_hist_kernel<2><<<dim3(tiles_n, rows), ST, 0, st>>>(keys, s_stride, row_pos, h1, h2, h3, fb);
        nck_hist_kernel<3><<<dim3(tiles_n, rows), ST, 0, st>>>(keys, s_stride, row_pos, h1, h2, h3, fb);
        nck_tile_count_kernel<<<dim3(tiles_n, rows), ST, 0, st>>>(keys, s_stride, row_pos, h1, h2, h3, tc, tiles, fb);
    }
    nck_emit_kernel<<<dim3(tiles_n, rows), ST, 0, st>>>(keys, s_stride, row_pos, h1, h2, h3, tc, tiles, out, count, fb);
    return GB_CHECK_LAUNCH();
}

}  // namespace

// Scores and selection for `rows` rows. `n_max` bounds every row's pos + 1 (sizes the grid); s_stride >= n_max, a multiple of 4,096.
// `heads`: the indexer's, 4 or 8.
GB_EXPORT int gb_nck_index(int heads, const void* q8, const float* wq, const void* pages, const int* block_table, int max_blocks, const int* row_slot,
                           const int* row_pos, int rows, int n_max, int s_stride, void* ws, int* out, int* count, void* stream) {
    switch (heads) {
        case 4: return index_heads<4>(q8, wq, pages, block_table, max_blocks, row_slot, row_pos, rows, n_max, s_stride, ws, out, count, stream);
        case 8: return index_heads<8>(q8, wq, pages, block_table, max_blocks, row_slot, row_pos, rows, n_max, s_stride, ws, out, count, stream);
        default: return (int)cudaErrorInvalidValue;
    }
}
