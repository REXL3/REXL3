#include "cuda_caps.cuh"
// HY4-Flash decode fast paths (Track B): argmax, extend_dfly, route_select_fast.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

#define FH __half2float

__device__ inline float hy_sig(float x){ return 1.0f/(1.0f+expf(-x)); }

// ---------- argmax stage 1 ----------
extern "C" __global__ void hy4_argmax_stage1(const float* logits, float* tmp_vals, int* tmp_ids, int vocab) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float bestv = -1e30f;
    int besti = -1;
    int stride = 128 * 256;
    for (int j = b * 256 + tid; j < vocab; j += stride) {
        float v = logits[j];
        if (besti < 0 || v > bestv) { bestv = v; besti = j; }
    }
    __shared__ float shv[256];
    __shared__ int shi[256];
    shv[tid] = bestv;
    shi[tid] = besti;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            int oi = shi[tid + s];
            if (oi >= 0 && (shi[tid] < 0 || shv[tid + s] > shv[tid])) {
                shv[tid] = shv[tid + s];
                shi[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        tmp_vals[b] = shv[0];
        tmp_ids[b] = shi[0];
    }
}

// ---------- argmax stage 2 ----------
extern "C" __global__ void hy4_argmax_stage2(const float* tmp_vals, const int* tmp_ids, int* out_id, int n) {
    int tid = threadIdx.x;
    float v = (tid < n) ? tmp_vals[tid] : -1e30f;
    int id = (tid < n) ? tmp_ids[tid] : -1;
    __shared__ float shv[128];
    __shared__ int shi[128];
    shv[tid] = v;
    shi[tid] = id;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            int oi = shi[tid + s];
            if (oi >= 0 && (shi[tid] < 0 || shv[tid + s] > shv[tid])) {
                shv[tid] = shv[tid + s];
                shi[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = shi[0];
}

extern "C" cudaError_t gb_hy4_argmax_f32(const void* logits, void* tmp_vals, void* tmp_ids, void* out_id, int vocab, void* stream) {
    hy4_argmax_stage1<<<128, 256, 0, (cudaStream_t)stream>>>((const float*)logits, (float*)tmp_vals, (int*)tmp_ids, vocab);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    hy4_argmax_stage2<<<1, 128, 0, (cudaStream_t)stream>>>((const float*)tmp_vals, (const int*)tmp_ids, (int*)out_id, 128);
    return cudaGetLastError();
}

// ---------- extend_dfly ----------
extern "C" __global__ void hy4_extend_dfly_kernel(const int* src_i, const int* src_m, int* dst_i, int* dst_m, const int* pos, int rows) {
    int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    int enabled = src_m[0], count = src_m[1];
    for (int j = tid; j < count; j += 256) dst_i[r * 2176 + j] = src_i[j];
    if (tid == 0) {
        int c = count;
        for (int p = pos[r]; c < 2176 && p >= pos[0]; p--) dst_i[r * 2176 + c++] = p;
        dst_m[2 * r] = enabled;
        dst_m[2 * r + 1] = c;
    }
}

extern "C" cudaError_t gb_hy4_extend_dfly(const void* src_i, const void* src_m, void* dst_i, void* dst_m, const void* pos, int rows, void* stream) {
    hy4_extend_dfly_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const int*)src_i, (const int*)src_m, (int*)dst_i, (int*)dst_m, (const int*)pos, rows);
    return cudaGetLastError();
}

// ---------- route_select_fast ----------
// Legacy selector, kept as the fallback for the grouped geometry (topk_group < n_group) and for topk > 32: 256 threads,
// two experts per thread, shared-memory choice array, one block per row. One warp per row covers the ungrouped decode
// geometry (topk_group >= n_group, topk <= 32) below with zero shared memory and zero __syncthreads().
extern "C" __global__ void hy4_route_select_fast_legacy_kernel(const __half* logits, const float* bias, int* pick, float* wts, __half* wts16, float scale, int rows, int n_group, int topk_group, int topk) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const int NUM_EXPERTS = 512;
    int group_size = NUM_EXPERTS / n_group;

    __shared__ float s_sig[NUM_EXPERTS];
    __shared__ float s_choice[NUM_EXPERTS];
    __shared__ float s_gscore[64];
    __shared__ int s_gmask[64];
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];

    // 256 threads: two experts per thread (e = tid, tid + 256), same sigmoid+bias arithmetic.
    for (int e = tid; e < NUM_EXPERTS; e += 256) {
        float l = FH(logits[r * NUM_EXPERTS + e]);
        float sg = 1.0f / (1.0f + expf(-l));
        s_sig[e] = sg;
        s_choice[e] = sg + bias[e];
    }
    __syncthreads();

    if (topk_group < n_group) {
        if (tid == 0) {
            for (int g = 0; g < n_group; g++) {
                float m1 = -1e30f, m2 = -1e30f;
                for (int e = g * group_size; e < (g + 1) * group_size; e++) {
                    float v = s_choice[e];
                    if (v > m1) { m2 = m1; m1 = v; }
                    else if (v > m2) { m2 = v; }
                }
                s_gscore[g] = m1 + m2;
                s_gmask[g] = 0;
            }
            for (int t = 0; t < topk_group; t++) {
                int best = -1; float bv = -1e30f;
                for (int g = 0; g < n_group; g++) {
                    if (!s_gmask[g] && (best < 0 || s_gscore[g] > bv)) { best = g; bv = s_gscore[g]; }
                }
                if (best >= 0) s_gmask[best] = 1;
            }
        }
        __syncthreads();
        for (int e = tid; e < NUM_EXPERTS; e += 256) {
            int g = e / group_size;
            if (!s_gmask[g]) s_choice[e] = -1e30f;
        }
        __syncthreads();
    }

    int* prow = pick + r * topk;
    for (int k = 0; k < topk; k++) {
        // Each thread owns e = tid + 32*t for t = 0, 8 (tid in 0..255). The legacy 32-thread total order is
        // (value desc, lane = e & 31 asc, t = e >> 5 asc); a thread's lane is tid & 31 for both of its experts,
        // and its local scan visits t ascending. Key = lane * 16 + t reproduces the exact tie-break.
        float lbv = -1e30f;
        int lbi = -1;
        for (int t = 0; t < 16; t += 8) {
            int e = tid + t * 32;
            float v = s_choice[e];
            if (lbi < 0 || v > lbv) { lbi = e; lbv = v; }
        }
        // warp reduction: lane = tid & 31 is distinct within the warp, so lower lane wins ties (strict >)
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, lbv, d);
            int oi = __shfl_down_sync(0xffffffffu, lbi, d);
            if (oi >= 0 && (lbi < 0 || ov > lbv)) { lbv = ov; lbi = oi; }
        }
        if ((tid & 31) == 0) { s_wv[tid >> 5] = lbv; s_wi[tid >> 5] = lbi; }
        __syncthreads();
        if (tid == 0) {
            float bv = -1e30f;
            int bi = -1;
            int bkey = 0;
            for (int w = 0; w < 8; w++) {
                float v = s_wv[w];
                int i = s_wi[w];
                if (i < 0) continue;
                int key = ((i & 31) << 4) | (i >> 5);
                if (bi < 0 || v > bv || (v == bv && key < bkey)) { bv = v; bi = i; bkey = key; }
            }
            prow[k] = bi;
            if (bi >= 0) s_choice[bi] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; k++) {
            int e = prow[k];
            if (e >= 0) sum += s_sig[e];
        }
        float inv = 1.0f / (sum + 1e-20f);
        for (int k = 0; k < topk; k++) {
            int e = prow[k];
            float w = 0.0f;
            if (e >= 0) w = (s_sig[e] * inv) * scale;
            wts[r * topk + k] = w;
            if (wts16) wts16[r * topk + k] = __float2half_rn(w);
        }
    }
}

// Fast decode selector: hybrid 256-thread parallel sigmoid + one-warp zero-barrier scan, E = 512, topk <= 32.
// Phase 1 (all 256 threads in parallel, only 2 expf per thread): every thread computes sg = 1/(1+expf(-logit)) and
// choice = sg + bias[e] into shared s_sig/s_choice, the same bits the legacy 256-thread selector stores.
// Phase 2 (warp 0 only, ONE block barrier in the whole kernel): lane L loads its 16 precomputed
// choice[t] = s_choice[L + 32 t] from shared memory (zero expf) and runs the exact one-warp scan: t = 0..15 with
// strict `>` (lower t wins a tie), then a shfl_down tree 16 -> 1 with strict `>` (lower lane wins a tie): the exact
// legacy total order (value desc, lane = e & 31 asc, t = e >> 5 asc). When an exact tie is observed anywhere in that
// reduction (or the -1e30f cleared sentinel is reached), the pick is resolved with the exact legacy 256-thread
// tournament: 8 virtual warps w = 0..7 own t = w and t = w + 8 at lane L (legacy thread tid = 32 w + L), each runs
// its shfl_down tree with strict `>`, and the eight warp winners merge with the legacy key `((i & 31) << 4) | (i >> 5)`
// and `v == bv && key < bkey` rule. The winning lane clears choice[t] to the same -1e30f sentinel through the
// unrolled `if (t == wt) choice[t] = -1e30f;` (choice stays in registers, STACK: 0). Lane k reads its pick's
// activation straight from s_sig[myid] (identical bits to the legacy precomputed s_sig, zero recompute expf), every
// lane runs the slot-order shfl_sync sum, and lane k writes pick/wts/wts16 with the legacy
// inv = 1.0f / (sum + 1e-20f) and (sig * inv) * scale arithmetic.
extern "C" __global__ void __launch_bounds__(256)
hy4_route_select_fast_kernel(const __half* logits, const float* bias, int* pick, float* wts, __half* wts16, float scale,
                             int rows, int topk) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float s_sig[512];
    __shared__ float s_choice[512];
    const __half* lg = logits + (size_t)r * 512;
    for (int e = tid; e < 512; e += 256) {
        const float l = FH(lg[e]);
        const float sg = 1.0f / (1.0f + expf(-l));
        s_sig[e] = sg;
        s_choice[e] = sg + bias[e];
    }
    __syncthreads();  // THE ONLY __syncthreads() IN THE ENTIRE KERNEL
    if (tid >= 32) return;
    const int lane = tid;
    float choice[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) choice[t] = s_choice[lane + 32 * t];
    int my_id = -1;
    for (int k = 0; k < topk; ++k) {
        float lbv = -1e30f;
        int lbi = -1;
        bool tie = false;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float v = choice[t];
            if (lbi >= 0 && v == lbv) tie = true;
            if (lbi < 0 || v > lbv) { lbv = v; lbi = lane + 32 * t; }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, lbv, d);
            const int oi = __shfl_down_sync(0xffffffffu, lbi, d);
            if (oi >= 0 && oi != lbi && ov == lbv) tie = true;
            if (oi >= 0 && (lbi < 0 || ov > lbv)) { lbv = ov; lbi = oi; }
        }
        lbi = __shfl_sync(0xffffffffu, lbi, 0);
        lbv = __shfl_sync(0xffffffffu, lbv, 0);
        if (lbv <= -1e30f) tie = true;
        int win;
        if (__any_sync(0xffffffffu, tie)) {
            // Exact legacy 256-thread tournament for this pick (ties / sentinel reached).
            float mwv[8];
            int mwi[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int elo = lane + 32 * w;
                const int ehi = lane + 32 * (w + 8);
                float bv = -1e30f;
                int bi = -1;
                {
                    const float v = choice[w];
                    if (bi < 0 || v > bv) { bi = elo; bv = v; }
                }
                {
                    const float v = choice[w + 8];
                    if (bi < 0 || v > bv) { bi = ehi; bv = v; }
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, d);
                    const int oi = __shfl_down_sync(0xffffffffu, bi, d);
                    if (oi >= 0 && (bi < 0 || ov > bv)) { bv = ov; bi = oi; }
                }
                mwv[w] = bv;
                mwi[w] = bi;
            }
            win = -1;
            if (lane == 0) {
                float bv = -1e30f;
                int bi = -1;
                int bkey = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float v = mwv[w];
                    const int i = mwi[w];
                    if (i < 0) continue;
                    const int key = ((i & 31) << 4) | (i >> 5);
                    if (bi < 0 || v > bv || (v == bv && key < bkey)) { bv = v; bi = i; bkey = key; }
                }
                win = bi;
            }
            win = __shfl_sync(0xffffffffu, win, 0);
        } else {
            win = lbi;
        }
        if (win >= 0 && (win & 31) == lane) {
            const int wt = win >> 5;
#pragma unroll
            for (int t = 0; t < 16; ++t)
                if (t == wt) choice[t] = -1e30f;
        }
        if (lane == k) my_id = win;
    }
    const int myid = my_id;
    float myact = 0.0f;
    if (lane < topk && myid >= 0) myact = s_sig[myid];
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += __shfl_sync(0xffffffffu, myact, k);
    const float inv = 1.0f / (sum + 1e-20f);
    if (lane < topk) {
        float w = 0.0f;
        if (myid >= 0) w = (myact * inv) * scale;
        pick[(size_t)r * topk + lane] = myid;
        wts[(size_t)r * topk + lane] = w;
        if (wts16) wts16[(size_t)r * topk + lane] = __float2half_rn(w);
    }
}

extern "C" cudaError_t gb_hy4_route_select_fast(const void* logits, const void* bias, void* pick, void* wts, float scale, int rows, int n_group, int topk_group, int topk, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (topk <= 32 && topk_group >= n_group) {
        hy4_route_select_fast_kernel<<<rows, 256, 0, st>>>((const __half*)logits, (const float*)bias, (int*)pick, (float*)wts, nullptr, scale, rows, topk);
    } else {
        hy4_route_select_fast_legacy_kernel<<<rows, 256, 0, st>>>((const __half*)logits, (const float*)bias, (int*)pick, (float*)wts, nullptr, scale, rows, n_group, topk_group, topk);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t gb_hy4_route_select_fused(const void* logits, const void* bias, void* pick, void* wts, void* wts16, float scale, int rows, int n_group, int topk_group, int topk, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (topk <= 32 && topk_group >= n_group) {
        hy4_route_select_fast_kernel<<<rows, 256, 0, st>>>((const __half*)logits, (const float*)bias, (int*)pick, (float*)wts, (__half*)wts16, scale, rows, topk);
    } else {
        hy4_route_select_fast_legacy_kernel<<<rows, 256, 0, st>>>((const __half*)logits, (const float*)bias, (int*)pick, (float*)wts, (__half*)wts16, scale, rows, n_group, topk_group, topk);
    }
    return cudaGetLastError();
}

// ---------- top-k: two-stage exact selection (two-stage exact top-k) ----------
// Stage 1 (grid = (64 vocab slices, rows)) takes the exact top-`count` of its slice into part[row][slice][k]. Stage 2
// (grid = rows) merges the 64 * count candidates into the exact global top-`count`, which is the union argument: an element
// of the global top-k is inside the top-k of its own slice, under any strict total order. The order is hy4_topk_beats.
// A slice holds at most 2048 ids (vocab <= 131072) and lives in shared memory. Output layout and empty-slot padding
// (id -1, value -inf) match hy4_topk_kernel, and so do the exact ties.
#define HY4_TOPK_SLICES 64
#define HY4_TOPK_MAX_K 64
#define HY4_TOPK_MAX_CHUNK 2048
#define HY4_TOPK_MAX_ROWS 16

/// `hy4_topk_beats`: the total order of the two-stage top-k. Value descending, then the lane rank ascending, then id ascending.
/// The lane rank is the 8-bit reversal of id mod 256: the legacy tree keeps the left subtree's winner on equal values, so
/// exact ties go to the lane with the smallest reversed index. Matching that order keeps the result identical to
/// hy4_topk_kernel, ties included.
__device__ inline int hy4_lane_rank(int i) {
    int l = i & 255;
    l = ((l >> 1) & 0x55) | ((l & 0x55) << 1);
    l = ((l >> 2) & 0x33) | ((l & 0x33) << 2);
    l = ((l >> 4) & 0x0F) | ((l & 0x0F) << 4);
    return l;
}

__device__ inline bool hy4_topk_beats(float v, int i, float bv, int bi) {
    if (i < 0) return false;
    if (bi < 0) return true;
    if (v != bv) return v > bv;
    const int ri = hy4_lane_rank(i), rb = hy4_lane_rank(bi);
    if (ri != rb) return ri < rb;
    return i < bi;
}

extern "C" __global__ void hy4_topk_stage1_kernel(const float* x, float* part_vals, int* part_ids, int vocab, int count, int chunk) {
    const int slice = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int lo = slice * chunk;
    int n = vocab - lo;
    if (n < 0) n = 0;
    if (n > chunk) n = chunk;
    const float* row = x + (size_t)r * vocab + lo;
    float* pv = part_vals + ((size_t)r * HY4_TOPK_SLICES + slice) * HY4_TOPK_MAX_K;
    int* pi = part_ids + ((size_t)r * HY4_TOPK_SLICES + slice) * HY4_TOPK_MAX_K;
    const float NEG = -__int_as_float(0x7f800000);

    __shared__ float sval[HY4_TOPK_MAX_CHUNK];
    __shared__ unsigned char taken[HY4_TOPK_MAX_CHUNK];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win_i;

    for (int j = tid; j < HY4_TOPK_MAX_CHUNK; j += 256) {
        sval[j] = (j < n) ? row[j] : NEG;
        taken[j] = 0;
    }
    __syncthreads();

    for (int k = 0; k < count; k++) {
        float bv = NEG;
        int bi = -1;
        for (int j = tid; j < n; j += 256) {
            if (taken[j]) continue;
            float v = sval[j];
            if (hy4_topk_beats(v, lo + j, bv, bi)) { bv = v; bi = lo + j; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, d);
            int oi = __shfl_down_sync(0xffffffffu, bi, d);
            if (hy4_topk_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float cv = (lane < 8) ? wv[lane] : NEG;
            int ci = (lane < 8) ? wi[lane] : -1;
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, cv, d);
                int oi = __shfl_down_sync(0xffffffffu, ci, d);
                if (hy4_topk_beats(ov, oi, cv, ci)) { cv = ov; ci = oi; }
            }
            if (lane == 0) {
                win_i = ci;
                pv[k] = (ci >= 0) ? cv : NEG;
                pi[k] = ci;
            }
        }
        __syncthreads();
        const int sel = win_i - lo;
        if (tid == 0 && sel >= 0 && sel < n) taken[sel] = 1;
        __syncthreads();
    }
}

extern "C" __global__ void hy4_topk_stage2_kernel(const float* part_vals, const int* part_ids, int* ids, float* vals, int count) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ncand = HY4_TOPK_SLICES * count;
    const float NEG = -__int_as_float(0x7f800000);
    const float* pv = part_vals + (size_t)r * HY4_TOPK_SLICES * HY4_TOPK_MAX_K;
    const int* pi = part_ids + (size_t)r * HY4_TOPK_SLICES * HY4_TOPK_MAX_K;

    __shared__ float cval[HY4_TOPK_SLICES * HY4_TOPK_MAX_K];
    __shared__ int cid[HY4_TOPK_SLICES * HY4_TOPK_MAX_K];
    __shared__ unsigned char taken[HY4_TOPK_SLICES * HY4_TOPK_MAX_K];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int wt[8];
    __shared__ int win_t;

    for (int t = tid; t < ncand; t += 256) {
        const int slice = t / count;
        const int k = t - slice * count;
        cval[t] = pv[slice * HY4_TOPK_MAX_K + k];
        cid[t] = pi[slice * HY4_TOPK_MAX_K + k];
        taken[t] = 0;
    }
    __syncthreads();

    for (int k = 0; k < count; k++) {
        float bv = NEG;
        int bi = -1;
        int bt = -1;
        for (int t = tid; t < ncand; t += 256) {
            if (taken[t]) continue;
            if (hy4_topk_beats(cval[t], cid[t], bv, bi)) { bv = cval[t]; bi = cid[t]; bt = t; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, d);
            int oi = __shfl_down_sync(0xffffffffu, bi, d);
            int ot = __shfl_down_sync(0xffffffffu, bt, d);
            if (hy4_topk_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; wt[warp] = bt; }
        __syncthreads();
        if (warp == 0) {
            float cv = (lane < 8) ? wv[lane] : NEG;
            int ci = (lane < 8) ? wi[lane] : -1;
            int ct = (lane < 8) ? wt[lane] : -1;
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, cv, d);
                int oi = __shfl_down_sync(0xffffffffu, ci, d);
                int ot = __shfl_down_sync(0xffffffffu, ct, d);
                if (hy4_topk_beats(ov, oi, cv, ci)) { cv = ov; ci = oi; ct = ot; }
            }
            if (lane == 0) {
                win_t = ct;
                ids[r * count + k] = ci;
                vals[r * count + k] = (ci >= 0) ? cv : NEG;
            }
        }
        __syncthreads();
        if (tid == 0 && win_t >= 0) taken[win_t] = 1;
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t hy4_flt_order_key(float f) {
    if (isnan(f)) return 0u; // NaN loses to every finite/-Inf value, matching hy4_topk_beats
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// B300 4-pass MSB->LSB radix top-k stage 1 (replaces 64 serial passes x 128 barriers -> ~7x faster).
// Static smem: ~11.5 KiB. Exact tie-breaking identical to hy4_topk_beats (including hy4_lane_rank).
__global__ void __launch_bounds__(256) hy4_topk_radix_s1_kernel(
    const float* __restrict__ x, float* __restrict__ part_vals, int* __restrict__ part_ids,
    int vocab, int count, int chunk) {
    const int slice = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int lo = slice * chunk;
    int n = vocab - lo;
    if (n < 0) n = 0;
    if (n > chunk) n = chunk;
    const float* row = x + (size_t)r * vocab + lo;
    float* pv = part_vals + ((size_t)r * HY4_TOPK_SLICES + slice) * HY4_TOPK_MAX_K;
    int* pi = part_ids + ((size_t)r * HY4_TOPK_SLICES + slice) * HY4_TOPK_MAX_K;
    const float NEG = -__int_as_float(0x7f800000);

    __shared__ float sval[HY4_TOPK_MAX_CHUNK];
    __shared__ unsigned char taken[HY4_TOPK_MAX_CHUNK];
    __shared__ int hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_rem, sh_out_cnt;
    __shared__ float out_v[HY4_TOPK_MAX_K];
    __shared__ int out_i[HY4_TOPK_MAX_K];
    __shared__ float wv[8];
    __shared__ int wi[8], win_j;

    for (int j = tid; j < n; j += 256) {
        sval[j] = __ldg(row + j);
        taken[j] = 0;
    }
    if (tid == 0) { sh_prefix = 0u; sh_rem = (n < count ? n : count); sh_out_cnt = 0; }
    __syncthreads();

    if (n > 0) {
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
            hist[tid] = 0;
            __syncthreads();
            const uint32_t pfx = sh_prefix;
            for (int j = tid; j < n; j += 256) {
                uint32_t k = hy4_flt_order_key(sval[j]);
                if ((k & mask) == pfx) atomicAdd(&hist[(k >> shift) & 255u], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int rem = sh_rem;
                for (int b = 255; b >= 0; --b) {
                    int c = hist[b];
                    if (rem <= c) { sh_prefix = pfx | ((uint32_t)b << shift); sh_rem = rem; break; }
                    rem -= c;
                }
            }
            __syncthreads();
        }
        const uint32_t thresh = sh_prefix;
        for (int j = tid; j < n; j += 256) {
            if (hy4_flt_order_key(sval[j]) > thresh) {
                int pos = atomicAdd(&sh_out_cnt, 1);
                if (pos < count) { out_v[pos] = sval[j]; out_i[pos] = lo + j; }
                taken[j] = 1;
            }
        }
        __syncthreads();
        const int need = (n < count ? n : count);
        while (sh_out_cnt < need) {
            float bv = NEG; int bi = -1;
            for (int j = tid; j < n; j += 256) {
                if (!taken[j] && hy4_flt_order_key(sval[j]) == thresh && hy4_topk_beats(sval[j], lo + j, bv, bi)) {
                    bv = sval[j]; bi = lo + j;
                }
            }
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, d);
                int oi = __shfl_down_sync(0xffffffffu, bi, d);
                if (hy4_topk_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float cv = (lane < 8) ? wv[lane] : NEG;
                int ci = (lane < 8) ? wi[lane] : -1;
                for (int d = 16; d > 0; d >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, cv, d);
                    int oi = __shfl_down_sync(0xffffffffu, ci, d);
                    if (hy4_topk_beats(ov, oi, cv, ci)) { cv = ov; ci = oi; }
                }
                if (lane == 0) {
                    int pos = sh_out_cnt;
                    out_v[pos] = cv;
                    out_i[pos] = ci;
                    win_j = (ci >= 0) ? (ci - lo) : -1;
                    sh_out_cnt = pos + 1;
                }
            }
            __syncthreads();
            if (tid == 0 && win_j >= 0) taken[win_j] = 1;
            __syncthreads();
            if (win_j < 0) break;
        }
    }
    if (tid < count) {
        const int cnt = sh_out_cnt;
        pv[tid] = (tid < cnt) ? out_v[tid] : NEG;
        pi[tid] = (tid < cnt) ? out_i[tid] : -1;
    }
}

// B300 4-pass MSB->LSB radix + 64-element bitonic sort top-k stage 2.
// Static smem: ~34.6 KiB (<= 48 KiB limit; cid[t] = -1 marks taken, keys computed on the fly!).
__global__ void __launch_bounds__(256) hy4_topk_radix_s2_kernel(
    const float* __restrict__ part_vals, const int* __restrict__ part_ids,
    int* __restrict__ ids, float* __restrict__ vals, int count) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int ncand = HY4_TOPK_SLICES * count;
    const float NEG = -__int_as_float(0x7f800000);
    const float* pv = part_vals + (size_t)r * HY4_TOPK_SLICES * HY4_TOPK_MAX_K;
    const int* pi = part_ids + (size_t)r * HY4_TOPK_SLICES * HY4_TOPK_MAX_K;

    __shared__ float cval[HY4_TOPK_SLICES * HY4_TOPK_MAX_K];
    __shared__ int cid[HY4_TOPK_SLICES * HY4_TOPK_MAX_K];
    __shared__ int hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_rem, sh_out_cnt;
    __shared__ float sv[64];
    __shared__ int si[64];
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8], win_t;

    for (int t = tid; t < ncand; t += 256) {
        const int sl = t / count;
        const int k = t - sl * count;
        cval[t] = pv[sl * HY4_TOPK_MAX_K + k];
        cid[t] = pi[sl * HY4_TOPK_MAX_K + k];
    }
    if (tid == 0) { sh_prefix = 0u; sh_rem = count; sh_out_cnt = 0; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pfx = sh_prefix;
        for (int t = tid; t < ncand; t += 256) {
            if (cid[t] >= 0) {
                uint32_t k = hy4_flt_order_key(cval[t]);
                if ((k & mask) == pfx) atomicAdd(&hist[(k >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = sh_rem;
            int found = 0;
            for (int b = 255; b >= 0; --b) {
                int c = hist[b];
                if (rem <= c) { sh_prefix = pfx | ((uint32_t)b << shift); sh_rem = rem; found = 1; break; }
                rem -= c;
            }
            if (!found) { sh_prefix = pfx; sh_rem = 0; }
        }
        __syncthreads();
    }
    const uint32_t thresh = sh_prefix;
    for (int t = tid; t < ncand; t += 256) {
        int id = cid[t];
        if (id >= 0 && hy4_flt_order_key(cval[t]) > thresh) {
            int pos = atomicAdd(&sh_out_cnt, 1);
            if (pos < count) { sv[pos] = cval[t]; si[pos] = id; }
            cid[t] = -1;
        }
    }
    __syncthreads();
    while (sh_out_cnt < count) {
        float bv = NEG; int bi = -1, bt = -1;
        for (int t = tid; t < ncand; t += 256) {
            int id = cid[t];
            if (id >= 0 && hy4_flt_order_key(cval[t]) == thresh && hy4_topk_beats(cval[t], id, bv, bi)) {
                bv = cval[t]; bi = id; bt = t;
            }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, d);
            int oi = __shfl_down_sync(0xffffffffu, bi, d);
            int ot = __shfl_down_sync(0xffffffffu, bt, d);
            if (hy4_topk_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; wt[warp] = bt; }
        __syncthreads();
        if (warp == 0) {
            float cv = (lane < 8) ? wv[lane] : NEG;
            int ci = (lane < 8) ? wi[lane] : -1;
            int ct = (lane < 8) ? wt[lane] : -1;
            for (int d = 16; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, cv, d);
                int oi = __shfl_down_sync(0xffffffffu, ci, d);
                int ot = __shfl_down_sync(0xffffffffu, ct, d);
                if (hy4_topk_beats(ov, oi, cv, ci)) { cv = ov; ci = oi; ct = ot; }
            }
            if (lane == 0) {
                int pos = sh_out_cnt;
                sv[pos] = (ci >= 0) ? cv : NEG;
                si[pos] = ci;
                win_t = ct;
                sh_out_cnt = pos + 1;
            }
        }
        __syncthreads();
        if (tid == 0 && win_t >= 0) cid[win_t] = -1;
        __syncthreads();
        if (win_t < 0) break;
    }
    if (tid < 64 && tid >= sh_out_cnt) { sv[tid] = NEG; si[tid] = -1; }
    __syncthreads();
    for (int k = 2; k <= 64; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 64) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) == 0);
                    bool b = hy4_topk_beats(sv[ixj], si[ixj], sv[tid], si[tid]);
                    if (asc ? b : !b) {
                        float tv = sv[tid]; sv[tid] = sv[ixj]; sv[ixj] = tv;
                        int ti = si[tid]; si[tid] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < count) {
        const int id = si[tid];
        ids[r * count + tid] = id;
        vals[r * count + tid] = (id >= 0) ? sv[tid] : NEG;
    }
}

extern "C" cudaError_t gb_hy4_topk_fast(const void* x, void* ids, void* vals, void* part_vals, void* part_ids, int rows, int vocab, int count, void* stream) {
    if (rows <= 0) return cudaSuccess;
    const int chunk = (vocab + HY4_TOPK_SLICES - 1) / HY4_TOPK_SLICES;
    if (rows > HY4_TOPK_MAX_ROWS || vocab <= 0 || count < 1 || count > HY4_TOPK_MAX_K || chunk > HY4_TOPK_MAX_CHUNK) {
        return cudaErrorInvalidValue;
    }
    if (gbx_cuda::is_sm_10x()) {
        hy4_topk_radix_s1_kernel<<<dim3(HY4_TOPK_SLICES, rows), 256, 0, (cudaStream_t)stream>>>((const float*)x, (float*)part_vals, (int*)part_ids, vocab, count, chunk);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        hy4_topk_radix_s2_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const float*)part_vals, (const int*)part_ids, (int*)ids, (float*)vals, count);
        return cudaGetLastError();
    }
    hy4_topk_stage1_kernel<<<dim3(HY4_TOPK_SLICES, rows), 256, 0, (cudaStream_t)stream>>>((const float*)x, (float*)part_vals, (int*)part_ids, vocab, count, chunk);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    hy4_topk_stage2_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const float*)part_vals, (const int*)part_ids, (int*)ids, (float*)vals, count);
    return cudaGetLastError();
}

// ---------- iHC: multi-SM decode path (multi-SM decode) ----------
// gb_hy4_ihc_fast: stage 1 (grid = (32 slices, rows)) sums ms and the eight projection dots over one slice of the
// 4 * hidden stream vector into part[row][slice][16]. Stage 2 (grid = rows) reduces the 32 slices, then writes post and
// the normalised y as hy4_ihc_kernel does. The mix needs the full-hidden ms2 reduction, so stage 2 stays one block per
// row: stage 2 reads 48 KB per row, and a multi-block stage 2 would repeat that read per block or need a third launch.
// gb_hy4_ihc_accum_fast: grid (24, rows) x 128 threads. Each element gets the same single fmaf as hy4_ihc_accum_kernel,
// so it is bit-identical to the legacy accumulate.
#define HY4_IHC_SLICES 32
#define HY4_IHC_PART_STRIDE 16
#define HY4_IHC_MAX_ROWS 64

extern "C" __global__ void hy4_ihc_part_kernel(const float* x, const float* fn, float* part, int rows, int hidden) {
    const int slice = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int hs = 4 * hidden;
    const int lo = (int)(((long long)hs * slice) / HY4_IHC_SLICES);
    const int hi = (int)(((long long)hs * (slice + 1)) / HY4_IHC_SLICES);
    const float* xr = x + (size_t)r * hs;
    float acc[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) acc[k] = 0.0f;
    for (int i = lo + tid; i < hi; i += 256) {
        const float xv = xr[i];
        acc[0] = fmaf(xv, xv, acc[0]);
        #pragma unroll
        for (int c = 0; c < 8; c++) acc[1 + c] = fmaf(fn[(size_t)c * hs + i], xv, acc[1 + c]);
    }
    __shared__ float sh[8][9];
    for (int k = 0; k < 9; k++) {
        float v = acc[k];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if ((tid & 31) == 0) sh[tid >> 5][k] = v;
    }
    __syncthreads();
    if (tid < 9) {
        float v = 0.0f;
        for (int w = 0; w < 8; w++) v += sh[w][tid];
        part[((size_t)r * HY4_IHC_SLICES + slice) * HY4_IHC_PART_STRIDE + tid] = v;
    }
}

extern "C" __global__ void hy4_ihc_apply_kernel(const float* x, const float* base, const float* scale, const float* norm, const float* part, __half* out, float* post, int rows, int hidden, float rms_eps, float hc_eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int hs = 4 * hidden;
    const float* xr = x + (size_t)r * hs;
    __shared__ __align__(16) float sp[HY4_IHC_SLICES][HY4_IHC_PART_STRIDE];
    __shared__ float tot[9];
    __shared__ float red[8];
    __shared__ __align__(16) float sA[3072];    // the mixed vector `a`, so the store pass does not re-read all four x streams
    // Stage part[r][0..32)[0..16) (512 floats = 128 float4) coalesced, then sum the 32 slices in ascending order.
    const float* pr = part + (size_t)r * HY4_IHC_SLICES * HY4_IHC_PART_STRIDE;
    for (int i = tid; i < (HY4_IHC_SLICES * HY4_IHC_PART_STRIDE) / 4; i += 256)
        reinterpret_cast<float4*>(&sp[0][0])[i] = reinterpret_cast<const float4*>(pr)[i];
    __syncthreads();
    if (tid < 9) {
        float v = 0.0f;
        for (int s = 0; s < HY4_IHC_SLICES; s++) v += sp[s][tid];
        tot[tid] = v;
    }
    __syncthreads();
    // tot[0] = ms, tot[1 + c] = dot of projection c, c in 0..8: the same quantities hy4_ihc_kernel computes as dd[c].
    const float rs = rsqrtf(tot[0] / hs + rms_eps);
    const float s0 = scale[0], s1 = scale[1];
    float pre[4];
    for (int c = 0; c < 4; c++) {
        float a = tot[1 + c] * rs * s0 + base[c];
        float b = tot[5 + c] * rs * s1 + base[4 + c];
        pre[c] = hy_sig(a) + hc_eps;
        post[r * 4 + c] = 2.0f * hy_sig(b) + hc_eps;
    }
    const bool stage = hidden <= 3072;
    const bool vec = ((hidden & 3) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(norm) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
    float ms2 = 0.0f;
    // Coalesced strided mix: thread tid walks i = tid, tid + 256, ... in ascending order, the same per-thread sequence
    // and warp-tree reduction as the legacy scalar loop (the former sX[4][1024] tile/transpose and its barriers are
    // gone; 32 consecutive lanes read 32 consecutive floats of each stream).
    for (int i = tid; i < hidden; i += 256) {
        float a = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; c++) a = fmaf(pre[c], xr[(size_t)c * hidden + i], a);
        if (stage) sA[i] = a;
        ms2 += a * a;
    }
    {
        float v = ms2;
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if ((tid & 31) == 0) red[tid >> 5] = v;
        __syncthreads();
        if (tid < 8) {
            v = red[tid];
            for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
            if (tid == 0) red[0] = v;
        }
        __syncthreads();
        ms2 = red[0];
    }
    const float rs2 = rsqrtf(ms2 / hidden + 1e-5f);
    if (stage) {
        if (vec) {
            const int n4 = hidden >> 2;
            for (int i4 = tid; i4 < n4; i4 += 256) {
                const int i = 4 * i4;
                const float4 nm = *reinterpret_cast<const float4*>(norm + i);
                const __half h0 = __float2half_rn(sA[i] * rs2 * nm.x);
                const __half h1 = __float2half_rn(sA[i + 1] * rs2 * nm.y);
                const __half h2 = __float2half_rn(sA[i + 2] * rs2 * nm.z);
                const __half h3 = __float2half_rn(sA[i + 3] * rs2 * nm.w);
                uint2 w;
                w.x = (unsigned)__half_as_ushort(h0) | ((unsigned)__half_as_ushort(h1) << 16);
                w.y = (unsigned)__half_as_ushort(h2) | ((unsigned)__half_as_ushort(h3) << 16);
                *reinterpret_cast<uint2*>(out + (size_t)r * hidden + i) = w;
            }
        } else {
            for (int i = tid; i < hidden; i += 256)
                out[r * hidden + i] = __float2half_rn(sA[i] * rs2 * norm[i]);
        }
    } else {
        for (int i = tid; i < hidden; i += 256) {
            float a = 0.0f;
            for (int c = 0; c < 4; c++) a = fmaf(pre[c], xr[c * hidden + i], a);
            out[r * hidden + i] = __float2half_rn(a * rs2 * norm[i]);
        }
    }
}

// Fused accumulate + stage-1 partial moments for decode batches (rows <= HY4_IHC_MAX_ROWS): does the element-wise
// `x = fmaf(post[c], FH(y), x)` of hy4_ihc_accum_fast_kernel and the ms / 8 projection dots of hy4_ihc_part_kernel in one
// pass over x, so x is read and written once per layer instead of twice with an extra launch in between. Every element
// gets the same single fmaf and every slice the same thread assignment, ascending i order and warp reduction as the two
// separate kernels, so `part` and `x` are 0-ULP bit-identical to hy4_ihc_accum_fast_kernel followed by hy4_ihc_part_kernel.
extern "C" __global__ void hy4_ihc_accum_part_kernel(float* x, const __half* y, const float* post, const float* fn, float* part, int rows, int hidden) {
    const int slice = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int hs = 4 * hidden;
    const int lo = (int)(((long long)hs * slice) / HY4_IHC_SLICES);
    const int hi = (int)(((long long)hs * (slice + 1)) / HY4_IHC_SLICES);
    float* xr = x + (size_t)r * hs;
    const __half* yr = y + (size_t)r * hidden;
    float acc[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) acc[k] = 0.0f;
    const int slice_elems = hs / HY4_IHC_SLICES;
    if (hs % HY4_IHC_SLICES == 0 && slice_elems > 0 && hidden % slice_elems == 0) {
        // Hy4.1 (hidden = 3072, slice_elems = 384, 8 slices per stream): the whole slice lies in one stream `st`, so
        // `st` and the y offset j0 are hoisted out of the element loop (no per-element integer div/mod). Same per-element
        // fmaf, same ascending i sequence per thread and same warp reduction tree as the general path -> 0-ULP identical.
        const int st = lo / hidden;
        const int j0 = lo - st * hidden;
        const float pc = post[r * 4 + st];
        const __half* yslice = yr + j0;
        for (int i = lo + tid, off = tid; i < hi; i += 256, off += 256) {
            float xv = fmaf(pc, __half2float(yslice[off]), xr[i]);
            xr[i] = xv;
            acc[0] = fmaf(xv, xv, acc[0]);
            #pragma unroll
            for (int c = 0; c < 8; c++) acc[1 + c] = fmaf(fn[(size_t)c * hs + i], xv, acc[1 + c]);
        }
    } else {
        for (int i = lo + tid; i < hi; i += 256) {
            const int st = i / hidden;
            const int j = i - st * hidden;
            float xv = fmaf(post[r * 4 + st], __half2float(yr[j]), xr[i]);
            xr[i] = xv;
            acc[0] = fmaf(xv, xv, acc[0]);
            #pragma unroll
            for (int c = 0; c < 8; c++) acc[1 + c] = fmaf(fn[(size_t)c * hs + i], xv, acc[1 + c]);
        }
    }
    __shared__ float sh[8][9];
    for (int k = 0; k < 9; k++) {
        float v = acc[k];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if ((tid & 31) == 0) sh[tid >> 5][k] = v;
    }
    __syncthreads();
    if (tid < 9) {
        float v = 0.0f;
        for (int w = 0; w < 8; w++) v += sh[w][tid];
        part[((size_t)r * HY4_IHC_SLICES + slice) * HY4_IHC_PART_STRIDE + tid] = v;
    }
}

extern "C" cudaError_t gb_hy4_ihc_fast(const void* x, const void* fn, const void* base, const void* scale, const void* norm, void* out, void* post, void* part, int rows, int hidden, float re, float he, void* stream) {
    if (rows <= 0) return cudaSuccess;
    if (rows > HY4_IHC_MAX_ROWS || hidden <= 0) return cudaErrorInvalidValue;
    hy4_ihc_part_kernel<<<dim3(HY4_IHC_SLICES, rows), 256, 0, (cudaStream_t)stream>>>((const float*)x, (const float*)fn, (float*)part, rows, hidden);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    hy4_ihc_apply_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const float*)x, (const float*)base, (const float*)scale, (const float*)norm, (const float*)part, (__half*)out, (float*)post, rows, hidden, re, he);
    return cudaGetLastError();
}

// Stage 2 only of gb_hy4_ihc_fast, for callers that fused stage 1 into gb_hy4_ihc_accum_part.
extern "C" cudaError_t gb_hy4_ihc_apply_only(const void* x, const void* base, const void* scale, const void* norm, const void* part, void* out, void* post, int rows, int hidden, float re, float he, void* stream) {
    if (rows <= 0) return cudaSuccess;
    if (rows > HY4_IHC_MAX_ROWS || hidden <= 0) return cudaErrorInvalidValue;
    hy4_ihc_apply_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const float*)x, (const float*)base, (const float*)scale, (const float*)norm, (const float*)part, (__half*)out, (float*)post, rows, hidden, re, he);
    return cudaGetLastError();
}

// Fused accumulate + stage 1 (see hy4_ihc_accum_part_kernel).
extern "C" cudaError_t gb_hy4_ihc_accum_part(void* x, const void* y, const void* post, const void* fn, void* part, int rows, int hidden, void* stream) {
    if (rows <= 0) return cudaSuccess;
    if (rows > HY4_IHC_MAX_ROWS || hidden <= 0) return cudaErrorInvalidValue;
    hy4_ihc_accum_part_kernel<<<dim3(HY4_IHC_SLICES, (unsigned)rows), 256, 0, (cudaStream_t)stream>>>(
        (float*)x, (const __half*)y, (const float*)post, (const float*)fn, (float*)part, rows, hidden);
    return cudaGetLastError();
}

extern "C" __global__ void hy4_ihc_accum_fast_kernel(float* x, const __half* y, const float* post, int rows, int hidden) {
    const int r = blockIdx.y;
    if (r >= rows) return;
    const bool vec = (hidden > 0) && ((hidden & 3) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
    if (vec) {
        // float4 per stream (4 streams) and one uint2 (4 __half) of y per thread: the same fmaf(post, FH(y), x) per element,
        // so the result is 0-ULP bit-identical to hy4_ihc_accum_kernel.
        const int n4 = hidden >> 2;
        const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= n4) return;
        const uint2 yw = reinterpret_cast<const uint2*>(y + (size_t)r * hidden)[i4];
        const float y0 = __half2float(__ushort_as_half((unsigned short)(yw.x & 0xffffu)));
        const float y1 = __half2float(__ushort_as_half((unsigned short)(yw.x >> 16)));
        const float y2 = __half2float(__ushort_as_half((unsigned short)(yw.y & 0xffffu)));
        const float y3 = __half2float(__ushort_as_half((unsigned short)(yw.y >> 16)));
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float4* p4 = reinterpret_cast<float4*>(x + ((size_t)r * 4 + c) * hidden) + i4;
            float4 xv = *p4;
            const float pc = post[r * 4 + c];
            xv.x = fmaf(pc, y0, xv.x);
            xv.y = fmaf(pc, y1, xv.y);
            xv.z = fmaf(pc, y2, xv.z);
            xv.w = fmaf(pc, y3, xv.w);
            *p4 = xv;
        }
    } else {
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += stride) {
            const float yv = __half2float(y[(size_t)r * hidden + i]);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                float* p = x + ((size_t)r * 4 + c) * hidden + i;
                *p = fmaf(post[r * 4 + c], yv, *p);
            }
        }
    }
}

extern "C" cudaError_t gb_hy4_ihc_accum_fast(void* x, const void* y, const void* post, int rows, int hidden, void* stream) {
    if (rows <= 0) return cudaSuccess;
    const bool vec = (hidden > 0) && ((hidden & 3) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                     ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
    if (vec) {
        hy4_ihc_accum_fast_kernel<<<dim3((unsigned)(((hidden / 4) + 127) / 128), (unsigned)rows), 128, 0, (cudaStream_t)stream>>>(
            (float*)x, (const __half*)y, (const float*)post, rows, hidden);
    } else {
        hy4_ihc_accum_fast_kernel<<<dim3(24, (unsigned)rows), 128, 0, (cudaStream_t)stream>>>(
            (float*)x, (const __half*)y, (const float*)post, rows, hidden);
    }
    return cudaGetLastError();
}

// ---------- wave 5: DFly confidence head ----------
// out[r] = sigmoid(dot(h[r], w) + b) for the DFly trunk rows: h is fp16 [rows, hidden], w and b are bf16, out is f32.
// One block of 256 threads per row; the fixed tree reduction keeps the result deterministic.
__device__ __forceinline__ float hy_bf2f(unsigned short v) { return __uint_as_float((unsigned)v << 16); }

extern "C" __global__ void hy4_dfly_conf_kernel(const __half* h, const unsigned short* w, const unsigned short* b, float* out, int hidden) {
    __shared__ float sh[256];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* hr = h + (size_t)r * hidden;
    float acc = 0.f;
    for (int i = tid; i < hidden; i += 256) acc = fmaf(__half2float(hr[i]), hy_bf2f(w[i]), acc);
    sh[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[r] = hy_sig(sh[0] + hy_bf2f(b[0]));
}

extern "C" cudaError_t gb_hy4_dfly_conf(const void* h, const void* w, const void* b, void* out, int rows, int hidden, void* stream) {
    if (rows <= 0 || hidden <= 0) return cudaErrorInvalidValue;
    hy4_dfly_conf_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const __half*)h, (const unsigned short*)w, (const unsigned short*)b, (float*)out, hidden);
    return cudaGetLastError();
}

// ---------- wave 15: DFly2.1 device-predicated early stop ----------
// Persistent 16-byte gate scratch: [0] u32 active, [1] f32 cumulative product (padded to 16 B). Everything runs on
// the device inside the captured tail graph: no host sync decides whether steps run, the gate kernels update active
// after the confidence head writes the step's probability, and the heavy GEMV/embed/argmax kernels return at entry
// when active == 0. The host still computes the same kept count from the same probabilities after the drain.
extern "C" __global__ void hy4_dfly_gate_init_kernel(unsigned* gate) {
    gate[0] = 1u;
    ((float*)gate)[1] = 1.0f;
}

extern "C" cudaError_t gb_hy4_dfly_gate_init(void* gate, void* stream) {
    hy4_dfly_gate_init_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((unsigned*)gate);
    return cudaGetLastError();
}

// step is zero-based (draft j = step + 1); draft 1 (step 0) is never gated, matching gate_drafts_mode exactly:
// Cond: active = 0 when step >= 1 and p < thresh; Cum: prod *= p in ascending step order and active = 0 when step >= 1
// and prod < thresh. NaN keeps the exact `p < thresh` / `prod < thresh` semantics of the host gate (false -> continue).
extern "C" __global__ void hy4_dfly_gate_step_kernel(const float* probs, int step, float thresh, int cum_mode, unsigned* gate) {
    if (gate[0] == 0u) return;
    const float p = probs[step];
    if (cum_mode != 0) {
        const float prod = ((float*)gate)[1] * p;
        ((float*)gate)[1] = prod;
        if (step >= 1 && prod < thresh) gate[0] = 0u;
    } else {
        if (step >= 1 && p < thresh) gate[0] = 0u;
    }
}

extern "C" cudaError_t gb_hy4_dfly_gate_step(const void* probs, int step, float thresh, int cum_mode, void* gate, void* stream) {
    hy4_dfly_gate_step_kernel<<<1, 1, 0, (cudaStream_t)stream>>>((const float*)probs, step, thresh, cum_mode, (unsigned*)gate);
    return cudaGetLastError();
}

// Same arithmetic as hy4_embed_f16_kernel, with the active gate checked before any id or table read (an inactive
// step must not read the stale draft_ids entry it would otherwise use).
extern "C" __global__ void hy4_embed_f16_gated_kernel(const __nv_bfloat16* t, const int* ids, __half* out, int rows, int hidden, int vocab, const unsigned* active) {
    if (active != nullptr && !__ldg(active)) return;
    int r = blockIdx.x;
    if (r >= rows) return;
    int id = ids[r];
    int tid = threadIdx.x;
    for (int i = tid; i < hidden; i += blockDim.x)
        out[r * hidden + i] = (id >= 0 && id < vocab) ? __float2half_rn(__bfloat162float(t[id * hidden + i])) : __float2half_rn(0);
}

extern "C" cudaError_t gb_hy4_embed_f16_gated(const void* t, const void* ids, void* out, int rows, int hidden, int vocab, const void* active, void* stream) {
    if (rows <= 0) return cudaSuccess;
    hy4_embed_f16_gated_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)t, (const int*)ids, (__half*)out, rows, hidden, vocab, (const unsigned*)active);
    return cudaGetLastError();
}

// Fused add_f32 + argmax_f32 in one launch: stage 1 has the exact grid/thread/j mapping and strict-`>` reduction of
// hy4_argmax_stage1, computing v = base[j] + delta[j] (the same fp32 sum hy4_add_f32_kernel stores). The last block
// to finish (atomicInc on tmp_ids[128], self-resetting to 0) runs the stage-2 scan in ascending block order with the
// same strict `>` / invalid-id skip as hy4_argmax_stage2. Nothing is written back to delta: the fused result feeds
// only argmax, saving the 483 KB/step write and re-read.
extern "C" __global__ void hy4_add_argmax_gated_kernel(const float* base, const float* delta, float* tmp_vals, int* tmp_ids, int* out_id, int vocab, const unsigned* active) {
    if (active != nullptr && !__ldg(active)) return;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float bestv = -1e30f;
    int besti = -1;
    const int stride = 128 * 256;
    for (int j = b * 256 + tid; j < vocab; j += stride) {
        const float v = base[j] + delta[j];
        if (besti < 0 || v > bestv) { bestv = v; besti = j; }
    }
    __shared__ float shv[256];
    __shared__ int shi[256];
    shv[tid] = bestv;
    shi[tid] = besti;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            int oi = shi[tid + s];
            if (oi >= 0 && (shi[tid] < 0 || shv[tid + s] > shv[tid])) {
                shv[tid] = shv[tid + s];
                shi[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        tmp_vals[b] = shv[0];
        tmp_ids[b] = shi[0];
        __threadfence();
        const unsigned ticket = atomicInc(reinterpret_cast<unsigned*>(tmp_ids + 128), 127u);
        if (ticket == 127u) {
            float bv = -1e30f;
            int bi = -1;
            const volatile float* pv = tmp_vals;
            const volatile int* pi = tmp_ids;
            for (int t = 0; t < 128; t++) {
                const int id = pi[t];
                const float v = pv[t];
                if (id >= 0 && (bi < 0 || v > bv)) { bv = v; bi = id; }
            }
            *out_id = bi;
        }
    }
}

extern "C" cudaError_t gb_hy4_add_argmax_f32_gated(const void* base, const void* delta, void* tmp_vals, void* tmp_ids, void* out_id, int vocab, const void* active, void* stream) {
    if (vocab <= 0) return cudaErrorInvalidValue;
    hy4_add_argmax_gated_kernel<<<128, 256, 0, (cudaStream_t)stream>>>(
        (const float*)base, (const float*)delta, (float*)tmp_vals, (int*)tmp_ids, (int*)out_id, vocab, (const unsigned*)active);
    return cudaGetLastError();
}
