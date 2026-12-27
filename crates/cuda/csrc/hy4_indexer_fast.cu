// hy4_indexer_fast.cu — race-free multi-row index write + 4-pass radix top-511 select.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <mma.h>

#define HI __float2half_rn
#define HB __float2bfloat16_rn
#define FH __half2float
#define FB __bfloat162float

__device__ inline float hy_sig(float x){ return 1.0f/(1.0f+expf(-x)); }
__device__ inline float hy_wsum(float x, int /*lane*/){
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return __shfl_sync(0xffffffffu, x, 0);
}
__device__ inline void hy_rope(float &a, float &b, float c, float s){ float x = a; a = x*c - b*s; b = x*s + b*c; }

extern "C" __global__ void hy4_idx_save_current_kernel(const void* slots, const void* current, void* idx_cur, int rows) {
    int s0 = ((const int*)slots)[0];
    int t = threadIdx.x;
    for (int col = t; col < 128; col += 32) {
        for (int j = 0; j < 4; j++) {
            (( __half*)idx_cur)[j*128 + col] = ((__half*)current)[(size_t)(s0*4 + j)*128 + col];
        }
    }
}

// Four-row-batched single-block projection + RMSNorm (prefill chunks and rows > 8). Launch: Grid = ceil(rows / 4), Block = 256.
// Each warp owns the same columns (c_base + warp) and the same lane-strided dot as the one-row kernel, but one tw load feeds
// the four rows' accumulators (4x less tw traffic); every row's fp32 chain is bit-identical to the one-row kernel.
extern "C" __global__ void hy4_idx_proj_norm_kernel(
    const void* x, const void* tw, const void* tn, const void* pos,
    void* idx_cur, int rows, int hidden, int cap) {
    const int r0 = blockIdx.x * 4;
    if (r0 >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    bool act[4];
    const __half* xp[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = r0 + rr;
        act[rr] = false;
        if (r < rows) {
            const int p = ((const int*)pos)[r];
            act[rr] = (p >= 0 && p < cap);
        }
        xp[rr] = (const __half*)x + (size_t)(act[rr] ? r : 0) * hidden;
    }

    __shared__ float sh_a[4][128];
    __shared__ float red[4][8];

    float localsq[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c_base = 0; c_base < 128; c_base += 8) {
        const int c = c_base + warp;
        if (c >= 128) continue;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = lane; j < hidden; j += 32) {
            const float wv = FH(((const __half*)tw)[c*hidden + j]);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float xv = FH(xp[rr][j]);
                a[rr] += xv * wv;
            }
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            a[rr] = hy_wsum(a[rr], lane);
            if (lane == 0) { sh_a[rr][c] = a[rr]; localsq[rr] += a[rr] * a[rr]; }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) red[rr][warp] = localsq[rr];
    }
    __syncthreads();
    if (tid < 4) {
        const int rr = tid;
        float v = 0; for (int i = 0; i < 8; i++) v += red[rr][i];
        red[rr][0] = v;
    }
    __syncthreads();
    float rs[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) rs[rr] = rsqrtf(red[rr][0] / 128.0f + 1e-5f);
    if (tid < 128) {
        const float tn_v = FH(((const __half*)tn)[tid]);
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (act[rr]) {
                const int r = r0 + rr;
                (( __half*)idx_cur)[(4 + r) * 128 + tid] = HI(sh_a[rr][tid] * rs[rr] * tn_v);
            }
        }
    }
}

// ---- tensor-core prefill projection + RMSNorm (rows >= 16) ----
// Shared tile shapes for both prefill WMMA kernels: BM=64 rows, BN=128 columns, BK=64 K-slice, 8 warps, 256 threads.
// sA (64x64 fp16 = 8 KiB) + sB (128x64 fp16 = 16 KiB) = 24 KiB during the K loop; after the loop the same 32 KiB
// union holds the fp32 output tile sOut (64x128). Each warp owns one 16-row strip and four 16-column accumulator
// fragments. Every row's dot runs a fixed ascending k-fold through 16x16x16 fp16 MMAs with fp32 accumulation, so a
// row's result depends only on that row (row-invariant and independent of the batch / tile slot). Static smem
// 32 KiB + epilogue vectors <= 49,152 B (2 CTAs/SM).
#define HY4_TC_BM 64
#define HY4_TC_BK 64
struct Hy4IdxLd { __half sA[HY4_TC_BM][HY4_TC_BK]; __half sB[128][HY4_TC_BK]; };
union Hy4IdxSh { Hy4IdxLd ld; float sOut[HY4_TC_BM][128]; };

// Prefill projection + RMSNorm: C[r, c] = sum_j x[r, j] * tw[c, j] (x [rows, hidden] fp16, tw [128, hidden] fp16),
// then RMSNorm over 128 columns and tn scale. Grid = ceil(rows / 64), Block = 256. Replaces the scalar four-row
// kernel for prefill batches: the weight matrix is loaded once per 64-row tile instead of once per 4 rows (16x less
// L2 traffic) and the dot runs on Tensor Cores instead of scalar fmaf. The RMSNorm squares are summed over a fixed
// partition of the 128 columns (4 threads x 32 ascending columns, then ((p0+p2)+(p1+p3))), identical for every row.
extern "C" __global__ void __launch_bounds__(256, 2) hy4_idx_proj_norm_tc_kernel(
    const void* x, const void* tw, const void* tn, const void* pos,
    void* idx_cur, int rows, int hidden, int cap) {
    const int r0 = blockIdx.x * HY4_TC_BM;
    if (r0 >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;        // 16-row strip (0..3)
    const int wn = (warp & 1) * 4;   // four 16-column fragments starting here

    __shared__ __align__(256) Hy4IdxSh sh;
    __shared__ int sAct[HY4_TC_BM];
    __shared__ float sRs[HY4_TC_BM];
    __shared__ float sTn[128];

    if (tid < HY4_TC_BM) {
        const int r = r0 + tid;
        int a = 0;
        if (r < rows) { const int p = ((const int*)pos)[r]; a = (p >= 0 && p < cap) ? 1 : 0; }
        sAct[tid] = a;
    }
    if (tid < 128) sTn[tid] = FH(((const __half*)tn)[tid]);
    __syncthreads();

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1, acc2, acc3;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    wmma::fill_fragment(acc2, 0.0f);
    wmma::fill_fragment(acc3, 0.0f);

    const __half* xb = (const __half*)x;
    const __half* tb = (const __half*)tw;
    const int nkb = (hidden + HY4_TC_BK - 1) / HY4_TC_BK;
    for (int kb = 0; kb < nkb; ++kb) {
        const int j_base = kb * HY4_TC_BK;
        // sA: 64 rows x 8 chunks of 8 halves = 512 uint4 over 256 threads (2 each).
        for (int i = tid; i < HY4_TC_BM * 8; i += 256) {
            const int m = i >> 3, ch = i & 7;
            const int j0 = j_base + ch * 8;
            const int r = r0 + m;
            uint4* dst = reinterpret_cast<uint4*>(&sh.ld.sA[m][ch * 8]);
            if (!(r < rows && sAct[m]) || j0 >= hidden) {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const __half* src = xb + (size_t)r * hidden + j0;
                if (j0 + 8 <= hidden) {
                    *dst = *reinterpret_cast<const uint4*>(src);
                } else {
                    __half* d = reinterpret_cast<__half*>(dst);
                    for (int e = 0; e < 8; ++e) d[e] = (j0 + e < hidden) ? src[e] : __float2half_rn(0.0f);
                }
            }
        }
        // sB: 128 weight rows x 8 chunks = 1024 uint4 over 256 threads (4 each).
        for (int i = tid; i < 128 * 8; i += 256) {
            const int c = i >> 3, ch = i & 7;
            const int j0 = j_base + ch * 8;
            uint4* dst = reinterpret_cast<uint4*>(&sh.ld.sB[c][ch * 8]);
            if (j0 >= hidden) {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const __half* src = tb + (size_t)c * hidden + j0;
                if (j0 + 8 <= hidden) {
                    *dst = *reinterpret_cast<const uint4*>(src);
                } else {
                    __half* d = reinterpret_cast<__half*>(dst);
                    for (int e = 0; e < 8; ++e) d[e] = (j0 + e < hidden) ? src[e] : __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < HY4_TC_BK / 16; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sh.ld.sA[wm * 16][ks * 16], HY4_TC_BK);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 0) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc0, a, b, acc0);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 1) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc1, a, b, acc1);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 2) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc2, a, b, acc2);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 3) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc3, a, b, acc3);
        }
        __syncthreads();
    }

    // Epilogue: all warps done reading sA/sB, so the union now holds the fp32 output tile.
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 0) * 16], acc0, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 1) * 16], acc1, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 2) * 16], acc2, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 3) * 16], acc3, 128, wmma::mem_row_major);
    __syncthreads();

    // RMSNorm sum of squares: 4 threads per row, 32 ascending columns each, then pairwise combine.
    {
        const int m = tid >> 2, q = tid & 3;
        const float* rp = sh.sOut[m];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { const float v = rp[q * 32 + i]; ss += v * v; }
        ss += __shfl_down_sync(0xffffffffu, ss, 2);
        ss += __shfl_down_sync(0xffffffffu, ss, 1);
        if (q == 0) sRs[m] = rsqrtf(ss / 128.0f + 1e-5f);
    }
    __syncthreads();
    for (int i = tid; i < HY4_TC_BM * 128; i += 256) {
        const int m = i >> 7, c = i & 127;
        const int r = r0 + m;
        if (r < rows && sAct[m])
            ((__half*)idx_cur)[(size_t)(4 + r) * 128 + c] = HI(sh.sOut[m][c] * sRs[m] * sTn[c]);
    }
}

// Multi-SM projection for decode batches (rows <= 8). Grid = (16, rows), Block = 256: block (cb, r) covers columns
// cb*8 .. cb*8+7 of row r, and warp w owns column cb*8 + w. Each column runs the same lane-strided dot and warp tree as
// hy4_idx_proj_norm_kernel, so every raw f32 projection is bit-identical. Output: proj[r*128 + c] (f32 raw, unnormalised).
extern "C" __global__ void hy4_idx_proj_split_kernel(
    const void* x, const void* tw, const void* pos, void* proj, int rows, int hidden, int cap) {
    int r = blockIdx.y; if (r >= rows) return;
    int p = ((const int*)pos)[r];
    if (p < 0 || p >= cap) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 8 + warp;
    float a = 0.0f;
    for (int j = lane; j < hidden; j += 32) {
        float xv = FH(((const __half*)x)[r*hidden + j]);
        float wv = FH(((const __half*)tw)[c*hidden + j]);
        a += xv * wv;
    }
    a = hy_wsum(a, lane);
    if (lane == 0) ((float*)proj)[r*128 + c] = a;
}

// RMSNorm + tn scale of the split projections. Grid = rows, Block = 128. The sum of squares keeps the legacy order: warp
// partial w = sum over columns w + 8k (k ascending), then the eight partials in order 0..7, so the result matches
// hy4_idx_proj_norm_kernel bit for bit.
extern "C" __global__ void hy4_idx_proj_finish_kernel(
    const void* proj, const void* tn, const void* pos, void* idx_cur, int rows, int cap) {
    int r = blockIdx.x; if (r >= rows) return;
    int p = ((const int*)pos)[r];
    if (p < 0 || p >= cap) return;
    int tid = threadIdx.x;
    __shared__ float sh_a[128];
    __shared__ float red[8];
    sh_a[tid] = ((const float*)proj)[r*128 + tid];
    __syncthreads();
    if (tid < 8) {
        float localsq = 0.0f;
        for (int k = 0; k < 16; k++) { float a = sh_a[tid + 8*k]; localsq += a*a; }
        red[tid] = localsq;
    }
    __syncthreads();
    if (tid == 0) {
        float v = 0; for (int i = 0; i < 8; i++) v += red[i];
        red[0] = v;
    }
    __syncthreads();
    float rs = rsqrtf(red[0] / 128.0f + 1e-5f);
    float tn_v = FH(((const __half*)tn)[tid]);
    (( __half*)idx_cur)[(4 + r) * 128 + tid] = HI(sh_a[tid] * rs * tn_v);
}

extern "C" __global__ void hy4_idx_tail_update_kernel(
    void* current, const void* idx_cur, const void* slots, const void* pos, int rows, int cap) {
    int c = threadIdx.x; if (c >= 128) return;
    int start = (rows > 512) ? (rows - 4) : 0;
    for (int r = start; r < rows; r++) {
        int s = ((const int*)slots)[r];
        int p = ((const int*)pos)[r];
        if (p < 0 || p >= cap) continue;
        int member = p & 3;
        (( __half*)current)[(size_t)(s*4 + member)*128 + c] = ((__half*)idx_cur)[(4 + r)*128 + c];
    }
}

extern "C" __global__ void hy4_idx_pool_kernel(
    const void* idx_cur, const void* current, const void* gw, const void* vw, const void* ape,
    const void* kn, const void* cs, const void* sn, const void* slots, const void* pos,
    void* pool, int rows, int hidden, int cap) {
    int r = blockIdx.x; if (r >= rows) return;
    int c = threadIdx.x; if (c >= 128) return;
    int s = ((const int*)slots)[r];
    int p = ((const int*)pos)[r];
    if (p < 0 || p >= cap) return;
    if ((p & 3) != 3) return;

    // Multi-slot exact lookup: hy4_idx_tail_update_kernel runs AFTER this kernel, so current[s*4 + j]
    // still holds every slot's unmodified pre-step members while idx_cur[4 + r - off] holds any predecessor
    // member computed in this batch for the same slot and position.
    int idx_row_member[4];
    for (int j = 0; j < 4; j++) {
        const int off = 3 - j;
        if (r >= off && ((const int*)slots)[r - off] == s && ((const int*)pos)[r - off] == p - off) {
            idx_row_member[j] = 4 + r - off;
        } else {
            idx_row_member[j] = -1;
        }
    }

    // Stage the four key rows (fp16) coalesced in smem once, then walk four 32-wide d-tiles with ALL 128 threads:
    // thread c owns output column c for the whole 128-column tile (instead of 32 of 128 threads idling in each 32-col
    // tile). Each tile stages the 128 x 32 (gw, vw) weight strip with coalesced float4 loads along the contiguous d
    // dimension into padded [128][33] rows (bank-conflict-free reads at sWg[c][dl]). Thread c keeps its column's
    // strict ascending d = 0..127 fmaf chain (gates[j], vals[j]) across the four tiles, then runs the same
    // softmax / pool / RoPE path -> 0-ULP bit-identical.
    __shared__ __align__(16) __half sKd[4][128];
    __shared__ float sWg[128][33];
    __shared__ float sWv[128][33];
    __shared__ float sh_pool[128];
    __shared__ float red[4];

#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (idx_row_member[j] >= 0) sKd[j][c] = ((const __half*)idx_cur)[idx_row_member[j]*128 + c];
        else sKd[j][c] = ((const __half*)current)[(size_t)(s*4 + j)*128 + c];
    }

    float gates[4], vals[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { gates[j] = 0.0f; vals[j] = 0.0f; }
    for (int tile = 0; tile < 4; ++tile) {
        const int d0 = tile * 32;
        // This d-tile of gw and vw: row (output column) 0..127, 8 float4 (32 contiguous d) each.
        for (int i = c; i < 128 * 8; i += 128) {
            const int row = i >> 3;
            const int ch = i & 7;
            const int dl = ch * 4;
            const float4 g4 = *reinterpret_cast<const float4*>((const float*)gw + (size_t)row * 128 + d0 + dl);
            const float4 v4 = *reinterpret_cast<const float4*>((const float*)vw + (size_t)row * 128 + d0 + dl);
            sWg[row][dl + 0] = g4.x; sWg[row][dl + 1] = g4.y; sWg[row][dl + 2] = g4.z; sWg[row][dl + 3] = g4.w;
            sWv[row][dl + 0] = v4.x; sWv[row][dl + 1] = v4.y; sWv[row][dl + 2] = v4.z; sWv[row][dl + 3] = v4.w;
        }
        __syncthreads();
        for (int j = 0; j < 4; j++) {
            float g = gates[j], v = vals[j];
            for (int dl = 0; dl < 32; dl++) {
                const float kd = FH(sKd[j][d0 + dl]);
                g = fmaf(kd, sWg[c][dl], g);
                v = fmaf(kd, sWv[c][dl], v);
            }
            gates[j] = g; vals[j] = v;
        }
        __syncthreads();
    }
    float mx = -__int_as_float(0x7f800000);
    for (int j = 0; j < 4; j++) {
        gates[j] += ((const float*)ape)[j*128 + c];
        if (gates[j] > mx) mx = gates[j];
    }
    float sum = 0.0f;
    for (int j = 0; j < 4; j++) { gates[j] = expf(gates[j] - mx); sum += gates[j]; }
    float pooled_c = 0.0f;
    for (int j = 0; j < 4; j++) pooled_c += (gates[j]/sum) * vals[j];

    sh_pool[c] = pooled_c;
    float pm = pooled_c * pooled_c;
    // reduce within warp
    for (int d = 16; d; d >>= 1) pm += __shfl_down_sync(0xffffffffu, pm, d);
    if ((c & 31) == 0) red[c >> 5] = pm;
    __syncthreads();
    if (c == 0) { float v = red[0]+red[1]+red[2]+red[3]; red[0] = v; }
    __syncthreads();
    float pr = rsqrtf(red[0] / 128.0f + 1e-5f);
    __syncthreads();

    int group = p / 4;
    int gpos = group * 4;
    size_t base = ((size_t)s * ((cap + 3)/4) + group) * 128;

    if (c < 64) {
        (( __nv_bfloat16*)pool)[base + c] = HB(sh_pool[c]*pr*((const float*)kn)[c]);
    }
    if (c >= 64 && c < 96) {
        int j = c - 64;
        int c0 = 64 + 2*j;
        int c1 = c0 + 1;
        float a = sh_pool[c0]*pr*((const float*)kn)[c0];
        float b = sh_pool[c1]*pr*((const float*)kn)[c1];
        hy_rope(a, b, ((const float*)cs)[gpos*32 + j], ((const float*)sn)[gpos*32 + j]);
        (( __nv_bfloat16*)pool)[base + c0] = HB(a);
        (( __nv_bfloat16*)pool)[base + c1] = HB(b);
    }
    (void)hidden;
}

// ---- speculative rollback (F2) ----
// Snapshot of the verify slot's `current` (4 members), taken before the verify writes anything.
extern "C" __global__ void hy4_idx_prev_save_kernel(const void* slots, const void* current, void* prev_current) {
    int s0 = ((const int*)slots)[0];
    int c = threadIdx.x; if (c >= 128) return;
    for (int j = 0; j < 4; j++) {
        size_t at = (size_t)(s0*4 + j)*128 + c;
        ((__half*)prev_current)[at] = ((const __half*)current)[at];
    }
}

// Keep each verified row's projection (idx_cur row 4 + r) for the replay: verify_cur[r] = projection of row r.
extern "C" __global__ void hy4_idx_verify_save_kernel(const void* idx_cur, void* verify_cur, int rows) {
    int r = blockIdx.x; if (r >= rows || r >= 16) return;
    int c = threadIdx.x; if (c >= 128) return;
    ((__half*)verify_cur)[r*128 + c] = ((const __half*)idx_cur)[(4 + r)*128 + c];
}

// Restore the pre-verify members, then replay the accepted rows in order (member = position & 3). The result is the
// state a serial run of the accepted rows leaves behind. Each thread owns one column, so there are no races.
extern "C" __global__ void hy4_idx_rollback_replay_kernel(const void* prev_current, const void* verify_cur, void* current,
                                                          int slot, int first_pos, int keep) {
    int c = threadIdx.x; if (c >= 128) return;
    for (int j = 0; j < 4; j++) {
        size_t at = (size_t)(slot*4 + j)*128 + c;
        ((__half*)current)[at] = ((const __half*)prev_current)[at];
    }
    for (int j = 0; j < keep; j++) {
        int member = (first_pos + j) & 3;
        ((__half*)current)[(size_t)(slot*4 + member)*128 + c] = ((const __half*)verify_cur)[j*128 + c];
    }
}

extern "C" cudaError_t gb_hy4_index_write_fast(
    const void* x, const void* tw, const void* tn, const void* gw, const void* vw,
    const void* kn, const void* ape, const void* slots, const void* pos,
    const void* cs, const void* sn, void* idx_cur, void* current, void* pool,
    void* prev_current, void* verify_cur, void* proj,
    int rows, int hidden, int cap, void* stream) {
    if (rows <= 0) return cudaSuccess;
    if ((prev_current == nullptr) != (verify_cur == nullptr)) return cudaErrorInvalidValue; // rollback pair (F2)
    if (verify_cur && rows > 16) return cudaErrorInvalidValue;                              // DECODE_MOE_ROWS verified rows
    if (prev_current) hy4_idx_prev_save_kernel<<<1, 128, 0, (cudaStream_t)stream>>> (slots, current, prev_current);
    hy4_idx_save_current_kernel<<<1, 32, 0, (cudaStream_t)stream>>> (slots, current, idx_cur, rows);
    // proj: f32 scratch of rows x 128 for the multi-SM projection (decode, rows <= 8). Null selects the single-block kernel.
    if (proj && rows <= 8) {
        hy4_idx_proj_split_kernel<<<dim3(16, rows), 256, 0, (cudaStream_t)stream>>> (x, tw, pos, proj, rows, hidden, cap);
        hy4_idx_proj_finish_kernel<<<rows, 128, 0, (cudaStream_t)stream>>> (proj, tn, pos, idx_cur, rows, cap);
    } else if (rows >= 16) {
        // Prefill: 64-row WMMA tiles (16x less weight traffic, Tensor Core dots); decode rows <= 8 untouched.
        hy4_idx_proj_norm_tc_kernel<<<(rows + HY4_TC_BM - 1) / HY4_TC_BM, 256, 0, (cudaStream_t)stream>>> (
            x, tw, tn, pos, idx_cur, rows, hidden, cap);
    } else {
        hy4_idx_proj_norm_kernel<<<(rows + 3) / 4, 256, 0, (cudaStream_t)stream>>> (x, tw, tn, pos, idx_cur, rows, hidden, cap);
    }
    if (verify_cur) hy4_idx_verify_save_kernel<<<rows, 128, 0, (cudaStream_t)stream>>> (idx_cur, verify_cur, rows);
    hy4_idx_pool_kernel<<<rows, 128, 0, (cudaStream_t)stream>>> (idx_cur, current, gw, vw, ape, kn, cs, sn, slots, pos, pool, rows, hidden, cap);
    hy4_idx_tail_update_kernel<<<1, 128, 0, (cudaStream_t)stream>>> (current, idx_cur, slots, pos, rows, cap);
    return cudaGetLastError();
}

extern "C" cudaError_t gb_hy4_index_rollback_replay(const void* prev_current, const void* verify_cur, void* current,
    int slot, int first_pos, int keep, void* stream) {
    if (slot < 0 || first_pos < 0 || keep < 0 || keep > 16) return cudaErrorInvalidValue;
    hy4_idx_rollback_replay_kernel<<<1, 128, 0, (cudaStream_t)stream>>> (prev_current, verify_cur, current, slot, first_pos, keep);
    return cudaGetLastError();
}

// ---- select fast ----
// Four-row-batched query projection + RoPE + ReLU for one head per block: grid = ceil(rows / 4) x 16, block = 256.
// Every (row, column) keeps the one-row kernel's exact lane-strided fmaf chain and warp tree; one qw load feeds four rows.
extern "C" __global__ void hy4_idx_q_kernel(
    const void* qr, const void* qw, const void* cs, const void* sn, const void* pos,
    void* idx_q, void* meta, int rows, int cap) {
    const int h = blockIdx.y;
    if (h >= 16) return;
    const int r0 = blockIdx.x * 4;
    if (r0 >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int pp[4];
    bool act[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = r0 + rr;
        act[rr] = false;
        pp[rr] = -1;
        if (r < rows) {
            const int p = ((const int*)pos)[r];
            pp[rr] = p;
            act[rr] = (p >= 2048 && p < cap);
        }
    }
    // meta (head 0, thread 0) exactly as the one-row kernel: rows with an out-of-range p write nothing; p < 2048 zeroes both.
    if (h == 0 && tid == 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = r0 + rr;
            if (r >= rows) continue;
            const int p = ((const int*)pos)[r];
            if (p < 0 || p >= cap) continue;
            if (p < 2048) {
                ((int*)meta)[2*r] = 0;
                ((int*)meta)[2*r + 1] = 0;
            } else {
                ((int*)meta)[2*r] = 1;
            }
        }
    }
    bool any = false;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) any = any || act[rr];
    if (!any) return;

    const __half* qp[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) qp[rr] = (const __half*)qr + (size_t)(act[rr] ? (r0 + rr) : 0) * 1024;

    // 16 columns a warp, processed in two 8-column passes: acc[4][8] (32 floats) stays in registers (`STACK: 0`,
    // REG <= 64) while the qw load still feeds all four rows. Every column's accumulation order is unchanged
    // (t ascending, one fmaf per element), so the result is bit-identical to the 16-column form.
    float acc[4][8];
#pragma unroll 1
    for (int half_c = 0; half_c < 2; ++half_c) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[rr][k] = 0.0f;
        for (int t = 0; t < 32; t++) {
            const int j = lane + 32 * t;
            float qv[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) qv[rr] = FH(qp[rr][j]);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int c = warp * 16 + half_c * 8 + k;
                const float wv = FH(((const __half*)qw)[(h * 128 + c) * 1024 + j]);
#pragma unroll
                for (int rr = 0; rr < 4; rr++) acc[rr][k] += qv[rr] * wv;
            }
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (!act[rr]) continue;
            const int r = r0 + rr;
            float* out = (float*)idx_q + (r * 16 + h) * 128;
#pragma unroll
            for (int k = 0; k < 8; k++) acc[rr][k] = hy_wsum(acc[rr][k], lane);
            if (lane == 0) {
#pragma unroll
                for (int k = 0; k < 8; k++) { const int c = warp * 16 + half_c * 8 + k; out[c] = acc[rr][k]; }
            }
        }
    }
    __syncthreads();
    if (tid < 128) {
        const int rr = tid >> 5;
        const int j = tid & 31;
        if (act[rr]) {
            const int r = r0 + rr;
            float* out = (float*)idx_q + (r * 16 + h) * 128;
            const int c0 = 64 + 2 * j;
            float a = out[c0], b = out[c0 + 1];
            hy_rope(a, b, ((const float*)cs)[pp[rr] * 32 + j], ((const float*)sn)[pp[rr] * 32 + j]);
            out[c0] = a; out[c0 + 1] = b;
        }
    }
    __syncthreads();
    for (int i = tid; i < 4 * 128; i += 256) {
        const int rr = i >> 7;
        const int c = i & 127;
        if (act[rr]) {
            const int r = r0 + rr;
            float* out = (float*)idx_q + (r * 16 + h) * 128;
            out[c] = fmaxf(out[c], 0.0f);
        }
    }
}

// ---- tensor-core prefill query projection + RoPE + ReLU (rows >= 16 or prefill batches) ----
// C[r, c] = sum_j qr[r, j] * qw[h*128 + c, j] (K = 1024 fixed, qr and qw fp16), one head per blockIdx.y and a 64-row
// tile per blockIdx.x: grid = (ceil(rows / 64), 16), block = 256, same Hy4IdxSh tile layout as the projection
// kernel. The 128-column weight slice of a head is loaded once per 64-row tile instead of once per 4 rows (16x less
// L2 traffic) and the dot runs on 16x16x16 fp16 WMMA with fp32 accumulation. Epilogue in shared fp32: RoPE on
// columns 64..127 (pairs at 64 + 2j) with the same hy_rope formula and cs/sn indexing, then ReLU on all 128
// columns. Row-invariant: each row's dot is a fixed ascending k-fold independent of rows / tile slot. meta is written
// by head 0 exactly as the legacy kernel (p < 2048 zeroes both entries; p < 0 or p >= cap writes nothing).
extern "C" __global__ void __launch_bounds__(256, 2) hy4_idx_q_tc_kernel(
    const void* qr, const void* qw, const void* cs, const void* sn, const void* pos,
    void* idx_q, void* meta, int rows, int cap) {
    const int h = blockIdx.y;
    if (h >= 16) return;
    const int r0 = blockIdx.x * HY4_TC_BM;
    if (r0 >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;        // 16-row strip (0..3)
    const int wn = (warp & 1) * 4;   // four 16-column fragments starting here

    __shared__ __align__(256) Hy4IdxSh sh;
    __shared__ int sP[HY4_TC_BM];

    if (tid < HY4_TC_BM) {
        const int r = r0 + tid;
        sP[tid] = (r < rows) ? ((const int*)pos)[r] : -1;
    }
    if (h == 0 && tid == 0) {
        for (int m = 0; m < HY4_TC_BM; ++m) {
            const int r = r0 + m;
            if (r >= rows) continue;
            const int p = ((const int*)pos)[r];
            if (p < 0 || p >= cap) continue;
            if (p < 2048) {
                ((int*)meta)[2 * r] = 0;
                ((int*)meta)[2 * r + 1] = 0;
            } else {
                ((int*)meta)[2 * r] = 1;
            }
        }
    }
    __syncthreads();

    int any = 0;
    for (int m = 0; m < HY4_TC_BM; ++m) {
        const int p = sP[m];
        any |= (p >= 2048 && p < cap) ? 1 : 0;
    }
    if (!any) return;

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1, acc2, acc3;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    wmma::fill_fragment(acc2, 0.0f);
    wmma::fill_fragment(acc3, 0.0f);

    const __half* qb = (const __half*)qr;
    const __half* wb = (const __half*)qw + (size_t)(h * 128) * 1024;
    for (int kb = 0; kb < 1024 / HY4_TC_BK; ++kb) {
        const int j_base = kb * HY4_TC_BK;
        // sA: 64 rows x 8 chunks of 8 halves = 512 uint4 over 256 threads (2 each).
        for (int i = tid; i < HY4_TC_BM * 8; i += 256) {
            const int m = i >> 3, ch = i & 7;
            const int r = r0 + m;
            const int p = sP[m];
            uint4* dst = reinterpret_cast<uint4*>(&sh.ld.sA[m][ch * 8]);
            if (r < rows && p >= 2048 && p < cap)
                *dst = *reinterpret_cast<const uint4*>(qb + (size_t)r * 1024 + j_base + ch * 8);
            else
                *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        // sB: 128 weight rows x 8 chunks = 1024 uint4 over 256 threads (4 each).
        for (int i = tid; i < 128 * 8; i += 256) {
            const int c = i >> 3, ch = i & 7;
            *reinterpret_cast<uint4*>(&sh.ld.sB[c][ch * 8]) =
                *reinterpret_cast<const uint4*>(wb + (size_t)c * 1024 + j_base + ch * 8);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < HY4_TC_BK / 16; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sh.ld.sA[wm * 16][ks * 16], HY4_TC_BK);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 0) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc0, a, b, acc0);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 1) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc1, a, b, acc1);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 2) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc2, a, b, acc2);
            wmma::load_matrix_sync(b, &sh.ld.sB[(wn + 3) * 16][ks * 16], HY4_TC_BK);
            wmma::mma_sync(acc3, a, b, acc3);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 0) * 16], acc0, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 1) * 16], acc1, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 2) * 16], acc2, 128, wmma::mem_row_major);
    wmma::store_matrix_sync(&sh.sOut[wm * 16][(wn + 3) * 16], acc3, 128, wmma::mem_row_major);
    __syncthreads();

    // RoPE on columns 64..127: one thread per (row, pair j).
    for (int i = tid; i < HY4_TC_BM * 32; i += 256) {
        const int m = i >> 5, j = i & 31;
        const int r = r0 + m;
        const int p = sP[m];
        if (r < rows && p >= 2048 && p < cap) {
            const int c0 = 64 + 2 * j;
            float a = sh.sOut[m][c0], b = sh.sOut[m][c0 + 1];
            hy_rope(a, b, ((const float*)cs)[p * 32 + j], ((const float*)sn)[p * 32 + j]);
            sh.sOut[m][c0] = a; sh.sOut[m][c0 + 1] = b;
        }
    }
    __syncthreads();
    // ReLU + store all 128 columns.
    for (int i = tid; i < HY4_TC_BM * 128; i += 256) {
        const int m = i >> 7, c = i & 127;
        const int r = r0 + m;
        const int p = sP[m];
        if (r < rows && p >= 2048 && p < cap) {
            float* out = (float*)idx_q + (size_t)(r * 16 + h) * 128;
            out[c] = fmaxf(sh.sOut[m][c], 0.0f);
        }
    }
}

extern "C" __global__ void hy4_idx_score_kernel(
    const void* idx_q, const void* pool, const void* x, const void* hw,
    const void* slots, const void* pos, void* scores,
    int rows, int hidden, int cap) {
    int r = blockIdx.x; if (r >= rows) return;
    int p = ((const int*)pos)[r];
    if (p < 0 || p >= cap) return;
    if (p < 2048) return;
    int s = ((const int*)slots)[r];
    int groups = p / 4;
    int max_groups = (cap + 3) / 4;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float sh_q[16*128];
    __shared__ float sh_w[16];
    // load idx_q
    float* iq = (float*)idx_q + (r*16)*128;
    for (int i = tid; i < 16*128; i += 256) sh_q[i] = iq[i];
    if (tid < 16) {
        float a = 0.0f;
        for (int j = 0; j < hidden; j++) {
            a = fmaf(FH(((const __half*)x)[r*hidden + j]), FH(((const __half*)hw)[tid*hidden + j]), a);
        }
        sh_w[tid] = a * 0.0220970869f;
    }
    __syncthreads();

    for (int g = blockIdx.y*8 + warp; g < groups; g += gridDim.y*8) {
        float head_dot[16]; for (int i = 0; i < 16; i++) head_dot[i] = 0.0f;
        for (int t = 0; t < 4; t++) {
            int c = lane + 32*t;
            size_t pbase = ((size_t)s * max_groups + g) * 128;
            float pv = FB(((__nv_bfloat16*)pool)[pbase + c]);
            for (int hh = 0; hh < 16; hh++) {
                head_dot[hh] += sh_q[hh*128 + c] * pv;
            }
        }
        float total = 0.0f;
        for (int hh = 0; hh < 16; hh++) {
            float v = head_dot[hh];
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) total += sh_w[hh] * v;
        }
        if (lane == 0) {
            ((float*)scores)[r*max_groups + g] = total;
        }
    }
    (void)hidden;
}

// ---- tensor-core score (prefill, rows >= 16) ----
// score(r, g) = sum_h w[r,h] * sum_c q[r,h,c] * pool[s,g,c], with q = idx_q (already ReLU'd by hy4_idx_q_kernel) and
// w[r,h] = (x[r] . hw[h]) * 0.0220970869f (the legacy weight). Grid = (min(tiles, 128), ceil(rows/8)), Block = 256.
// A block owns 8 rows (warp w = row rb + w) and walks 32-group pool tiles with a grid-stride loop, staging each tile
// once for all 8 rows. Per warp and tile: 8 k-steps x {q_hi, q_lo} x {groups 0..15, 16..31} = 32 WMMA 16x16x16 bf16 MMAs
// with fp32 accumulation. The pool is already bf16, so it enters the MMA exactly; q is split into bf16 hi + lo, so the
// q side keeps about 16 mantissa bits (the legacy path keeps 24). Not bit-identical to the legacy scalar path.
// Static smem: sPool 8 KiB | sAh 4 KiB | sAl 4 KiB | sAcc 16 KiB | sW 512 B | sG 32 B = 32.5 KiB.
#define HY4_TC_ROWS 8
#define HY4_TC_GROUPS 32
#define HY4_TC_HEADS 16
#define HY4_TC_DIM 128
#define HY4_SW_MAX_ROWS 512

// Hoisted head weights for the tensor-core score: w[r, h] = (x[r] . hw[h]) * 0.0220970869f, [rows][HY4_TC_HEADS].
// 32 KiB of module-scope device memory (rows <= INDEX_BATCH_ROWS = 512), zero allocation, CUDA-graph safe.
__device__ float hy4_idx_head_w_dev[HY4_SW_MAX_ROWS * HY4_TC_HEADS];

// Computes the head weights once per row (the score kernel used to repeat this dot per 32-group pool tile). One warp
// per row, the same lane-strided fmaf chain and warp tree as the in-kernel form -> bit-identical.
extern "C" __global__ void __launch_bounds__(256) hy4_idx_head_weights_kernel(
    const void* x, const void* hw, const void* pos, int rows, int hidden, int cap) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int p = ((const int*)pos)[r];
    if (p < 2048 || p >= cap) return;
    float acc[HY4_TC_HEADS];
#pragma unroll
    for (int h = 0; h < HY4_TC_HEADS; h++) acc[h] = 0.0f;
    const __half* xr = (const __half*)x + (size_t)r * hidden;
    for (int j = lane; j < hidden; j += 32) {
        const float xv = FH(xr[j]);
#pragma unroll
        for (int h = 0; h < HY4_TC_HEADS; h++) acc[h] = fmaf(xv, FH(((const __half*)hw)[h * hidden + j]), acc[h]);
    }
#pragma unroll
    for (int h = 0; h < HY4_TC_HEADS; h++) {
        const float v = hy_wsum(acc[h], lane);
        if (lane == 0) hy4_idx_head_w_dev[(size_t)r * HY4_TC_HEADS + h] = v * 0.0220970869f;
    }
}

extern "C" __global__ void __launch_bounds__(256) hy4_idx_score_tc_kernel(
    const void* idx_q, const void* pool, const void* x, const void* hw,
    const void* slots, const void* pos, void* scores, int rows, int hidden, int cap) {
    const int rb = blockIdx.y * HY4_TC_ROWS;
    if (rb >= rows) return;                                  // block-uniform
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int max_groups = (cap + 3) / 4;
    const int r = rb + warp;
    const int slot = ((const int*)slots)[rb];                // the caller guarantees one slot per batch (single_slot)
    const int p = (r < rows) ? ((const int*)pos)[r] : -1;
    const bool active = (r < rows) && p >= 2048 && p < cap && ((const int*)slots)[r] == slot;

    __shared__ __align__(256) __nv_bfloat16 sPool[HY4_TC_GROUPS * HY4_TC_DIM];
    __shared__ __align__(256) __nv_bfloat16 sAh[HY4_TC_ROWS][HY4_TC_HEADS * 16];
    __shared__ __align__(256) __nv_bfloat16 sAl[HY4_TC_ROWS][HY4_TC_HEADS * 16];
    __shared__ __align__(256) float sAcc[HY4_TC_ROWS][HY4_TC_HEADS * HY4_TC_GROUPS];
    __shared__ float sW[HY4_TC_ROWS][HY4_TC_HEADS];
    __shared__ int sG[HY4_TC_ROWS];

    sG[warp] = active ? p / 4 : 0;
    __syncthreads();
    int gmax = 0;
    for (int w = 0; w < HY4_TC_ROWS; w++) gmax = sG[w] > gmax ? sG[w] : gmax;
    if (gmax == 0) return;                                   // block-uniform: no active row

    // (1) Head weights of the active rows: hoisted to hy4_idx_head_weights_kernel for batches up to HY4_SW_MAX_ROWS;
    // larger batches keep the in-kernel computation.
    if (rows <= HY4_SW_MAX_ROWS) {
        if (active && lane < HY4_TC_HEADS) sW[warp][lane] = hy4_idx_head_w_dev[(size_t)r * HY4_TC_HEADS + lane];
    } else if (active) {
        float acc[HY4_TC_HEADS];
        for (int h = 0; h < HY4_TC_HEADS; h++) acc[h] = 0.0f;
        const __half* xr = (const __half*)x + (size_t)r * hidden;
        for (int j = lane; j < hidden; j += 32) {
            const float xv = FH(xr[j]);
            for (int h = 0; h < HY4_TC_HEADS; h++) acc[h] = fmaf(xv, FH(((const __half*)hw)[h * hidden + j]), acc[h]);
        }
        for (int h = 0; h < HY4_TC_HEADS; h++) {
            const float v = hy_wsum(acc[h], lane);
            if (lane == 0) sW[warp][h] = v * 0.0220970869f;
        }
    }
    __syncthreads();

    const int ntiles = (gmax + HY4_TC_GROUPS - 1) / HY4_TC_GROUPS;
    const __nv_bfloat16* poolb = (const __nv_bfloat16*)pool;
    for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const int g0 = t * HY4_TC_GROUPS;
        // (2) Stage the 32 x 128 bf16 pool tile once for the block: 512 sixteen-byte chunks over 256 threads.
        for (int i = tid; i < HY4_TC_GROUPS * HY4_TC_DIM / 8; i += 256) {
            const int n = i >> 4, c8 = i & 15;
            const int g = g0 + n;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < max_groups) v = *reinterpret_cast<const uint4*>(poolb + ((size_t)slot * max_groups + g) * HY4_TC_DIM + c8 * 8);
            *reinterpret_cast<uint4*>(&sPool[n * HY4_TC_DIM + c8 * 8]) = v;
        }
        __syncthreads();

        if (active) {
            using namespace nvcuda;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
            wmma::fill_fragment(acc0, 0.0f);
            wmma::fill_fragment(acc1, 0.0f);
            const float* q = (const float*)idx_q + (size_t)r * HY4_TC_HEADS * HY4_TC_DIM;
            for (int ks = 0; ks < HY4_TC_DIM / 16; ks++) {
                // (3a) This warp's 16 heads x 16 dims of q, split into bf16 hi and lo (row-major, ldm 16).
                for (int e = lane; e < HY4_TC_HEADS * 16; e += 32) {
                    const int h = e >> 4, k = e & 15;
                    const float v = q[h * HY4_TC_DIM + ks * 16 + k];
                    const __nv_bfloat16 hi = __float2bfloat16_rn(v);
                    sAh[warp][e] = hi;
                    sAl[warp][e] = __float2bfloat16_rn(v - __bfloat162float(hi));
                }
                __syncwarp();
                // (3b) B = pool^T for 16 groups (col-major, B(k, n) = pool[g0 + n0 + n][ks*16 + k], ldm 128).
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> aH, aL;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0, b1;
                wmma::load_matrix_sync(aH, sAh[warp], 16);
                wmma::load_matrix_sync(aL, sAl[warp], 16);
                wmma::load_matrix_sync(b0, sPool + ks * 16, HY4_TC_DIM);
                wmma::load_matrix_sync(b1, sPool + 16 * HY4_TC_DIM + ks * 16, HY4_TC_DIM);
                wmma::mma_sync(acc0, aH, b0, acc0);
                wmma::mma_sync(acc0, aL, b0, acc0);
                wmma::mma_sync(acc1, aH, b1, acc1);
                wmma::mma_sync(acc1, aL, b1, acc1);
                __syncwarp();                                // sAh/sAl are reused by the next k-step
            }
            // (4) acc tile [head][group] -> smem, then lane = group: sum over heads with the row's weights.
            wmma::store_matrix_sync(&sAcc[warp][0], acc0, HY4_TC_GROUPS, wmma::mem_row_major);
            wmma::store_matrix_sync(&sAcc[warp][16], acc1, HY4_TC_GROUPS, wmma::mem_row_major);
            __syncwarp();
            const int g = g0 + lane;
            if (g < p / 4) {
                float total = 0.0f;
                for (int h = 0; h < HY4_TC_HEADS; h++) total += sW[warp][h] * sAcc[warp][h * HY4_TC_GROUPS + lane];
                ((float*)scores)[(size_t)r * max_groups + g] = total;
            }
        }
        __syncthreads();                                     // the next tile overwrites sPool
    }
}

__device__ inline uint32_t c3_key(float v) {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Appends one selected group's four member positions (g*4 .. g*4+3) at `at` of the row's index list, capped at 2048 entries.
__device__ inline void hy4_idx_emit_group(int* row_idx, int at, int g) {
    for (int j = 0; j < 4; j++) {
        if (at + j < 2048) row_idx[at + j] = g * 4 + j;
    }
}

extern "C" __global__ void hy4_idx_top511_radix_kernel(
    const void* pos, void* scores, void* indices, void* meta, int rows, int cap) {
    int r = blockIdx.x; if (r >= rows) return;
    int tid = threadIdx.x;
    int p = ((const int*)pos)[r];
    if (p < 0 || p >= cap) return;
    int groups = (p >= 0) ? (p / 4) : 0;
    int max_groups = (cap + 3) / 4;
    if (p < 2048) {
        if (tid == 0) ((int*)meta)[2*r + 1] = (((int*)meta)[2*r] == 0) ? 0 : ((int*)meta)[2*r + 1];
        return;
    }
    int* row_idx = (int*)indices + r*2176;
    const float* row_scores = (const float*)scores + r*max_groups;

    __shared__ int hist[256];
    __shared__ int sh_gt, sh_eq;
    __shared__ int wcnt_gt[8], wcnt_eq[8];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_thresh;

    // Tail: positions p-member .. p in ascending order, ahead of the group entries (one thread per entry).
    int member = p & 3;
    if (tid <= member) row_idx[tid] = p - member + tid;

    // if groups <= 511 not here (pos>=2048 => groups>=512)
    int target = groups - 511; // ascending index of boundary

    if (tid == 0) sh_prefix = 0;
    __syncthreads();

    int rem = target;
    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - pass*8;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        uint32_t prefix = sh_prefix;
        uint32_t mask;
        if (shift == 24) mask = 0u;
        else mask = 0xFFFFFFFFu << (shift + 8);
        for (int g = tid; g < groups; g += 256) {
            float v = row_scores[g];
            uint32_t key = c3_key(v);
            if ((key & mask) != prefix) continue;
            uint32_t byte = (key >> shift) & 0xFFu;
            atomicAdd(&hist[byte], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0; int ch = -1; int cb = 0;
            for (int b = 0; b < 256; b++) {
                if (cum + hist[b] > rem) { ch = b; cb = cum; break; }
                cum += hist[b];
            }
            rem = rem - cb;
            sh_prefix = sh_prefix | ((uint32_t)ch << shift);
        }
        __syncthreads();
    }
    if (tid == 0) sh_thresh = sh_prefix;
    __syncthreads();
    uint32_t thresh = sh_thresh;

    // Totals: groups strictly above the boundary key (gt) and exactly on it (eq). The serial order keeps the first
    // min(gt, 511) gt groups, then the first 511 - that many eq groups, both in ascending g.
    if (tid == 0) { sh_gt = 0; sh_eq = 0; }
    __syncthreads();
    int c_gt = 0, c_eq = 0;
    for (int g = tid; g < groups; g += 256) {
        uint32_t key = c3_key(row_scores[g]);
        c_gt += (key > thresh);
        c_eq += (key == thresh);
    }
    atomicAdd(&sh_gt, c_gt);
    atomicAdd(&sh_eq, c_eq);
    __syncthreads();
    const int n_gt = min(sh_gt, 511);    // gt groups emitted
    const int n_eq = 511 - n_gt;         // at most this many eq groups emitted
    const int base = member + 1;         // group entries start after the tail

    // Emission in 256-group chunks, ascending g. Per chunk: warp ballots of the gt and eq flags, popc of the lanes
    // below, and the eight warp totals prefix-summed from shared memory. Every thread runs the same chunk loop, since a
    // ballot needs the whole warp, and the scores of four chunks are loaded together to overlap their latency.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nchunks = (groups + 255) / 256;
    int run_gt = 0, run_eq = 0;
    for (int c0 = 0; c0 < nchunks; c0 += 4) {
        float sv[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int g = (c0 + u) * 256 + tid;
            sv[u] = (c0 + u < nchunks && g < groups) ? row_scores[g] : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            if (c0 + u >= nchunks) break;   // uniform across the block
            const int g = (c0 + u) * 256 + tid;
            const bool valid = g < groups;
            const uint32_t key = c3_key(sv[u]);
            const bool f_gt = valid && key > thresh;
            const bool f_eq = valid && key == thresh;
            const unsigned m_gt = __ballot_sync(0xffffffffu, f_gt);
            const unsigned m_eq = __ballot_sync(0xffffffffu, f_eq);
            if (lane == 0) { wcnt_gt[warp] = __popc(m_gt); wcnt_eq[warp] = __popc(m_eq); }
            __syncthreads();
            int w_gt = 0, w_eq = 0, t_gt = 0, t_eq = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                if (w < warp) { w_gt += wcnt_gt[w]; w_eq += wcnt_eq[w]; }
                t_gt += wcnt_gt[w];
                t_eq += wcnt_eq[w];
            }
            if (f_gt) {
                const int slot = run_gt + w_gt + __popc(m_gt & ((1u << lane) - 1u));
                if (slot < n_gt) hy4_idx_emit_group(row_idx, base + 4 * slot, g);
            }
            if (f_eq) {
                const int slot = run_eq + w_eq + __popc(m_eq & ((1u << lane) - 1u));
                if (slot < n_eq) hy4_idx_emit_group(row_idx, base + 4 * (n_gt + slot), g);
            }
            run_gt += t_gt;
            run_eq += t_eq;
            __syncthreads();
        }
    }
    if (tid == 0) {
        int sel = n_gt + min(sh_eq, n_eq);
        int count = base + 4 * sel;
        ((int*)meta)[2*r + 1] = count < 2048 ? count : 2048;
    }
}

extern "C" cudaError_t gb_hy4_index_select_fast(
    const void* qr, const void* qw, const void* x, const void* hw, const void* pool,
    const void* cs, const void* sn, const void* slots, const void* pos,
    void* idx_q, void* scores, void* indices, void* meta,
    int rows, int hidden, int cap, int score_tc, void* stream) {
    if (rows <= 0) return cudaSuccess;
    // Step1 q kernel: prefill batches take the 64-row WMMA tiles (score_tc is set from the outer chunk's row count,
    // so every index batch of a prefill chunk takes the same arm, including its small tail piece); decode and
    // sub-16 batches keep the four-row scalar kernel untouched.
    if (score_tc || rows >= 16) {
        hy4_idx_q_tc_kernel<<<dim3((rows + HY4_TC_BM - 1) / HY4_TC_BM, 16), 256, 0, (cudaStream_t)stream>>> (
            qr, qw, cs, sn, pos, idx_q, meta, rows, cap);
    } else {
        hy4_idx_q_kernel<<<dim3((rows + 3) / 4, 16), 256, 0, (cudaStream_t)stream>>> (
            qr, qw, cs, sn, pos, idx_q, meta, rows, cap);
    }
    // Step2 score kernel: tensor-core tiles for prefill batches (score_tc, rows >= 16), the scalar kernel otherwise.
    int max_groups = (cap + 3) / 4;
    if (score_tc && rows >= 16) {
        if (rows <= HY4_SW_MAX_ROWS)
            hy4_idx_head_weights_kernel<<<dim3((rows + 7) / 8), 256, 0, (cudaStream_t)stream>>> (
                x, hw, pos, rows, hidden, cap);
        int tiles = (max_groups + 31) / 32;
        dim3 grid(tiles < 128 ? tiles : 128, (rows + 7) / 8);
        hy4_idx_score_tc_kernel<<<grid, 256, 0, (cudaStream_t)stream>>> (
            idx_q, pool, x, hw, slots, pos, scores, rows, hidden, cap);
    } else {
        int yblocks = max_groups > 8 ? 128 : ( (max_groups + 7)/8 < 1 ? 1 : (max_groups +7)/8 );
        if (yblocks > 128) yblocks = 128;
        if (yblocks < 1) yblocks = 1;
        hy4_idx_score_kernel<<<dim3(rows, yblocks), 256, 0, (cudaStream_t)stream>>> (
            idx_q, pool, x, hw, slots, pos, scores, rows, hidden, cap);
    }
    // Step3 top kernel
    hy4_idx_top511_radix_kernel<<<rows, 256, 0, (cudaStream_t)stream>>> (
        pos, scores, indices, meta, rows, cap);
    return cudaGetLastError();
}
