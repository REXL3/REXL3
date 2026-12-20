// gb-nvcc: --fmad=false
// MiniCPM5-MoE's strict-fp32 sigmoid router (`src/minicpm5_router.rs`). The gate projection is a fp32 linear over bf16
// rows; selection is sigmoid score, fp32 correction bias for choice only, deterministic top-16, then renormalised
// unbiased sigmoid weights scaled by 3.66. A row is handled in an order fixed by the shapes alone, never by the other
// rows in the launch.
//
// The logits dot product is one warp per (row, expert): lane l owns hidden columns l, l + 32, ... in ascending order
// with one explicitly rounded fmaf per column, then the 32 partial sums fold pairwise at offsets 16, 8, 4, 2, 1. The
// Rust host mirror in `minicpm5_router.rs` repeats exactly that order, so device and host bits can be compared directly.
// The sigmoid uses the same fixed polynomial in both places rather than the two platforms' different libm expf routines;
// it is within about 2 fp32 ulps of exp over the clamped range, far inside the router's 1e-6 oracle tolerance.
#include "common.cuh"

namespace {

constexpr int M5_WARPS = 4;
constexpr int M5_MAX_EXPERTS = 160;
constexpr int M5_HIDDEN = 2048;
constexpr int M5_TILE_ROWS = 8;
constexpr int M5_TILE_EXPERTS = 8;
constexpr int M5_TILE_THREADS = 1024;
constexpr int M5_TILE_X_BYTES = M5_TILE_ROWS * M5_HIDDEN * 2;
constexpr int M5_TILE_SMEM_BYTES = M5_TILE_X_BYTES + M5_TILE_EXPERTS * M5_HIDDEN * 4;
constexpr int M5_SEQ_ROWS = 16;
constexpr int M5_SEQ_EXPERT_GROUPS = 4;
constexpr int M5_SEQ_THREADS = 256;
constexpr int M5_SEQ_SMEM_BYTES = M5_SEQ_ROWS * M5_HIDDEN * 2 + 4 * M5_HIDDEN * 4;
constexpr int M5_SELECT_WARPS = 4;

__device__ __forceinline__ float m5_bf16(unsigned short v) { return __uint_as_float((unsigned int)v << 16); }

// exp(x) for x clamped to [-80, 80]: round-to-nearest-even range reduction over ln2, then a degree-7 Taylor polynomial
// on the reduced interval. Every operation is written out and no contraction is allowed, so CUDA and the Rust mirror
// round the same operations in the same order. The clamp covers every finite router logit that can affect a fp32 sigmoid.
__device__ __forceinline__ float m5_exp(float x) {
    if (isnan(x)) return x;
    if (x < -80.0f) {
        x = -80.0f;
    } else if (x > 80.0f) {
        x = 80.0f;
    }
    const float nf = rintf(x * 1.4426950408889634f);
    const int n = (int)nf;
    float t = x - nf * 0.693359375f;
    t = t - nf * -0.00021219444005469057f;
    float p = 0.0001984126984126984f; // 1 / 7!
    p = 0.001388888888888889f + t * p; // 1 / 6!
    p = 0.008333333333333333f + t * p; // 1 / 5!
    p = 0.041666666666666664f + t * p; // 1 / 4!
    p = 0.16666666666666666f + t * p; // 1 / 3!
    p = 0.5f + t * p;
    p = 1.0f + t * p;
    p = 1.0f + t * p;
    return p * __int_as_float((n + 127) << 23);
}

__device__ __forceinline__ float m5_sigmoid(float x) { return 1.0f / (1.0f + m5_exp(-x)); }

__global__ void __launch_bounds__(M5_WARPS * 32) m5_router_logits_k(const unsigned short* __restrict__ x,
                                                                    const float* __restrict__ gate, float* __restrict__ logits,
                                                                    int rows, int hidden, int experts) {
    const int lane = threadIdx.x & 31;
    const int task = blockIdx.x * M5_WARPS + (threadIdx.x >> 5);
    if (task >= rows * experts) return;
    const int row = task / experts;
    const int expert = task - row * experts;
    const unsigned short* xr = x + (size_t)row * hidden;
    const float* gr = gate + (size_t)expert * hidden;
    float acc = 0.0f;
    for (int j = lane; j < hidden; j += 32) acc = fmaf(m5_bf16(xr[j]), gr[j], acc);
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, acc, off);
        if (lane < off) acc = acc + other;
    }
    if (lane == 0) logits[(size_t)row * experts + expert] = acc;
}

// Narrow tile: eight rows x eight experts. Every output dot is the scalar kernel's exact lane-strided fmaf chain and
// 16/8/4/2/1 fold; only the source of the unchanged input bits moves from repeated global-memory reads to one staged
// tile. Rows or experts outside the tile are zero-filled and never stored. At MiniCPM5's 160 experts this cuts gate
// reads by the eight rows of the tile and x reads by the eight experts of the tile.
__global__ void __launch_bounds__(M5_TILE_THREADS, 1) m5_router_logits_tile_k(const unsigned short* __restrict__ x,
                                                                              const float* __restrict__ gate,
                                                                              float* __restrict__ logits, int rows, int experts) {
    extern __shared__ unsigned char smem[];
    unsigned short* xs = reinterpret_cast<unsigned short*>(smem);
    float* gs = reinterpret_cast<float*>(smem + M5_TILE_X_BYTES);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0 = blockIdx.x * M5_TILE_ROWS;
    const int e0 = blockIdx.y * M5_TILE_EXPERTS;

    // x as uint4 pieces: eight rows x 256 pieces, two iterations for 1,024 threads.
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* xs4 = reinterpret_cast<uint4*>(xs);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * M5_TILE_THREADS + tid;
        const int rr = idx >> 8;
        const int c = idx & 255;
        const int row = r0 + rr;
        xs4[rr * 256 + c] = row < rows ? x4[(size_t)row * 256 + c] : make_uint4(0u, 0u, 0u, 0u);
    }

    // gate as uint4 pieces: eight experts x 512 pieces, four iterations. The copies preserve the fp32 bits exactly.
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    uint4* gs4 = reinterpret_cast<uint4*>(gs);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * M5_TILE_THREADS + tid;
        const int ee = idx >> 9;
        const int c = idx & 511;
        const int expert = e0 + ee;
        gs4[ee * 512 + c] = expert < experts ? g4[(size_t)expert * 512 + c] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // Warp w owns row w & 7 at expert w / 8 and the same row at expert w / 8 + 4. The two independent output chains
    // are interleaved; each chain itself keeps the exact ascending fmaf order of the scalar kernel.
    const int rr = warp & (M5_TILE_ROWS - 1);
    const int ee0 = warp >> 3;
    const int row = r0 + rr;
    if (row < rows && e0 + ee0 + 4 < experts) {
        const unsigned short* xr = xs + rr * M5_HIDDEN;
        const float* g0 = gs + ee0 * M5_HIDDEN;
        const float* g1 = gs + (ee0 + 4) * M5_HIDDEN;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int j = lane; j < M5_HIDDEN; j += 32) {
            const float xv = m5_bf16(xr[j]);
            acc0 = fmaf(xv, g0[j], acc0);
            acc1 = fmaf(xv, g1[j], acc1);
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o0 = __shfl_down_sync(0xffffffffu, acc0, off);
            const float o1 = __shfl_down_sync(0xffffffffu, acc1, off);
            if (lane < off) {
                acc0 = acc0 + o0;
                acc1 = acc1 + o1;
            }
        }
        if (lane == 0) {
            logits[(size_t)row * experts + e0 + ee0] = acc0;
            logits[(size_t)row * experts + e0 + ee0 + 4] = acc1;
        }
    } else if (row < rows) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ee = ee0 + half * 4;
            const int expert = e0 + ee;
            if (expert < experts) {
                const unsigned short* xr = xs + rr * M5_HIDDEN;
                const float* gr = gs + ee * M5_HIDDEN;
                float acc = 0.0f;
                for (int j = lane; j < M5_HIDDEN; j += 32) acc = fmaf(m5_bf16(xr[j]), gr[j], acc);
                for (int off = 16; off > 0; off >>= 1) {
                    const float other = __shfl_down_sync(0xffffffffu, acc, off);
                    if (lane < off) acc = acc + other;
                }
                if (lane == 0) logits[(size_t)row * experts + expert] = acc;
            }
        }
    }
}

// Wide-row variant: one block keeps 16 x rows resident for its whole quarter of the expert list and restages only
// four expert rows at a time. The dot loop and reduction remain instruction-for-instruction the scalar kernel's. Four
// expert-group blocks cover the same 16-row strip, so x is read at most four times (instead of once per expert) while
// gate reads drop by the 16 rows of the strip.
__global__ void __launch_bounds__(M5_SEQ_THREADS, 1) m5_router_logits_wide_k(const unsigned short* __restrict__ x,
                                                                              const float* __restrict__ gate,
                                                                              float* __restrict__ logits, int rows, int experts) {
    extern __shared__ unsigned char smem[];
    unsigned short* xs = reinterpret_cast<unsigned short*>(smem);
    float* gs = reinterpret_cast<float*>(smem + M5_SEQ_ROWS * M5_HIDDEN * 2);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0 = blockIdx.x * M5_SEQ_ROWS;
    const int per = (experts + M5_SEQ_EXPERT_GROUPS - 1) / M5_SEQ_EXPERT_GROUPS;
    const int e_begin = blockIdx.y * per;
    const int e_end = min(experts, e_begin + per);
    if (e_begin >= e_end) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* xs4 = reinterpret_cast<uint4*>(xs);
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = it * M5_SEQ_THREADS + tid;
        const int rr = idx >> 8;  // 256 uint4 pieces of one 4,096-byte bf16 row
        const int c = idx & 255;
        const int row = r0 + rr;
        xs4[rr * 256 + c] = row < rows ? x4[(size_t)row * 256 + c] : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    uint4* gs4 = reinterpret_cast<uint4*>(gs);
    for (int eb = e_begin; eb < e_end; eb += 4) {
        const int ne = min(4, e_end - eb);
        // Four staged expert rows: 2,048 uint4 pieces. Invalid tail rows are zero-filled but never stored.
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * M5_SEQ_THREADS + tid;
            const int ee = idx >> 9;
            const int c = idx & 511;
            gs4[ee * 512 + c] = ee < ne ? g4[(size_t)(eb + ee) * 512 + c] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Two warps own each of the four staged experts, covering rows 0..7 and 8..15 of the tile. The eight row chains
        // in one warp are independent outputs; interleaving them does not reorder any chain's own sum.
        {
            const int ee = warp >> 1;
            const int rg = warp & 1;
            if (ee < ne) {
                const float* gr = gs + ee * M5_HIDDEN;
                float acc[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
                for (int j = lane; j < M5_HIDDEN; j += 32) {
                    const float gv = gr[j];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const int rr = rg * 8 + c;
                        acc[c] = fmaf(m5_bf16(xs[rr * M5_HIDDEN + j]), gv, acc[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    for (int off = 16; off > 0; off >>= 1) {
                        const float other = __shfl_down_sync(0xffffffffu, acc[c], off);
                        if (lane < off) acc[c] = acc[c] + other;
                    }
                    const int row = r0 + rg * 8 + c;
                    if (lane == 0 && row < rows) logits[(size_t)row * experts + eb + ee] = acc[c];
                }
            }
        }
        __syncthreads();
    }
}

// One warp owns one row. Finite keys use a warp-parallel form of the same deterministic maximum: an exactly equal key
// keeps the lower id. NaN keys take the original ascending-scan order because unordered comparisons make that order
// observable. The bias participates only in the choice key: the weight gathered after selection is the unbiased sigmoid score.
__global__ void __launch_bounds__(M5_SELECT_WARPS * 32) m5_router_select_k(const float* __restrict__ logits,
                                                                            const float* __restrict__ bias, int* __restrict__ pick,
                                                                            float* __restrict__ wts, float scale, int rows, int experts,
                                                                            int top_k) {
    __shared__ float scores_sh[M5_SELECT_WARPS][M5_MAX_EXPERTS];
    __shared__ float keys_sh[M5_SELECT_WARPS][M5_MAX_EXPERTS];
    __shared__ int sel_sh[M5_SELECT_WARPS][M5_MAX_EXPERTS];
    __shared__ unsigned char chosen_sh[M5_SELECT_WARPS][M5_MAX_EXPERTS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * M5_SELECT_WARPS + warp;
    if (row >= rows) return;
    float* scores = scores_sh[warp];
    float* keys = keys_sh[warp];
    int* sel = sel_sh[warp];
    unsigned char* chosen = chosen_sh[warp];
    const float* lr = logits + (size_t)row * experts;

    // Five strided experts a lane.  Each sigmoid and bias addition is the scalar kernel's operation for that expert;
    // they are independent experts, so performing them in parallel cannot change a bit.
    bool any_nan = false;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int e = lane + 32 * j;
        if (e < experts) {
            const float sc = m5_sigmoid(lr[e]);
            const float key = sc + bias[e];
            scores[e] = sc;
            keys[e] = key;
            chosen[e] = 0;
            any_nan = any_nan || isnan(key);
        }
    }
    __syncwarp();
    const bool parallel = __ballot_sync(0xffffffffu, any_nan) == 0;

    if (parallel) {
        // For finite keys the scalar ascending scan is exactly the associative lexicographic maximum of (key, lower
        // expert id).  Five compact bitmasks replicate the chosen set in every lane; 16 shuffle reductions combine
        // the lanes. Exact key equality still keeps the lower id. NaN keys take the scalar path below because NaN's
        // unordered comparisons make the legacy scan order observable.
        uint32_t used[5] = {0u, 0u, 0u, 0u, 0u};
        for (int slot = 0; slot < top_k; ++slot) {
            float best = -INFINITY;
            int best_e = -1;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int e = lane + 32 * j;
                if (e < experts && (used[j] & (1u << lane)) == 0u) {
                    const float v = keys[e];
                    if (best_e < 0 || v > best || (v == best && e < best_e)) {
                        best = v;
                        best_e = e;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, best, off);
                const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
                if (oe >= 0 && (best_e < 0 || ov > best || (ov == best && oe < best_e))) {
                    best = ov;
                    best_e = oe;
                }
            }
            best_e = __shfl_sync(0xffffffffu, best_e, 0);
            used[best_e >> 5] |= 1u << (best_e & 31);
            if (lane == 0) sel[slot] = best_e;
        }
    } else if (lane == 0) {
        // Bit-for-bit fallback for NaN keys: the original ascending scan, including the original unordered-comparison
        // behaviour. This path is cold for finite router inputs and exists so the kernel has no changed edge case.
        for (int slot = 0; slot < top_k; ++slot) {
            float best = -INFINITY;
            int best_e = -1;
            for (int e = 0; e < experts; ++e) {
                if (chosen[e]) continue;
                const float v = keys[e];
                if (best_e < 0 || v > best || (v == best && e < best_e)) {
                    best = v;
                    best_e = e;
                }
            }
            chosen[best_e] = 1;
            sel[slot] = best_e;
        }
    }
    __syncwarp();

    // The denominator's 16 additions remain in ascending slot order in one lane.  Only the independent output stores
    // and their per-slot division/multiplication are spread over lanes.
    float denominator = 0.0f;
    if (lane == 0) {
        float sum = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) sum = sum + scores[sel[slot]];
        denominator = sum + 1e-20f;
    }
    denominator = __shfl_sync(0xffffffffu, denominator, 0);
    int* pr = pick + (size_t)row * top_k;
    float* wr = wts + (size_t)row * top_k;
    for (int slot = lane; slot < top_k; slot += 32) {
        const int e = sel[slot];
        pr[slot] = e;
        wr[slot] = (scores[e] / denominator) * scale;
    }
}

}  // namespace

// x bf16 [rows, hidden], gate f32 [experts, hidden], logits f32 [rows, experts]. Zero rows is a no-op.
GB_EXPORT int gb_m5_router_logits_f32(const void* x, const void* gate, void* logits, int rows, int hidden, int experts,
                                      void* stream) {
    if (rows < 0 || hidden < 1 || experts < 1 || experts > M5_MAX_EXPERTS) return 1;
    if (rows == 0) return 0;
    if (!x || !gate || !logits) return 1;
    const long long tasks = (long long)rows * experts;
    if (tasks > (long long)INT_MAX * M5_WARPS) return 1;
    const bool aligned = ((uintptr_t)x & 15u) == 0 && ((uintptr_t)gate & 15u) == 0;
    if (rows >= 512 && hidden == M5_HIDDEN && aligned) {
        static bool attr_wide = false;
        if (!attr_wide) {
            const cudaError_t e = cudaFuncSetAttribute(m5_router_logits_wide_k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       M5_SEQ_SMEM_BYTES);
            if (e != cudaSuccess) return (int)e;
            attr_wide = true;
        }
        dim3 grid((unsigned)((rows + M5_SEQ_ROWS - 1) / M5_SEQ_ROWS), M5_SEQ_EXPERT_GROUPS);
        m5_router_logits_wide_k<<<grid, M5_SEQ_THREADS, M5_SEQ_SMEM_BYTES, gb_stream(stream)>>>(
            (const unsigned short*)x, (const float*)gate, (float*)logits, rows, experts);
    } else if (rows >= M5_TILE_ROWS && hidden == M5_HIDDEN && aligned) {
        static bool attr_set = false;
        if (!attr_set) {
            const cudaError_t e = cudaFuncSetAttribute(m5_router_logits_tile_k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       M5_TILE_SMEM_BYTES);
            if (e != cudaSuccess) return (int)e;
            attr_set = true;
        }
        dim3 grid((unsigned)((rows + M5_TILE_ROWS - 1) / M5_TILE_ROWS),
                  (unsigned)((experts + M5_TILE_EXPERTS - 1) / M5_TILE_EXPERTS));
        m5_router_logits_tile_k<<<grid, M5_TILE_THREADS, M5_TILE_SMEM_BYTES, gb_stream(stream)>>>(
            (const unsigned short*)x, (const float*)gate, (float*)logits, rows, experts);
    } else {
        const int blocks = (int)((tasks + M5_WARPS - 1) / M5_WARPS);
        m5_router_logits_k<<<blocks, M5_WARPS * 32, 0, gb_stream(stream)>>>((const unsigned short*)x, (const float*)gate,
                                                                            (float*)logits, rows, hidden, experts);
    }
    return GB_CHECK_LAUNCH();
}

// logits f32 [rows, experts], bias f32 [experts], pick i32 and wts f32 [rows, top_k]. Zero rows is a no-op.
GB_EXPORT int gb_m5_router_select_top16(const void* logits, const void* bias, void* pick, void* wts, float scale, int rows,
                                        int experts, int top_k, void* stream) {
    if (rows < 0 || experts < 1 || experts > M5_MAX_EXPERTS || top_k < 1 || top_k > experts) return 1;
    if (rows == 0) return 0;
    if (!logits || !bias || !pick || !wts) return 1;
    const int threads = M5_SELECT_WARPS * 32;
    const int blocks = (rows + M5_SELECT_WARPS - 1) / M5_SELECT_WARPS;
    m5_router_select_k<<<blocks, threads, 0, gb_stream(stream)>>>((const float*)logits, (const float*)bias, (int*)pick,
                                                                  (float*)wts, scale, rows, experts, top_k);
    return GB_CHECK_LAUNCH();
}
