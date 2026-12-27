// gb-nvcc: --fmad=false
#include "common.cuh"
#include "cuda_caps.cuh"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int ERR_INVALID = 1;
constexpr int MT = 8;
constexpr int NC = 4;

__device__ __forceinline__ float bf2f(u16 b) { return __uint_as_float((u32)b << 16); }

__device__ __forceinline__ u32 cvt2_bf16_to_f16_b(u32 u) {
    const float f0 = bf2f(u & 0xFFFFu);
    const float f1 = bf2f(u >> 16);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const u32*>(&h);
}

__device__ __forceinline__ uint4 cvt8_bf16_to_f16_b(uint4 u) {
    return make_uint4(cvt2_bf16_to_f16_b(u.x), cvt2_bf16_to_f16_b(u.y), cvt2_bf16_to_f16_b(u.z), cvt2_bf16_to_f16_b(u.w));
}

__device__ __forceinline__ void ldsm_x4_b(u32 (&a)[4], const void* smem) {
    const u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(s));
}

__device__ __forceinline__ void mma16816_b(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg16_b(void* smem, const void* gmem, bool valid) {
    const u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit_b() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait_b() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#endif

// 2D L2 tile raster for the prefill tiles (BM=128 rows of fp16 A, BN columns of bf16 B). Linear block id `bid` in
// [0, num_m * num_n) maps to (mt, nt) by grouping `group_m` M-tiles: within a group the M-tiles stride fastest, then
// the N tiles, so every group's A stripe is reused across all N-tiles while each B tile is shared by the `group_m`
// concurrent M-tiles. `group_m` is sized from K so one group's A stays <= 16 MiB in GB10's 24 MiB L2 (each 128-row A
// tile is 128 * k * 2 = 256 * k bytes): k = 3072 -> group_m = 21 (A group = 15.75 MiB, 63 M-tiles = 3 exact groups,
// B read 3x instead of 63x), k = 13824 -> group_m = 4 (A group = 13.5 MiB). Pure block scheduling: every block runs
// the same k-order and stores the same bits, so the output is 0-ULP identical to the unswizzled grid.
__device__ __forceinline__ void prefill_tile_of(int bid, int num_m, int num_n, int k, int& mt, int& nt) {
    const int a_tile_bytes = 128 * k * 2;
    int group_m = a_tile_bytes > 0 ? (16 * 1024 * 1024) / a_tile_bytes : 8;
    if (group_m < 4) group_m = 4;
    if (group_m > 24) group_m = 24;
    const int group_size = group_m * num_n;
    const int group_id = bid / group_size;
    const int first_m = group_id * group_m;
    int gsz = num_m - first_m;
    if (gsz > group_m) gsz = group_m;
    const int in_group = bid - group_id * group_size;
    mt = first_m + in_group % gsz;
    nt = in_group / gsz;
}

// Streaming (evict-first) epilogue stores: 8-byte float2 / 4-byte half2 write-combining stores that do not keep the
// output matrix in L2, so the 221 MB L0 MLP / Engram outputs do not evict the A and B stripes the swizzle reuses.
// Same bytes and alignment as the plain stores (0-ULP bit-identical).
__device__ __forceinline__ void stcs_f2(void* p, float a, float b) {
    __stcs(reinterpret_cast<uint2*>(p), make_uint2(__float_as_uint(a), __float_as_uint(b)));
}
__device__ __forceinline__ void stcs_h2(void* p, __half2 h) {
    const u32 bits = *reinterpret_cast<const u32*>(&h);
    __stcs(reinterpret_cast<unsigned int*>(p), bits);
}

__global__ void __launch_bounds__(128) bf16_mma_k(const __half* __restrict__ x,
                                                  const u16* __restrict__ w,
                                                  void* __restrict__ y,
                                                  int m,
                                                  int k,
                                                  int n,
                                                  int y_f32) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 64;
    __shared__ __align__(128) __half sa[BM * BK];
    __shared__ __align__(128) uint4 sb[BN * 8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lc = lane >> 4;

    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    const int col = n0 + warp * 8 + 2 * t;

    float acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[mt][c] = 0.0f;

    for (int k_base = 0; k_base < k; k_base += BK) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + tid;
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gr = m0 + r;
            const int dst_off = r * BK + ((c ^ (r & 7)) << 3);
            *reinterpret_cast<uint4*>(sa + dst_off) =
                (gr < m) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr * k + k_base + c * 8))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + tid;
            const int nr = idx >> 3;
            const int c = idx & 7;
            const int gn = n0 + nr;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + (size_t)gn * k + k_base + c * 8));
            sb[nr * 8 + (c ^ (nr & 7))] = cvt8_bf16_to_f16_b(raw);
        }
        __syncthreads();

        const int nr = warp * 8 + g;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            u32 a0[4], a1[4];
            const int r0 = lr;
            const int r1 = 16 + lr;
            const int c = ks * 2 + lc;
            ldsm_x4_b(a0, sa + r0 * BK + ((c ^ (r0 & 7)) << 3));
            ldsm_x4_b(a1, sa + r1 * BK + ((c ^ (r1 & 7)) << 3));
            const u32* p0 = reinterpret_cast<const u32*>(&sb[nr * 8 + ((ks * 2) ^ (nr & 7))]);
            const u32* p1 = reinterpret_cast<const u32*>(&sb[nr * 8 + ((ks * 2 + 1) ^ (nr & 7))]);
            const u32 b[2] = {p0[t], p1[t]};
            mma16816_b(acc[0], a0, b);
            mma16816_b(acc[1], a1, b);
        }
        __syncthreads();
    }

    if (col < n) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = m0 + mt * 16 + g;
            const int r1 = r0 + 8;
            if (y_f32) {
                float* yf = static_cast<float*>(y);
                if (r0 < m) *reinterpret_cast<float2*>(yf + (size_t)r0 * n + col) = make_float2(acc[mt][0], acc[mt][1]);
                if (r1 < m) *reinterpret_cast<float2*>(yf + (size_t)r1 * n + col) = make_float2(acc[mt][2], acc[mt][3]);
            } else {
                __half* yh = static_cast<__half*>(y);
                if (r0 < m) *reinterpret_cast<__half2*>(yh + (size_t)r0 * n + col) = __floats2half2_rn(acc[mt][0], acc[mt][1]);
                if (r1 < m) *reinterpret_cast<__half2*>(yh + (size_t)r1 * n + col) = __floats2half2_rn(acc[mt][2], acc[mt][3]);
            }
        }
    }
}

// Prefill specialization: BM=128, BN=64, BK=64, 256 threads (8 warps = 4 m-blocks x 2 n-blocks). Each warp owns a
// 32x32 output tile (2 mma m16 tiles x 4 mma n8 tiles). Same BK=64 k-step and same ks=0..3 mma16816 accumulation order as
// bf16_mma_k, so every output element is bit-identical to the old path, while each BF16 weight matrix is re-read m/128
// times instead of m/32 (4x less weight traffic).
//
// sm_80+: 2-stage cp.async.cg double buffer. sa[2] (2 x 128*64 fp16 = 32 KiB) and sb[2] (2 x 64*8 uint4 raw BF16 = 16 KiB)
// make 48 KiB of static smem. Each stage's A rows and raw BF16 B chunks stream in through cp.async.cg by the 16-byte
// chunk; a stage's B chunks are converted BF16 -> FP16 in place (the same cvt8_bf16_to_f16_b on the same words, each thread
// converting the 2 chunks it copied) after cp_async_wait, so the fragments the mma consumes and their accumulation order
// are bit-identical to the single-buffer build while HBM weight/activation loads overlap the previous stage's mma work.
// The pre-sm_80 build keeps the original synchronous __ldg loads (stage 0 only).
__global__ void __launch_bounds__(256, 2) bf16_mma_prefill_k(const __half* __restrict__ x,
                                                            const u16* __restrict__ w,
                                                            void* __restrict__ y,
                                                            int m,
                                                            int k,
                                                            int n,
                                                            int y_f32) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WARP_M = 2;  // 16-row mma tiles per warp -> 32 rows
    constexpr int WARP_N = 4;  // 8-col mma tiles per warp -> 32 cols
    static_assert(2 * BM * BK * (int)sizeof(__half) + 2 * BN * 8 * (int)sizeof(uint4) <= 48 * 1024, "static smem <= 48 KiB");
    __shared__ __align__(128) __half sa[2][BM * BK];
    __shared__ __align__(128) uint4 sb[2][BN * 8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lc = lane >> 4;

    const int warp_m = warp >> 1;  // 0..3
    const int warp_n = warp & 1;   // 0..1
    // 1D grid of num_m * num_n blocks, K-aware 2D L2 raster: a group of group_m M-tiles (whose 128 x k fp16 A stripes
    // stay <= 16 MiB in L2) is swept N-fastest with the M-tiles fastest inside each N tile, so A stays resident across
    // all N tiles and each B tile is read once per group instead of once per M tile.
    const int num_m = (m + BM - 1) / BM;
    const int num_n = (n + BN - 1) / BN;
    int mt, nt;
    prefill_tile_of(blockIdx.x, num_m, num_n, k, mt, nt);
    const int m0 = mt * BM;
    const int n0 = nt * BN;

    float acc[WARP_M][WARP_N][4];
#pragma unroll
    for (int mt = 0; mt < WARP_M; ++mt)
#pragma unroll
        for (int nt = 0; nt < WARP_N; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    // The 4 ks tiles of one BK=64 stage: the same ldsm / mma order as the single-buffer build, on the stage's smem.
    auto compute_stage = [&](const __half* sas, const uint4* sbs) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            u32 a[WARP_M][4];
#pragma unroll
            for (int mt = 0; mt < WARP_M; ++mt) {
                const int r = warp_m * 32 + mt * 16 + lr;
                const int c = ks * 2 + lc;
                ldsm_x4_b(a[mt], sas + r * BK + ((c ^ (r & 7)) << 3));
            }
#pragma unroll
            for (int nt = 0; nt < WARP_N; ++nt) {
                const int nr = warp_n * 32 + nt * 8 + g;
                const u32* p0 = reinterpret_cast<const u32*>(&sbs[nr * 8 + ((ks * 2) ^ (nr & 7))]);
                const u32* p1 = reinterpret_cast<const u32*>(&sbs[nr * 8 + ((ks * 2 + 1) ^ (nr & 7))]);
                const u32 b[2] = {p0[t], p1[t]};
#pragma unroll
                for (int mt = 0; mt < WARP_M; ++mt) mma16816_b(acc[mt][nt], a[mt], b);
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nk = k / BK;
    // One K tile into stage `s`: 128 rows x 8 uint4 chunks of A (4 iterations of 256 threads) and 64 rows x 8 uint4 chunks
    // of raw BF16 B (2 iterations), each chunk one cp.async.cg. Rows past m are zero-filled (src-size 0).
    auto issue_stage = [&](int s, int kb) {
        const int k_base = kb * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gr = m0 + r;
            const bool ok = gr < m;
            const int dst_off = r * BK + ((c ^ (r & 7)) << 3);
            const __half* src = x + (size_t)(ok ? gr : 0) * k + k_base + c * 8;
            cp_async_cg16_b(sa[s] + dst_off, src, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 3;
            const int c = idx & 7;
            const int gn = n0 + nr;
            cp_async_cg16_b(&sb[s][nr * 8 + (c ^ (nr & 7))], w + (size_t)gn * k + k_base + c * 8, true);
        }
        cp_async_commit_b();
    };

    // Two groups stay in flight: the current tile's (retired by wait<1>) and the next tile's (loading during the mma work).
    if (nk > 0) {
        issue_stage(0, 0);
        if (nk > 1) issue_stage(1, 1);
        else cp_async_commit_b();  // placeholder so wait<1> always retires the current stage's group
    }
#pragma unroll 1
    for (int kb = 0; kb < nk; ++kb) {
        const int s = kb & 1;
        cp_async_wait_b<1>();  // stage s has landed; the other group may still be in flight
        // Convert this thread's own 2 B chunks BF16 -> FP16 in place, before the barrier publishes the stage.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 3;
            const int c = idx & 7;
            const int dst = nr * 8 + (c ^ (nr & 7));
            sb[s][dst] = cvt8_bf16_to_f16_b(sb[s][dst]);
        }
        __syncthreads();  // stage s's A and FP16 B visible to all; the other stage's previous readers are done
        compute_stage(sa[s], sb[s]);
        if (kb + 2 < nk) {
            __syncthreads();  // every warp has finished reading stage s before it is refilled
            issue_stage(s, kb + 2);
        } else {
            cp_async_commit_b();  // keep the group count balanced for the next wait<1>
        }
    }
#else
    for (int k_base = 0; k_base < k; k_base += BK) {
        // 128 rows x 8 uint4 chunks = 1024 uint4, 4 iterations of 256 threads.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gr = m0 + r;
            const int dst_off = r * BK + ((c ^ (r & 7)) << 3);
            *reinterpret_cast<uint4*>(sa[0] + dst_off) =
                (gr < m) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr * k + k_base + c * 8))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        // 64 rows x 8 uint4 chunks = 512 uint4, 2 iterations of 256 threads.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 3;
            const int c = idx & 7;
            const int gn = n0 + nr;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + (size_t)gn * k + k_base + c * 8));
            sb[0][nr * 8 + (c ^ (nr & 7))] = cvt8_bf16_to_f16_b(raw);
        }
        __syncthreads();
        compute_stage(sa[0], sb[0]);
        __syncthreads();
    }
#endif

#pragma unroll
    for (int nt = 0; nt < WARP_N; ++nt) {
        const int col = n0 + warp_n * 32 + nt * 8 + 2 * t;
        if (col < n) {
#pragma unroll
            for (int mt = 0; mt < WARP_M; ++mt) {
                const int r0 = m0 + warp_m * 32 + mt * 16 + g;
                const int r1 = r0 + 8;
                if (y_f32) {
                    float* yf = static_cast<float*>(y);
                    if (r0 < m) stcs_f2(yf + (size_t)r0 * n + col, acc[mt][nt][0], acc[mt][nt][1]);
                    if (r1 < m) stcs_f2(yf + (size_t)r1 * n + col, acc[mt][nt][2], acc[mt][nt][3]);
                } else {
                    __half* yh = static_cast<__half*>(y);
                    if (r0 < m) stcs_h2(yh + (size_t)r0 * n + col, __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]));
                    if (r1 < m) stcs_h2(yh + (size_t)r1 * n + col, __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]));
                }
            }
        }
    }
}

// Prefill specialization for 128-wide N tiles (q_a N=1024, latent_down N=1536, latent_up N=3072): BM=128, BN=128, BK=32,
// 256 threads (8 warps = 4 m-blocks x 2 n-blocks). Each warp owns a 32x64 output tile (2 mma m16 tiles x 8 mma n8 tiles =
// 64 fp32 accumulators). Same ascending m16n8k16 (k_step = 16) accumulation order as bf16_mma_k / bf16_mma_prefill_k: a
// BK=32 stage runs the exact two k-steps (0..15, 16..31) that a BK=64 stage runs in its first and second half, so every
// output element is bit-identical (0-ULP) to both while each BF16 weight matrix is re-read m/128 times and there are half
// as many n-blocks as BN=64 (2x the arithmetic intensity; 4x less A traffic per byte of weights).
//
// sm_80+: 3-stage cp.async.cg ring, 48 KiB static smem total (exactly the 48 KiB static limit, no opt-in needed):
//   sa[3][128*32] fp16 = 24 KiB, sb[3][128*32] raw bf16 converted to fp16 in place = 24 KiB.
// 2 * (49152 + 1024 reserved) = 100,352 B <= 99 KiB (101,376 B) per SM on GB10, so __launch_bounds__(256, 2)
// still runs 2 blocks/SM = 16 warps/SM. With 3 stages the single barrier per K tile (after wait + B conversion)
// also proves every warp finished computing the stage from the previous iteration, so the prefetch two tiles ahead
// (into stage (kb+2)%3 == (kb-1)%3) can be issued right after that barrier, with no second barrier, while the current
// stage computes and 2 cp.async groups (kb+1 and kb+2) stay in flight. That halves the barriers (2 -> 1 per K tile:
// 192 -> 96 at k = 3072) and keeps the same 0-ULP mma order (each K tile is still consumed in ascending order on the
// same fragments), so the output is bit-identical to bf16_mma_k / bf16_mma_prefill_k.
// Grid is 1D (num_m * num_n) with the K-aware 2D L2 raster `prefill_tile_of` (M-tiles fastest inside a group, N next),
// so a group's A stripes stay in L2 across all N tiles and each B tile is read once per group instead of once per M
// tile. Epilogue stores use evict-first streaming stores so output writes do not evict those A/B stripes.
// A BK=32 row is 64 B = 4 16-byte chunks; chunk c of row r lives at chunk c ^ ((r >> 1) & 3). With a 64-byte row stride
// (16 banks = 4 chunk groups) the bank group of a chunk is ((r & 1) * 4 + phys) mod 8, so the 8 consecutive rows of an
// ldmatrix phase (and of a B fragment) map to 8 distinct chunk groups -> zero shared-memory bank conflicts.
// The pre-sm_80 build keeps the synchronous __ldg loads (stage 0 only).
__global__ void __launch_bounds__(256, 2) bf16_mma_prefill_128_k(const __half* __restrict__ x,
                                                                const u16* __restrict__ w,
                                                                void* __restrict__ y,
                                                                int m,
                                                                int k,
                                                                int n,
                                                                int y_f32) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int ST = 3;      // 3-stage cp.async ring; 48 KiB static smem keeps 2 CTAs/SM on GB10
    constexpr int WARP_M = 2;  // 16-row mma tiles per warp -> 32 rows (4 warp rows x 32 = 128)
    constexpr int WARP_N = 8;  // 8-col mma tiles per warp -> 64 cols (2 warp cols x 64 = 128)
    static_assert(ST * BM * BK * (int)sizeof(__half) + ST * BN * 4 * (int)sizeof(uint4) <= 48 * 1024, "static smem <= 48 KiB");
    __shared__ __align__(128) __half sa[ST][BM * BK];
    __shared__ __align__(128) uint4 sb[ST][BN * 4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lc = lane >> 4;

    const int warp_m = warp >> 1;  // 0..3
    const int warp_n = warp & 1;   // 0..1
    // 1D grid of num_m * num_n blocks, K-aware 2D L2 raster (see prefill_tile_of): mt fastest inside a group, then nt.
    const int num_m = (m + BM - 1) / BM;
    const int num_n = (n + BN - 1) / BN;
    int mt, nt;
    prefill_tile_of(blockIdx.x, num_m, num_n, k, mt, nt);
    const int m0 = mt * BM;
    const int n0 = nt * BN;

    float acc[WARP_M][WARP_N][4];
#pragma unroll
    for (int mt = 0; mt < WARP_M; ++mt)
#pragma unroll
        for (int nt = 0; nt < WARP_N; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    // The 2 ks tiles of one BK=32 stage: same ldsm / mma order as bf16_mma_k's k-steps.
    auto compute_stage = [&](const __half* sas, const uint4* sbs) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 a[WARP_M][4];
#pragma unroll
            for (int mt = 0; mt < WARP_M; ++mt) {
                const int r = warp_m * 32 + mt * 16 + lr;
                const int c = ks * 2 + lc;
                ldsm_x4_b(a[mt], sas + r * BK + ((c ^ ((r >> 1) & 3)) << 3));
            }
#pragma unroll
            for (int nt = 0; nt < WARP_N; ++nt) {
                const int nr = warp_n * 64 + nt * 8 + g;
                const u32* p0 = reinterpret_cast<const u32*>(&sbs[nr * 4 + ((ks * 2) ^ ((nr >> 1) & 3))]);
                const u32* p1 = reinterpret_cast<const u32*>(&sbs[nr * 4 + ((ks * 2 + 1) ^ ((nr >> 1) & 3))]);
                const u32 b[2] = {p0[t], p1[t]};
#pragma unroll
                for (int mt = 0; mt < WARP_M; ++mt) mma16816_b(acc[mt][nt], a[mt], b);
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nk = k / BK;
    // One K tile into stage `s`: 128 rows x 4 uint4 chunks of A (2 iterations of 256 threads) and 128 rows x 4 uint4 chunks
    // of raw BF16 B (2 iterations), each chunk one cp.async.cg. Rows past m are zero-filled (src-size 0).
    auto issue_stage = [&](int s, int kb) {
        const int k_base = kb * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int gr = m0 + r;
            const bool ok = gr < m;
            const int dst_off = r * BK + ((c ^ ((r >> 1) & 3)) << 3);
            const __half* src = x + (size_t)(ok ? gr : 0) * k + k_base + c * 8;
            cp_async_cg16_b(sa[s] + dst_off, src, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 2;
            const int c = idx & 3;
            const int gn = n0 + nr;
            cp_async_cg16_b(&sb[s][nr * 4 + (c ^ ((nr >> 1) & 3))], w + (size_t)gn * k + k_base + c * 8, true);
        }
        cp_async_commit_b();
    };

    // Two groups stay in flight: the current tile's (retired by wait<1>) and the next tile's (loading during the mma work).
    if (nk > 0) {
        issue_stage(0, 0);
        if (nk > 1) issue_stage(1, 1);
        else cp_async_commit_b();  // placeholder so wait<1> always retires the current stage's group
    }
#pragma unroll 1
    for (int kb = 0; kb < nk; ++kb) {
        const int s = kb % ST;
        cp_async_wait_b<1>();  // stage kb has landed; only the next stage's group may still be in flight
        // Convert this thread's own 2 B chunks BF16 -> FP16 in place, before the barrier publishes the stage.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 2;
            const int c = idx & 3;
            const int dst = nr * 4 + (c ^ ((nr >> 1) & 3));
            sb[s][dst] = cvt8_bf16_to_f16_b(sb[s][dst]);
        }
        // This single barrier publishes stage s's A and FP16 B to every warp AND proves every warp has finished
        // computing iteration kb-1's stage, so stage (kb-1)%3 == (kb+2)%3 is free to refill with no second barrier.
        __syncthreads();
        if (kb + 2 < nk) {
            issue_stage((kb + 2) % ST, kb + 2);  // issued before compute: 2 groups in flight during the mma work
        } else {
            cp_async_commit_b();  // keep the group count balanced for the next wait<1>
        }
        compute_stage(sa[s], sb[s]);
    }
#else
    for (int k_base = 0; k_base < k; k_base += BK) {
        // 128 rows x 4 uint4 chunks = 512 uint4, 2 iterations of 256 threads.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int r = idx >> 2;
            const int c = idx & 3;
            const int gr = m0 + r;
            const int dst_off = r * BK + ((c ^ ((r >> 1) & 3)) << 3);
            *reinterpret_cast<uint4*>(sa[0] + dst_off) =
                (gr < m) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr * k + k_base + c * 8))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 256 + tid;
            const int nr = idx >> 2;
            const int c = idx & 3;
            const int gn = n0 + nr;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + (size_t)gn * k + k_base + c * 8));
            sb[0][nr * 4 + (c ^ ((nr >> 1) & 3))] = cvt8_bf16_to_f16_b(raw);
        }
        __syncthreads();
        compute_stage(sa[0], sb[0]);
        __syncthreads();
    }
#endif

#pragma unroll
    for (int nt = 0; nt < WARP_N; ++nt) {
        const int col = n0 + warp_n * 64 + nt * 8 + 2 * t;
        if (col < n) {
#pragma unroll
            for (int mt = 0; mt < WARP_M; ++mt) {
                const int r0 = m0 + warp_m * 32 + mt * 16 + g;
                const int r1 = r0 + 8;
                if (y_f32) {
                    float* yf = static_cast<float*>(y);
                    if (r0 < m) stcs_f2(yf + (size_t)r0 * n + col, acc[mt][nt][0], acc[mt][nt][1]);
                    if (r1 < m) stcs_f2(yf + (size_t)r1 * n + col, acc[mt][nt][2], acc[mt][nt][3]);
                } else {
                    __half* yh = static_cast<__half*>(y);
                    if (r0 < m) stcs_h2(yh + (size_t)r0 * n + col, __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]));
                    if (r1 < m) stcs_h2(yh + (size_t)r1 * n + col, __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]));
                }
            }
        }
    }
}

__global__ void bf16_linear_k(const __half* __restrict__ x, const u16* __restrict__ w, void* __restrict__ y, int m,
                              int k, int n, int y_f32) {
    const int n0 = blockIdx.y * NC;
    const int r0 = blockIdx.x * MT;
    float acc[NC][MT];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[c][i] = 0.f;

    const int rows = min(MT, m - r0);
    const int cols = min(NC, n - n0);

    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        float xv[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            xv[i] = (i < rows) ? __half2float(__ldg(&x[(size_t)(r0 + i) * k + t])) : 0.f;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < cols) {
                const float wv = bf2f(__ldg(&w[(size_t)(n0 + c) * k + t]));
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (i < rows) acc[c][i] = fmaf(xv[i], wv, acc[c][i]);
                }
            }
        }
    }
    __shared__ float sh[NC][MT][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float v = acc[c][i];
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
            if (lane == 0) sh[c][i][warp] = v;
        }
    }
    __syncthreads();
    const int nw = blockDim.x >> 5;
    if (warp < cols && lane < rows) {
        float v = 0.f;
        for (int q = 0; q < nw; ++q) v += sh[warp][lane][q];
        const int r = r0 + lane;
        const int col = n0 + warp;
        if (y_f32) {
            ((float*)y)[(size_t)r * n + col] = v;
        } else {
            ((__half*)y)[(size_t)r * n + col] = __float2half(v);
        }
    }
}

static inline bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

// Wave 5: the m <= 8 decode GEMV. One warp owns one output column. Lane L walks the uint4 chunks (8 bf16 = 16 bytes)
// L, L+32, ... of that weight row, so each warp step is one coalesced 512-byte read. Each chunk meets the matching uint4
// (8 fp16) of every activation row, which the warps of a block share through L1. bf16 has 8 significand bits and fp16
// has 11, so every product is exact in fp32 and only the fp32 accumulation order is in play. Each lane folds its chunks
// in a fixed order and an xor butterfly reduces the warp, so the result is deterministic. No shared memory and no
// __syncthreads. MR is the row capacity of the instance (1, 2, 4 or 8); rows past m are predicated off, and each row runs
// the same instructions whatever m is.
//
// GB10 (sm_121) decode tuning: one uint4 chunk is converted and folded 4 elements at a time (w[4], x[4]) instead of
// materializing wf[8] + xf[8], keeping the exact fmaf(xf[j], wf[j], acc[r]) j = 0..7 order (0-ULP, row-invariant).
// Weights stream through L1 (__ldcg), the small x rows stay in L1 (__ldg). __launch_bounds__(128, 8) caps the block
// at 64 registers so 8 blocks/SM (32 warps/SM) fit instead of 70-register blocks at 6 blocks/SM.
//
// Small-n shapes (n <= 3072, chunks >= 16: kv_a n = 576, q_a n = 1024, latent_down n = 1536, latent_up/dfly n = 3072)
// run the 2-warp K-split instance below instead:
// 256-thread blocks = 4 columns x 2 K-split warps (ks = 0, 1 take chunks c = lane + ks * 32, stride 64). Each split's
// lane-strided chain and xor butterfly are unchanged, and the two split sums are combined in fixed split order
// part[..][0] + part[..][1] after one barrier in <= 256 B of shared memory. The choice depends on (n, k) alone,
// never on m, so m = 1 and m = 8 stay bit-identical.
//
// Decode tuning: the inner K loop is branchless. The per-row x base offset is precomputed once per block as
// xoff[r] = (r < m ? r : 0) * chunks, so rows past m re-read row 0 and their accumulators are simply never stored;
// there is no `if (r < m)` in the hot loop and every row runs identical instructions whatever m is (0-ULP, row-invariant).
// MR = 4/8 unroll 4 (was 2) so four chunks' loads stay in flight per lane (four times the MLP of the 2-deep loop).
__device__ __forceinline__ void bf16x4_lo_to_f32(const uint4& u, float (&f)[4]) {
    f[0] = __uint_as_float(u.x << 16);
    f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16);
    f[3] = __uint_as_float(u.y & 0xFFFF0000u);
}

__device__ __forceinline__ void bf16x4_hi_to_f32(const uint4& u, float (&f)[4]) {
    f[0] = __uint_as_float(u.z << 16);
    f[1] = __uint_as_float(u.z & 0xFFFF0000u);
    f[2] = __uint_as_float(u.w << 16);
    f[3] = __uint_as_float(u.w & 0xFFFF0000u);
}

__device__ __forceinline__ void fp16x4_lo_to_f32(const uint4& u, float (&f)[4]) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

__device__ __forceinline__ void fp16x4_hi_to_f32(const uint4& u, float (&f)[4]) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

// One 16-byte BF16 weight chunk is converted to 8 fp32 weights ONCE per chunk (not once per row), then each row's
// activation chunk is folded in with the same per-row fmaf order as before (lo 4, then hi 4). Only the conversion
// moved: every accumulator sees exactly the same sequence of fmaf operations, so this is 0-ULP bit-identical.
template <int MR>
__device__ __forceinline__ void bf16_gemv_fma_w(const uint4& wv, const uint4* __restrict__ xrow, const int (&xoff)[MR],
                                                int c, float (&acc)[MR]) {
    float wlo[4], whi[4], xf[4];
    bf16x4_lo_to_f32(wv, wlo);
    bf16x4_hi_to_f32(wv, whi);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        // xoff[r] already clamps rows past m to row 0: no inner-loop branch, and the garbage accumulators are never stored
        const uint4 xv = __ldg(xrow + (size_t)xoff[r] + c);
        fp16x4_lo_to_f32(xv, xf);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r] = fmaf(xf[j], wlo[j], acc[r]);
        fp16x4_hi_to_f32(xv, xf);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r] = fmaf(xf[j], whi[j], acc[r]);
    }
}

// Same arithmetic as bf16_gemv_fma_w with the row activation chunks already loaded (current chunk's weights and
// activation chunks live together with the next chunk's, for the 2-stage pipeline).
template <int MR>
__device__ __forceinline__ void bf16_gemv_fma_wxv(const uint4& wv, const uint4 (&xv)[MR], float (&acc)[MR]) {
    float wlo[4], whi[4], xf[4];
    bf16x4_lo_to_f32(wv, wlo);
    bf16x4_hi_to_f32(wv, whi);
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        fp16x4_lo_to_f32(xv[r], xf);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r] = fmaf(xf[j], wlo[j], acc[r]);
        fp16x4_hi_to_f32(xv[r], xf);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r] = fmaf(xf[j], whi[j], acc[r]);
    }
}

// Software-pipelined chunk walk (c = c0, c0 + stride, ...). Chunk order and every accumulator's fmaf chain are
// unchanged (0-ULP bit-identical to the plain chunk loop). Two depths:
//   * PRELOAD_XV (MR <= 2, where the register budget holds it): 3-stage ring of (weight chunk, MR activation chunks)
//     -> two chunks (c + stride, c + 2 * stride) in flight while the current chunk's fmaf chain runs, so a DRAM load
//     has two fmaf chains to overlap instead of one.
//   * otherwise: 2-stage prefetch of the weight chunk alone (MR = 4 / 8 keep STACK: 0 under the 64- / 85-register caps).
template <int MR, bool PRELOAD_XV>
__device__ __forceinline__ void bf16_gemv_walk(const uint4* __restrict__ wrow, const uint4* __restrict__ xrow,
                                               const int (&xoff)[MR], int c0, int stride, int chunks, float (&acc)[MR]) {
    int c = c0;
    if (c >= chunks) return;
    uint4 wv = __ldcg(wrow + c);
    if constexpr (PRELOAD_XV) {
        uint4 xv[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) xv[r] = __ldg(xrow + (size_t)xoff[r] + c);
        int c1 = c + stride;
        if (c1 >= chunks) {
            bf16_gemv_fma_wxv<MR>(wv, xv, acc);
            return;
        }
        uint4 wv1 = __ldcg(wrow + c1);
        uint4 xv1[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) xv1[r] = __ldg(xrow + (size_t)xoff[r] + c1);
        for (;;) {
            const int c2 = c1 + stride;
            if (c2 >= chunks) {
                // Drain the two chunks still in flight, in ascending chunk order.
                bf16_gemv_fma_wxv<MR>(wv, xv, acc);
                bf16_gemv_fma_wxv<MR>(wv1, xv1, acc);
                return;
            }
            // Issue chunk c2 before consuming chunk c, then advance the ring (c1 -> c, c2 -> c1).
            const uint4 wv2 = __ldcg(wrow + c2);
            uint4 xv2[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) xv2[r] = __ldg(xrow + (size_t)xoff[r] + c2);
            bf16_gemv_fma_wxv<MR>(wv, xv, acc);
            wv = wv1;
            wv1 = wv2;
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                xv[r] = xv1[r];
                xv1[r] = xv2[r];
            }
            c1 = c2;
        }
    } else {
        for (int cn = c + stride; cn < chunks; cn += stride) {
            const uint4 wvn = __ldcg(wrow + cn);
            bf16_gemv_fma_w<MR>(wv, xrow, xoff, c, acc);
            wv = wvn;
            c = cn;
        }
        bf16_gemv_fma_w<MR>(wv, xrow, xoff, c, acc);
    }
}

template <int MR>
__global__ void __launch_bounds__(128, 8) bf16_gemv_vec_k(const __half* __restrict__ x,
                                                          const u16* __restrict__ w,
                                                          void* __restrict__ y,
                                                          int m,
                                                          int k,
                                                          int n,
                                                          int y_f32,
                                                          const unsigned* active) {
    // Device-predicated early stop: the gate scratch is checked before any weight or activation load, so an
    // inactive step exits the whole launch in a few cycles instead of streaming the matrix from DRAM.
    if (active != nullptr && !__ldg(active)) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nblk = (n + 3) >> 2;
    const int chunks = k >> 3;
    const uint4* xrow = reinterpret_cast<const uint4*>(x);
    int xoff[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) xoff[r] = (r < m ? r : 0) * chunks;
    // Persistent column-block grid-stride loop: every CTA walks its own cb = blockIdx.x, blockIdx.x + gridDim.x, ...
    // sequence, so all threads of a CTA execute the same iterations and each output column is produced exactly once
    // (bijection) regardless of how the launcher caps gridDim.x. No barrier in this kernel.
    for (int cb = blockIdx.x; cb < nblk; cb += gridDim.x) {
        const int col = cb * 4 + warp;
        if (col >= n) continue;  // whole warp skips together: the test reads only the block and warp index
        const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t)col * k);
        float acc[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) acc[r] = 0.f;
        // Software prefetch across chunks: MR <= 2 runs the 3-stage ring (current chunk plus two ahead in flight) within
        // the 64-register cap; MR = 4/8 prefetch the next weight chunk only so the loop stays at STACK: 0. Same chunk
        // order and fmaf chain per accumulator, so the bits are unchanged.
        if constexpr (MR <= 2) {
            bf16_gemv_walk<MR, true>(wrow, xrow, xoff, lane, 32, chunks, acc);
        } else {
            bf16_gemv_walk<MR, false>(wrow, xrow, xoff, lane, 32, chunks, acc);
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < m) {
                float v = acc[r];
#pragma unroll
                for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
                if (lane == 0) {
                    if (y_f32) {
                        static_cast<float*>(y)[(size_t)r * n + col] = v;
                    } else {
                        static_cast<__half*>(y)[(size_t)r * n + col] = __float2half(v);
                    }
                }
            }
        }
    }
}

// 2-warp K-split GEMV for small n (n <= 3072, chunks >= 16: kv_a n = 576, k = 3072 has 144 blocks, 8 warps each =
// 24 warps/SM instead of 12). Block = 256 threads = 4 output columns x 2 K-split warps: col_in_blk = warp >> 1,
// ks = warp & 1. Warp ks walks chunks c = lane + ks * 32, c < chunks, c += 64 in ascending order (half the chunks
// per warp, so half the dependency chain); each split's lane chain, xor butterfly and fmaf order are the vec kernel's
// unchanged, and the two split sums are added once in fixed order part[..][0] + part[..][1] after one barrier.
// Every thread reaches the barrier (columns past n clamp to row 0 and skip the store), and the choice of this kernel
// depends on (n, k) alone, never on m, so m = 1 and m = 8 give the same bits for a given column.
// __launch_bounds__(256, 3): 144 blocks on 48 SMs is exactly 3 blocks/SM (24 warps/SM), so asking for three leaves
// ptxas 85 registers a thread instead of the 64 a fourth block would need (the vec kernel's 8 x 64-register budget).
template <int MR>
__global__ void __launch_bounds__(256, 3) bf16_gemv_ksplit2_k(const __half* __restrict__ x,
                                                             const u16* __restrict__ w,
                                                             void* __restrict__ y,
                                                             int m,
                                                             int k,
                                                             int n,
                                                             int y_f32,
                                                             const unsigned* active) {
    // Whole block exits together before any load (all threads read the same gate word), so skipping an inactive
    // step never touches the matrix and never reaches the block barrier.
    if (active != nullptr && !__ldg(active)) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_blk = warp >> 1;  // 0..3
    const int ks = warp & 1;           // 0..1
    const int nblk = (n + 3) >> 2;
    const uint4* xrow = reinterpret_cast<const uint4*>(x);
    const int chunks = k >> 3;
    int xoff[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) xoff[r] = (r < m ? r : 0) * chunks;
    __shared__ float part[4][MR][2];
    // Persistent column-block grid-stride loop: every thread in the CTA computes the identical nblk and walks the
    // identical cb = blockIdx.x, blockIdx.x + gridDim.x, ... sequence, so both barriers inside the loop are reached by
    // all threads on every iteration (no early exits) and each output column is produced exactly once.
    for (int cb = blockIdx.x; cb < nblk; cb += gridDim.x) {
        const int col = cb * 4 + col_in_blk;
        const bool valid = col < n;
        const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t)(valid ? col : 0) * k);
        float acc[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) acc[r] = 0.f;
        // Software prefetch across chunks: MR <= 2 (85-register cap from __launch_bounds__(256, 3)) run the 3-stage ring
        // (current chunk plus two ahead in flight); MR = 4/8 prefetch the next weight chunk only so they stay at
        // STACK: 0 (MR = 4 held xvn[4] + wvn + the converted weight registers over the 85-register cap and spilled 8 bytes).
        // Chunk order and fmaf chain unchanged.
        if constexpr (MR <= 2) {
            bf16_gemv_walk<MR, true>(wrow, xrow, xoff, lane + ks * 32, 64, chunks, acc);
        } else {
            bf16_gemv_walk<MR, false>(wrow, xrow, xoff, lane + ks * 32, 64, chunks, acc);
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            float v = acc[r];
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
            if (lane == 0) part[col_in_blk][r][ks] = v;
        }
        __syncthreads();
        if (ks == 0 && lane == 0 && valid) {
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < m) {
                    const float v = part[col_in_blk][r][0] + part[col_in_blk][r][1];
                    if (y_f32) {
                        static_cast<float*>(y)[(size_t)r * n + col] = v;
                    } else {
                        static_cast<__half*>(y)[(size_t)r * n + col] = __float2half(v);
                    }
                }
            }
        }
        // Barrier before the next cb iteration can overwrite `part`: all threads reach it uniformly.
        __syncthreads();
    }
}

// Fused pair of the 2-warp K-split GEMVs: ONE launch computes y0 = x @ w0^T [m, n0] and y1 = x @ w1^T [m, n1] from the
// same activation x (q_a and kv_a read the same s.norm on every Hy4 layer). Grid = (n0 + n1) / 4 blocks; because n0 and
// n1 are multiples of 4, the 4 columns of a block always belong to the same matrix, so every block runs the exact same
// two-warp K-split walk, xor butterfly and part0 + part1 add as bf16_gemv_ksplit2_k<MR>, on the same row of w0 or w1 with
// the same output stride n0 or n1. Bits are therefore identical to launching the two GEMVs separately (0-ULP), with half
// the launches and one input read per layer.
template <int MR>
__global__ void __launch_bounds__(256, 3) bf16_gemv_ksplit2_pair_k(const __half* __restrict__ x,
                                                                   const u16* __restrict__ w0,
                                                                   const u16* __restrict__ w1,
                                                                   void* __restrict__ y0,
                                                                   void* __restrict__ y1,
                                                                   int m,
                                                                   int k,
                                                                   int n0,
                                                                   int n1,
                                                                   int y_f32) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_blk = warp >> 1;  // 0..3
    const int ks = warp & 1;           // 0..1
    const int nblk = (n0 + n1) / 4;
    const uint4* xrow = reinterpret_cast<const uint4*>(x);
    const int chunks = k >> 3;
    int xoff[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) xoff[r] = (r < m ? r : 0) * chunks;
    __shared__ float part[4][MR][2];
    // Persistent column-block grid-stride loop (same bijection + uniform-barrier rules as bf16_gemv_ksplit2_k).
    for (int cb = blockIdx.x; cb < nblk; cb += gridDim.x) {
        const int colg = cb * 4 + col_in_blk;
        const bool is0 = colg < n0;
        const int col = is0 ? colg : colg - n0;
        const int n = is0 ? n0 : n1;
        const u16* wm = is0 ? w0 : w1;
        void* ym = is0 ? y0 : y1;
        const bool valid = col < n;
        const uint4* wrow = reinterpret_cast<const uint4*>(wm + (size_t)(valid ? col : 0) * k);
        float acc[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) acc[r] = 0.f;
        if constexpr (MR <= 2) {
            bf16_gemv_walk<MR, true>(wrow, xrow, xoff, lane + ks * 32, 64, chunks, acc);
        } else {
            bf16_gemv_walk<MR, false>(wrow, xrow, xoff, lane + ks * 32, 64, chunks, acc);
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            float v = acc[r];
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
            if (lane == 0) part[col_in_blk][r][ks] = v;
        }
        __syncthreads();
        if (ks == 0 && lane == 0 && valid) {
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < m) {
                    const float v = part[col_in_blk][r][0] + part[col_in_blk][r][1];
                    if (y_f32) {
                        static_cast<float*>(ym)[(size_t)r * n + col] = v;
                    } else {
                        static_cast<__half*>(ym)[(size_t)r * n + col] = __float2half(v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---- wave 15: fused gate_proj + up_proj + swiglu, device-predicated ----
// One chunk of BOTH weight rows and the shared activation chunk, folded in the exact order bf16_gemv_fma_wxv<1>
// gives each accumulator: gate's 8 fmaf chain, then up's 8 fmaf chain. The activation chunk is loaded/converted
// once for both matrices; every accumulator still sees exactly the same sequence of fmaf operations as the two
// separate bf16_gemv_ksplit2_k<1> launches, so both sums are 0-ULP identical.
__device__ __forceinline__ void bf16_gemv_fma_pair1(const uint4& wgv, const uint4& wuv, const uint4& xv, float& acc_g, float& acc_u) {
    float wlo[4], whi[4], xf[4];
    bf16x4_lo_to_f32(wgv, wlo);
    bf16x4_hi_to_f32(wgv, whi);
    fp16x4_lo_to_f32(xv, xf);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_g = fmaf(xf[j], wlo[j], acc_g);
    fp16x4_hi_to_f32(xv, xf);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_g = fmaf(xf[j], whi[j], acc_g);
    bf16x4_lo_to_f32(wuv, wlo);
    bf16x4_hi_to_f32(wuv, whi);
    fp16x4_lo_to_f32(xv, xf);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_u = fmaf(xf[j], wlo[j], acc_u);
    fp16x4_hi_to_f32(xv, xf);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_u = fmaf(xf[j], whi[j], acc_u);
}

// 3-stage ring over chunks (c = c0, c0 + stride, ...), the same chunk order as bf16_gemv_walk<1, true>, prefetching
// both weight chunks and the shared activation chunk.
__device__ __forceinline__ void bf16_gemv_walk_pair1(const uint4* __restrict__ wgate, const uint4* __restrict__ wup,
                                                      const uint4* __restrict__ xrow, int c0, int stride, int chunks,
                                                      float& acc_g, float& acc_u) {
    int c = c0;
    if (c >= chunks) return;
    uint4 wgv = __ldcg(wgate + c);
    uint4 wuv = __ldcg(wup + c);
    uint4 xv = __ldg(xrow + c);
    int c1 = c + stride;
    if (c1 >= chunks) {
        bf16_gemv_fma_pair1(wgv, wuv, xv, acc_g, acc_u);
        return;
    }
    uint4 wgv1 = __ldcg(wgate + c1);
    uint4 wuv1 = __ldcg(wup + c1);
    uint4 xv1 = __ldg(xrow + c1);
    for (;;) {
        const int c2 = c1 + stride;
        if (c2 >= chunks) {
            bf16_gemv_fma_pair1(wgv, wuv, xv, acc_g, acc_u);
            bf16_gemv_fma_pair1(wgv1, wuv1, xv1, acc_g, acc_u);
            return;
        }
        const uint4 wgv2 = __ldcg(wgate + c2);
        const uint4 wuv2 = __ldcg(wup + c2);
        const uint4 xv2 = __ldg(xrow + c2);
        bf16_gemv_fma_pair1(wgv, wuv, xv, acc_g, acc_u);
        wgv = wgv1;
        wgv1 = wgv2;
        wuv = wuv1;
        wuv1 = wuv2;
        xv = xv1;
        xv1 = xv2;
        c1 = c2;
    }
}

// m == 1 gate_proj + up_proj + swiglu in one launch: the exact 2-warp K-split mapping of bf16_gemv_ksplit2_k<1>
// (block owns 4 columns, 2 K-split warps per column), computing both matrices' columns from one activation walk.
// The gate and up sums round through __float2half (the F16 output of each separate linear) and feed the exact
// hy4_swiglu_kernel expression a / (1 + expf(-a)) * b rounded to fp16. The gate word is checked before any load.
__global__ void __launch_bounds__(256, 3) bf16_gemv_gate_up_swiglu_k(const __half* __restrict__ x,
                                                                    const u16* __restrict__ wgate,
                                                                    const u16* __restrict__ wup,
                                                                    __half* __restrict__ y,
                                                                    int k,
                                                                    int n,
                                                                    const unsigned* active) {
    if (active != nullptr && !__ldg(active)) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_in_blk = warp >> 1;  // 0..3
    const int ks = warp & 1;           // 0..1
    const int nblk = (n + 3) >> 2;
    const uint4* xrow = reinterpret_cast<const uint4*>(x);
    const int chunks = k >> 3;
    __shared__ float part_g[4][2];
    __shared__ float part_u[4][2];
    // Persistent column-block grid-stride loop: uniform cb sequence and barriers per iteration, every column once.
    for (int cb = blockIdx.x; cb < nblk; cb += gridDim.x) {
        const int col = cb * 4 + col_in_blk;
        const bool valid = col < n;
        const uint4* wgr = reinterpret_cast<const uint4*>(wgate + (size_t)(valid ? col : 0) * k);
        const uint4* wur = reinterpret_cast<const uint4*>(wup + (size_t)(valid ? col : 0) * k);
        float acc_g = 0.f, acc_u = 0.f;
        bf16_gemv_walk_pair1(wgr, wur, xrow, lane + ks * 32, 64, chunks, acc_g, acc_u);
        float vg = acc_g;
        float vu = acc_u;
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            vg += __shfl_xor_sync(0xffffffffu, vg, s);
            vu += __shfl_xor_sync(0xffffffffu, vu, s);
        }
        if (lane == 0) {
            part_g[col_in_blk][ks] = vg;
            part_u[col_in_blk][ks] = vu;
        }
        __syncthreads();
        if (ks == 0 && lane == 0 && valid) {
            const float gv = part_g[col_in_blk][0] + part_g[col_in_blk][1];
            const float uv = part_u[col_in_blk][0] + part_u[col_in_blk][1];
            const float a = __half2float(__float2half(gv));
            const float b = __half2float(__float2half(uv));
            y[col] = __float2half_rn((a / (1.0f + expf(-a))) * b);
        }
        __syncthreads();
    }
}

}  // namespace

// Persistent-grid launchers: cap gridDim.x at (SM count) * (resident blocks per SM) so the column-block loop keeps
// GB10's 48 SMs evenly filled (48 * 3 = 144 for the 256-thread K-split / pair / gate_up kernels, 48 * 8 = 384 for the
// 128-thread vec kernel) instead of paying a fractional final wave on a grid like 384/400/768. Every column still
// runs exactly once because the kernels stride by gridDim.x; a failed probe falls back to the full nblk grid.
static int bf16_gemv_sm_count() {
    static int cached_sms[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev < 0 || dev >= 16) return 0;
    if (cached_sms[dev] == 0)
        cudaDeviceGetAttribute(&cached_sms[dev], cudaDevAttrMultiProcessorCount, dev);
    return cached_sms[dev];
}

static unsigned bf16_gemv_grid(int nblk, int per_sm) {
    if (nblk <= 0) return 1u;
    const int sms = bf16_gemv_sm_count();
    if (sms <= 0) return (unsigned)nblk;
    const long long cap = (long long)sms * per_sm;
    return (unsigned)(nblk < cap ? nblk : (int)cap);
}

// m <= 8 decode GEMV launch: small-n shapes (n <= 3072, at least 16 uint4 chunks) use the 2-warp K-split instance
// (256-thread blocks, 2x the warps/SM and half the per-lane chunk chain); all other shapes use the one-warp-per-column
// instance. The choice depends on (k, n) alone, never on m, so every row count takes the same kernel.
template <int MR>
static void launch_bf16_gemv(const __half* xh, const u16* wb, void* y, int m, int k, int n, int y_f32, cudaStream_t st,
                             const unsigned* active = nullptr) {
    const int nblk = (n + 3) / 4;
    if (n <= 3072 && (k >> 3) >= 16) {
        const dim3 g(bf16_gemv_grid(nblk, 3));
        bf16_gemv_ksplit2_k<MR><<<g, 256, 0, st>>>(xh, wb, y, m, k, n, y_f32, active);
    } else {
        const dim3 g(bf16_gemv_grid(nblk, 8));
        bf16_gemv_vec_k<MR><<<g, 128, 0, st>>>(xh, wb, y, m, k, n, y_f32, active);
    }
}

// Datacenter Blackwell (sm_100 / sm_103) pinned cuBLASLt BF16xBF16->F32 path for Hy4 m >= 9 (2.1x-4.8x faster
// than legacy mma.sync prefill kernels across m = 12..4096; row-invariant via fixed ref-M=4096 splitK=1 algo).
namespace {

__global__ void bf16_lt_f16_to_bf16_k(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    const size_t idx4 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 < n) {
        const uint2 v = *reinterpret_cast<const uint2*>(in + idx4);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        uint2 o;
        o.x = *reinterpret_cast<const u32*>(&b0);
        o.y = *reinterpret_cast<const u32*>(&b1);
        *reinterpret_cast<uint2*>(out + idx4) = o;
    } else {
        for (size_t j = idx4; j < n && j < idx4 + 4; ++j)
            out[j] = __float2bfloat16_rn(__half2float(in[j]));
    }
}

__global__ void bf16_lt_f32_to_f16_k(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t idx4 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(in + idx4);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 o;
        o.x = *reinterpret_cast<const u32*>(&h0);
        o.y = *reinterpret_cast<const u32*>(&h1);
        *reinterpret_cast<uint2*>(out + idx4) = o;
    } else {
        for (size_t j = idx4; j < n && j < idx4 + 4; ++j)
            out[j] = __float2half_rn(in[j]);
    }
}

struct Bf16LtPlan {
    int k = 0, n = 0;
    bool valid = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Bf16LtState {
    static constexpr int kMaxPlans = 32;
    cublasLtHandle_t lt = nullptr;
    Bf16LtPlan plans[kMaxPlans];
    int n_plans = 0;
    void* xb = nullptr;
    size_t xb_bytes = 0;
    void* yf32 = nullptr;
    size_t yf32_bytes = 0;
};

static bool bf16_lt_legacy_forced() {
    static const bool forced = []() {
        const char* v = std::getenv("REXL3_BF16_LEGACY");
        return v && (v[0] == '1' || v[0] == 'y' || v[0] == 't');
    }();
    return forced;
}

static bool bf16_lt_try_run(const void* x, const void* w, void* y, int m, int k, int n, int y_f32, cudaStream_t st) {
    if (!gbx_cuda::is_sm_10x() || bf16_lt_legacy_forced()) return false;
    if (m < 9 || (k & 7) != 0 || (n & 7) != 0) return false;
    static std::mutex mu;
    static Bf16LtState states[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lk(mu);
    Bf16LtState& S = states[dev];
    if (!S.lt) {
        if (capturing) return false;
        if (cublasLtCreate(&S.lt) != CUBLAS_STATUS_SUCCESS) {
            S.lt = nullptr;
            return false;
        }
    }
    const size_t need_xb = (size_t)m * (size_t)k * sizeof(__nv_bfloat16);
    const size_t need_y32 = y_f32 ? 0 : (size_t)m * (size_t)n * sizeof(float);
    if (need_xb > S.xb_bytes || need_y32 > S.yf32_bytes) {
        if (capturing) return false;
        if (need_xb > S.xb_bytes) {
            size_t alloc_sz = need_xb < (64ULL << 20) ? (64ULL << 20) : need_xb;
            void* p = nullptr;
            if (cudaMalloc(&p, alloc_sz) != cudaSuccess) return false;
            if (S.xb) cudaFree(S.xb);
            S.xb = p;
            S.xb_bytes = alloc_sz;
        }
        if (need_y32 > S.yf32_bytes) {
            size_t alloc_sz = need_y32 < (128ULL << 20) ? (128ULL << 20) : need_y32;
            void* p = nullptr;
            if (cudaMalloc(&p, alloc_sz) != cudaSuccess) return false;
            if (S.yf32) cudaFree(S.yf32);
            S.yf32 = p;
            S.yf32_bytes = alloc_sz;
        }
    }

    Bf16LtPlan* plan = nullptr;
    for (int i = 0; i < S.n_plans; ++i) {
        if (S.plans[i].k == k && S.plans[i].n == n) {
            plan = &S.plans[i];
            break;
        }
    }
    if (!plan) {
        if (capturing || S.n_plans >= Bf16LtState::kMaxPlans) return false;
        plan = &S.plans[S.n_plans++];
        plan->k = k;
        plan->n = n;
        plan->valid = false;
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const size_t wlim = 0;
        cublasLtMatmulPreference_t pref = nullptr;
        bool ok = cublasLtMatmulDescCreate(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16BF, k, n, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16BF, k, 4096, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_32F, n, 4096, n) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wlim, sizeof(wlim)) == CUBLAS_STATUS_SUCCESS;
        if (ok) {
            cublasLtMatmulHeuristicResult_t hs[8] = {};
            int nret = 0;
            if (cublasLtMatmulAlgoGetHeuristic(S.lt, plan->desc, plan->a, plan->b, plan->c, plan->c, pref, 8, hs, &nret) == CUBLAS_STATUS_SUCCESS && nret > 0) {
                for (int i = 0; i < nret; ++i) {
                    uint32_t sk = 0, red = 0;
                    size_t sz = 0;
                    cublasLtMatmulAlgoConfigGetAttribute(&hs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
                    cublasLtMatmulAlgoConfigGetAttribute(&hs[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
                    if (sk == 1 && red == CUBLASLT_REDUCTION_SCHEME_NONE && hs[i].workspaceSize == 0) {
                        plan->algo = hs[i].algo;
                        plan->valid = true;
                        break;
                    }
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
    }
    if (!plan->valid) return false;

    const uint64_t cols = (uint64_t)m;
    if (cublasLtMatrixLayoutSetAttribute(plan->b, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(plan->c, CUBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)) != CUBLAS_STATUS_SUCCESS)
        return false;

    const size_t el_in = (size_t)m * (size_t)k;
    const int blk_in = (int)(((el_in + 3) / 4 + 255) / 256);
    bf16_lt_f16_to_bf16_k<<<blk_in, 256, 0, st>>>(static_cast<const __half*>(x), static_cast<__nv_bfloat16*>(S.xb), el_in);

    void* c_out = y_f32 ? y : S.yf32;
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasLtMatmul(S.lt, plan->desc, &alpha, w, plan->a, S.xb, plan->b, &beta, c_out, plan->c, c_out, plan->c,
                       &plan->algo, nullptr, 0, st) != CUBLAS_STATUS_SUCCESS)
        return false;

    if (!y_f32) {
        const size_t el_out = (size_t)m * (size_t)n;
        const int blk_out = (int)(((el_out + 3) / 4 + 255) / 256);
        bf16_lt_f32_to_f16_k<<<blk_out, 256, 0, st>>>(static_cast<const float*>(S.yf32), static_cast<__half*>(y), el_out);
    }
    return true;
}

}  // namespace

// The shared dispatch. `allow_gemv` admits the m <= 8 warp GEMV; without it the call runs the dispatch that shipped before wave 5,
// so the DSv4 and Bailing Moe V3 callers keep their bits across the m = 8 -> 9 boundary.
static int bf16_linear_dispatch(const void* x, const void* w, void* y, int m, int k, int n, int y_f32, void* stream, bool allow_gemv,
                                const void* active = nullptr) {
    if (m < 0 || k <= 0 || n <= 0) return ERR_INVALID;
    if (!al16(x) || !al16(w) || !al16(y)) return ERR_INVALID;
    if (m == 0) return 0;
    if (allow_gemv && m <= 8 && (k % 8) == 0) {
        const __half* xh = (const __half*)x;
        const u16* wb = (const u16*)w;
        const unsigned* act = (const unsigned*)active;
        cudaStream_t st = gb_stream(stream);
        if (m == 1) {
            launch_bf16_gemv<1>(xh, wb, y, m, k, n, y_f32, st, act);
        } else if (m == 2) {
            launch_bf16_gemv<2>(xh, wb, y, m, k, n, y_f32, st, act);
        } else if (m <= 4) {
            launch_bf16_gemv<4>(xh, wb, y, m, k, n, y_f32, st, act);
        } else {
            launch_bf16_gemv<8>(xh, wb, y, m, k, n, y_f32, st, act);
        }
        return GB_CHECK_LAUNCH();
    }
    // Prefill tile kernel from m >= 9 (right above the m <= 8 GEMV): same ascending m16n8k16 accumulation order as
    // bf16_mma_k, so every m >= 9 output is bit-identical to bf16_mma_k, and prefill re-reads each weight matrix
    // ceil(m/128) times instead of ceil(m/32). Grid is 1D (num_m * num_n blocks) and the kernels apply the K-aware 2D
    // L2 raster `prefill_tile_of`: a group of group_m M-tiles (sized so its A stripes fit in ~16 MiB of L2) sweeps
    // all N tiles with the M-tiles fastest, so A stays L2-resident and each B tile is read once per group instead of
    // once per M tile. 128-wide n tiles (q_a N=1024, latent_down N=1536, latent_up N=3072, L0/Engram N=3072..13824)
    // take the BN=128, BK=32, 48 KiB 3-stage / 2-CTA-per-SM kernel; shapes whose n is not a multiple of 128 (kv_a
    // N=576 = 4*128 + 64) keep the BN=64 kernel.
    if (allow_gemv && m >= 9 && active == nullptr && bf16_lt_try_run(x, w, y, m, k, n, y_f32, gb_stream(stream))) {
        return GB_CHECK_LAUNCH();
    }
    if (m >= 9 && (k % 32) == 0 && (n % 128) == 0) {
        const dim3 g((unsigned)(((m + 127) / 128) * (n / 128)));
        bf16_mma_prefill_128_k<<<g, 256, 0, gb_stream(stream)>>>((const __half*)x, (const u16*)w, y, m, k, n, y_f32);
        return GB_CHECK_LAUNCH();
    }
    if (m >= 9 && (k % 64) == 0 && (n % 64) == 0) {
        const dim3 g((unsigned)(((m + 127) / 128) * (n / 64)));
        bf16_mma_prefill_k<<<g, 256, 0, gb_stream(stream)>>>((const __half*)x, (const u16*)w, y, m, k, n, y_f32);
        return GB_CHECK_LAUNCH();
    }
    if ((k % 64) == 0 && (n % 32) == 0) {
        const dim3 g((unsigned)((m + 31) / 32), (unsigned)(n / 32));
        bf16_mma_k<<<g, 128, 0, gb_stream(stream)>>>((const __half*)x, (const u16*)w, y, m, k, n, y_f32);
        return GB_CHECK_LAUNCH();
    }
    const dim3 g((unsigned)((m + MT - 1) / MT), (unsigned)((n + NC - 1) / NC));
    bf16_linear_k<<<g, 256, 0, gb_stream(stream)>>>((const __half*)x, (const u16*)w, y, m, k, n, y_f32);
    return GB_CHECK_LAUNCH();
}

// `y [m, n] = x [m, k] @ w^T` without the warp GEMV: the dispatch DSv4 and Bailing Moe V3 have always run.
GB_EXPORT int gb_bf16_linear(const void* x, const void* w, void* y, int m, int k, int n, int y_f32, void* stream) {
    return bf16_linear_dispatch(x, w, y, m, k, n, y_f32, stream, false);
}

// The same product for Hy4 (`hy_v4_flash`): m <= 8 with k % 8 == 0 takes the vectorized warp GEMV.
GB_EXPORT int gb_bf16_linear_gemv(const void* x, const void* w, void* y, int m, int k, int n, int y_f32, void* stream) {
    return bf16_linear_dispatch(x, w, y, m, k, n, y_f32, stream, true);
}

// Device-predicated early-stop entry: `active` may be null (identical to gb_bf16_linear_gemv) or point at the gate's
// u32 active word. When active == 0 the GEMV kernel exits before any weight load, in 0-ULP-identical steps that do
// run. Shapes outside the m <= 8 GEMV path fall back to the ordinary dispatch (still correct, just not gated).
GB_EXPORT int gb_bf16_linear_gemv_gated(const void* x, const void* w, void* y, int m, int k, int n, int y_f32,
                                        const void* active, void* stream) {
    return bf16_linear_dispatch(x, w, y, m, k, n, y_f32, stream, true, active);
}

template <int MR>
static void launch_bf16_gemv_pair(const __half* xh, const u16* w0, const u16* w1, void* y0, void* y1, int m, int k, int n0,
                                  int n1, int y_f32, cudaStream_t st) {
    const int nblk = (n0 + n1) / 4;
    const dim3 g(bf16_gemv_grid(nblk, 3));
    bf16_gemv_ksplit2_pair_k<MR><<<g, 256, 0, st>>>(xh, w0, w1, y0, y1, m, k, n0, n1, y_f32);
}

// One-launch pair of the Hy4 BF16 linears (`q_a` and `kv_a` on the same activation). Fast path: the two-warp K-split pair
// kernel (m <= 8, k % 8 == 0, at least 16 uint4 chunks, n0/n1 multiples of 4, n0 + n1 <= 3072), 0-ULP identical to two
// separate gb_bf16_linear_gemv calls. Any other shape falls back to exactly those two calls.
GB_EXPORT int gb_bf16_linear_pair_gemv(const void* x, const void* w0, const void* w1, void* y0, void* y1, int m, int k, int n0,
                                       int n1, int y_f32, void* stream) {
    if (m < 0 || k <= 0 || n0 <= 0 || n1 <= 0) return ERR_INVALID;
    if (!al16(x) || !al16(w0) || !al16(w1) || !al16(y0) || !al16(y1)) return ERR_INVALID;
    if (m == 0) return 0;
    if (m <= 8 && (k % 8) == 0 && (k >> 3) >= 16 && (n0 % 4) == 0 && (n1 % 4) == 0 && n0 + n1 <= 3072) {
        const __half* xh = (const __half*)x;
        const u16* a = (const u16*)w0;
        const u16* b = (const u16*)w1;
        cudaStream_t st = gb_stream(stream);
        if (m == 1) {
            launch_bf16_gemv_pair<1>(xh, a, b, y0, y1, m, k, n0, n1, y_f32, st);
        } else if (m == 2) {
            launch_bf16_gemv_pair<2>(xh, a, b, y0, y1, m, k, n0, n1, y_f32, st);
        } else if (m <= 4) {
            launch_bf16_gemv_pair<4>(xh, a, b, y0, y1, m, k, n0, n1, y_f32, st);
        } else {
            launch_bf16_gemv_pair<8>(xh, a, b, y0, y1, m, k, n0, n1, y_f32, st);
        }
        return GB_CHECK_LAUNCH();
    }
    int rc = bf16_linear_dispatch(x, w0, y0, m, k, n0, y_f32, stream, true);
    if (rc != 0) return rc;
    return bf16_linear_dispatch(x, w1, y1, m, k, n1, y_f32, stream, true);
}

// One-launch DFly2.1 score path: y[0, n] = swiglu(gate(x @ w_gate^T), up(x @ w_up^T)) for m == 1, the 2-warp
// K-split shape (k % 8 == 0, k/8 >= 16, n % 4 == 0, n <= 3072). 0-ULP identical to gate_proj.forward +
// up_proj.forward + hy4_swiglu, and when `active` points at 0 the whole launch returns before any weight load.
// `active` may be null (ungated, same arithmetic).
GB_EXPORT int gb_bf16_linear_gate_up_swiglu_gated(const void* x, const void* w_gate, const void* w_up, void* y, int m, int k, int n,
                                                  const void* active, void* stream) {
    if (m != 1 || k <= 0 || n <= 0) return ERR_INVALID;
    if (!al16(x) || !al16(w_gate) || !al16(w_up) || !al16(y)) return ERR_INVALID;
    if ((k % 8) != 0 || (n % 4) != 0 || (k >> 3) < 16 || n > 3072) return ERR_INVALID;
    const int nblk = (n + 3) / 4;
    const dim3 g(bf16_gemv_grid(nblk, 3));
    bf16_gemv_gate_up_swiglu_k<<<g, 256, 0, gb_stream(stream)>>>((const __half*)x, (const u16*)w_gate, (const u16*)w_up, (__half*)y, k, n,
                                                                 (const unsigned*)active);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_bf16_lt_prewarm(void* stream) {
    if (!gbx_cuda::is_sm_10x()) return 0;
    cudaStream_t st = gb_stream(stream);
    void* tmp = nullptr;
    const size_t bytes = 16ULL << 20;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) return 0;
    (void)cudaMemsetAsync(tmp, 0, bytes, st);
    const int shapes[][2] = {{3072, 1024}, {3072, 576}, {3072, 1536}, {1536, 3072}, {3072, 256}, {3072, 128}};
    for (auto& sh : shapes) {
        (void)bf16_lt_try_run(tmp, tmp, tmp, 16, sh[0], sh[1], 0, st);
    }
    (void)cudaStreamSynchronize(st);
    (void)cudaFree(tmp);
    return 0;
}
