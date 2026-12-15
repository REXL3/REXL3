// HCX: fused multi-HyperConnection pre-mix for Flash-Next (Qwen4_Exp). Original REXL3 code, Victor Cruz.
//
// Same math as gb_hc_pre / gb_hc_head (mhc.cu), restructured so the 13 MB of fp16 mixer weights a call are read once
// for every row of the window and the per-stream RMS no longer needs its own pass:
//   normed[s][d] = x[s][d] * rms_s * (1 + nw[s][d]),   rms_s = rsqrt(mean_d x[s][d]^2 + eps)
//   low[r]  = silu(  (1/hc) sum_s rms_s * P[r][s] ),   P[r][s] = sum_d down[r][s*H + d] * (1 + nw[s*H + d]) * x[s][d]
//   inj[q]  = 2 sigmoid((1/hc) sum_s rms_s * P[rank + q][s])     (inject rows ride along as extra rows of down)
//   y[d]    = (1/hc) sum_s sigmoid(up[s*H + d] . low) * normed[s][d]
// K1 computes P (one warp a (row, stream), weights read once for all rows of the window) and the sums of squares;
// K2 turns them into low / inj in every block and applies up. fp32 throughout, weights fp16 as stored.
//
// Decode fast path (k1b/k2c): the same arithmetic, bit for bit, with launch shapes tuned for the decode windows:
// - k1b uses 8-warp blocks (the same per-job math and reduction order); QFN CTAs cache their two norm rows in shared
//   memory and retain 128-bit x/down/norm loads. On sub-100-SM parts (48-SM GB10) k1p2_qfn_kernel gives each warp two
//   rows of one stream, so each x chunk is loaded once per two rows;
// - k2c gives each generic block 16 warps (512 threads) covering 16 columns; the QFN specialization uses at most 284
//   persistent 8-warp CTAs (two per SM on a 142-SM L40S) on >= 100-SM parts. Sub-100-SM parts use 16-column 512-thread
//   CTAs: k2c_qfn_512 (8, 9 and 12 rows) or k2r_qfn_kernel (row groups of 4, 64 registers). Per-column bodies are unchanged;
// - sub-100-SM parts run up to QFN_MAXW = 16 rows per pass, so the fp16 mixer weights are read once per window of up to
//   16 rows instead of once per 8;
// - hc_post is regridded over the whole [t, s, d] volume (elementwise, so any grid gives the same bits).
// The fast path is unconditional: the gate needs the bit-exact fast kernels always on. The reference launches are
// still reachable through gb_hcx_pre_ref / gb_hcx_pre_z_ref (used by the bit-exact GPU tests in tests/hcx_perf.rs).
// The QFN specializations are templated on the shape: Flash-Next (H 2560, rank 320) and Qwen4-35B-A3B (H 2048, rank 256).
#include "common.cuh"
#include "pdl.cuh"

namespace hcx {

inline bool pdl_mhc() { return gbp_pdl::on(gbp_pdl::kMhc); }

constexpr int TMAX = 8;   // rows a generic or reference pass (more rows loop in passes)
// Rows a Qwen4Exp fast pass covers. k1b/k2c are instantiated for NT = 1..QFN_MAXW, so a window of up to 16 rows
// reads the fp16 mixer weights once per call instead of once per 8 rows. Scratch holds QFN_MAXW rows of P and ss.
constexpr int QFN_MAXW = 16;

__device__ __forceinline__ void h8(const half* p, float (&v)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const half2* h = reinterpret_cast<const half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void h8_u4(const uint4 u, float (&v)[8]) {
    const half2* h = reinterpret_cast<const half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

// Fast-path shapes, both with hc = 4: Flash-Next (H = 2560, rank = 320) and Qwen4-35B-A3B (H = 2048, rank = 256), each
// with 0 or 4 inject rows added to the rank. The QFN kernels below are templates on <Q_H, Q_RANK, ...>, so every shape
// constant is a compile-time constant. A warp's lanes cover the H columns in K_STEPS = Q_H / 256 chunks of 256: the loops
// run the first K_STEPS - 1 chunks and the last chunk is the tail at (K_STEPS - 1) * 256.
constexpr int QFN_HC = 4;
// s_low for the QFN k2 kernels: row t starts at t * Q_LOWP, and rank index c sits at c + 4 * (c / 8), with
// Q_LOWP = (Q_RANK / 8) * 12 (480 floats a row at rank 320, 384 at rank 256). The 4-float pad per 8-rank group makes lane
// l's two 16-byte loads (c = 8l and 8l + 4) fall on distinct bank groups (2-way conflicts without it); at rank 256 the eight
// lanes of a quarter warp still cover all 32 banks once (12-float stride). Addressing only: the values and their reduction
// order are unchanged.
template <int Q_RANK>
__device__ __forceinline__ int low_index(int t, int c) {
    return t * ((Q_RANK / 8) * 12) + c + 4 * (c >> 3);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// K1. Jobs: (s, r) for r < R (rank down rows, then ninj inject rows), r fastest; then (t, s) sum-of-squares jobs.
// P [T][R][hc] fp32, ss [T][hc] fp32. Rows t0 .. t0 + nt - 1 of x [*, hc, H] fp32.
__global__ void __launch_bounds__(128) k1_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                 const half* __restrict__ down, const half* __restrict__ inj,
                                                 float* __restrict__ P, float* __restrict__ ss, int t0, int nt, int H,
                                                 int hc, int rank, int ninj) {
    const int lane = threadIdx.x & 31;
    const int job = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int R = rank + ninj;
    const size_t HC = (size_t)hc * H;
    if (job < R * hc) {
        const int s = job / R, r = job % R;
        const half* w = (r < rank ? down + (size_t)r * HC : inj + (size_t)(r - rank) * HC) + (size_t)s * H;
        const half* n = nw + (size_t)s * H;
        float acc[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) acc[t] = 0.f;
        for (int d = 8 * lane; d < H; d += 256) {
            float wv[8], nv[8];
            h8(w + d, wv);
            h8(n + d, nv);
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] *= 1.f + nv[i];
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if (t < nt) {
                    const float* xr = x + (size_t)(t0 + t) * HC + (size_t)s * H + d;
                    const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                    const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                    acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                              wv[6] * b.z + wv[7] * b.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t < nt) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) P[((size_t)t * R + r) * hc + s] = v;
            }
        }
        return;
    }
    const int q = job - R * hc;
    if (q >= nt * hc) return;
    const int t = q / hc, s = q % hc;
    const float* xr = x + (size_t)(t0 + t) * HC + (size_t)s * H;
    float a = 0.f;
    for (int d = 4 * lane; d < H; d += 128) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr + d));
        a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    a = warp_sum(a);
    if (lane == 0) ss[t * hc + s] = a;
}

// K2. Block: 8 warps, one hidden column d a warp. Every block first rebuilds low [nt][rank] in shared memory
// (block 0 also writes inj [nt][ninj]). y [*, H] bf16 rows t0 .. t0 + nt - 1.
__global__ void __launch_bounds__(256) k2_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                 const half* __restrict__ up, const float* __restrict__ P,
                                                 const float* __restrict__ ss, __nv_bfloat16* __restrict__ y,
                                                 float* __restrict__ inj_out, int t0, int nt, int H, int hc, int rank,
                                                 int ninj, float eps, float* __restrict__ dbg_z) {
    extern __shared__ float s_low[];  // [nt][rank]
    __shared__ float s_rms[TMAX * 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int R = rank + ninj;
    const float inv_hc = 1.f / (float)hc;
    if (tid < nt * hc) s_rms[tid] = rsqrtf(ss[tid] / (float)H + eps);
    __syncthreads();
    for (int i = tid; i < nt * rank; i += blockDim.x) {
        const int t = i / rank, r = i % rank;
        const float* p = P + ((size_t)t * R + r) * hc;
        float a = 0.f;
        for (int s = 0; s < hc; ++s) a += s_rms[t * hc + s] * p[s];
        a *= inv_hc;
        s_low[i] = a / (1.f + __expf(-a));
    }
    if (blockIdx.x == 0 && inj_out != nullptr) {
        for (int i = tid; i < nt * ninj; i += blockDim.x) {
            const int t = i / ninj, qq = i % ninj;
            const float* p = P + ((size_t)t * R + rank + qq) * hc;
            float a = 0.f;
            for (int s = 0; s < hc; ++s) a += s_rms[t * hc + s] * p[s];
            inj_out[(size_t)(t0 + t) * ninj + qq] = 2.f / (1.f + __expf(-a * inv_hc));
        }
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + warp;
    if (d >= H) return;
    const size_t HC = (size_t)hc * H;
    float out[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) out[t] = 0.f;
    for (int s = 0; s < hc; ++s) {
        const half* row = up + ((size_t)s * H + d) * rank;
        float acc[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) acc[t] = 0.f;
        for (int c = 8 * lane; c < rank; c += 256) {
            float wv[8];
            h8(row + c, wv);
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if (t < nt) {
                    const float* l = s_low + t * rank + c;
                    const float4 a = *reinterpret_cast<const float4*>(l);
                    const float4 b = *reinterpret_cast<const float4*>(l + 4);
                    acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                              wv[6] * b.z + wv[7] * b.w;
                }
            }
        }
        const float nv = 1.f + __half2float(nw[(size_t)s * H + d]);
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t < nt) {
                const float z = warp_sum(acc[t]);
                if (dbg_z) dbg_z[((size_t)s * nt + t) * H + d] = z;
                const float xv = x[(size_t)(t0 + t) * HC + (size_t)s * H + d];
                out[t] += xv * s_rms[t * hc + s] * nv / (1.f + __expf(-z));
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TMAX; ++t)
            if (t < nt) y[(size_t)(t0 + t) * H + d] = __float2bfloat16(out[t] * inv_hc);
    }
}

// k1b: the reference k1's jobs and reduction order, launched with 8 warps a block (the decode window's 1..8 rows
// and the real shapes make the grid small; fewer blocks cut the launch and drain tail). Per-job math is unchanged:
// the same per-thread add sequence and the same warp-shuffle reduction tree produce bit-identical P and ss.
__global__ void __launch_bounds__(256) k1b_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                  const half* __restrict__ down, const half* __restrict__ inj,
                                                  float* __restrict__ P, float* __restrict__ ss, int t0, int nt,
                                                  int H, int hc, int rank, int ninj) {
    const int lane = threadIdx.x & 31;
    const int job = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int R = rank + ninj;
    const size_t HC = (size_t)hc * H;
    if (job < R * hc) {
        const int s = job / R, r = job % R;
        const half* w = (r < rank ? down + (size_t)r * HC : inj + (size_t)(r - rank) * HC) + (size_t)s * H;
        const half* n = nw + (size_t)s * H;
        float acc[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) acc[t] = 0.f;
        for (int d = 8 * lane; d < H; d += 256) {
            float wv[8], nv[8];
            h8(w + d, wv);
            h8(n + d, nv);
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] *= 1.f + nv[i];
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if (t < nt) {
                    const float* xr = x + (size_t)(t0 + t) * HC + (size_t)s * H + d;
                    const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                    const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                    acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                              wv[6] * b.z + wv[7] * b.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t < nt) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) P[((size_t)t * R + r) * hc + s] = v;
            }
        }
        return;
    }
    const int q = job - R * hc;
    if (q >= nt * hc) return;
    const int t = q / hc, s = q % hc;
    const float* xr = x + (size_t)(t0 + t) * HC + (size_t)s * H;
    float a = 0.f;
    for (int d = 4 * lane; d < H; d += 128) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr + d));
        a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    a = warp_sum(a);
    if (lane == 0) ss[t * hc + s] = a;
}


// Shared-norm path for high-SM-count discrete GPUs. Q_H / Q_RANK select the shape; NINJ is 0 or 4 inject rows.
template <int Q_H, int Q_RANK, int NT, int NINJ>
__global__ void __launch_bounds__(256) k1b_qfn_cached_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                             const half* __restrict__ down, const half* __restrict__ inj,
                                                             float* __restrict__ P, float* __restrict__ ss, int t0) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int R = RANK + NINJ;
    constexpr int RHC = R * HC;
    constexpr size_t HC_H = (size_t)HC * H;
    constexpr int K_STEPS = H / 256;
    const int lane = threadIdx.x & 31;
    const int first_job = blockIdx.x * 8;
    const int job = first_job + (threadIdx.x >> 5);
    // Eight consecutive jobs span at most two streams. Cache those two norm rows once per CTA instead of issuing the
    // same 128-bit global loads in every down/inject warp. The fp16 bits and every subsequent arithmetic op are intact.
    __shared__ __align__(16) half s_nw[2 * H];
    const int s0 = min(first_job, RHC - 1) / R;
    const int s1 = min(first_job + 7, RHC - 1) / R;
    uint4* sn = reinterpret_cast<uint4*>(s_nw);
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        sn[i] = __ldg(reinterpret_cast<const uint4*>(nw + (size_t)s0 * H + 8 * i));
        sn[H / 8 + i] = s1 == s0 ? sn[i] : __ldg(reinterpret_cast<const uint4*>(nw + (size_t)s1 * H + 8 * i));
    }
    __syncthreads();
    gbp_pdl::pdl_wait();
    if (job < RHC) {
        const int s = job / R, r = job % R;
        const half* w = (r < RANK ? down + (size_t)r * HC_H : inj + (size_t)(r - RANK) * HC_H) + (size_t)s * H;
        const half* n = s_nw + (s - s0) * H;
        const float* xb = x + (size_t)t0 * HC_H + (size_t)s * H;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.f;
        uint4 wu = __ldg(reinterpret_cast<const uint4*>(w + 8 * lane));
        uint4 nu = *reinterpret_cast<const uint4*>(n + 8 * lane);
#pragma unroll
        for (int k = 0; k < K_STEPS - 1; ++k) {
            const int d = 8 * lane + 256 * k;
            const uint4 wu_n = __ldg(reinterpret_cast<const uint4*>(w + d + 256));
            const uint4 nu_n = *reinterpret_cast<const uint4*>(n + d + 256);
            float wv[8], nv[8];
            h8_u4(wu, wv);
            h8_u4(nu, nv);
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] *= 1.f + nv[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xr = xb + (size_t)t * HC_H + d;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                          wv[6] * b.z + wv[7] * b.w;
            }
            wu = wu_n;
            nu = nu_n;
        }
        {
            const int d = 8 * lane + (K_STEPS - 1) * 256;
            float wv[8], nv[8];
            h8_u4(wu, wv);
            h8_u4(nu, nv);
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] *= 1.f + nv[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xr = xb + (size_t)t * HC_H + d;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                          wv[6] * b.z + wv[7] * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) P[((size_t)t * R + r) * HC + s] = v;
        }
        return;
    }
    const int q = job - RHC;
    if (q >= NT * HC) return;
    const int t = q / HC, s = q % HC;
    const float* xr = x + (size_t)(t0 + t) * HC_H + (size_t)s * H;
    float a = 0.f;
    for (int dd = 4 * lane; dd < H; dd += 128) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr + dd));
        a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    a = warp_sum(a);
    if (lane == 0) ss[t * HC + s] = a;
}


// k2c: the reference k2 body with 16 warps a block (512 threads) covering 16 columns, so the encode grid halves
// (320 -> 160 blocks) while every column's arithmetic is exactly the reference's (same per-column add order, same
// warp-shuffle reduction). Bit-identical to k2 by construction; the bit-exact GPU tests assert it.
__global__ void __launch_bounds__(512) k2c_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                  const half* __restrict__ up, const float* __restrict__ P,
                                                  const float* __restrict__ ss, __nv_bfloat16* __restrict__ y,
                                                  float* __restrict__ inj_out, int t0, int nt, int H, int hc,
                                                  int rank, int ninj, float eps, float* __restrict__ dbg_z) {
    extern __shared__ float s_low[];  // [nt][rank]
    __shared__ float s_rms[TMAX * 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int R = rank + ninj;
    const float inv_hc = 1.f / (float)hc;
    if (tid < nt * hc) s_rms[tid] = rsqrtf(ss[tid] / (float)H + eps);
    __syncthreads();
    for (int i = tid; i < nt * rank; i += blockDim.x) {
        const int t = i / rank, r = i % rank;
        const float* p = P + ((size_t)t * R + r) * hc;
        float a = 0.f;
        for (int s = 0; s < hc; ++s) a += s_rms[t * hc + s] * p[s];
        a *= inv_hc;
        s_low[i] = a / (1.f + __expf(-a));
    }
    if (blockIdx.x == 0 && inj_out != nullptr) {
        for (int i = tid; i < nt * ninj; i += blockDim.x) {
            const int t = i / ninj, qq = i % ninj;
            const float* p = P + ((size_t)t * R + rank + qq) * hc;
            float a = 0.f;
            for (int s = 0; s < hc; ++s) a += s_rms[t * hc + s] * p[s];
            inj_out[(size_t)(t0 + t) * ninj + qq] = 2.f / (1.f + __expf(-a * inv_hc));
        }
    }
    __syncthreads();

    const int d = blockIdx.x * 16 + warp;
    if (d >= H) return;
    const size_t HC = (size_t)hc * H;
    float out[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) out[t] = 0.f;
    for (int s = 0; s < hc; ++s) {
        const half* row = up + ((size_t)s * H + d) * rank;
        float acc[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) acc[t] = 0.f;
        for (int c = 8 * lane; c < rank; c += 256) {
            float wv[8];
            h8(row + c, wv);
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                if (t < nt) {
                    const float* l = s_low + t * rank + c;
                    const float4 a = *reinterpret_cast<const float4*>(l);
                    const float4 b = *reinterpret_cast<const float4*>(l + 4);
                    acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                              wv[6] * b.z + wv[7] * b.w;
                }
            }
        }
        const float nv = 1.f + __half2float(nw[(size_t)s * H + d]);
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t < nt) {
                const float z = warp_sum(acc[t]);
                if (dbg_z) dbg_z[((size_t)s * nt + t) * H + d] = z;
                const float xv = x[(size_t)(t0 + t) * HC + (size_t)s * H + d];
                out[t] += xv * s_rms[t * hc + s] * nv / (1.f + __expf(-z));
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TMAX; ++t)
            if (t < nt) y[(size_t)(t0 + t) * H + d] = __float2bfloat16(out[t] * inv_hc);
    }
}

// k2c_qfn: the QFN specialization of k2c for the Flash-Next (H = 2560, rank = 320) and Qwen4-35B-A3B (H = 2048, rank = 256)
// shapes. Identical shared-memory stage and per-column arithmetic as k2c (same s_rms/rsqrtf, same low/inj silu sequence, same
// per-column FMA chains and warp_sum butterfly, same bf16 rounding), so every output bit equals k2c / ref k2. Low-SM-count
// parts use 160 sixteen-warp CTAs, retaining enough resident warps to hide LPDDR5x latency. Parts with at least 100 SMs use at
// most 2*SM persistent eight-warp CTAs (two per SM on the 142-SM L40S), reusing the RMS/low stage on later tiles.
// NT is a compile-time constant (dispatch guarantees NT == runtime nt): the per-row guards vanish and s_low is a static
// NT * Q_LOWP shared array.
// The first fp16 chunk of every `up` row and the nw scale for this column are issued BEFORE the first barrier:
// they depend only on (blockIdx, warp, lane), so the 6.55 MB up DRAM stream starts while s_rms + low still run in
// shared memory instead of waiting for both __syncthreads() barriers.
template <int Q_H>
__device__ __forceinline__ float qfn_nv(const half* nw, int s, int d) {
    return 1.f + __half2float(nw[(size_t)s * Q_H + d]);
}

// One stream's contribution to column d of a row group: the rank dot product of the `up` row (uprow, Q_RANK halves), the
// output scaled by the RMS, the norm weight and the sigmoid of z. Ranks 256..319 (the tail chunk) exist only at Q_RANK > 256.
template <int Q_H, int Q_RANK, int NT, bool PF>
__device__ __forceinline__ void k2c_qfn_stream(uint4 u0, const half* uprow, const float nv, const float* low,
                                               const float* xrow, const float* rms, int lane, int d, int s,
                                               float (&out)[NT], float* dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC;
    constexpr int LOWP = (Q_RANK / 8) * 12;
    if constexpr (!PF) u0 = __ldg(reinterpret_cast<const uint4*>(uprow + 8 * lane));
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    float wv[8];
    h8_u4(u0, wv);
    {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* l = low + t * LOWP + 12 * lane;  // == low_index(t, 8 * lane)
            const float4 a = *reinterpret_cast<const float4*>(l);
            const float4 b = *reinterpret_cast<const float4*>(l + 4);
            acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                      wv[6] * b.z + wv[7] * b.w;
        }
    }
    if constexpr (Q_RANK > 256) {
        if (lane < 8) {
            const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(uprow + 256 + 8 * lane));
            h8_u4(u1, wv);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* l = low + t * LOWP + 384 + 12 * lane;  // == low_index(t, 256 + 8 * lane)
                const float4 a = *reinterpret_cast<const float4*>(l);
                const float4 b = *reinterpret_cast<const float4*>(l + 4);
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                          wv[6] * b.z + wv[7] * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float z = warp_sum(acc[t]);
        if (dbg_z) dbg_z[((size_t)s * NT + t) * H + d] = z;
        const float xv = xrow[(size_t)t * (size_t)HC * H + d];
        out[t] += xv * rms[t * HC + s] * nv / (1.f + __expf(-z));
    }
}

// Full-occupancy path for low-SM-count parts, including 48-SM sm_121 GB10.
template <int Q_H, int Q_RANK, int NT, int NINJ>
__global__ void __launch_bounds__(512) k2c_qfn_512_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                          const half* __restrict__ up, const float* __restrict__ P,
                                                          const float* __restrict__ ss, __nv_bfloat16* __restrict__ y,
                                                          float* __restrict__ inj_out, int t0, float eps,
                                                          float* __restrict__ dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int R = RANK + NINJ;
    constexpr float INV_HC = 1.f / (float)HC;
    constexpr int LOWP = (RANK / 8) * 12;
    __shared__ float s_rms[NT * HC];
    __shared__ float s_low[NT * LOWP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int d = blockIdx.x * 16 + warp;
    constexpr bool PF = NT < 8;  // 8-row windows keep 2 CTAs/SM (<=64 regs): load up chunks lazily instead.
    const half* upbase = up + (size_t)d * RANK;
    const uint4 u0a = PF ? __ldg(reinterpret_cast<const uint4*>(upbase + 8 * lane)) : make_uint4(0, 0, 0, 0);
    const uint4 u1a = PF ? __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)H * RANK + 8 * lane))
                         : make_uint4(0, 0, 0, 0);
    const uint4 u2a = PF ? __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)(2 * H) * RANK + 8 * lane))
                         : make_uint4(0, 0, 0, 0);
    const uint4 u3a = PF ? __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)(3 * H) * RANK + 8 * lane))
                         : make_uint4(0, 0, 0, 0);
    const float nv0 = qfn_nv<H>(nw, 0, d);
    const float nv1 = qfn_nv<H>(nw, 1, d);
    const float nv2 = qfn_nv<H>(nw, 2, d);
    const float nv3 = qfn_nv<H>(nw, 3, d);
    gbp_pdl::pdl_wait();
    if (tid < NT * HC) s_rms[tid] = rsqrtf(ss[tid] / (float)H + eps);
    __syncthreads();
    for (int i = tid; i < NT * RANK; i += 512) {
        const int t = i / RANK, r = i % RANK;
        const float* p = P + ((size_t)t * R + r) * HC;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
        a *= INV_HC;
        s_low[low_index<RANK>(t, r)] = a / (1.f + __expf(-a));
    }
    if constexpr (NINJ > 0) {
        if (blockIdx.x == 0 && inj_out != nullptr) {
            for (int i = tid; i < NT * NINJ; i += 512) {
                const int t = i / NINJ, qq = i % NINJ;
                const float* p = P + ((size_t)t * R + RANK + qq) * HC;
                float a = 0.f;
#pragma unroll
                for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
                inj_out[(size_t)(t0 + t) * NINJ + qq] = 2.f / (1.f + __expf(-a * INV_HC));
            }
        }
    }
    __syncthreads();
    gbp_pdl::pdl_trigger();
    float out[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = 0.f;
    const float* xrow0 = x + (size_t)t0 * (size_t)HC * H;
    k2c_qfn_stream<H, RANK, NT, PF>(u0a, upbase, nv0, s_low, xrow0, s_rms, lane, d, 0, out, dbg_z);
    k2c_qfn_stream<H, RANK, NT, PF>(u1a, upbase + (size_t)H * RANK, nv1, s_low, xrow0 + (size_t)H, s_rms, lane, d, 1,
                                    out, dbg_z);
    k2c_qfn_stream<H, RANK, NT, PF>(u2a, upbase + (size_t)(2 * H) * RANK, nv2, s_low, xrow0 + (size_t)(2 * H), s_rms,
                                    lane, d, 2, out, dbg_z);
    k2c_qfn_stream<H, RANK, NT, PF>(u3a, upbase + (size_t)(3 * H) * RANK, nv3, s_low, xrow0 + (size_t)(3 * H), s_rms,
                                    lane, d, 3, out, dbg_z);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) y[(size_t)(t0 + t) * H + d] = __float2bfloat16(out[t] * INV_HC);
    }
}

// k1p2_qfn_kernel: the k1b jobs with two rows per warp. A warp takes rows r and r+1 (r even, so a pair never straddles two
// streams) of one stream and loads each x chunk once for both rows. Each row keeps the k1b accumulation sequence (k order,
// the same 8-element expression, the same warp_sum), so P is bit-identical. The x rows are read by every job of their
// stream, so this halves the k1 stage's x traffic at wide windows.
template <int Q_H, int Q_RANK, int NT, int NINJ>
__global__ void __launch_bounds__(256) k1p2_qfn_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                       const half* __restrict__ down, const half* __restrict__ inj,
                                                       float* __restrict__ P, float* __restrict__ ss, int t0) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int R = RANK + NINJ;
    static_assert(R % 2 == 0, "rows per stream must be even");
    constexpr int PAIRS = R * HC / 2;
    constexpr size_t HC_H = (size_t)HC * H;
    constexpr int K_STEPS = H / 256;
    const int lane = threadIdx.x & 31;
    const int job = blockIdx.x * 8 + (threadIdx.x >> 5);
    gbp_pdl::pdl_wait();
    if (job < PAIRS) {
        const int j = 2 * job;
        const int s = j / R, r = j % R;
        const half* w0 = (r < RANK ? down + (size_t)r * HC_H : inj + (size_t)(r - RANK) * HC_H) + (size_t)s * H;
        const half* w1 =
            (r < RANK ? down + (size_t)(r + 1) * HC_H : inj + (size_t)(r + 1 - RANK) * HC_H) + (size_t)s * H;
        const half* n = nw + (size_t)s * H;
        const float* xb = x + (size_t)t0 * HC_H + (size_t)s * H;
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc0[t] = 0.f;
            acc1[t] = 0.f;
        }
        uint4 wa = __ldg(reinterpret_cast<const uint4*>(w0 + 8 * lane));
        uint4 wb = __ldg(reinterpret_cast<const uint4*>(w1 + 8 * lane));
        uint4 nu = __ldg(reinterpret_cast<const uint4*>(n + 8 * lane));
#pragma unroll
        for (int k = 0; k < K_STEPS - 1; ++k) {
            const int d = 8 * lane + 256 * k;
            const uint4 wa_n = __ldg(reinterpret_cast<const uint4*>(w0 + d + 256));
            const uint4 wb_n = __ldg(reinterpret_cast<const uint4*>(w1 + d + 256));
            const uint4 nu_n = __ldg(reinterpret_cast<const uint4*>(n + d + 256));
            float va[8], vb[8], vn[8];
            h8_u4(wa, va);
            h8_u4(wb, vb);
            h8_u4(nu, vn);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                va[i] *= 1.f + vn[i];
                vb[i] *= 1.f + vn[i];
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xr = xb + (size_t)t * HC_H + d;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                acc0[t] += va[0] * a.x + va[1] * a.y + va[2] * a.z + va[3] * a.w + va[4] * b.x + va[5] * b.y +
                           va[6] * b.z + va[7] * b.w;
                acc1[t] += vb[0] * a.x + vb[1] * a.y + vb[2] * a.z + vb[3] * a.w + vb[4] * b.x + vb[5] * b.y +
                           vb[6] * b.z + vb[7] * b.w;
            }
            wa = wa_n;
            wb = wb_n;
            nu = nu_n;
        }
        {
            const int d = 8 * lane + (K_STEPS - 1) * 256;
            float va[8], vb[8], vn[8];
            h8_u4(wa, va);
            h8_u4(wb, vb);
            h8_u4(nu, vn);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                va[i] *= 1.f + vn[i];
                vb[i] *= 1.f + vn[i];
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xr = xb + (size_t)t * HC_H + d;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
                const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
                acc0[t] += va[0] * a.x + va[1] * a.y + va[2] * a.z + va[3] * a.w + va[4] * b.x + va[5] * b.y +
                           va[6] * b.z + va[7] * b.w;
                acc1[t] += vb[0] * a.x + vb[1] * a.y + vb[2] * a.z + vb[3] * a.w + vb[4] * b.x + vb[5] * b.y +
                           vb[6] * b.z + vb[7] * b.w;
            }
        }
        gbp_pdl::pdl_trigger();
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v0 = warp_sum(acc0[t]);
            const float v1 = warp_sum(acc1[t]);
            if (lane == 0) {
                P[((size_t)t * R + r) * HC + s] = v0;
                P[((size_t)t * R + r + 1) * HC + s] = v1;
            }
        }
        return;
    }
    const int q = job - PAIRS;
    if (q >= NT * HC) return;
    const int t = q / HC, s = q % HC;
    const float* xr = x + (size_t)(t0 + t) * HC_H + (size_t)s * H;
    float a = 0.f;
    for (int dd = 4 * lane; dd < H; dd += 128) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr + dd));
        a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    a = warp_sum(a);
    if (lane == 0) ss[t * HC + s] = a;
}

// k2r_stream: one stream's contribution to a group of TG rows: the k2c_qfn_stream arithmetic for those rows.
// t_base is the group's first row (for the dbg_z layout only).
template <int Q_H, int Q_RANK, int TG, int NT>
__device__ __forceinline__ void k2r_stream(const half* uprow, const float nv, const float* low, const float* xrow,
                                           const float* rms, int lane, int d, int s, int t_base, float (&out)[TG],
                                           float* dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC;
    constexpr int LOWP = (Q_RANK / 8) * 12;
    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(uprow + 8 * lane));
    float acc[TG];
#pragma unroll
    for (int t = 0; t < TG; ++t) acc[t] = 0.f;
    float wv[8];
    h8_u4(u0, wv);
    {
        const int c = 12 * lane;  // low_index(t, 8 * lane)
#pragma unroll
        for (int t = 0; t < TG; ++t) {
            const float* l = low + t * LOWP + c;
            const float4 a = *reinterpret_cast<const float4*>(l);
            const float4 b = *reinterpret_cast<const float4*>(l + 4);
            acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                      wv[6] * b.z + wv[7] * b.w;
        }
    }
    if constexpr (Q_RANK > 256) {
        if (lane < 8) {
            const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(uprow + 256 + 8 * lane));
            h8_u4(u1, wv);
            const int c = 384 + 12 * lane;  // low_index(t, 256 + 8 * lane)
#pragma unroll
            for (int t = 0; t < TG; ++t) {
                const float* l = low + t * LOWP + c;
                const float4 a = *reinterpret_cast<const float4*>(l);
                const float4 b = *reinterpret_cast<const float4*>(l + 4);
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y +
                          wv[6] * b.z + wv[7] * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TG; ++t) {
        const float z = warp_sum(acc[t]);
        if (dbg_z) dbg_z[((size_t)s * NT + t_base + t) * H + d] = z;
        const float xv = xrow[(size_t)t * (size_t)HC * H + d];
        out[t] += xv * rms[t * HC + s] * nv / (1.f + __expf(-z));
    }
}

// k2r_qfn_kernel: the k2c arithmetic with compile-time row groups of K2R_TG rows (a partial last group is allowed), so NT
// need not be a multiple of the group size. Each group runs every stream for its rows, then stores its outputs.
constexpr int K2R_TG = 4;  // rows per register group of k2r_qfn_kernel: 64 registers, two 512-thread CTAs per SM
template <int Q_H, int Q_RANK, int NT, int TB, int GS>
__device__ __forceinline__ void k2r_rows(const half* up, const float (&nvs)[QFN_HC], const float* low, const float* rms,
                                         const float* x, __nv_bfloat16* y, float inv_hc, int t0, int lane, int d,
                                         float* dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int LOWP = (RANK / 8) * 12;
    float out[GS];
#pragma unroll
    for (int t = 0; t < GS; ++t) out[t] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s)
        k2r_stream<Q_H, Q_RANK, GS, NT>(up + ((size_t)s * H + d) * RANK, nvs[s], low + TB * LOWP,
                                        x + (size_t)s * H + (size_t)TB * HC * H, rms + TB * HC, lane, d, s, TB, out,
                                        dbg_z);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < GS; ++t) y[(size_t)(t0 + TB + t) * H + d] = __float2bfloat16(out[t] * inv_hc);
    }
}

template <int Q_H, int Q_RANK, int NT, int TB>
__device__ __forceinline__ void k2r_all(const half* up, const float (&nvs)[QFN_HC], const float* low, const float* rms,
                                        const float* x, __nv_bfloat16* y, float inv_hc, int t0, int lane, int d,
                                        float* dbg_z) {
    if constexpr (TB < NT) {
        constexpr int rem = NT - TB;
        constexpr int GS = rem < K2R_TG ? rem : K2R_TG;
        k2r_rows<Q_H, Q_RANK, NT, TB, GS>(up, nvs, low, rms, x, y, inv_hc, t0, lane, d, dbg_z);
        k2r_all<Q_H, Q_RANK, NT, TB + GS>(up, nvs, low, rms, x, y, inv_hc, t0, lane, d, dbg_z);
    }
}

template <int Q_H, int Q_RANK, int NT, int NINJ>
__global__ void __launch_bounds__(512, 2) k2r_qfn_kernel(const float* __restrict__ x, const half* __restrict__ nw,
                                                         const half* __restrict__ up, const float* __restrict__ P,
                                                         const float* __restrict__ ss, __nv_bfloat16* __restrict__ y,
                                                         float* __restrict__ inj_out, int t0, float eps,
                                                         float* __restrict__ dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int R = RANK + NINJ;
    constexpr float INV_HC = 1.f / (float)HC;
    constexpr int LOWP = (RANK / 8) * 12;
    __shared__ float s_rms[NT * HC];
    __shared__ float s_low[NT * LOWP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int d = blockIdx.x * 16 + warp;
    float nvs[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) nvs[s] = qfn_nv<H>(nw, s, d);
    gbp_pdl::pdl_wait();
    if (tid < NT * HC) s_rms[tid] = rsqrtf(ss[tid] / (float)H + eps);
    __syncthreads();
    for (int i = tid; i < NT * RANK; i += 512) {
        const int t = i / RANK, r = i % RANK;
        const float* p = P + ((size_t)t * R + r) * HC;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
        a *= INV_HC;
        s_low[low_index<RANK>(t, r)] = a / (1.f + __expf(-a));
    }
    if constexpr (NINJ > 0) {
        if (blockIdx.x == 0 && inj_out != nullptr) {
            for (int i = tid; i < NT * NINJ; i += 512) {
                const int t = i / NINJ, qq = i % NINJ;
                const float* p = P + ((size_t)t * R + RANK + qq) * HC;
                float a = 0.f;
#pragma unroll
                for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
                inj_out[(size_t)(t0 + t) * NINJ + qq] = 2.f / (1.f + __expf(-a * INV_HC));
            }
        }
    }
    __syncthreads();
    gbp_pdl::pdl_trigger();
    k2r_all<H, RANK, NT, 0>(up, nvs, s_low, s_rms, x + (size_t)t0 * (size_t)HC * H, y, INV_HC, t0, lane, d, dbg_z);
}

// Persistent path for high-SM-count discrete GPUs, including 142-SM sm_89 L40S.
template <int Q_H, int Q_RANK, int NT, int NINJ>
__global__ void __launch_bounds__(256, 2) k2c_qfn_persistent_kernel(const float* __restrict__ x,
                                                                    const half* __restrict__ nw,
                                                                    const half* __restrict__ up,
                                                                    const float* __restrict__ P,
                                                                    const float* __restrict__ ss,
                                                                    __nv_bfloat16* __restrict__ y,
                                                                    float* __restrict__ inj_out, int t0, float eps,
                                                                    float* __restrict__ dbg_z) {
    constexpr int H = Q_H, HC = QFN_HC, RANK = Q_RANK;
    constexpr int R = RANK + NINJ;
    constexpr float INV_HC = 1.f / (float)HC;
    constexpr int LOWP = (RANK / 8) * 12;
    __shared__ float s_rms[NT * HC];
    __shared__ float s_low[NT * LOWP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tiles = (H + 7) / 8;
    const int d0 = blockIdx.x * 8 + warp;
    constexpr bool PF = true;
    const half* upbase0 = up + (size_t)d0 * RANK;
    // Pre-barrier prefetch for the first tile; two CTAs/SM allow 128 registers per thread.
    const uint4 p0 = PF ? __ldg(reinterpret_cast<const uint4*>(upbase0 + 8 * lane)) : make_uint4(0, 0, 0, 0);
    const uint4 p1 = PF ? __ldg(reinterpret_cast<const uint4*>(upbase0 + (size_t)H * RANK + 8 * lane))
                        : make_uint4(0, 0, 0, 0);
    const uint4 p2 = PF ? __ldg(reinterpret_cast<const uint4*>(upbase0 + (size_t)(2 * H) * RANK + 8 * lane))
                        : make_uint4(0, 0, 0, 0);
    const uint4 p3 = PF ? __ldg(reinterpret_cast<const uint4*>(upbase0 + (size_t)(3 * H) * RANK + 8 * lane))
                        : make_uint4(0, 0, 0, 0);
    const float nva0 = qfn_nv<H>(nw, 0, d0);
    const float nva1 = qfn_nv<H>(nw, 1, d0);
    const float nva2 = qfn_nv<H>(nw, 2, d0);
    const float nva3 = qfn_nv<H>(nw, 3, d0);
    gbp_pdl::pdl_wait();
    if (tid < NT * HC) s_rms[tid] = rsqrtf(ss[tid] / (float)H + eps);
    __syncthreads();
    for (int i = tid; i < NT * RANK; i += 256) {
        const int t = i / RANK, r = i % RANK;
        const float* p = P + ((size_t)t * R + r) * HC;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
        a *= INV_HC;
        s_low[low_index<RANK>(t, r)] = a / (1.f + __expf(-a));
    }
    if constexpr (NINJ > 0) {
        if (blockIdx.x == 0 && inj_out != nullptr) {
            for (int i = tid; i < NT * NINJ; i += 256) {
                const int t = i / NINJ, qq = i % NINJ;
                const float* p = P + ((size_t)t * R + RANK + qq) * HC;
                float a = 0.f;
#pragma unroll
                for (int s = 0; s < HC; ++s) a += s_rms[t * HC + s] * p[s];
                inj_out[(size_t)(t0 + t) * NINJ + qq] = 2.f / (1.f + __expf(-a * INV_HC));
            }
        }
    }
    __syncthreads();
    const float* xrow0 = x + (size_t)t0 * (size_t)HC * H;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const bool first = tile == blockIdx.x;
        const int d = tile * 8 + warp;
        const half* upbase = up + (size_t)d * RANK;
        const uint4 u0a = PF ? (first ? p0 : __ldg(reinterpret_cast<const uint4*>(upbase + 8 * lane)))
                             : make_uint4(0, 0, 0, 0);
        const uint4 u1a = PF ? (first ? p1 : __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)H * RANK + 8 * lane)))
                             : make_uint4(0, 0, 0, 0);
        const uint4 u2a = PF ? (first ? p2 : __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)(2 * H) * RANK + 8 * lane)))
                             : make_uint4(0, 0, 0, 0);
        const uint4 u3a = PF ? (first ? p3 : __ldg(reinterpret_cast<const uint4*>(upbase + (size_t)(3 * H) * RANK + 8 * lane)))
                             : make_uint4(0, 0, 0, 0);
        const float nv0 = first ? nva0 : qfn_nv<H>(nw, 0, d);
        const float nv1 = first ? nva1 : qfn_nv<H>(nw, 1, d);
        const float nv2 = first ? nva2 : qfn_nv<H>(nw, 2, d);
        const float nv3 = first ? nva3 : qfn_nv<H>(nw, 3, d);
        float out[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) out[t] = 0.f;
        k2c_qfn_stream<H, RANK, NT, PF>(u0a, upbase, nv0, s_low, xrow0, s_rms, lane, d, 0, out, dbg_z);
        k2c_qfn_stream<H, RANK, NT, PF>(u1a, upbase + (size_t)H * RANK, nv1, s_low, xrow0 + (size_t)H, s_rms, lane, d, 1,
                                        out, dbg_z);
        k2c_qfn_stream<H, RANK, NT, PF>(u2a, upbase + (size_t)(2 * H) * RANK, nv2, s_low, xrow0 + (size_t)(2 * H), s_rms,
                                        lane, d, 2, out, dbg_z);
        k2c_qfn_stream<H, RANK, NT, PF>(u3a, upbase + (size_t)(3 * H) * RANK, nv3, s_low, xrow0 + (size_t)(3 * H), s_rms,
                                        lane, d, 3, out, dbg_z);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) y[(size_t)(t0 + t) * H + d] = __float2bfloat16(out[t] * INV_HC);
        }
    }
}

}  // namespace hcx

using namespace hcx;

static int hcx_sm_count() {
    static int cached_sms[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (dev < 0 || dev >= 16) return 0;
    if (cached_sms[dev] == 0)
        cudaDeviceGetAttribute(&cached_sms[dev], cudaDevAttrMultiProcessorCount, dev);
    return cached_sms[dev];
}

// Scratch floats: P [QFN_MAXW][rank + ninj][hc] + ss [QFN_MAXW][hc].
GB_EXPORT size_t gb_hcx_scratch_bytes(int hc, int rank, int ninj) {
    return ((size_t)QFN_MAXW * (rank + ninj) * hc + (size_t)QFN_MAXW * hc) * sizeof(float);
}

// The operands of one QFN pass. inj_out reaches the k2 kernels only when the mixer has inject rows.
struct QfnPass {
    const float* streams;
    const half* hc_norm_w;
    const half* down_w;
    const half* up_w;
    const half* inject_w;
    __nv_bfloat16* y_out;
    float* inj_out;
    float* P;
    float* ss;
    int t0;
    float eps;
    float* dbg_z;
    int sms;
    cudaStream_t st;
};

// k1 of an NT-row pass: k1b_qfn_cached on >= 100-SM parts, k1p2_qfn (two rows a warp) on fewer SMs.
template <int Q_H, int Q_RANK, int NT, int NINJ>
static int qfn_k1(const QfnPass& p) {
    constexpr int R = Q_RANK + NINJ;
    const bool pdl = pdl_mhc();
    if (p.sms >= 100) {
        const int grid = (R * QFN_HC + NT * QFN_HC + 7) / 8;
        return gbp_pdl::launch_pdl(pdl, k1b_qfn_cached_kernel<Q_H, Q_RANK, NT, NINJ>, dim3(grid), dim3(256), 0, p.st,
                                   p.streams, p.hc_norm_w, p.down_w, p.inject_w, p.P, p.ss, p.t0);
    } else {
        const int grid = (R * QFN_HC / 2 + NT * QFN_HC + 7) / 8;
        return gbp_pdl::launch_pdl(pdl, k1p2_qfn_kernel<Q_H, Q_RANK, NT, NINJ>, dim3(grid), dim3(256), 0, p.st,
                                   p.streams, p.hc_norm_w, p.down_w, p.inject_w, p.P, p.ss, p.t0);
    }
}

// k2 of an NT-row pass: 8-warp persistent CTAs (at most two an SM) on >= 100-SM parts; on fewer SMs 16-column 512-thread
// CTAs: k2c_qfn_512 at NT = 8, 9, 12 and k2r_qfn (row groups of K2R_TG) elsewhere.
template <int Q_H, int Q_RANK, int NT, int NINJ>
static int qfn_k2(const QfnPass& p) {
    const bool pdl = pdl_mhc();
    if (p.sms >= 100) {
        const int tiles = (Q_H + 7) / 8;
        int p_ctas = 2 * p.sms;
        if (p_ctas > tiles) p_ctas = tiles;
        return gbp_pdl::launch_pdl(pdl, k2c_qfn_persistent_kernel<Q_H, Q_RANK, NT, NINJ>, dim3(p_ctas), dim3(256), 0,
                                   p.st, p.streams, p.hc_norm_w, p.up_w, p.P, p.ss, p.y_out, p.inj_out, p.t0, p.eps,
                                   p.dbg_z);
    } else {
        if constexpr (NT == 8 || NT == 9 || NT == 12) {
            return gbp_pdl::launch_pdl(pdl, k2c_qfn_512_kernel<Q_H, Q_RANK, NT, NINJ>, dim3((Q_H + 15) / 16), dim3(512),
                                       0, p.st, p.streams, p.hc_norm_w, p.up_w, p.P, p.ss, p.y_out, p.inj_out, p.t0,
                                       p.eps, p.dbg_z);
        } else {
            return gbp_pdl::launch_pdl(pdl, k2r_qfn_kernel<Q_H, Q_RANK, NT, NINJ>, dim3((Q_H + 15) / 16), dim3(512), 0,
                                       p.st, p.streams, p.hc_norm_w, p.up_w, p.P, p.ss, p.y_out, p.inj_out, p.t0, p.eps,
                                       p.dbg_z);
        }
    }
}

// One NT-row pass: k1 writes P and ss, then k2 reads them. Returns the first launch error, or 0.
template <int Q_H, int Q_RANK, int NT, int NINJ>
static int qfn_pass(const QfnPass& p) {
    const int rc = qfn_k1<Q_H, Q_RANK, NT, NINJ>(p);
    if (rc) return rc;
    return qfn_k2<Q_H, Q_RANK, NT, NINJ>(p);
}

// The pass for `nt` rows (1..QFN_MAXW): one template instance per row count.
template <int Q_H, int Q_RANK, int NINJ>
static int qfn_rows(int nt, const QfnPass& p) {
    switch (nt) {
        case 1: return qfn_pass<Q_H, Q_RANK, 1, NINJ>(p);
        case 2: return qfn_pass<Q_H, Q_RANK, 2, NINJ>(p);
        case 3: return qfn_pass<Q_H, Q_RANK, 3, NINJ>(p);
        case 4: return qfn_pass<Q_H, Q_RANK, 4, NINJ>(p);
        case 5: return qfn_pass<Q_H, Q_RANK, 5, NINJ>(p);
        case 6: return qfn_pass<Q_H, Q_RANK, 6, NINJ>(p);
        case 7: return qfn_pass<Q_H, Q_RANK, 7, NINJ>(p);
        case 8: return qfn_pass<Q_H, Q_RANK, 8, NINJ>(p);
        case 9: return qfn_pass<Q_H, Q_RANK, 9, NINJ>(p);
        case 10: return qfn_pass<Q_H, Q_RANK, 10, NINJ>(p);
        case 11: return qfn_pass<Q_H, Q_RANK, 11, NINJ>(p);
        case 12: return qfn_pass<Q_H, Q_RANK, 12, NINJ>(p);
        case 13: return qfn_pass<Q_H, Q_RANK, 13, NINJ>(p);
        case 14: return qfn_pass<Q_H, Q_RANK, 14, NINJ>(p);
        case 15: return qfn_pass<Q_H, Q_RANK, 15, NINJ>(p);
        default: return qfn_pass<Q_H, Q_RANK, 16, NINJ>(p);
    }
}

// The shape's pass for `ninj` inject rows (0 or 4).
template <int Q_H, int Q_RANK>
static int qfn_run(int nt, int ninj, const QfnPass& p) {
    return ninj == 0 ? qfn_rows<Q_H, Q_RANK, 0>(nt, p) : qfn_rows<Q_H, Q_RANK, 4>(nt, p);
}

// y [T][H] bf16 (and inj [T][hc] when inject_w != null) from streams [T][hc][H] fp32. Same contract as gb_hc_pre.
// `ref=false` (gb_hcx_pre / gb_hcx_pre_z) runs the decode fast kernels, bit-identical to k1/k2; `ref=true`
// (gb_hcx_pre_ref / gb_hcx_pre_z_ref) launches the reference k1_kernel/k2_kernel directly for the bit-exact GPU tests.
// The QFN fast path covers Flash-Next (H 2560, rank 320) and Qwen4-35B-A3B (H 2048, rank 256) at hc 4 with 0 or 4 inject
// rows. On parts with fewer than 100 SMs a pass covers up to QFN_MAXW rows, so the fp16 mixer weights are read once per
// pass; parts with >= 100 SMs keep TMAX-row passes.
static int hcx_pre_impl(const void* streams, const void* hc_norm_w, const void* down_w, const void* up_w,
                        const void* inject_w, void* y_out, float* inj_out, void* scratch, unsigned int hidden_size,
                        unsigned int hc_mult, unsigned int rank, float eps, unsigned int num_tokens, void* stream,
                        bool ref, float* dbg_z) {
    if (num_tokens == 0) return 0;
    const int H = (int)hidden_size, hc = (int)hc_mult, rk = (int)rank;
    if (H % 256 || rk % 8 || hc > 8) return (int)cudaErrorInvalidValue;
    const int ninj = inject_w ? hc : 0;
    const int R = rk + ninj;
    const bool qfn_fe = H == 2560 && rk == 320;
    const bool qfn_q4 = H == 2048 && rk == 256;
    const bool qfn = !ref && hc == QFN_HC && (qfn_fe || qfn_q4) && (ninj == 0 || ninj == 4);
    const int sms = qfn ? hcx_sm_count() : 0;
    cudaStream_t st = gb_stream(stream);
    float* P = static_cast<float*>(scratch);
    float* ss = P + (size_t)QFN_MAXW * R * hc;
    const int pw = (qfn && sms < 100) ? QFN_MAXW : TMAX;  // one weight read per pass (sub-100-SM parts)
    for (int t0 = 0; t0 < (int)num_tokens; t0 += pw) {
        const int nt = min(pw, (int)num_tokens - t0);
        if (qfn) {
            const QfnPass p{(const float*)streams, (const half*)hc_norm_w, (const half*)down_w, (const half*)up_w,
                            (const half*)inject_w, (__nv_bfloat16*)y_out, inject_w ? inj_out : nullptr, P, ss, t0,
                            eps, dbg_z, sms, st};
            const int rc = qfn_fe ? qfn_run<2560, 320>(nt, ninj, p) : qfn_run<2048, 256>(nt, ninj, p);
            if (rc) return rc;
            continue;
        }
        const int jobs = R * hc + nt * hc;
        const bool use_k1b = !ref;
        const bool use_k2b = !ref;
        if (use_k1b) {
            k1b_kernel<<<(jobs + 7) / 8, 256, 0, st>>>((const float*)streams, (const half*)hc_norm_w,
                                                       (const half*)down_w, (const half*)inject_w, P, ss, t0, nt, H,
                                                       hc, rk, ninj);
        } else {
            k1_kernel<<<(jobs + 3) / 4, 128, 0, st>>>((const float*)streams, (const half*)hc_norm_w,
                                                      (const half*)down_w, (const half*)inject_w, P, ss, t0, nt, H,
                                                      hc, rk, ninj);
        }
        int rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        if (use_k2b) {
            k2c_kernel<<<(H + 15) / 16, 512, (size_t)nt * rk * sizeof(float), st>>>(
                (const float*)streams, (const half*)hc_norm_w, (const half*)up_w, P, ss, (__nv_bfloat16*)y_out,
                inject_w ? inj_out : nullptr, t0, nt, H, hc, rk, ninj, eps, dbg_z);
        } else {
            k2_kernel<<<(H + 7) / 8, 256, (size_t)nt * rk * sizeof(float), st>>>(
                (const float*)streams, (const half*)hc_norm_w, (const half*)up_w, P, ss, (__nv_bfloat16*)y_out,
                inject_w ? inj_out : nullptr, t0, nt, H, hc, rk, ninj, eps, dbg_z);
        }
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
    }
    return 0;
}

GB_EXPORT int gb_hcx_pre(const void* streams, const void* hc_norm_w, const void* down_w, const void* up_w,
                         const void* inject_w, void* y_out, float* inj_out, void* scratch, unsigned int hidden_size,
                         unsigned int hc_mult, unsigned int rank, float eps, unsigned int num_tokens, void* stream) {
    return hcx_pre_impl(streams, hc_norm_w, down_w, up_w, inject_w, y_out, inj_out, scratch, hidden_size, hc_mult,
                        rank, eps, num_tokens, stream, false, nullptr);
}

GB_EXPORT int gb_hcx_pre_ref(const void* streams, const void* hc_norm_w, const void* down_w, const void* up_w,
                             const void* inject_w, void* y_out, float* inj_out, void* scratch,
                             unsigned int hidden_size, unsigned int hc_mult, unsigned int rank, float eps,
                             unsigned int num_tokens, void* stream) {
    return hcx_pre_impl(streams, hc_norm_w, down_w, up_w, inject_w, y_out, inj_out, scratch, hidden_size, hc_mult,
                        rank, eps, num_tokens, stream, true, nullptr);
}

// z-dump entry points (debug aids, not a production path): run the new/ref k2 with dbg_z writes into `z_out`
// ([hc * nt, H] floats) and the same P/ss machinery, so the test can compare the pre-sigmoid sums bit for bit.
GB_EXPORT int gb_hcx_pre_z(const void* streams, const void* hc_norm_w, const void* down_w, const void* up_w,
                           const void* inject_w, void* y_out, float* inj_out, void* scratch, float* z_out,
                           unsigned int hidden_size, unsigned int hc_mult, unsigned int rank, float eps,
                           unsigned int num_tokens, void* stream) {
    return hcx_pre_impl(streams, hc_norm_w, down_w, up_w, inject_w, y_out, inj_out, scratch, hidden_size, hc_mult,
                        rank, eps, num_tokens, stream, false, z_out);
}

GB_EXPORT int gb_hcx_pre_z_ref(const void* streams, const void* hc_norm_w, const void* down_w, const void* up_w,
                               const void* inject_w, void* y_out, float* inj_out, void* scratch, float* z_out,
                               unsigned int hidden_size, unsigned int hc_mult, unsigned int rank, float eps,
                               unsigned int num_tokens, void* stream) {
    return hcx_pre_impl(streams, hc_norm_w, down_w, up_w, inject_w, y_out, inj_out, scratch, hidden_size, hc_mult,
                        rank, eps, num_tokens, stream, true, z_out);
}
