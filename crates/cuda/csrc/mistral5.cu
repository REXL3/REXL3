// gb-nvcc: --fmad=false
// CUDA kernels for the Mistral 5 Flash (NemoChonk) hybrid architecture:
//   - 3-stream wide residual (embed replicate, read+RMSNorm, write+retention)
//   - Gated Delta Product (GDP): causal width-4 conv1d+SiLU, 3-Householder linear attention recurrence,
//     SiLU output gate, per-head RMSNorm
//   - Sparse-MQA (32 Q heads, 1 KV head, dim=256, NoPE) + DSA Lightning Indexer (8 heads, dim=128, top-2048)
//   - Shortcut Latent MoE routing (logit-space bias, top-10 normalized sigmoid * 3.16, TP-owned bucketing,
//     clamped_relu2(16.0), TP-owned combine) -- EXL3 3-bit Mul1 expert matmuls reuse gb_nm2_gemmk
//   - Plain BF16 linear (for small non-FP8 projections, router gate, and FP32-logit LM head)
//   - Exact F32 top-k + log-sum-exp readout

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>

#include "common.cuh"

namespace {

constexpr int ERR_INVALID = 1;
constexpr int kM5Experts = 512;
constexpr int kM5TopK = 10;

bool m5_cuda_alive() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess;
}

struct M5CublasHandle {
    cublasHandle_t h = nullptr;
    ~M5CublasHandle() {
        if (h && m5_cuda_alive()) cublasDestroy(h);
        h = nullptr;
    }
};

cublasHandle_t m5_cublas_handle() {
    static thread_local M5CublasHandle t;
    if (!t.h && cublasCreate(&t.h) != CUBLAS_STATUS_SUCCESS) t.h = nullptr;
    return t.h;
}

__device__ __forceinline__ float bf2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f2bf(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_exact(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float siluf_exact(float x) {
    return x * sigmoidf_exact(x);
}

__device__ __forceinline__ float clamped_relu2_val(float x, float clamp_scale) {
    float c = bf2f(f2bf(clamp_scale * tanhf(x / clamp_scale)));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// -----------------------------------------------------------------------------
// 1. Embedding -> 3-stream wide residual [rows, num_streams, hidden] BF16
// -----------------------------------------------------------------------------
__global__ void m5_embed_wide_k(
    const int32_t* __restrict__ tokens,
    const uint16_t* __restrict__ emb,
    uint16_t* __restrict__ out,
    int rows,
    int hidden,
    int num_streams,
    int vocab
) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || h >= hidden) return;
    int32_t tok = tokens[r];
    if (tok < 0 || tok >= vocab) tok = 0;
    const uint16_t v = emb[(size_t)tok * hidden + h];
    for (int s = 0; s < num_streams; ++s) {
        out[((size_t)r * num_streams + s) * hidden + h] = v;
    }
}

// -----------------------------------------------------------------------------
// 2. Wide residual read + RMSNorm: [rows, S, H] BF16 -> [rows, H] BF16
// -----------------------------------------------------------------------------
__global__ void m5_wide_read_norm_k(
    const uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out,
    int rows,
    int hidden,
    int num_streams,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;

    __shared__ float u_s[8];
    __shared__ float warp_sum[8];
    if (tid < num_streams) {
        // Exact match to wide_read: sigmoid(read_logit.float()).to(BF).float()
        u_s[tid] = bf2f(f2bf(sigmoidf_exact(bf2f(read_logit[tid]))));
    }
    __syncthreads();

    float sum_sq = 0.0f;
    const uint16_t* base = streams + (size_t)r * num_streams * hidden;
    uint16_t* dst = out + (size_t)r * hidden;

    if ((hidden & 7) == 0 && num_streams == 3) {
        const int h8 = hidden >> 3;
        const uint4* s0 = reinterpret_cast<const uint4*>(base);
        const uint4* s1 = reinterpret_cast<const uint4*>(base + hidden);
        const uint4* s2 = reinterpret_cast<const uint4*>(base + (size_t)2 * hidden);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const float u0 = u_s[0], u1 = u_s[1], u2 = u_s[2];
        for (int idx = tid; idx < h8; idx += blockDim.x) {
            const uint4 v0 = s0[idx], v1 = s1[idx], v2 = s2[idx];
            const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&v0);
            const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&v1);
            const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&v2);
            uint4 out4;
            uint16_t* o = reinterpret_cast<uint16_t*>(&out4);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float acc = bf2f(a0[e]) * u0 + bf2f(a1[e]) * u1 + bf2f(a2[e]) * u2;
                uint16_t mb = f2bf(acc);
                o[e] = mb;
                float mf = bf2f(mb);
                sum_sq += mf * mf;
            }
            d4[idx] = out4;
        }
    } else {
        for (int h = tid; h < hidden; h += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                acc += bf2f(base[(size_t)s * hidden + h]) * u_s[s];
            }
            uint16_t mb = f2bf(acc);
            dst[h] = mb;
            float mf = bf2f(mb);
            sum_sq += mf * mf;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sum[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) warp_sum[0] = rsqrtf(v / (float)hidden + eps);
    }
    __syncthreads();
    const float inv_rms = warp_sum[0];

    if ((hidden & 7) == 0) {
        const int h8 = hidden >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
        for (int idx = tid; idx < h8; idx += blockDim.x) {
            uint4 dv = d4[idx];
            const uint4 wv = w4[idx];
            uint16_t* dp = reinterpret_cast<uint16_t*>(&dv);
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                dp[e] = f2bf(bf2f(dp[e]) * inv_rms * bf2f(wp[e]));
            }
            d4[idx] = dv;
        }
    } else {
        for (int h = tid; h < hidden; h += blockDim.x) {
            float mf = bf2f(dst[h]);
            float wf = bf2f(norm_w[h]);
            dst[h] = f2bf(mf * inv_rms * wf);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Wide residual write (+ optional second update added before writing)
// -----------------------------------------------------------------------------
__global__ void m5_wide_write_k(
    uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ update2,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    int rows,
    int hidden,
    int num_streams,
    float max_forget
) {
    const int r = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || h >= hidden) return;

    __shared__ float w_s[8], ret_s[8];
    if (threadIdx.x < num_streams) {
        w_s[threadIdx.x] = 2.0f * sigmoidf_exact(bf2f(write_logit[threadIdx.x]));
        ret_s[threadIdx.x] = 1.0f - max_forget * sigmoidf_exact(-bf2f(retention_logit[threadIdx.x]));
    }
    __syncthreads();

    float u = bf2f(update[(size_t)r * hidden + h]);
    if (update2 != nullptr) {
        u = bf2f(f2bf(u + bf2f(update2[(size_t)r * hidden + h])));
    }
    uint16_t* base = streams + (size_t)r * num_streams * hidden;
    for (int s = 0; s < num_streams; ++s) {
        const float cur = bf2f(base[(size_t)s * hidden + h]);
        base[(size_t)s * hidden + h] = f2bf(cur * ret_s[s] + u * w_s[s]);
    }
}

// -----------------------------------------------------------------------------
// 4. Standalone RMSNorm & LayerNorm & Casts & Clamped-ReLU^2
// -----------------------------------------------------------------------------
__global__ void m5_rmsnorm_bf16_k(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float warp_sum[8];
    const uint16_t* xr = x + (size_t)r * dim;
    uint16_t* yr = out + (size_t)r * dim;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = bf2f(xr[i]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) warp_sum[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = f2bf(bf2f(xr[i]) * inv * bf2f(w[i]));
    }
}

__global__ void m5_layernorm_bf16_k(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float warp_s1[8];
    __shared__ float warp_s2[8];
    const uint16_t* xr = x + (size_t)r * dim;
    uint16_t* yr = out + (size_t)r * dim;

    float s1 = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) s1 += bf2f(xr[i]);
    for (int off = 16; off > 0; off >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_s1[warp] = s1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_s1[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) warp_s1[0] = v / (float)dim;
    }
    __syncthreads();
    const float mean = warp_s1[0];

    float s2 = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = bf2f(xr[i]) - mean;
        s2 += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    if (lane == 0) warp_s2[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_s2[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) warp_s2[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv = warp_s2[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = (bf2f(xr[i]) - mean) * inv * bf2f(w[i]) + bf2f(b[i]);
        yr[i] = f2bf(v);
    }
}

__global__ void m5_bf16_to_f32_k(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf2f(src[i]);
}

__global__ void m5_f32_to_bf16_k(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(src[i]);
}

__global__ void m5_clamped_relu2_bf16_k(uint16_t* __restrict__ x, size_t n, float clamp_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f2bf(clamped_relu2_val(bf2f(x[i]), clamp_scale));
}

__global__ void m5_clamped_relu2_f32_k(float* __restrict__ x, size_t n, float clamp_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamped_relu2_val(x[i], clamp_scale);
}

// -----------------------------------------------------------------------------
// 5. BF16 Linear: y[m, n] = x[m, k] @ w[n, k]^T (y in BF16 or F32)
//    Warp per output column, tiling up to 4 rows per launch block to reuse weight loads.
// -----------------------------------------------------------------------------
__global__ void m5_bf16_linear_k(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    void* __restrict__ y,
    int m,
    int k,
    int n,
    int y_f32
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int row0 = blockIdx.y * 4;
    if (col >= n || row0 >= m) return;

    const int n_rows = min(4, m - row0);
    const uint16_t* wc = w + (size_t)col * k;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Vectorized 8-bf16 (16-byte) loop when k % 8 == 0
    const int k8 = k >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wc);
    const uint4* xv0 = reinterpret_cast<const uint4*>(x + (size_t)(row0 + 0) * k);
    const uint4* xv1 = (n_rows > 1) ? reinterpret_cast<const uint4*>(x + (size_t)(row0 + 1) * k) : nullptr;
    const uint4* xv2 = (n_rows > 2) ? reinterpret_cast<const uint4*>(x + (size_t)(row0 + 2) * k) : nullptr;
    const uint4* xv3 = (n_rows > 3) ? reinterpret_cast<const uint4*>(x + (size_t)(row0 + 3) * k) : nullptr;

    auto dot8 = [](uint4 a, uint4 b) -> float {
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(a2[i]);
            float2 fb = __bfloat1622float2(b2[i]);
            s += fa.x * fb.x + fa.y * fb.y;
        }
        return s;
    };

    for (int i = lane; i < k8; i += 32) {
        const uint4 w8 = __ldg(wv + i);
        acc0 += dot8(w8, __ldg(xv0 + i));
        if (n_rows > 1) acc1 += dot8(w8, __ldg(xv1 + i));
        if (n_rows > 2) acc2 += dot8(w8, __ldg(xv2 + i));
        if (n_rows > 3) acc3 += dot8(w8, __ldg(xv3 + i));
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        if (n_rows > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
        if (n_rows > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
        if (n_rows > 3) acc3 += __shfl_xor_sync(0xffffffffu, acc3, off);
    }

    if (lane == 0) {
        if (y_f32) {
            float* yf = static_cast<float*>(y);
            yf[(size_t)(row0 + 0) * n + col] = acc0;
            if (n_rows > 1) yf[(size_t)(row0 + 1) * n + col] = acc1;
            if (n_rows > 2) yf[(size_t)(row0 + 2) * n + col] = acc2;
            if (n_rows > 3) yf[(size_t)(row0 + 3) * n + col] = acc3;
        } else {
            uint16_t* yb = static_cast<uint16_t*>(y);
            yb[(size_t)(row0 + 0) * n + col] = f2bf(acc0);
            if (n_rows > 1) yb[(size_t)(row0 + 1) * n + col] = f2bf(acc1);
            if (n_rows > 2) yb[(size_t)(row0 + 2) * n + col] = f2bf(acc2);
            if (n_rows > 3) yb[(size_t)(row0 + 3) * n + col] = f2bf(acc3);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. GDP (Gated Delta Product): causal width-4 conv1d + SiLU + rolling state
//    conv_state: [channels, 3] BF16 (holds the 3 previous raw inputs)
//    conv_w:     [channels, 4] BF16 (w[0] oldest .. w[3] current)
//    out_f32:    [rows, channels] F32 = F.silu(z).to(BF16).float()
// -----------------------------------------------------------------------------
__global__ void m5_gdp_conv_silu_k(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ conv_w,
    uint16_t* __restrict__ conv_state,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ snap0,
    uint16_t* __restrict__ snap1,
    uint16_t* __restrict__ snap2,
    int rows,
    int channels
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const float w0 = bf2f(conv_w[(size_t)c * 4 + 0]);
    const float w1 = bf2f(conv_w[(size_t)c * 4 + 1]);
    const float w2 = bf2f(conv_w[(size_t)c * 4 + 2]);
    const float w3 = bf2f(conv_w[(size_t)c * 4 + 3]);

    float s0 = bf2f(conv_state[(size_t)c * 3 + 0]);
    float s1 = bf2f(conv_state[(size_t)c * 3 + 1]);
    float s2 = bf2f(conv_state[(size_t)c * 3 + 2]);

    uint16_t* snaps[3] = {snap0, snap1, snap2};
    for (int t = 0; t < rows; ++t) {
        const float xcur = bf2f(x[(size_t)t * channels + c]);
        const float z = s0 * w0 + s1 * w1 + s2 * w2 + xcur * w3;
        out_f32[(size_t)t * channels + c] = bf2f(f2bf(siluf_exact(z)));
        s0 = s1;
        s1 = s2;
        s2 = xcur;
        if (t < 3 && t + 1 < rows && snaps[t]) {
            snaps[t][(size_t)c * 3 + 0] = f2bf(s0);
            snaps[t][(size_t)c * 3 + 1] = f2bf(s1);
            snaps[t][(size_t)c * 3 + 2] = f2bf(s2);
        }
    }

    conv_state[(size_t)c * 3 + 0] = f2bf(s0);
    conv_state[(size_t)c * 3 + 1] = f2bf(s1);
    conv_state[(size_t)c * 3 + 2] = f2bf(s2);
}

// -----------------------------------------------------------------------------
// 7. GDP Recurrence (40 heads, k=128, v=64, 3 Householder steps) + Gate + Per-head RMSNorm
//    Grid: (n_heads = 40), Block: 128 threads (4 warps, 16 v-rows per warp).
//    State [n_heads, 64, 128] F32 is loaded into 32KB shared memory once per call.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) m5_gdp_recurrence_k(
    const float* __restrict__ q_all,         // [rows, H, 128]
    const float* __restrict__ k_all,         // [rows, H, 3, 128]
    const float* __restrict__ v_all,         // [rows, H, 3, 64]
    const uint16_t* __restrict__ beta_all,   // [rows, H * 3] BF16
    const uint16_t* __restrict__ decay_all,  // [rows, H] BF16
    const uint16_t* __restrict__ a_log,      // [H] BF16
    const uint16_t* __restrict__ dt_bias,    // [H] BF16
    const uint16_t* __restrict__ o_gate_all, // [rows, H * 64] BF16
    const uint16_t* __restrict__ o_norm_w,   // [H * 64] BF16
    float* __restrict__ state_global,        // [H, 64, 128] F32
    uint16_t* __restrict__ out_bf16,         // [rows, H * 64] BF16
    float* __restrict__ snap0,
    float* __restrict__ snap1,
    float* __restrict__ snap2,
    int rows,
    int n_heads,
    float eps
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float st[64][128];
    __shared__ float q_s[128];
    __shared__ float k_s[3][128];
    __shared__ float v_s[3][64];
    __shared__ float o_s[64];
    __shared__ float norm_s[64];
    __shared__ float red_s[4];

    const float a_exp = expf(bf2f(a_log[h]));
    const float dt_b = bf2f(dt_bias[h]);
    if (tid < 64) {
        norm_s[tid] = bf2f(o_norm_w[h * 64 + tid]);
    }

    // Load state[h, 64, 128] -> shared memory
    float* st_g = state_global + (size_t)h * 64 * 128;
    for (int idx = tid; idx < 64 * 128; idx += 128) {
        st[idx >> 7][idx & 127] = st_g[idx];
    }
    __syncthreads();

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < rows; ++t) {
        // Load & L2-normalize q (128) and k[0..2] (3 x 128)
        const float* qt = q_all + ((size_t)t * n_heads + h) * 128;
        const float* kt = k_all + ((size_t)t * n_heads + h) * 3 * 128;
        const float* vt = v_all + ((size_t)t * n_heads + h) * 3 * 64;

        float qv = qt[tid];
        float q2 = qv * qv;
        for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        if (lane == 0) red_s[warp] = q2;
        __syncthreads();
        const float q_inv = rsqrtf(red_s[0] + red_s[1] + red_s[2] + red_s[3] + 1e-6f);
        q_s[tid] = qv * q_inv;
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float kv = kt[j * 128 + tid];
            float k2 = kv * kv;
            for (int off = 16; off > 0; off >>= 1) k2 += __shfl_xor_sync(0xffffffffu, k2, off);
            if (lane == 0) red_s[warp] = k2;
            __syncthreads();
            const float k_inv = rsqrtf(red_s[0] + red_s[1] + red_s[2] + red_s[3] + 1e-6f);
            k_s[j][tid] = kv * k_inv;
            if (tid < 64) v_s[j][tid] = vt[j * 64 + tid];
            __syncthreads();
        }

        const float g_log = fmaxf(-20.0f, -a_exp * softplusf_exact(bf2f(decay_all[(size_t)t * n_heads + h]) + dt_b));
        const float g = expf(g_log);
        const float b0 = sigmoidf_exact(bf2f(beta_all[((size_t)t * n_heads + h) * 3 + 0]));
        const float b1 = sigmoidf_exact(bf2f(beta_all[((size_t)t * n_heads + h) * 3 + 1]));
        const float b2 = sigmoidf_exact(bf2f(beta_all[((size_t)t * n_heads + h) * 3 + 2]));
        const float betas[3] = {b0, b1, b2};

        // Each warp handles 16 v-rows; each lane holds 4 k-columns (lane*4 + 0..3)
        const int c0 = lane * 4;
        const int r_lo = warp * 16;
        for (int rr = 0; rr < 16; ++rr) {
            const int r = r_lo + rr;
            float s0 = st[r][c0 + 0] * g;
            float s1 = st[r][c0 + 1] * g;
            float s2 = st[r][c0 + 2] * g;
            float s3 = st[r][c0 + 3] * g;

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float k0 = k_s[j][c0 + 0];
                const float k1 = k_s[j][c0 + 1];
                const float k2 = k_s[j][c0 + 2];
                const float k3 = k_s[j][c0 + 3];
                float dot = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float upd = (v_s[j][r] - dot) * betas[j];
                s0 += upd * k0;
                s1 += upd * k1;
                s2 += upd * k2;
                s3 += upd * k3;
            }

            st[r][c0 + 0] = s0;
            st[r][c0 + 1] = s1;
            st[r][c0 + 2] = s2;
            st[r][c0 + 3] = s3;

            float qdot = s0 * q_s[c0 + 0] + s1 * q_s[c0 + 1] + s2 * q_s[c0 + 2] + s3 * q_s[c0 + 3];
            for (int off = 16; off > 0; off >>= 1) qdot += __shfl_xor_sync(0xffffffffu, qdot, off);
            if (lane == 0) {
                const float og = bf2f(o_gate_all[((size_t)t * n_heads + h) * 64 + r]);
                // Match m5_model_forward: out.to(BF).float() * silu(o_gate)
                o_s[r] = bf2f(f2bf(qdot * scale)) * siluf_exact(og);
            }
        }
        __syncthreads();

        // Per-head RMSNorm across 64 dims -> BF16
        if (tid < 64) {
            float v = o_s[tid];
            float sq = v * v;
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0) red_s[warp] = sq;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv = rsqrtf((red_s[0] + red_s[1]) / 64.0f + eps);
            out_bf16[((size_t)t * n_heads + h) * 64 + tid] = f2bf(o_s[tid] * inv * norm_s[tid]);
        }
        if (t < 3 && t + 1 < rows) {
            float* sp = (t == 0) ? snap0 : (t == 1 ? snap1 : snap2);
            if (sp) {
                float* sp_h = sp + (size_t)h * 64 * 128;
                for (int idx = tid; idx < 64 * 128; idx += 128) {
                    sp_h[idx] = st[idx >> 7][idx & 127];
                }
            }
        }
        __syncthreads();
    }

    // Store state[h, 64, 128] back to global memory
    for (int idx = tid; idx < 64 * 128; idx += 128) {
        st_g[idx] = st[idx >> 7][idx & 127];
    }
}

// -----------------------------------------------------------------------------
// 8. Sparse-MQA (32 Q heads, 1 KV head, head_dim=256, NoPE) + DSA Indexer
// -----------------------------------------------------------------------------
__global__ void m5_kv_write_k(
    const uint16_t* __restrict__ k_in,     // [rows, 256]
    const uint16_t* __restrict__ v_in,     // [rows, 256]
    const uint16_t* __restrict__ idx_k_in, // [rows, 128]
    uint16_t* __restrict__ k_cache,        // [max_ctx, 256]
    uint16_t* __restrict__ v_cache,        // [max_ctx, 256]
    uint16_t* __restrict__ idx_k_cache,    // [max_ctx, 128]
    int pos_scalar,
    const int32_t* __restrict__ pos_dev,
    int rows
) {
    const int pos = pos_dev ? *pos_dev : pos_scalar;
    const int r = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || d >= 256) return;
    const size_t dst = (size_t)(pos + r) * 256 + d;
    const size_t src = (size_t)r * 256 + d;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
    if (d < 128 && idx_k_in && idx_k_cache) {
        idx_k_cache[(size_t)(pos + r) * 128 + d] = idx_k_in[(size_t)r * 128 + d];
    }
}

// Indexer scoring: scores[row, s] = sum_{h=0..7} (w[row, h] * wscale) * max(0, q[row, h] . idx_k_cache[s])
// Grid: (ceil(max_seq / 256), rows), Block: 256 (each thread scores one KV position s)
__global__ void m5_indexer_scores_k(
    const uint16_t* __restrict__ idx_q,       // [rows, 8, 128] BF16
    const uint16_t* __restrict__ idx_w,       // [rows, 8] BF16
    const uint16_t* __restrict__ idx_k_cache, // [max_ctx, 128] BF16
    float* __restrict__ scores,               // [rows, max_seq] F32
    int pos_scalar,
    const int32_t* __restrict__ pos_dev,
    int rows,
    int max_seq
) {
    const int pos = pos_dev ? *pos_dev : pos_scalar;
    const int r = blockIdx.y;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || s >= max_seq) return;
    const int seq_len = pos + r + 1;
    if (s >= seq_len) {
        scores[(size_t)r * max_seq + s] = -1e30f;
        return;
    }
    const float wscale = 0.03125f; // (128^-0.5) * (8^-0.5) = 1/32
    const uint16_t* ks = idx_k_cache + (size_t)s * 128;
    const uint16_t* qr = idx_q + (size_t)r * 8 * 128;
    const uint16_t* wr = idx_w + (size_t)r * 8;

    float total = 0.0f;
    for (int h = 0; h < 8; ++h) {
        const float wh = bf2f(wr[h]) * wscale;
        const uint16_t* qh = qr + h * 128;
        float dot = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 128; ++d) {
            dot += bf2f(qh[d]) * bf2f(ks[d]);
        }
        if (dot > 0.0f) total += wh * dot;
    }
    scores[(size_t)r * max_seq + s] = total;
}

// Fast exact DETERMINISTIC top-K (K = 2048) selection per row over scores[row, 0..seq_len).
// Emits indices in strictly ascending order with deterministic lowest-index tie-breaking so TP ranks agree bit-for-bit.
// Grid: (rows), Block: 256
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void m5_indexer_topk_k(
    const float* __restrict__ scores, // [rows, max_seq]
    int32_t* __restrict__ topk_idx,   // [rows, topk]
    int pos_scalar,
    const int32_t* __restrict__ pos_dev,
    int rows,
    int max_seq,
    int topk
) {
    const int pos = pos_dev ? *pos_dev : pos_scalar;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_len = pos + r + 1;
    int32_t* out = topk_idx + (size_t)r * topk;
    if (seq_len <= topk) {
        for (int i = tid; i < seq_len; i += blockDim.x) out[i] = i;
        return;
    }

    const float* sc = scores + (size_t)r * max_seq;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int rem_k;
    __shared__ int gt_total_s;
    __shared__ int warp_cnt[8];
    __shared__ int warp_off[8];

    if (tid == 0) {
        prefix_val = 0;
        rem_k = topk;
        gt_total_s = 0;
    }
    __syncthreads();

    // 4-byte MSB-first radix search to find the exact K-th largest ordered uint32 key
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pfx = prefix_val;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < seq_len; i += blockDim.x) {
            uint32_t key = float_to_ordered(sc[i]);
            if ((key & mask) == pfx) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)hist[b];
                if (acc + c >= rem_k) {
                    rem_k -= acc;
                    prefix_val = pfx | ((uint32_t)b << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = prefix_val;

    // Pass 1: exact count of elements strictly greater than thresh
    int my_gt = 0;
    for (int i = tid; i < seq_len; i += 256) {
        if (float_to_ordered(sc[i]) > thresh) my_gt += 1;
    }
    for (int off = 16; off > 0; off >>= 1) my_gt += __shfl_xor_sync(0xffffffffu, my_gt, off);
    if (lane == 0) warp_cnt[warp] = my_gt;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
        gt_total_s = tot;
    }
    __syncthreads();
    const int eq_budget = topk - gt_total_s;

    // Pass 2: deterministic ascending sweep using warp-ballot prefix sums (strictly sorted output)
    int eq_seen = 0;
    int out_base = 0;
    const uint32_t lane_mask = (1u << lane) - 1u;
    for (int base = 0; base < seq_len && out_base < topk; base += 256) {
        const int i = base + tid;
        const bool in_range = (i < seq_len);
        const uint32_t key = in_range ? float_to_ordered(sc[i]) : 0u;
        const bool is_gt = in_range && (key > thresh);
        const bool is_eq = in_range && (key == thresh);

        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const int eq_before = __popc(eq_ballot & lane_mask);
        if (lane == 0) warp_cnt[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                warp_off[w] = acc;
                acc += warp_cnt[w];
            }
            warp_cnt[0] = acc;
        }
        __syncthreads();
        const int eq_rank = eq_seen + warp_off[warp] + eq_before;
        const int chunk_eq = warp_cnt[0];
        __syncthreads();

        const bool take = is_gt || (is_eq && eq_rank < eq_budget);
        const uint32_t take_ballot = __ballot_sync(0xffffffffu, take);
        const int take_before = __popc(take_ballot & lane_mask);
        if (lane == 0) warp_cnt[warp] = __popc(take_ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                warp_off[w] = acc;
                acc += warp_cnt[w];
            }
            warp_cnt[0] = acc;
        }
        __syncthreads();
        if (take) {
            const int dst = out_base + warp_off[warp] + take_before;
            if (dst < topk) out[dst] = i;
        }
        eq_seen += chunk_eq;
        out_base += warp_cnt[0];
        __syncthreads();
    }
}

// Sparse-MQA Attention (Prefill / general): 1 warp (32 lanes x 8 dims/lane) per (head, row).
// ZERO __syncthreads() in the KV loop! Vectorized uint4 loads (8 BF16s = 16 bytes per lane).
// Grid: (n_heads, rows), Block: 32
__global__ void __launch_bounds__(32) m5_mqa_attn_k(
    const uint16_t* __restrict__ q,          // [rows, n_heads, 256] BF16
    const uint16_t* __restrict__ k_cache,    // [max_ctx, 256] BF16
    const uint16_t* __restrict__ v_cache,    // [max_ctx, 256] BF16
    const int32_t* __restrict__ topk_idx,    // [rows, topk] or null if dense
    uint16_t* __restrict__ out,              // [rows, n_heads, 256] BF16
    int pos_scalar,
    const int32_t* __restrict__ pos_dev,
    int rows,
    int n_heads,
    int topk
) {
    const int pos = pos_dev ? *pos_dev : pos_scalar;
    const int head = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 8 dims [lane*8 .. lane*8+7]
    if (head >= n_heads || r >= rows) return;

    const int seq_len = pos + r + 1;
    const bool sparse = (topk_idx != nullptr) && (seq_len > topk);
    const int n_kv = sparse ? topk : seq_len;
    const int32_t* idx_row = sparse ? (topk_idx + (size_t)r * topk) : nullptr;

    const uint4 qv_raw = reinterpret_cast<const uint4*>(q + ((size_t)r * n_heads + head) * 256)[lane];
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(&qv_raw);
    float qd[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) qd[e] = bf2f(q16[e]) * 0.0625f;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = 0; i < n_kv; ++i) {
        const int kv_pos = sparse ? idx_row[i] : i;
        const uint4 kv_raw = reinterpret_cast<const uint4*>(k_cache + (size_t)kv_pos * 256)[lane];
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kv_raw);
        float prod = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) prod += qd[e] * bf2f(k16[e]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);

        const float m_new = fmaxf(m_run, prod);
        const float alpha = expf(m_run - m_new);
        const float p = expf(prod - m_new);
        l_run = l_run * alpha + p;
        const uint4 vv_raw = reinterpret_cast<const uint4*>(v_cache + (size_t)kv_pos * 256)[lane];
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vv_raw);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + p * bf2f(v16[e]);
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint4 out_raw;
    uint16_t* o16 = reinterpret_cast<uint16_t*>(&out_raw);
    #pragma unroll
    for (int e = 0; e < 8; ++e) o16[e] = f2bf(acc[e] * inv_l);
    reinterpret_cast<uint4*>(out + ((size_t)r * n_heads + head) * 256)[lane] = out_raw;
}

// Flash-Decoding Split-K MQA for rows == 1: S = 16 splits per head -> 256 blocks saturate GB10!
// Scratch layout: [n_heads, 16, 258] F32 (256 out floats + m + l per split).
constexpr int kMqaSplits = 16;

__global__ void __launch_bounds__(32) m5_mqa_attn_splitk_k(
    const uint16_t* __restrict__ q,          // [1, n_heads, 256] BF16
    const uint16_t* __restrict__ k_cache,    // [max_ctx, 256] BF16
    const uint16_t* __restrict__ v_cache,    // [max_ctx, 256] BF16
    const int32_t* __restrict__ topk_idx,    // [1, topk] or null if dense
    float* __restrict__ split_buf,           // [n_heads, kMqaSplits, 258] F32
    int pos_scalar,
    const int32_t* __restrict__ pos_dev,
    int n_heads,
    int topk
) {
    const int pos = pos_dev ? *pos_dev : pos_scalar;
    const int head = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    if (head >= n_heads || sp >= kMqaSplits) return;

    const int seq_len = pos + 1;
    const bool sparse = (topk_idx != nullptr) && (seq_len > topk);
    const int n_kv = sparse ? topk : seq_len;

    const int chunk = (n_kv + kMqaSplits - 1) / kMqaSplits;
    const int i0 = sp * chunk;
    const int i1 = min(n_kv, i0 + chunk);

    float* dst = split_buf + ((size_t)head * kMqaSplits + sp) * 258;
    if (i0 >= i1) {
        if (lane == 0) { dst[256] = -1e30f; dst[257] = 0.0f; }
        return;
    }

    const uint4 qv_raw = reinterpret_cast<const uint4*>(q + (size_t)head * 256)[lane];
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(&qv_raw);
    float qd[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) qd[e] = bf2f(q16[e]) * 0.0625f;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = i0; i < i1; ++i) {
        const int kv_pos = sparse ? topk_idx[i] : i;
        const uint4 kv_raw = reinterpret_cast<const uint4*>(k_cache + (size_t)kv_pos * 256)[lane];
        const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kv_raw);
        float prod = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) prod += qd[e] * bf2f(k16[e]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);

        const float m_new = fmaxf(m_run, prod);
        const float alpha = expf(m_run - m_new);
        const float p = expf(prod - m_new);
        l_run = l_run * alpha + p;
        const uint4 vv_raw = reinterpret_cast<const uint4*>(v_cache + (size_t)kv_pos * 256)[lane];
        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vv_raw);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + p * bf2f(v16[e]);
        m_run = m_new;
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) dst[lane * 8 + e] = acc[e];
    if (lane == 0) {
        dst[256] = m_run;
        dst[257] = l_run;
    }
}

__global__ void __launch_bounds__(256) m5_mqa_attn_combine_k(
    const float* __restrict__ split_buf, // [n_heads, kMqaSplits, 258] F32
    uint16_t* __restrict__ out,          // [1, n_heads, 256] BF16
    int n_heads
) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (head >= n_heads || d >= 256) return;

    const float* base = split_buf + (size_t)head * kMqaSplits * 258;
    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < kMqaSplits; ++sp) {
        float l = base[sp * 258 + 257];
        if (l > 0.0f) m_max = fmaxf(m_max, base[sp * 258 + 256]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kMqaSplits; ++sp) {
        float l = base[sp * 258 + 257];
        if (l > 0.0f) {
            float w = expf(base[sp * 258 + 256] - m_max);
            l_sum += l * w;
            acc += base[sp * 258 + d] * w;
        }
    }
    out[(size_t)head * 256 + d] = f2bf((l_sum > 0.0f) ? (acc / l_sum) : 0.0f);
}

// Pack [mixer_bf16 (rows, h), routed_f32 (rows, lat)] -> fused_f32 [rows * (h + lat)]
__global__ void __launch_bounds__(256) m5_pack_fused_reduce_k(
    const uint16_t* __restrict__ mixer_bf16,
    const float* __restrict__ routed_f32,
    float* __restrict__ fused_f32,
    int n_mixer,
    int n_routed
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = n_mixer + n_routed;
    if (idx >= tot) return;
    if (idx < n_mixer) {
        fused_f32[idx] = bf2f(mixer_bf16[idx]);
    } else {
        fused_f32[idx] = routed_f32[idx - n_mixer];
    }
}

// Unpack fused_f32 [rows * (h + lat)] -> mixer_bf16 [n_mixer] + routed_bf16 [n_routed]
__global__ void __launch_bounds__(256) m5_unpack_fused_reduce_k(
    const float* __restrict__ fused_f32,
    uint16_t* __restrict__ mixer_bf16,
    uint16_t* __restrict__ routed_bf16,
    int n_mixer,
    int n_routed
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = n_mixer + n_routed;
    if (idx >= tot) return;
    if (idx < n_mixer) {
        mixer_bf16[idx] = f2bf(fused_f32[idx]);
    } else {
        routed_bf16[idx - n_mixer] = f2bf(fused_f32[idx]);
    }
}

// Row-wise split of fused [rows, n0+n1+n2+n3] BF16 -> 4 contiguous outputs
__global__ void __launch_bounds__(256) m5_split4_bf16_k(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst0, int n0,
    uint16_t* __restrict__ dst1, int n1,
    uint16_t* __restrict__ dst2, int n2,
    uint16_t* __restrict__ dst3, int n3,
    int rows
) {
    const int ntot = n0 + n1 + n2 + n3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * ntot;
    if (idx >= total) return;
    const int r = idx / ntot;
    const int c = idx - r * ntot;
    const uint16_t v = src[idx];
    if (c < n0) {
        dst0[(size_t)r * n0 + c] = v;
    } else if (c < n0 + n1) {
        dst1[(size_t)r * n1 + (c - n0)] = v;
    } else if (c < n0 + n1 + n2) {
        dst2[(size_t)r * n2 + (c - n0 - n1)] = v;
    } else {
        dst3[(size_t)r * n3 + (c - n0 - n1 - n2)] = v;
    }
}

__global__ void __launch_bounds__(256) m5_zero_u32_k(uint32_t* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = 0u;
}

__global__ void __launch_bounds__(256) m5_add_bf16_inplace_k(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ add,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = f2bf(bf2f(dst[idx]) + bf2f(add[idx]));
}

__global__ void __launch_bounds__(256) m5_split2_bf16_k(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst0, int n0,
    uint16_t* __restrict__ dst1, int n1,
    int rows
) {
    const int ntot = n0 + n1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * ntot;
    if (idx >= total) return;
    const int r = idx / ntot;
    const int c = idx - r * ntot;
    const uint16_t v = src[idx];
    if (c < n0) {
        dst0[(size_t)r * n0 + c] = v;
    } else {
        dst1[(size_t)r * n1 + (c - n0)] = v;
    }
}

// -----------------------------------------------------------------------------
// 9. Shortcut Latent MoE: Logit-space bias Top-10 Select + TP-owned Bucketing + Combine
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(512) m5_router_select_k(
    const float* __restrict__ logits, // [rows, 512]
    const float* __restrict__ bias,   // [512]
    float scale,
    int32_t* __restrict__ pick,       // [rows, 10]
    float* __restrict__ wts,          // [rows, 10]
    int rows
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x; // 0..511

    const float z = logits[(size_t)r * kM5Experts + tid];
    float key = z + bias[tid];

    __shared__ float s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float sel_sig[kM5TopK];

    for (int k = 0; k < kM5TopK; ++k) {
        s_val[tid] = key;
        s_id[tid] = tid;
        __syncthreads();
        for (int stride = 256; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float a = s_val[tid];
                const float b = s_val[tid + stride];
                const int ia = s_id[tid];
                const int ib = s_id[tid + stride];
                if (b > a || (b == a && ib < ia)) {
                    s_val[tid] = b;
                    s_id[tid] = ib;
                }
            }
            __syncthreads();
        }
        const int best = s_id[0];
        if (tid == best) {
            pick[(size_t)r * kM5TopK + k] = best;
            sel_sig[k] = sigmoidf_exact(z);
            key = -1e38f;
        }
        __syncthreads();
    }

    if (tid < kM5TopK) {
        float denom = 0.0f;
        #pragma unroll
        for (int k = 0; k < kM5TopK; ++k) denom += sel_sig[k];
        wts[(size_t)r * kM5TopK + tid] = (sel_sig[tid] / denom) * scale;
    }
}

// Bucket ONLY owned experts [owned_lo, owned_hi) into (cnt[512], lists[512, cap], active[512], nact[1]).
// Grid: (1), Block: 512 (one thread per expert)
__global__ void __launch_bounds__(512) m5_bucket_owned_k(
    const int32_t* __restrict__ pick, // [rows, 10]
    int rows,
    int cap,
    int owned_lo,
    int owned_hi,
    int32_t* __restrict__ cnt,        // [512]
    int32_t* __restrict__ lists,      // [512, cap]
    int32_t* __restrict__ active,     // [512]
    int32_t* __restrict__ nact        // [1]
) {
    const int e = threadIdx.x;
    if (e == 0) *nact = 0;
    __syncthreads();

    int c = 0;
    if (e >= owned_lo && e < owned_hi) {
        const int P = rows * kM5TopK;
        int32_t* out = lists + (size_t)e * cap;
        for (int p = 0; p < P; ++p) {
            if (pick[p] == e) {
                if (c < cap) out[c] = p;
                ++c;
            }
        }
    }
    cnt[e] = c;
    if (c > 0) {
        int slot = atomicAdd(nact, 1);
        active[slot] = e;
    }
}

// Combine ONLY owned expert slots into out_f32 [rows, N].
__global__ void m5_moe_combine_owned_k(
    const float* __restrict__ y,      // [rows * 10, N]
    const int32_t* __restrict__ pick, // [rows, 10]
    const float* __restrict__ wts,    // [rows, 10]
    float* __restrict__ out,          // [rows, N]
    int rows,
    int n_dim,
    int owned_lo,
    int owned_hi
) {
    const int r = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || col >= n_dim) return;
    float acc = 0.0f;
    for (int s = 0; s < kM5TopK; ++s) {
        const int e = pick[(size_t)r * kM5TopK + s];
        if (e >= owned_lo && e < owned_hi) {
            acc += wts[(size_t)r * kM5TopK + s] * y[((size_t)r * kM5TopK + s) * n_dim + col];
        }
    }
    out[(size_t)r * n_dim + col] = acc;
}

// -----------------------------------------------------------------------------
// 10. Exact F32 Top-K + LogSumExp readout over [rows, vocab]
//     Grid: (rows), Block: 256
// -----------------------------------------------------------------------------
// Fast exact radix top-k (k <= 64) over [rows, vocab] with optional id_offset for TP-sharded LM head.
// Uses 4-byte MSB-first radix threshold (4 scans + 1 collect scan) instead of k scans (~12x faster!).
__global__ void __launch_bounds__(256) m5_topk_f32_k(
    const float* __restrict__ logits, // [rows, vocab]
    int32_t* __restrict__ out_ids,    // [rows, k]
    float* __restrict__ out_vals,     // [rows, k]
    float* __restrict__ out_lse,      // [rows] (optional)
    int rows,
    int vocab,
    int k,
    int id_offset
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ int rem_k;
    __shared__ int cand_cnt;
    __shared__ int32_t cand_id[64];
    __shared__ float cand_val[64];

    if (out_lse != nullptr) {
        __shared__ float s_val[256];
        float local_max = -1e38f;
        for (int i = tid; i < vocab; i += 256) {
            float v = row[i];
            if (v > local_max) local_max = v;
        }
        s_val[tid] = local_max;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_val[tid + st] > s_val[tid]) s_val[tid] = s_val[tid + st];
            __syncthreads();
        }
        const float rmax = s_val[0];
        float lsum = 0.0f;
        for (int i = tid; i < vocab; i += 256) lsum += expf(row[i] - rmax);
        s_val[tid] = lsum;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s_val[tid] += s_val[tid + st];
            __syncthreads();
        }
        if (tid == 0) out_lse[r] = rmax + logf(s_val[0]);
        __syncthreads();
    }

    const int kk = min(k, min(vocab, 64));
    if (tid == 0) {
        prefix_val = 0;
        rem_k = kk;
        cand_cnt = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pfx = prefix_val;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < vocab; i += 256) {
            uint32_t key = float_to_ordered(row[i]);
            if ((key & mask) == pfx) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)hist[b];
                if (acc + c >= rem_k) {
                    rem_k -= acc;
                    prefix_val = pfx | ((uint32_t)b << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = prefix_val;
    // Collect strictly > thresh first
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (float_to_ordered(v) > thresh) {
            int p = atomicAdd(&cand_cnt, 1);
            if (p < kk) {
                cand_id[p] = i + id_offset;
                cand_val[p] = v;
            }
        }
    }
    __syncthreads();
    // Fill ties == thresh in parallel across 256 threads (deterministic tie-break by lowest index)
    if (cand_cnt < kk) {
        for (int i = tid; i < vocab; i += 256) {
            if (cand_cnt >= kk) break;
            float v = row[i];
            if (float_to_ordered(v) == thresh) {
                int p = atomicAdd(&cand_cnt, 1);
                if (p < kk) {
                    cand_id[p] = i + id_offset;
                    cand_val[p] = v;
                }
            }
        }
    }
    __syncthreads();

    // Exact insertion sort descending by (val, -id) on <= 64 elements
    if (tid == 0) {
        const int n = min(cand_cnt, kk);
        for (int i = 1; i < n; ++i) {
            float kv = cand_val[i];
            int32_t ki = cand_id[i];
            int j = i - 1;
            while (j >= 0 && (cand_val[j] < kv || (cand_val[j] == kv && cand_id[j] > ki))) {
                cand_val[j + 1] = cand_val[j];
                cand_id[j + 1] = cand_id[j];
                --j;
            }
            cand_val[j + 1] = kv;
            cand_id[j + 1] = ki;
        }
        for (int i = 0; i < k; ++i) {
            out_ids[(size_t)r * k + i] = (i < n) ? cand_id[i] : -1;
            out_vals[(size_t)r * k + i] = (i < n) ? cand_val[i] : -1e38f;
        }
    }
}

struct TopkPair {
    int32_t id;
    float val;
};

__global__ void m5_pack_topk_pairs_k(
    const int32_t* __restrict__ ids,  // [rows, k]
    const float* __restrict__ vals,   // [rows, k]
    TopkPair* __restrict__ dst,       // [rows, k] (at rank slot inside allgather buf)
    int total
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i].id = ids[i];
        dst[i].val = vals[i];
    }
}

// Merge top-k from `ranks` gathered rank buffers: gathered[rank, row, j] -> out_ids[row, k], out_vals[row, k].
// Grid: (rows), Block: 1 (rows * k <= 64*64, merging 2*64=128 pairs takes <2us on GPU and is graph-capturable!).
__global__ void m5_merge_topk_k(
    const TopkPair* __restrict__ gathered, // [ranks, rows, k]
    int32_t* __restrict__ out_ids,         // [rows, k]
    float* __restrict__ out_vals,          // [rows, k]
    int rows,
    int k,
    int ranks
) {
    const int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    TopkPair best[64];
    int n = 0;
    const int kk = min(k, 64);
    for (int rk = 0; rk < ranks; ++rk) {
        const TopkPair* src = gathered + ((size_t)rk * rows + r) * k;
        for (int j = 0; j < kk; ++j) {
            TopkPair cur = src[j];
            if (cur.id < 0) continue;
            if (n < kk) {
                int pos = n++;
                while (pos > 0 && (best[pos - 1].val < cur.val || (best[pos - 1].val == cur.val && best[pos - 1].id > cur.id))) {
                    best[pos] = best[pos - 1];
                    --pos;
                }
                best[pos] = cur;
            } else if (cur.val > best[kk - 1].val || (cur.val == best[kk - 1].val && cur.id < best[kk - 1].id)) {
                int pos = kk - 1;
                while (pos > 0 && (best[pos - 1].val < cur.val || (best[pos - 1].val == cur.val && best[pos - 1].id > cur.id))) {
                    best[pos] = best[pos - 1];
                    --pos;
                }
                best[pos] = cur;
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        out_ids[(size_t)r * k + i] = (i < n) ? best[i].id : -1;
        out_vals[(size_t)r * k + i] = (i < n) ? best[i].val : -1e38f;
    }
}

} // namespace

// =============================================================================
// C ABI Exports
// =============================================================================

GB_EXPORT int gb_m5_embed_wide(
    const void* tokens, const void* emb, void* out,
    int rows, int hidden, int num_streams, int vocab, void* stream
) {
    if (rows < 1 || hidden < 1 || num_streams < 1 || !tokens || !emb || !out) return ERR_INVALID;
    dim3 grid((unsigned)((hidden + 255) / 256), (unsigned)rows);
    m5_embed_wide_k<<<grid, 256, 0, gb_stream(stream)>>>(
        static_cast<const int32_t*>(tokens),
        static_cast<const uint16_t*>(emb),
        static_cast<uint16_t*>(out),
        rows, hidden, num_streams, vocab
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_wide_read_norm(
    const void* streams, const void* read_logit, const void* norm_w, void* out,
    int rows, int hidden, int num_streams, float eps, void* stream
) {
    if (rows < 1 || hidden < 1 || num_streams < 1 || num_streams > 8) return ERR_INVALID;
    m5_wide_read_norm_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(streams),
        static_cast<const uint16_t*>(read_logit),
        static_cast<const uint16_t*>(norm_w),
        static_cast<uint16_t*>(out),
        rows, hidden, num_streams, eps
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_wide_write(
    void* streams, const void* update, const void* update2,
    const void* write_logit, const void* retention_logit,
    int rows, int hidden, int num_streams, float max_forget, void* stream
) {
    if (rows < 1 || hidden < 1 || num_streams < 1) return ERR_INVALID;
    dim3 grid((unsigned)((hidden + 255) / 256), (unsigned)rows);
    m5_wide_write_k<<<grid, 256, 0, gb_stream(stream)>>>(
        static_cast<uint16_t*>(streams),
        static_cast<const uint16_t*>(update),
        static_cast<const uint16_t*>(update2),
        static_cast<const uint16_t*>(write_logit),
        static_cast<const uint16_t*>(retention_logit),
        rows, hidden, num_streams, max_forget
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_rmsnorm_bf16(
    const void* x, const void* w, void* out, int rows, int dim, float eps, void* stream
) {
    if (rows < 1 || dim < 1) return ERR_INVALID;
    m5_rmsnorm_bf16_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(x),
        static_cast<const uint16_t*>(w),
        static_cast<uint16_t*>(out),
        rows, dim, eps
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_layernorm_bf16(
    const void* x, const void* w, const void* b, void* out, int rows, int dim, float eps, void* stream
) {
    if (rows < 1 || dim < 1) return ERR_INVALID;
    m5_layernorm_bf16_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(x),
        static_cast<const uint16_t*>(w),
        static_cast<const uint16_t*>(b),
        static_cast<uint16_t*>(out),
        rows, dim, eps
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_bf16_to_f32(const void* src, void* dst, size_t n, void* stream) {
    if (n == 0) return 0;
    m5_bf16_to_f32_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(src), static_cast<float*>(dst), n
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_f32_to_bf16(const void* src, void* dst, size_t n, void* stream) {
    if (n == 0) return 0;
    m5_f32_to_bf16_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(src), static_cast<uint16_t*>(dst), n
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_clamped_relu2_bf16(void* x, size_t n, float clamp_scale, void* stream) {
    if (n == 0) return 0;
    m5_clamped_relu2_bf16_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<uint16_t*>(x), n, clamp_scale
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_clamped_relu2_f32(void* x, size_t n, float clamp_scale, void* stream) {
    if (n == 0) return 0;
    m5_clamped_relu2_f32_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<float*>(x), n, clamp_scale
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_bf16_linear(
    const void* x, const void* w, void* y, int m, int k, int n, int y_f32, void* stream
) {
    if (m < 1 || k < 8 || (k & 7) != 0 || n < 1) return ERR_INVALID;
    cublasHandle_t h = m5_cublas_handle();
    if (h != nullptr) {
        if (cublasSetStream(h, gb_stream(stream)) == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const cudaDataType_t c_type = y_f32 ? CUDA_R_32F : CUDA_R_16BF;
            cublasStatus_t st = cublasGemmEx(
                h,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                &alpha,
                w, CUDA_R_16BF, k,
                x, CUDA_R_16BF, k,
                &beta,
                y, c_type, n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            );
            if (st == CUBLAS_STATUS_SUCCESS) return 0;
        }
    }
    // Fallback custom BF16 warp-dot kernel if cuBLAS unavailable
    constexpr int warps_per_block = 4;
    dim3 grid((unsigned)((n + warps_per_block - 1) / warps_per_block), (unsigned)((m + 3) / 4));
    m5_bf16_linear_k<<<grid, warps_per_block * 32, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(x),
        static_cast<const uint16_t*>(w),
        y, m, k, n, y_f32
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_gdp_conv_silu_snaps(
    const void* x, const void* conv_w, void* conv_state, void* out_f32,
    void* snap0, void* snap1, void* snap2,
    int rows, int channels, void* stream
) {
    if (rows < 1 || channels < 1) return ERR_INVALID;
    m5_gdp_conv_silu_k<<<(unsigned)((channels + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(x),
        static_cast<const uint16_t*>(conv_w),
        static_cast<uint16_t*>(conv_state),
        static_cast<float*>(out_f32),
        static_cast<uint16_t*>(snap0),
        static_cast<uint16_t*>(snap1),
        static_cast<uint16_t*>(snap2),
        rows, channels
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_gdp_conv_silu(
    const void* x, const void* conv_w, void* conv_state, void* out_f32,
    int rows, int channels, void* stream
) {
    return gb_m5_gdp_conv_silu_snaps(x, conv_w, conv_state, out_f32, nullptr, nullptr, nullptr, rows, channels, stream);
}

GB_EXPORT int gb_m5_gdp_recurrence_snaps(
    const void* q_all, const void* k_all, const void* v_all,
    const void* beta_all, const void* decay_all,
    const void* a_log, const void* dt_bias,
    const void* o_gate_all, const void* o_norm_w,
    void* state_global, void* out_bf16,
    void* snap0, void* snap1, void* snap2,
    int rows, int n_heads, float eps, void* stream
) {
    if (rows < 1 || n_heads < 1) return ERR_INVALID;
    m5_gdp_recurrence_k<<<(unsigned)n_heads, 128, 0, gb_stream(stream)>>>(
        static_cast<const float*>(q_all),
        static_cast<const float*>(k_all),
        static_cast<const float*>(v_all),
        static_cast<const uint16_t*>(beta_all),
        static_cast<const uint16_t*>(decay_all),
        static_cast<const uint16_t*>(a_log),
        static_cast<const uint16_t*>(dt_bias),
        static_cast<const uint16_t*>(o_gate_all),
        static_cast<const uint16_t*>(o_norm_w),
        static_cast<float*>(state_global),
        static_cast<uint16_t*>(out_bf16),
        static_cast<float*>(snap0),
        static_cast<float*>(snap1),
        static_cast<float*>(snap2),
        rows, n_heads, eps
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_gdp_recurrence(
    const void* q_all, const void* k_all, const void* v_all,
    const void* beta_all, const void* decay_all,
    const void* a_log, const void* dt_bias,
    const void* o_gate_all, const void* o_norm_w,
    void* state_global, void* out_bf16,
    int rows, int n_heads, float eps, void* stream
) {
    return gb_m5_gdp_recurrence_snaps(
        q_all, k_all, v_all, beta_all, decay_all, a_log, dt_bias, o_gate_all, o_norm_w,
        state_global, out_bf16, nullptr, nullptr, nullptr, rows, n_heads, eps, stream
    );
}

GB_EXPORT int gb_m5_kv_write(
    const void* k_in, const void* v_in, const void* idx_k_in,
    void* k_cache, void* v_cache, void* idx_k_cache,
    int pos, const void* pos_dev, int rows, void* stream
) {
    if (rows < 1 || (pos_dev == nullptr && pos < 0)) return ERR_INVALID;
    dim3 grid(1, (unsigned)rows);
    m5_kv_write_k<<<grid, 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(k_in),
        static_cast<const uint16_t*>(v_in),
        static_cast<const uint16_t*>(idx_k_in),
        static_cast<uint16_t*>(k_cache),
        static_cast<uint16_t*>(v_cache),
        static_cast<uint16_t*>(idx_k_cache),
        pos, static_cast<const int32_t*>(pos_dev), rows
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_indexer_topk(
    const void* idx_q, const void* idx_w, const void* idx_k_cache,
    void* scores_scratch, void* topk_idx,
    int pos, const void* pos_dev, int max_seq_cap, int rows, int topk, void* stream
) {
    if (rows < 1 || (pos_dev == nullptr && pos < 0) || topk < 1) return ERR_INVALID;
    const int max_seq = (pos_dev != nullptr) ? max_seq_cap : (pos + rows);
    if (max_seq < 1) return ERR_INVALID;
    dim3 g1((unsigned)((max_seq + 255) / 256), (unsigned)rows);
    m5_indexer_scores_k<<<g1, 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(idx_q),
        static_cast<const uint16_t*>(idx_w),
        static_cast<const uint16_t*>(idx_k_cache),
        static_cast<float*>(scores_scratch),
        pos, static_cast<const int32_t*>(pos_dev), rows, max_seq
    );
    m5_indexer_topk_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(scores_scratch),
        static_cast<int32_t*>(topk_idx),
        pos, static_cast<const int32_t*>(pos_dev), rows, max_seq, topk
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_mqa_attn(
    const void* q, const void* k_cache, const void* v_cache, const void* topk_idx,
    void* out, void* split_buf, int pos, const void* pos_dev, int rows, int n_heads, int topk, void* stream
) {
    if (rows < 1 || n_heads < 1 || (pos_dev == nullptr && pos < 0)) return ERR_INVALID;
    if (rows == 1 && split_buf != nullptr) {
        dim3 g1((unsigned)n_heads, (unsigned)kMqaSplits);
        m5_mqa_attn_splitk_k<<<g1, 32, 0, gb_stream(stream)>>>(
            static_cast<const uint16_t*>(q),
            static_cast<const uint16_t*>(k_cache),
            static_cast<const uint16_t*>(v_cache),
            static_cast<const int32_t*>(topk_idx),
            static_cast<float*>(split_buf),
            pos, static_cast<const int32_t*>(pos_dev), n_heads, topk
        );
        m5_mqa_attn_combine_k<<<(unsigned)n_heads, 256, 0, gb_stream(stream)>>>(
            static_cast<const float*>(split_buf),
            static_cast<uint16_t*>(out),
            n_heads
        );
        return (int)cudaGetLastError();
    }
    dim3 grid((unsigned)n_heads, (unsigned)rows);
    m5_mqa_attn_k<<<grid, 32, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(q),
        static_cast<const uint16_t*>(k_cache),
        static_cast<const uint16_t*>(v_cache),
        static_cast<const int32_t*>(topk_idx),
        static_cast<uint16_t*>(out),
        pos, static_cast<const int32_t*>(pos_dev), rows, n_heads, topk
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_pack_fused_reduce(
    const void* mixer_bf16, const void* routed_f32, void* fused_f32,
    int n_mixer, int n_routed, void* stream
) {
    const int tot = n_mixer + n_routed;
    if (tot < 1) return ERR_INVALID;
    m5_pack_fused_reduce_k<<<(unsigned)((tot + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(mixer_bf16),
        static_cast<const float*>(routed_f32),
        static_cast<float*>(fused_f32),
        n_mixer, n_routed
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_unpack_fused_reduce(
    const void* fused_f32, void* mixer_bf16, void* routed_bf16,
    int n_mixer, int n_routed, void* stream
) {
    const int tot = n_mixer + n_routed;
    if (tot < 1) return ERR_INVALID;
    m5_unpack_fused_reduce_k<<<(unsigned)((tot + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(fused_f32),
        static_cast<uint16_t*>(mixer_bf16),
        static_cast<uint16_t*>(routed_bf16),
        n_mixer, n_routed
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_split4_bf16(
    const void* src,
    void* dst0, int n0, void* dst1, int n1, void* dst2, int n2, void* dst3, int n3,
    int rows, void* stream
) {
    const int total = rows * (n0 + n1 + n2 + n3);
    if (total < 1) return ERR_INVALID;
    m5_split4_bf16_k<<<(unsigned)((total + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(src),
        static_cast<uint16_t*>(dst0), n0,
        static_cast<uint16_t*>(dst1), n1,
        static_cast<uint16_t*>(dst2), n2,
        static_cast<uint16_t*>(dst3), n3,
        rows
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_zero_u32(void* dst, int n, void* stream) {
    if (n < 1) return 0;
    m5_zero_u32_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<uint32_t*>(dst), n
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_add_bf16_inplace(void* dst, const void* add, int n, void* stream) {
    if (n < 1) return 0;
    m5_add_bf16_inplace_k<<<(unsigned)((n + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<uint16_t*>(dst), static_cast<const uint16_t*>(add), n
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_split2_bf16(
    const void* src,
    void* dst0, int n0, void* dst1, int n1,
    int rows, void* stream
) {
    const int total = rows * (n0 + n1);
    if (total < 1) return ERR_INVALID;
    m5_split2_bf16_k<<<(unsigned)((total + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint16_t*>(src),
        static_cast<uint16_t*>(dst0), n0,
        static_cast<uint16_t*>(dst1), n1,
        rows
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_router_select_bucket(
    const void* logits, const void* bias, float scale,
    int rows, int cap, int owned_lo, int owned_hi,
    void* pick, void* wts, void* cnt, void* lists, void* active, void* nact, void* stream
) {
    if (rows < 1 || cap < 1) return ERR_INVALID;
    m5_router_select_k<<<(unsigned)rows, 512, 0, gb_stream(stream)>>>(
        static_cast<const float*>(logits),
        static_cast<const float*>(bias),
        scale,
        static_cast<int32_t*>(pick),
        static_cast<float*>(wts),
        rows
    );
    m5_bucket_owned_k<<<1, 512, 0, gb_stream(stream)>>>(
        static_cast<const int32_t*>(pick),
        rows, cap, owned_lo, owned_hi,
        static_cast<int32_t*>(cnt),
        static_cast<int32_t*>(lists),
        static_cast<int32_t*>(active),
        static_cast<int32_t*>(nact)
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_moe_combine_owned(
    const void* y, const void* pick, const void* wts, void* out,
    int rows, int n_dim, int owned_lo, int owned_hi, void* stream
) {
    if (rows < 1 || n_dim < 1) return ERR_INVALID;
    dim3 grid((unsigned)((n_dim + 255) / 256), (unsigned)rows);
    m5_moe_combine_owned_k<<<grid, 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(y),
        static_cast<const int32_t*>(pick),
        static_cast<const float*>(wts),
        static_cast<float*>(out),
        rows, n_dim, owned_lo, owned_hi
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_topk_f32(
    const void* logits, void* out_ids, void* out_vals, void* out_lse,
    int rows, int vocab, int k, int id_offset, void* stream
) {
    if (rows < 1 || vocab < 1 || k < 1 || k > 64) return ERR_INVALID;
    m5_topk_f32_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(logits),
        static_cast<int32_t*>(out_ids),
        static_cast<float*>(out_vals),
        static_cast<float*>(out_lse),
        rows, vocab, k, id_offset
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_pack_topk_pairs(
    const void* ids, const void* vals, void* dst_pairs, int dst_offset_pairs, int total, void* stream
) {
    if (total < 1) return ERR_INVALID;
    TopkPair* dst = static_cast<TopkPair*>(dst_pairs) + dst_offset_pairs;
    m5_pack_topk_pairs_k<<<(unsigned)((total + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const int32_t*>(ids),
        static_cast<const float*>(vals),
        dst,
        total
    );
    return (int)cudaGetLastError();
}

__global__ void m5_concat2_bf16_k(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int rows, int dim_a, int dim_b
) {
    int total = rows * (dim_a + dim_b);
    int idx = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (idx >= total) return;
    int stride = dim_a + dim_b;
    int r = idx / stride;
    int c = idx % stride;
    out[idx] = (c < dim_a) ? a[r * dim_a + c] : b[r * dim_b + (c - dim_a)];
}

GB_EXPORT int gb_m5_concat2_bf16(
    const void* a, const void* b, void* out, int rows, int dim_a, int dim_b, void* stream
) {
    if (rows < 1 || dim_a < 1 || dim_b < 1) return ERR_INVALID;
    int total = rows * (dim_a + dim_b);
    m5_concat2_bf16_k<<<(unsigned)((total + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        rows, dim_a, dim_b
    );
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_m5_merge_topk(
    const void* gathered_pairs, void* out_ids, void* out_vals,
    int rows, int k, int ranks, void* stream
) {
    if (rows < 1 || k < 1 || k > 64 || ranks < 1) return ERR_INVALID;
    m5_merge_topk_k<<<(unsigned)rows, 1, 0, gb_stream(stream)>>>(
        static_cast<const TopkPair*>(gathered_pairs),
        static_cast<int32_t*>(out_ids),
        static_cast<float*>(out_vals),
        rows, k, ranks
    );
    return (int)cudaGetLastError();
}

__global__ void m5_mtp_chain_advance_k(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ tok_id_dst,
    int32_t* __restrict__ pos_dev,
    int32_t* __restrict__ draft_out,
    int step_idx,
    int advance_state,
    const uint16_t* __restrict__ x_norm,
    uint16_t* __restrict__ mtp_h_in,
    int h
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        const int32_t tok = topk_ids[0];
        draft_out[step_idx] = tok;
        if (advance_state) {
            tok_id_dst[0] = tok;
            pos_dev[0] += 1;
        }
    }
    if (advance_state && idx < h) {
        mtp_h_in[idx] = x_norm[idx];
    }
}

GB_EXPORT int gb_m5_mtp_chain_advance(
    const void* topk_ids, void* tok_id_dst, void* pos_dev, void* draft_out,
    int step_idx, int advance_state, const void* x_norm, void* mtp_h_in, int h, void* stream
) {
    int blocks = advance_state ? ((h + 255) / 256) : 1;
    m5_mtp_chain_advance_k<<<(unsigned)blocks, 256, 0, gb_stream(stream)>>>(
        static_cast<const int32_t*>(topk_ids),
        static_cast<int32_t*>(tok_id_dst),
        static_cast<int32_t*>(pos_dev),
        static_cast<int32_t*>(draft_out),
        step_idx, advance_state,
        static_cast<const uint16_t*>(x_norm),
        static_cast<uint16_t*>(mtp_h_in),
        h
    );
    return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(256) m5_argmax_bf16_stage1_k(
    const uint16_t* __restrict__ logits,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int vocab,
    int id_offset
) {
    const int bid = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid = threadIdx.x;
    const int stride = nblk * 256;

    float best_v = -1e38f;
    int32_t best_i = 0x7fffffff;
    for (int i = bid * 256 + tid; i < vocab; i += stride) {
        float v = bf2f(logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        part_vals[bid] = bv;
        part_ids[bid] = bi + id_offset;
    }
}

__global__ void __launch_bounds__(64) m5_argmax_bf16_stage2_k(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val,
    int nparts
) {
    const int tid = threadIdx.x;
    float v = (tid < nparts) ? part_vals[tid] : -1e38f;
    int32_t id = (tid < nparts) ? part_ids[tid] : 0x7fffffff;
    __shared__ float sv[64];
    __shared__ int32_t si[64];
    sv[tid] = v;
    si[tid] = id;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            float ov = sv[tid + st];
            int32_t oi = si[tid + st];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_id[0] = si[0];
        out_val[0] = sv[0];
    }
}

GB_EXPORT int gb_m5_argmax_bf16(
    const void* logits_bf16, void* scratch_ids, void* scratch_vals,
    void* out_id, void* out_val, int vocab, int id_offset, void* stream
) {
    if (vocab < 1) return ERR_INVALID;
    const int nblk = 64;
    cudaStream_t st = gb_stream(stream);
    m5_argmax_bf16_stage1_k<<<nblk, 256, 0, st>>>(
        static_cast<const uint16_t*>(logits_bf16),
        static_cast<int32_t*>(scratch_ids),
        static_cast<float*>(scratch_vals),
        vocab, id_offset
    );
    m5_argmax_bf16_stage2_k<<<1, 64, 0, st>>>(
        static_cast<const int32_t*>(scratch_ids),
        static_cast<const float*>(scratch_vals),
        static_cast<int32_t*>(out_id),
        static_cast<float*>(out_val),
        nblk
    );
    return (int)cudaGetLastError();
}
