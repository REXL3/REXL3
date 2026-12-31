// gb-nvcc: --fmad=false
// LFM3-1.7B / LFM3-VL-2B custom ops that the dense REXL3 kernels do not cover: raw-gamma BF16 RMSNorm (plain and fused
// residual add), the 7-tap causal depthwise short convolution (chain forward, zero-replay prefix rewind, exact tree verify
// and path commit), QK RMSNorm + zero-tail partial RoPE + KV write (paged BF16 pages of 256, the 2-page 512-token sliding
// ring, or node-indexed tree scratch), row-invariant GQA attention (16 query / 4 KV heads of 128; full or 256-token sliding,
// chain or exact tree path), the per-head sigmoid attention output gate, and the vision tower ops of LFM3-VL-2B (gated 3x3
// depthwise spatial conv over the 2x2 merge grid, axial 2D RoPE on 64-dim heads, bidirectional per-frame GQA 16Q/8KV, and
// the projector LayerNorm + exact GELU).
//
// Reference: docs/models/lfm3/INTERFACES.md §6 (the pinned LiquidAI modeling files: modeling_lfm3.py, lfm3_conv.py,
// modeling_lfm3_vl.py). The Rust host mirror and the tests live in crates/cuda/src/lfm3_ops.rs (mod `cpu`); its formulas
// are the same as these kernels' and its tests prove tree == per-path serial bit for bit.
//
// Conventions (as inkling2_loop.cu): bf16 activations / weights are uint16_t bits, math is fp32, a bf16 value enters fp32
// by a shift and leaves by one round-to-nearest-even. Compiled with --fmad=false: every `a * b + c` below is two separately
// rounded ops, so the host mirror with the same order reproduces the bits.
//
// ROW INVARIANCE: a row's output bits depend on that row alone. One CTA (or one warp) owns each row, vector or (row, head)
// pair; every reduction runs in a fixed order that depends only on the vector length (lane ownership by stride, an xor
// butterfly 16..1 inside a warp, warps 0..NT/32-1 summed in order inside a block). The row count is only a grid dimension,
// never a reduction extent.
//
// COALESCED / VECTORIZED: rmsnorm and the short conv move 8 bf16 per thread with uint4 (16 B) loads and stores; attention
// moves one K or V vector per warp with 32 coalesced lane loads (uint2 = 4 bf16 at head_dim 128, u32 = 2 bf16 at 64), so
// a 128-dim vector is 256 B contiguous = two cache lines with no stride amplification. Row-invariant attention runs one
// CTA per (row, query head) with 8 warps splitting the row's key range into contiguous chunks merged in warp order 0..7;
// `gb_lfm3_gqa_attn_split` adds an optional split-K path (one warp per (row, kv head, split) sharing each K/V load across
// all query heads of the KV group) with a caller-supplied float workspace and a deterministic split-order reduction;
// `gb_lfm3_gqa_attn_tree_mma` is the tensor-core shared-KV tree kernel (mma.m16n8k16) of the 16Q/4KV/head_dim-128
// model for every row count: absolute 16-key blocks (block b owned by split b % 12) plus a trailing 16-key tail of
// one-key online-softmax updates (key j owned by split j % 12), a 16-row tile sharing each committed-prefix K/V tile
// (swizzled shared memory) across all its rows and 4 query heads, and a deterministic split-order merge. The key
// grouping and split ownership depend only on absolute logical positions (never on cache vs tree-node origin), so
// serial (rows == 1), chain and tree windows are bit-for-bit identical (tests in crates/cuda/tests/lfm3_exact.rs).
//
// ARITHMETIC: the LFM3 norms are raw gamma (no `1 + w`), eps = 1e-5, fp32 variance, one bf16 rounding:
// y = bf16((x * rsqrt(mean(x^2) + eps)) * gamma). The short conv multiplies gated inputs u = bf16(B * x), runs the 7-tap
// depthwise conv in fp32 in tap order k = 0..6 and rounds the conv sum to bf16 before the output gate
// y = bf16(C * bf16(conv)) (the reference's conv1d returns bf16, then C * conv is a bf16 product).
//
// KV layouts (head_dim 128): a (token, kv head) vector is 128 bf16 = 256 B.
//   mode 0 (paged full attention): cache [page][256 tokens][kv_heads][head_dim]; page p of slot s is
//     block_table[s * max_pages + p] (s < n_slots; an unallocated page writes nothing and reads as no key).
//   mode 1 (sliding attention): ring [n_slots][512 tokens][kv_heads][head_dim]; logical position p is ring row p % 512.
//   mode 2 (tree scratch): [rows][kv_heads][head_dim], row r is node r.
#include "common.cuh"
#include "exl3_linear_decode.cuh"  // gbx::fwht128 / gbx::HAD_SCALE: the exact rotate-in arithmetic of exl3_linear.cu
#include <math.h>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int ERR_INVALID = 1;   // cudaErrorInvalidValue
constexpr int NORM_NT = 256;     // threads per row for the block reductions (8 warps)
constexpr int WARP_NT = 128;     // 4 warps per CTA; one (row, head) pair or vector per warp
constexpr int HEADS_PER_CTA = WARP_NT / 32;
constexpr int ATTN_WARPS = 8;    // warps per CTA of the attention kernels (one (row, head) CTA, key range split 8 ways)
constexpr int ATTN_NT = ATTN_WARPS * 32;
constexpr int SPLIT_WARPS = 4;   // warps per CTA of gqa_attn_split_k (one (row, kv head, split) tile per warp)
constexpr int SPLIT_NT = SPLIT_WARPS * 32;
constexpr int TREE_MMA_TILE_ROWS = 16;  // query rows per CTA of gqa_attn_tree_mma_k (one m16 tile)
constexpr int TREE_MMA_NT = 128;        // 4 warps: 1 warp per query head of the GQA-4 group
constexpr int TREE_MMA_BLOCK = 16;      // keys per absolute 16-key block (one mma n16 column tile)
constexpr int TREE_MMA_TAIL = 16;       // trailing logical keys processed one per online-softmax update
constexpr int TREE_MMA_SPLITS = 6;      // split-K workers per (kv head, row tile): 6 x 4 kv heads x 2 tiles = 48 CTAs on GB10
constexpr int TREE_MERGE_WARPS = 4;     // warps per CTA of gqa_attn_tree_merge_k (one (row, head) per warp)
constexpr int TREE_MMA_C = 16;          // 16-byte pieces per 128-dim row (8 bf16 each)
constexpr int PREFILL_TILE_Q = 32;      // query rows per CTA of gqa_attn_prefill_mma_k (two m16 tiles, 2 warps per head)
constexpr int PREFILL_TILE_K = 32;      // keys per shared K/V tile (two 16-key mma blocks), absolute 32-aligned
constexpr int PREFILL_NT = 256;         // 8 warps: 4 query heads x 2 query halves (16 rows each)
constexpr int PREFILL_C = 16;           // 16-byte pieces per 128-dim row (8 bf16 each)
constexpr int VIS_TILE_Q = 32;          // query rows per CTA of vision_bidir_attn_mma_k (two m16 tiles)
constexpr int VIS_TILE_K = 64;          // keys per shared K/V tile of vision_bidir_attn_mma_k (four 16-key mma blocks)
constexpr int VIS_NT = 128;             // 4 warps: 2 query heads of GQA-2 x 2 query halves
constexpr int VIS_C = 8;                // 16-byte pieces per 64-dim row (8 bf16 each)
constexpr float LOG2E = 1.4426950408889634f;  // log2(e): exp(x) = exp2(x * LOG2E) on the hardware SFU
constexpr int PAGE = 256;        // tokens per full-attention KV page
constexpr int RING = 512;        // tokens in the sliding ring (pos % 512)
constexpr int CONV_K = 7;        // short-conv taps (config.conv_L_cache)
constexpr int CONV_STATE = 6;    // short-conv decode state rows (conv_L_cache - 1)
constexpr int PATH_STRIDE = 128; // i32 entries of one row's tree path (== crates/cuda/src/tree.rs PATH_STRIDE)
constexpr int MAX_NODES = 128;   // tree rows of one window (== crates/cuda/src/tree.rs MAX_NODES)
constexpr int VIS_HEAD_DIM = 64; // vision head dim (16 query / 8 KV heads of 64)
constexpr int COMMIT_MAX_CH = 4096;                        // channels `conv7_commit_path_k` supports
constexpr int COMMIT_NT = 128;                             // threads per CTA of conv7_commit_path_k (4 channels per thread)
constexpr int KV_COMMIT_NT = 64;                           // threads per CTA of kv_commit_path_k (8-bf16 groups per thread)
constexpr float INV_SQRT2 = 0.70710678118654752440f;

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }  // round to bf16 precision
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
// x / (1 + exp(-x)) — glue.cu's silu_f, the swiglu activation the LFM3 FFN uses.
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float gelu_f(float x) { return (0.5f * x) * (1.0f + erff(x * INV_SQRT2)); }

// Two bf16 bits packed little-endian into one u32 (the lane order of a uint2 / uint4 bf16 load).
__device__ __forceinline__ u32 pack_bf16x2(u16 a, u16 b) { return (u32)a | ((u32)b << 16); }

// Load NV bf16 values (NV = 1, 2, 4) from a 2*NV-byte-aligned pointer as fp32: NV = 2 is one u32, NV = 4 one uint2.
template <int NV>
__device__ __forceinline__ void load_nv(const u16* __restrict__ p, float (&out)[NV]) {
    if (NV == 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
        out[0] = bf2f((u16)(raw.x & 0xffffu));
        out[1] = bf2f((u16)(raw.x >> 16));
        out[2] = bf2f((u16)(raw.y & 0xffffu));
        out[3] = bf2f((u16)(raw.y >> 16));
    } else if (NV == 2) {
        const u32 raw = *reinterpret_cast<const u32*>(p);
        out[0] = bf2f((u16)(raw & 0xffffu));
        out[1] = bf2f((u16)(raw >> 16));
    } else {
#pragma unroll
        for (int i = 0; i < NV; ++i) out[i] = bf2f(p[i]);
    }
}

// Store NV fp32 values (NV = 1, 2, 4) as bf16 with one round-to-nearest-even each, vectorized like load_nv.
template <int NV>
__device__ __forceinline__ void store_nv(u16* __restrict__ p, const float (&v)[NV]) {
    if (NV == 4) {
        *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(f2bf(v[0]), f2bf(v[1])), pack_bf16x2(f2bf(v[2]), f2bf(v[3])));
    } else if (NV == 2) {
        *reinterpret_cast<u32*>(p) = pack_bf16x2(f2bf(v[0]), f2bf(v[1]));
    } else {
#pragma unroll
        for (int i = 0; i < NV; ++i) p[i] = f2bf(v[i]);
    }
}

// Raw (bit-exact) vector load of NV bf16 values (NV = 1, 2, 4) for software prefetch in the attention loop: the same
// words load_nv reads, converted to fp32 later by unpack() in the same order, so the arithmetic is unchanged.
template <int NV>
struct RawBf16 {
    u32 lo, hi;
    __device__ __forceinline__ void load(const u16* __restrict__ p) {
        if (NV == 4) {
            const uint2 raw = *reinterpret_cast<const uint2*>(p);
            lo = raw.x;
            hi = raw.y;
        } else if (NV == 2) {
            lo = *reinterpret_cast<const u32*>(p);
            hi = 0u;
        } else {
            lo = p[0];
            hi = 0u;
        }
    }
    __device__ __forceinline__ void unpack(float (&out)[NV]) const {
        if (NV == 1) {
            out[0] = bf2f((u16)lo);
        } else {
            out[0] = bf2f((u16)(lo & 0xffffu));
            out[1] = bf2f((u16)(lo >> 16));
            if (NV == 4) {
                out[2] = bf2f((u16)(hi & 0xffffu));
                out[3] = bf2f((u16)(hi >> 16));
            }
        }
    }
};

// Load / store 8 bf16 values (one uint4 = 16 B) as fp32.
__device__ __forceinline__ void load_bf16x8(const u16* __restrict__ p, float (&out)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    out[0] = bf2f((u16)(raw.x & 0xffffu));
    out[1] = bf2f((u16)(raw.x >> 16));
    out[2] = bf2f((u16)(raw.y & 0xffffu));
    out[3] = bf2f((u16)(raw.y >> 16));
    out[4] = bf2f((u16)(raw.z & 0xffffu));
    out[5] = bf2f((u16)(raw.z >> 16));
    out[6] = bf2f((u16)(raw.w & 0xffffu));
    out[7] = bf2f((u16)(raw.w >> 16));
}

__device__ __forceinline__ void store_bf16x8(u16* __restrict__ p, const float (&v)[8]) {
    *reinterpret_cast<uint4*>(p) = make_uint4(pack_bf16x2(f2bf(v[0]), f2bf(v[1])), pack_bf16x2(f2bf(v[2]), f2bf(v[3])),
                                              pack_bf16x2(f2bf(v[4]), f2bf(v[5])), pack_bf16x2(f2bf(v[6]), f2bf(v[7])));
}

// Host / device alignment and vector-width predicates (the launcher and the kernel agree on the same condition).
__host__ __device__ inline bool aligned_to(const void* p, unsigned bytes) {
    return (((uintptr_t)p) & (uintptr_t)(bytes - 1)) == 0;
}

// uint4 (8-wide) path condition: dim a multiple of 8 and the three read/write pointers 16 B aligned (opt may be null).
__host__ __device__ inline bool vec8_ok16(int dim, const void* a, const void* b, const void* c, const void* opt) {
    return ((dim & 7) == 0) && aligned_to(a, 16) && aligned_to(b, 16) && aligned_to(c, 16) && (opt == nullptr || aligned_to(opt, 16));
}

// uint4 (8-wide) path condition of rmsnorm_add_norm_k: dim a multiple of 8 and all five pointers 16 B aligned.
__host__ __device__ inline bool vec8_ok16_norm(int dim, const void* x, const void* g1, const void* r, const void* g2, const void* y) {
    return ((dim & 7) == 0) && aligned_to(x, 16) && aligned_to(g1, 16) && aligned_to(r, 16) && aligned_to(g2, 16) &&
           aligned_to(y, 16);
}

// conv7 uint2 (4-wide) path condition: channels a multiple of 4 and bcx / state / y (and optional undo) 8 B aligned.
__host__ __device__ inline bool conv7_vec4_ok(int channels, const void* bcx, const void* state, const void* y, const void* undo) {
    return ((channels & 3) == 0) && aligned_to(bcx, 8) && aligned_to(state, 8) && aligned_to(y, 8) &&
           (undo == nullptr || aligned_to(undo, 8));
}

// Sum over a warp with the fixed xor butterfly 16, 8, 4, 2, 1; every lane ends with the same bits.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Sum over a block of NT threads: warp butterfly, then warps 0..NT/32-1 added in order. `sm` has NT/32 floats.
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < NT / 32; ++w) s = s + sm[w];
    __syncthreads();  // sm may be reused by the caller
    return s;
}

// ------------------------------------------------------------------------------------------------- RMSNorm family

// y = bf16((x * inv) * gamma), inv = 1 / sqrtf(ss / dim + eps), ss = sum x^2 with the block order. gamma is the checkpoint's
// bf16 RMSNorm weight (raw gamma, not gamma - 1). One CTA per row; thread t owns the 8-element blocks b = t, t + 256, ...
// (uint4 loads / stores when dim is a multiple of 8 and the pointers are 16 B aligned; the scalar fallback walks the same
// element ownership so the arithmetic order is identical either way).
__global__ void __launch_bounds__(NORM_NT) rmsnorm_k(const u16* __restrict__ x, const u16* __restrict__ gamma,
                                                     u16* __restrict__ y, int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    const u16* xr = x + base;
    u16* yr = y + base;
    const bool vec = vec8_ok16(dim, xr, gamma, yr, nullptr);
    float ss = 0.f;
    if (vec) {
        const int nb = dim >> 3;
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8];
            load_bf16x8(xr + 8 * b, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = ss + v[k] * v[k];
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) {
                    const float v = bf2f(xr[i]);
                    ss = ss + v * v;
                }
            }
        }
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    if (vec) {
        const int nb = dim >> 3;
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8], g[8];
            load_bf16x8(xr + 8 * b, v);
            load_bf16x8(gamma + 8 * b, g);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = (v[k] * inv) * g[k];
            store_bf16x8(yr + 8 * b, v);
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) yr[i] = f2bf((bf2f(xr[i]) * inv) * bf2f(gamma[i]));
            }
        }
    }
}

// resid = bf16(bf16(resid) + bf16(rmsnorm(x, gamma))): the fused sandwich post-norm + residual add of a decoder layer
// (`hidden_states = hidden_states + post_operator_norm(op(...))` in bf16). Same element ownership, vector path and
// reduction order as rmsnorm_k, so the norm bits are identical.
__global__ void __launch_bounds__(NORM_NT) rmsnorm_add_k(const u16* __restrict__ x, const u16* __restrict__ gamma,
                                                         u16* __restrict__ resid, int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    const u16* xr = x + base;
    u16* rr = resid + base;
    const bool vec = vec8_ok16(dim, xr, gamma, rr, nullptr);
    float ss = 0.f;
    if (vec) {
        const int nb = dim >> 3;
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8];
            load_bf16x8(xr + 8 * b, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = ss + v[k] * v[k];
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) {
                    const float v = bf2f(xr[i]);
                    ss = ss + v * v;
                }
            }
        }
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    if (vec) {
        const int nb = dim >> 3;
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8], g[8], r[8];
            load_bf16x8(xr + 8 * b, v);
            load_bf16x8(gamma + 8 * b, g);
            load_bf16x8(rr + 8 * b, r);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float n = rbf((v[k] * inv) * g[k]);
                v[k] = r[k] + n;
            }
            store_bf16x8(rr + 8 * b, v);
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) {
                    const float r = rbf((bf2f(xr[i]) * inv) * bf2f(gamma[i]));
                    rr[i] = f2bf(bf2f(rr[i]) + r);
                }
            }
        }
    }
}

// resid = bf16(bf16(resid) + bf16(rmsnorm(x, gamma1))) and then normed = bf16((bf16(resid) * inv2) * gamma2),
// inv2 = 1 / sqrtf(ss2 / dim + eps), ss2 = sum bf2f(resid)^2, in ONE CTA pass: bit for bit the bits of rmsnorm_add_k
// followed by rmsnorm_k on the new residual (same element ownership, vector path and block_sum order for both
// reductions), with one launch instead of two and no DRAM round trip of resid when a thread owns a single 8-element
// block (dim <= 8 * NORM_NT, every LFM3 dim). normed must not alias resid.
__global__ void __launch_bounds__(NORM_NT) rmsnorm_add_norm_k(const u16* __restrict__ x, const u16* __restrict__ gamma1,
                                                              u16* __restrict__ resid, const u16* __restrict__ gamma2,
                                                              u16* __restrict__ normed, int dim, float eps) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    const u16* xr = x + base;
    u16* rr = resid + base;
    u16* yr = normed + base;
    const bool vec = vec8_ok16_norm(dim, xr, gamma1, rr, gamma2, yr);
    const int nb = dim >> 3;
    const bool one_block = ((dim + 7) >> 3) <= NORM_NT;
    float hreg[8];  // the new residual's bf16 values in registers (one_block case), held across both reductions
    float ss = 0.f;
    if (vec) {
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8];
            load_bf16x8(xr + 8 * b, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = ss + v[k] * v[k];
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) {
                    const float v = bf2f(xr[i]);
                    ss = ss + v * v;
                }
            }
        }
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv1 = 1.0f / sqrtf(ss / (float)dim + eps);
    float ss2 = 0.f;
    if (vec) {
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8], g[8], r[8], h[8];
            load_bf16x8(xr + 8 * b, v);
            load_bf16x8(gamma1 + 8 * b, g);
            load_bf16x8(rr + 8 * b, r);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float n = rbf((v[k] * inv1) * g[k]);
                h[k] = rbf(r[k] + n);
                v[k] = h[k];
            }
            store_bf16x8(rr + 8 * b, v);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss2 = ss2 + h[k] * h[k];
            if (one_block) {
#pragma unroll
                for (int k = 0; k < 8; ++k) hreg[k] = h[k];
            }
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) {
                    const float n = rbf((bf2f(xr[i]) * inv1) * bf2f(gamma1[i]));
                    const float hv = rbf(bf2f(rr[i]) + n);
                    rr[i] = f2bf(hv);
                    ss2 = ss2 + hv * hv;
                    if (one_block) hreg[k] = hv;
                }
            }
        }
    }
    ss2 = block_sum<NORM_NT>(ss2, sm);
    const float inv2 = 1.0f / sqrtf(ss2 / (float)dim + eps);
    if (vec) {
        if (one_block) {
            const int b = threadIdx.x;
            if (b < nb) {
                float g[8], v[8];
                load_bf16x8(gamma2 + 8 * b, g);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = (hreg[k] * inv2) * g[k];
                store_bf16x8(yr + 8 * b, v);
            }
        } else {
            for (int b = threadIdx.x; b < nb; b += NORM_NT) {
                float h[8], g[8];
                load_bf16x8(rr + 8 * b, h);
                load_bf16x8(gamma2 + 8 * b, g);
#pragma unroll
                for (int k = 0; k < 8; ++k) h[k] = (h[k] * inv2) * g[k];
                store_bf16x8(yr + 8 * b, h);
            }
        }
    } else if (one_block) {
        const int b = threadIdx.x;
        if (8 * b < dim) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) yr[i] = f2bf((hreg[k] * inv2) * bf2f(gamma2[i]));
            }
        }
    } else {
        for (int b = threadIdx.x; 8 * b < dim; b += NORM_NT) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = 8 * b + k;
                if (i < dim) yr[i] = f2bf((bf2f(rr[i]) * inv2) * bf2f(gamma2[i]));
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- short convolution

// u = bf16(B * x) of row `row`, channel c: bcx is [rows, B(H) | C(H) | x(H)].
__device__ __forceinline__ float conv7_u(const u16* __restrict__ bcx, int row, int c, int channels) {
    const size_t bi = (size_t)row * 3 * channels;
    return rbf(bf2f(bcx[bi + c]) * bf2f(bcx[bi + 2 * channels + c]));
}

// One BF16-rounded gated input u = bf16(B * x), shared by the chain and tree conv kernels so both round B * x
// identically before it enters the 7-tap state / tap sum.
__device__ __forceinline__ float conv7_u_bf(float b, float x) { return rbf(b * x); }

// The 7-tap depthwise sum in fixed tap order k = 0 (oldest, lag 6) .. 6 (current, lag 0); uv[k] is the tap input at
// lag 6 - k. Both the chain and tree kernels call this, so the fp32 accumulation order is the same.
__device__ __forceinline__ float conv7_taps(const float (&wt)[CONV_K], const float (&uv)[CONV_K]) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < CONV_K; ++k) acc = acc + wt[k] * uv[k];
    return acc;
}

// One thread's walk over a 4-channel group (NV = 4, uint2 loads / stores) or one channel (NV = 1) of a sequence. Per
// channel the arithmetic is unchanged: u = bf16(B * x), 7 taps in tap order k = 0..6, bf16(conv), y = bf16(C * bf16(conv)).
template <int NV>
__device__ __forceinline__ void conv7_forward_nv(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                 u16* __restrict__ state, u16* __restrict__ y, u16* __restrict__ undo,
                                                 const int* __restrict__ slots, const int* __restrict__ row_off,
                                                 const int* __restrict__ row_len, int n_seq, int channels, int state_slots,
                                                 int seq, int c0) {
    const int slot = slots[seq];
    if (slot < 0 || slot >= state_slots) return;
    float wt[NV][CONV_K];
#pragma unroll
    for (int j = 0; j < NV; ++j)
#pragma unroll
        for (int k = 0; k < CONV_K; ++k) wt[j][k] = bf2f(w[(c0 + j) * CONV_K + k]);
    float h[NV][CONV_STATE];
#pragma unroll
    for (int j = 0; j < NV; ++j)
#pragma unroll
        for (int k = 0; k < CONV_STATE; ++k) h[j][k] = bf2f(state[((size_t)slot * CONV_STATE + k) * channels + c0 + j]);
    if (undo != nullptr) {
#pragma unroll
        for (int j = 0; j < NV; ++j)
#pragma unroll
            for (int k = 0; k < CONV_STATE; ++k) undo[((size_t)seq * CONV_STATE + k) * channels + c0 + j] = f2bf(h[j][k]);
    }
    const int off = row_off[seq], len = row_len[seq];
    for (int t = 0; t < len; ++t) {
        const int row = off + t;
        const size_t bbase = (size_t)row * 3 * channels + c0;
        float bf[NV], cf[NV], xf[NV];
        load_nv<NV>(bcx + bbase, bf);
        load_nv<NV>(bcx + bbase + channels, cf);
        load_nv<NV>(bcx + bbase + 2 * channels, xf);
        float u[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) u[j] = conv7_u_bf(bf[j], xf[j]);
        if (undo != nullptr) store_nv<NV>(undo + ((size_t)(n_seq * CONV_STATE + row)) * channels + c0, u);
        float out[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            float uv[CONV_K];
#pragma unroll
            for (int k = 0; k < CONV_STATE; ++k) uv[k] = h[j][k];
            uv[CONV_STATE] = u[j];
            const float conv = rbf(conv7_taps(wt[j], uv));
            out[j] = cf[j] * conv;
        }
        store_nv<NV>(y + (size_t)row * channels + c0, out);
#pragma unroll
        for (int j = 0; j < NV; ++j) {
#pragma unroll
            for (int k = 0; k < CONV_STATE - 1; ++k) h[j][k] = h[j][k + 1];
            h[j][CONV_STATE - 1] = u[j];
        }
    }
#pragma unroll
    for (int k = 0; k < CONV_STATE; ++k) {
        float rowv[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) rowv[j] = h[j][k];
        store_nv<NV>(state + ((size_t)slot * CONV_STATE + k) * channels + c0, rowv);
    }
}

// 7-tap causal depthwise short conv, chain form. One thread per (sequence, channel) walks the sequence's rows in order;
// the uint2 path gives each thread 4 adjacent channels (one 8 B load per B / C / x / state row, coalesced across the
// block). bcx bf16 [rows, 3 * channels] ([B, C, x]); w bf16 [channels, 7] (tap k = 0 the oldest, lag 6; k = 6 the current
// token); state bf16 [state_slots, 6, channels], read then rewritten: state[slot, k] holds the input u at lag 6 - k (row 0
// the oldest of the 6 previous inputs, row 5 the most recent). y bf16 [rows, channels] = bf16(C * bf16(conv)).
// Row r belongs to sequence `seq` with slot seq_slot[seq] and rows row_off[seq] .. row_off[seq] + row_len[seq] - 1.
// undo_buf (optional, bf16 [n_seq * 6 + rows, channels]): before a round, rows seq * 6 .. seq * 6 + 5 take the old state
// of sequence seq and rows n_seq * 6 + r take u of row r, so conv7_rewind_k restores the state after any prefix with no
// arithmetic (see its comment). A slot outside [0, state_slots) leaves its sequence unwritten.
__global__ void __launch_bounds__(WARP_NT) conv7_forward_k(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                           u16* __restrict__ state, u16* __restrict__ y,
                                                           u16* __restrict__ undo, const int* __restrict__ slots,
                                                           const int* __restrict__ row_off, const int* __restrict__ row_len,
                                                           int n_seq, int channels, int state_slots) {
    const int seq = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (conv7_vec4_ok(channels, bcx, state, y, undo)) {
        if (t >= (channels >> 2)) return;
        conv7_forward_nv<4>(bcx, w, state, y, undo, slots, row_off, row_len, n_seq, channels, state_slots, seq, t * 4);
    } else {
        if (t >= channels) return;
        conv7_forward_nv<1>(bcx, w, state, y, undo, slots, row_off, row_len, n_seq, channels, state_slots, seq, t);
    }
}

// Zero-replay prefix rewind of conv7_forward_k's undo window: state[slot of sequence i] becomes the window rows
// [seq_keep[i], seq_keep[i] + 6) of the sequence's [old state (6) ++ u rows] window. A slot outside [0, state_slots) is
// skipped. Entry j of the new state row: old state row seq_keep[i] + j when that is below 6, else u of row
// row_off[i] + seq_keep[i] + j - 6.
__global__ void __launch_bounds__(NORM_NT) conv7_rewind_k(const u16* __restrict__ undo, u16* __restrict__ state,
                                                          const int* __restrict__ slots, const int* __restrict__ row_off,
                                                          const int* __restrict__ seq_keep, int n_seq, int channels,
                                                          int state_slots) {
    const int seq = blockIdx.y;
    const int slot = slots[seq];
    if (slot < 0 || slot >= state_slots) return;
    const int elem = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem >= CONV_STATE * channels) return;
    const int j = elem / channels, c = elem % channels;
    const int keep = seq_keep[seq];
    long long src_row;
    if (keep + j < CONV_STATE) {
        src_row = (long long)seq * CONV_STATE + keep + j;
    } else {
        src_row = (long long)n_seq * CONV_STATE + row_off[seq] + (keep + j - CONV_STATE);
    }
    state[((size_t)slot * CONV_STATE + j) * channels + c] = undo[(size_t)src_row * channels + c];
}

// One thread's exact-tree short conv over a 4-channel group (NV = 4, uint2) or one channel (NV = 1). The per-channel
// arithmetic is the scalar kernel's: the 7 tap inputs in tap order k = 0..6 (u of the ancestor at lag 6 - k when within the
// path, else committed_state[slot, k + d] past the root), u = bf16(B * x), acc in k order, bf16(conv), y = bf16(C * conv).
template <int NV>
__device__ __forceinline__ void conv7_tree_nv(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                              const u16* __restrict__ cstate, const int* __restrict__ parents,
                                              u16* __restrict__ y, int rows, int channels, int slot, int state_slots,
                                              int r, int c0) {
    if (slot < 0 || slot >= state_slots) return;
    int dep = 0;
    int q = parents[r];
    while (q >= 0 && q < rows && dep < rows) {
        ++dep;
        q = parents[q];
    }
    float uval[NV][CONV_K];  // index k = 0 oldest (lag 6) .. 6 current (lag 0)
    int cur = r;
#pragma unroll
    for (int lag = 0; lag < CONV_K; ++lag) {
        float v[NV];
        if (lag <= dep) {
            const size_t bbase = (size_t)cur * 3 * channels + c0;
            float bf[NV], xf[NV];
            load_nv<NV>(bcx + bbase, bf);
            load_nv<NV>(bcx + bbase + 2 * channels, xf);
#pragma unroll
            for (int j = 0; j < NV; ++j) v[j] = conv7_u_bf(bf[j], xf[j]);
            if (lag < CONV_STATE) cur = parents[cur];
        } else {
            const int srow = CONV_STATE - (lag - dep);  // 0 (oldest committed input) .. 5 (most recent)
            load_nv<NV>(cstate + ((size_t)slot * CONV_STATE + srow) * channels + c0, v);
        }
#pragma unroll
        for (int j = 0; j < NV; ++j) uval[j][CONV_STATE - lag] = v[j];
    }
    float out[NV], cg[NV];
    load_nv<NV>(bcx + (size_t)r * 3 * channels + channels + c0, cg);
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        float wt[CONV_K];
#pragma unroll
        for (int k = 0; k < CONV_K; ++k) wt[k] = bf2f(w[(c0 + j) * CONV_K + k]);
        out[j] = cg[j] * rbf(conv7_taps(wt, uval[j]));
    }
    store_nv<NV>(y + (size_t)r * channels + c0, out);
}

// EXACT TREE-VERIFY 7-tap causal depthwise short conv. committed_state is READ-ONLY; nothing is written to it (the winning
// path is folded in afterwards by conv7_commit_path_k). One thread per (row, channel) (uint2: per 4-channel group):
//   * parents i32 [rows], row r's local parent (`-1` for a root; a well-formed tree has parents[r] < r);
//   * row r's depth d is its hop count to the root; its logical position is the committed length + d;
//   * the 7 tap inputs in tap order k = 0..6 (lag 6 - k) are: the ancestor at lag 6 - k when that is within the row's own
//     root path (lag <= d), otherwise committed_state[slot, 6 - (lag - d)] = committed_state[slot, k + d] (the committed
//     input just past the root);
//   * u = bf16(B * x) of each ancestor is recomputed from its bcx row; rows never read each other's outputs.
// With parents[i] = i - 1 this is conv7_forward_k's arithmetic bit for bit; each node equals serial decoding along its
// root path bit for bit (proven in crates/cuda/src/lfm3_ops.rs and crates/cuda/tests/lfm3_exact.rs).
__global__ void __launch_bounds__(NORM_NT) conv7_tree_k(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                        const u16* __restrict__ cstate, const int* __restrict__ parents,
                                                        u16* __restrict__ y, int rows, int channels, int slot,
                                                        int state_slots) {
    const bool vec = conv7_vec4_ok(channels, bcx, cstate, y, nullptr);
    const int ng = vec ? (channels >> 2) : channels;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * ng) return;
    const int r = (int)(i / ng), cg = (int)(i - (long long)r * ng);
    if (vec) {
        conv7_tree_nv<4>(bcx, w, cstate, parents, y, rows, channels, slot, state_slots, r, cg * 4);
    } else {
        conv7_tree_nv<1>(bcx, w, cstate, parents, y, rows, channels, slot, state_slots, r, cg);
    }
}

// u = bf16(B * x) of one channel from already-loaded bf16 bits: the same value as f2bf(conv7_u(bcx, row, c, channels))
// (conv7_u rounds to bf16 precision, f2bf rounds again; both are the one round-to-nearest-even of B * x).
__device__ __forceinline__ u16 conv7_u_bits(u16 b, u16 x) { return f2bf(rbf(bf2f(b) * bf2f(x))); }

// Shift committed_state[slot] by the winning root-to-leaf path: path i32 [keep] are bcx row indices in path order (root
// first). The state rows become the last 6 inputs after appending the path's u values: new row j = u(path[keep - 6 + j])
// when keep - 6 + j >= 0, else old row keep + j. Every channel is independent of every other channel, so each thread owns
// either a 4-channel group (uint2 loads / stores when 8 B aligned) or one channel (scalar): it stages that channel's six
// old rows in registers first, then writes all six new rows, so no block barrier is needed and the grid spreads channels
// over many CTAs.
__device__ __forceinline__ void conv7_commit_vec4(const u16* __restrict__ bcx, u16* __restrict__ cstate,
                                                  const int* __restrict__ path, int keep, int slot, int channels, int c0) {
    const size_t base = (size_t)slot * CONV_STATE * channels + (size_t)c0;
    uint2 oldv[CONV_STATE];
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) {
        const int src = keep + j;
        oldv[j] = src < CONV_STATE ? *reinterpret_cast<const uint2*>(cstate + base + (size_t)src * channels)
                                   : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) {
        const int srco = keep - CONV_STATE + j;
        uint2 nv = oldv[j];
        if (srco >= 0) {
            const int row = path[srco];
            const size_t bi = (size_t)row * 3 * channels + (size_t)c0;
            const uint2 b = *reinterpret_cast<const uint2*>(bcx + bi);
            const uint2 x = *reinterpret_cast<const uint2*>(bcx + bi + 2 * channels);
            nv = make_uint2(
                pack_bf16x2(conv7_u_bits((u16)(b.x & 0xffffu), (u16)(x.x & 0xffffu)),
                            conv7_u_bits((u16)(b.x >> 16), (u16)(x.x >> 16))),
                pack_bf16x2(conv7_u_bits((u16)(b.y & 0xffffu), (u16)(x.y & 0xffffu)),
                            conv7_u_bits((u16)(b.y >> 16), (u16)(x.y >> 16))));
        }
        *reinterpret_cast<uint2*>(cstate + base + (size_t)j * channels) = nv;
    }
}

__device__ __forceinline__ void conv7_commit_scalar(const u16* __restrict__ bcx, u16* __restrict__ cstate,
                                                    const int* __restrict__ path, int keep, int slot, int channels, int c) {
    const size_t base = (size_t)slot * CONV_STATE * channels + (size_t)c;
    u16 oldv[CONV_STATE];
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) {
        const int src = keep + j;
        oldv[j] = src < CONV_STATE ? cstate[base + (size_t)src * channels] : (u16)0;
    }
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) {
        const int srco = keep - CONV_STATE + j;
        cstate[base + (size_t)j * channels] =
            srco >= 0 ? f2bf(conv7_u(bcx, path[srco], c, channels)) : oldv[j];
    }
}

__device__ __forceinline__ void conv7_commit_path_body(const u16* __restrict__ bcx, u16* __restrict__ cstate,
                                                       const int* __restrict__ path, int keep, int slot, int channels,
                                                       int state_slots) {
    if (slot < 0 || slot >= state_slots) return;
    const bool v4 = (channels & 3) == 0;
    const int ng = v4 ? (channels >> 2) : channels;
    const int cg = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (cg >= ng) return;
    if (v4 && aligned_to(bcx, 8) && aligned_to(cstate, 8)) {
        conv7_commit_vec4(bcx, cstate, path, keep, slot, channels, cg * 4);
    } else if (v4) {
#pragma unroll
        for (int t = 0; t < 4; ++t) conv7_commit_scalar(bcx, cstate, path, keep, slot, channels, cg * 4 + t);
    } else {
        conv7_commit_scalar(bcx, cstate, path, keep, slot, channels, cg);
    }
}

// One layer's commit: multi-CTA over the channel groups (4 channels per thread on the vector path).
__global__ void __launch_bounds__(COMMIT_NT) conv7_commit_path_k(const u16* __restrict__ bcx, u16* __restrict__ cstate,
                                                                 const int* __restrict__ path, int keep, int slot,
                                                                 int channels, int state_slots) {
    conv7_commit_path_body(bcx, cstate, path, keep, slot, channels, state_slots);
}

// All conv layers in ONE launch: bcx_ptrs / cstate_ptrs are device arrays of n_layers u64 pointers; blockIdx.y picks the
// layer and blockIdx.x indexes the channel groups, so a 13-layer commit lights up the whole GPU at once.
__global__ void __launch_bounds__(COMMIT_NT) conv7_commit_path_all_k(const uint64_t* __restrict__ bcx_ptrs,
                                                                     const uint64_t* __restrict__ cstate_ptrs,
                                                                     int n_layers, const int* __restrict__ path,
                                                                     int keep, int slot, int channels, int state_slots) {
    const int li = (int)blockIdx.y;
    if (li >= n_layers) return;
    const u16* bcx = (const u16*)(uintptr_t)bcx_ptrs[li];
    u16* cstate = (u16*)(uintptr_t)cstate_ptrs[li];
    conv7_commit_path_body(bcx, cstate, path, keep, slot, channels, state_slots);
}

// --------------------------------------------------------------------------------- QK RMSNorm + RoPE + KV write

// 1 / theta^(2 p / head_dim), p in 0 .. head_dim / 2 - 1.
__device__ __forceinline__ float inv_freq_f(int p, int head_dim, float theta) {
    return 1.0f / powf(theta, (float)(2 * p) / (float)head_dim);
}

// One warp, one head vector: RMSNorm (raw gamma, fp32 variance) in fp32, then NeoX split-half RoPE with a zero tail:
// pairs (d, d + head_dim / 2) for d < rotary_pairs rotate at angle pos * inv_freq(d); pairs with d >= rotary_pairs keep
// their exact normed bits (no multiply by cos = 1 / sin = 0). One bf16 rounding at the end. Lane l owns dims
// [l * DPL, l * DPL + DPL), DPL = head_dim / 32 (4 at 128, 2 at 64); the partner lane is l ^ 16 for both.
template <int DPL>
__device__ __forceinline__ void rmsnorm_rope_vals(const u16* __restrict__ src, const u16* __restrict__ gamma, u16 (&out)[DPL],
                                                  int pos, int rotary_pairs, float theta, float eps, int head_dim, int lane) {
    float v[DPL];
    const int d0 = lane * DPL;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        v[i] = bf2f(src[d0 + i]);
        ss = ss + v[i] * v[i];
    }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)head_dim + eps);
#pragma unroll
    for (int i = 0; i < DPL; ++i) v[i] = (v[i] * inv) * bf2f(gamma[d0 + i]);
    const int half = head_dim / 2;
    float partner[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 16);
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        const int d = d0 + i;
        const int p = d & (half - 1);
        if (p >= rotary_pairs) {
            out[i] = f2bf(v[i]);  // zero frequency: the pair keeps its normed bits
        } else {
            const float ang = (float)pos * inv_freq_f(p, head_dim, theta);
            const float cs = cosf(ang), sn = sinf(ang);
            const float r = (d < half) ? (v[i] * cs - partner[i] * sn) : (v[i] * cs + partner[i] * sn);
            out[i] = f2bf(r);
        }
    }
}

// Q: one warp per (row, head). pos[row] < 0 copies the raw input (no norm, no rotation). q_out may alias q_in.
__global__ void __launch_bounds__(WARP_NT) qk_rope_q_k(const u16* __restrict__ q_in, const u16* __restrict__ q_gamma,
                                                       u16* __restrict__ q_out, const int* __restrict__ pos, int rows,
                                                       int heads, int head_dim, int rotary_pairs, float theta, float eps) {
    const int wid = blockIdx.x * HEADS_PER_CTA + (threadIdx.x >> 5);
    if (wid >= rows * heads) return;  // warp-uniform
    const int row = wid / heads, lane = threadIdx.x & 31;
    const size_t base = (size_t)wid * head_dim;
    const int p = pos[row];
    if (head_dim == 128) {
        constexpr int DPL = 4;
        if (p < 0) {
#pragma unroll
            for (int i = 0; i < DPL; ++i) q_out[base + lane * DPL + i] = q_in[base + lane * DPL + i];
            return;
        }
        u16 out[DPL];
        rmsnorm_rope_vals<DPL>(q_in + base, q_gamma, out, p, rotary_pairs, theta, eps, head_dim, lane);
#pragma unroll
        for (int i = 0; i < DPL; ++i) q_out[base + lane * DPL + i] = out[i];
    } else {
        constexpr int DPL = 2;
        if (p < 0) {
#pragma unroll
            for (int i = 0; i < DPL; ++i) q_out[base + lane * DPL + i] = q_in[base + lane * DPL + i];
            return;
        }
        u16 out[DPL];
        rmsnorm_rope_vals<DPL>(q_in + base, q_gamma, out, p, rotary_pairs, theta, eps, head_dim, lane);
#pragma unroll
        for (int i = 0; i < DPL; ++i) q_out[base + lane * DPL + i] = out[i];
    }
}

// The destination token row of a KV write, or -1 when the write is skipped.
//   mode 0 paged: page = block_table[slot * max_pages + pos / 256], token = page * 256 + pos % 256;
//   mode 1 ring:  token = slot * 512 + pos % 512;
//   mode 2 tree scratch: token = row (indexed by the node's row, not pos).
//   mode 3 prefill (rope only): no cache write at all (-1).
__device__ __forceinline__ long long kv_tok(const int* __restrict__ block_table, int slot, int pos, int max_pages, int n_slots,
                                            int mode, int row) {
    if (mode == 3) return -1;
    if (mode == 2) return row;
    if (slot < 0 || slot >= n_slots || pos < 0) return -1;
    if (mode == 1) return (long long)slot * RING + (pos % RING);
    const int pi = pos / PAGE;
    if (pi >= max_pages) return -1;
    const int page = block_table[(size_t)slot * max_pages + pi];
    if (page < 0) return -1;
    return (long long)page * PAGE + (pos % PAGE);
}

// K and V: one warp per (row, kv head). k_out gets the normed + roped K (row-indexed [rows, kv_heads, head_dim]), v_out the
// plain V copy; when k_cache / v_cache is non-null the same vectors are also written at kv_tok(...) (mode 2: at `row`).
__global__ void __launch_bounds__(WARP_NT) qk_rope_kv_k(const u16* __restrict__ k_in, const u16* __restrict__ v_in,
                                                        const u16* __restrict__ k_gamma, u16* __restrict__ k_out,
                                                        u16* __restrict__ v_out, const int* __restrict__ pos,
                                                        const int* __restrict__ slots, const int* __restrict__ block_table,
                                                        u16* __restrict__ k_cache, u16* __restrict__ v_cache, int rows,
                                                        int kv_heads, int head_dim, int max_pages, int n_slots,
                                                        int rotary_pairs, float theta, float eps, int mode) {
    const int wid = blockIdx.x * HEADS_PER_CTA + (threadIdx.x >> 5);
    if (wid >= rows * kv_heads) return;  // warp-uniform
    const int row = wid / kv_heads, g = wid - row * kv_heads;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t)wid * head_dim;
    const int p = pos[row];
    const int slot = (mode == 2 || mode == 3 || slots == nullptr) ? 0 : slots[row];
    const long long tok = (k_cache != nullptr || v_cache != nullptr)
                              ? kv_tok(block_table, slot, p, max_pages, n_slots, mode, row)
                              : -1;
    if (head_dim == 128) {
        constexpr int DPL = 4;
        u16 kk[DPL], vv[DPL];
        if (p < 0) {
#pragma unroll
            for (int i = 0; i < DPL; ++i) kk[i] = k_in[base + lane * DPL + i];
        } else {
            rmsnorm_rope_vals<DPL>(k_in + base, k_gamma, kk, p, rotary_pairs, theta, eps, head_dim, lane);
        }
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            vv[i] = v_in[base + lane * DPL + i];
            k_out[base + lane * DPL + i] = kk[i];
            v_out[base + lane * DPL + i] = vv[i];
        }
        if (tok >= 0) {
            const size_t co = ((size_t)tok * kv_heads + g) * head_dim + lane * DPL;
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                if (k_cache != nullptr) k_cache[co + i] = kk[i];
                if (v_cache != nullptr) v_cache[co + i] = vv[i];
            }
        }
    } else {
        constexpr int DPL = 2;
        u16 kk[DPL], vv[DPL];
        if (p < 0) {
#pragma unroll
            for (int i = 0; i < DPL; ++i) kk[i] = k_in[base + lane * DPL + i];
        } else {
            rmsnorm_rope_vals<DPL>(k_in + base, k_gamma, kk, p, rotary_pairs, theta, eps, head_dim, lane);
        }
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            vv[i] = v_in[base + lane * DPL + i];
            k_out[base + lane * DPL + i] = kk[i];
            v_out[base + lane * DPL + i] = vv[i];
        }
        if (tok >= 0) {
            const size_t co = ((size_t)tok * kv_heads + g) * head_dim + lane * DPL;
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                if (k_cache != nullptr) k_cache[co + i] = kk[i];
                if (v_cache != nullptr) v_cache[co + i] = vv[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------- attention

// A key source: one logical key position j -> the K and V vectors of KV head g (hd bf16 each), or false when the key is
// not available (an unallocated page, a missing ring slot, a -1 path entry).
struct CacheSrc {
    const u16* k_cache;
    const u16* v_cache;
    const int* block_table;
    const int* path;  // path_table + row * PATH_STRIDE (tree mode) or null
    const u16* tree_k;
    const u16* tree_v;
    int slot;
    int ctx_len;     // committed length L: j < L is a committed cached key, j >= L (tree mode) is ancestor j - L
    int max_pages;
    int n_slots;
    int ring;        // 0 paged, 1 ring
    int kv_heads;
    int hd;
    int g;
    int nodes;       // tree rows (bounds a path entry)
    size_t kv_stride;  // kv_heads * hd elements between token rows
    int g_off;         // g * hd elements to this KV head's vector
    long long slot_row;  // slot * max_pages row of block_table (paged mode)
    __device__ __forceinline__ bool ptr(int j, const u16*& kp, const u16*& vp) const {
        if (tree_k != nullptr && path != nullptr && j >= ctx_len) {
            const int node = path[j - ctx_len];
            if (node < 0 || node >= nodes) return false;
            kp = tree_k + (size_t)node * kv_stride + (size_t)g_off;
            vp = tree_v + (size_t)node * kv_stride + (size_t)g_off;
            return true;
        }
        if (j < 0 || slot < 0 || slot >= n_slots) return false;
        long long tok;
        if (ring) {
            tok = (long long)slot * RING + (j & (RING - 1));
        } else {
            const int pi = j >> 8;  // j / PAGE (PAGE = 256)
            if (pi >= max_pages) return false;
            const int page = block_table[(size_t)slot_row + pi];
            if (page < 0) return false;
            tok = (long long)page * PAGE + (j & (PAGE - 1));
        }
        kp = k_cache + (size_t)tok * kv_stride + (size_t)g_off;
        vp = v_cache + (size_t)tok * kv_stride + (size_t)g_off;
        return true;
    }
};

// A key source over one frame's contiguous K/V rows (vision bidirectional attention): key j is row j.
struct FrameSrc {
    const u16* k;
    const u16* v;
    int kv_heads;
    int hd;
    int g;
    __device__ __forceinline__ bool ptr(int j, const u16*& kp, const u16*& vp) const {
        kp = k + ((size_t)j * kv_heads + g) * (size_t)hd;
        vp = v + ((size_t)j * kv_heads + g) * (size_t)hd;
        return true;
    }
};

// Compose the row's key-source descriptor (the CacheSrc a row and KV head g reads).
__device__ __forceinline__ CacheSrc make_cache_src(const u16* k_cache, const u16* v_cache, const int* block_table,
                                                   const int* slots, const u16* tree_k, const u16* tree_v,
                                                   const int* path_table, int row, int rows, int kv_heads, int head_dim,
                                                   int g, int max_pages, int n_slots, int eff_ctx_len, int ring) {
    CacheSrc src;
    src.k_cache = k_cache;
    src.v_cache = v_cache;
    src.block_table = block_table;
    src.path = (tree_k != nullptr && path_table != nullptr) ? (path_table + (size_t)row * PATH_STRIDE) : nullptr;
    src.tree_k = tree_k;
    src.tree_v = tree_v;
    src.slot = slots != nullptr ? slots[row] : -1;
    src.ctx_len = eff_ctx_len;
    src.max_pages = max_pages;
    src.n_slots = n_slots;
    src.ring = ring;
    src.kv_heads = kv_heads;
    src.hd = head_dim;
    src.g = g;
    src.nodes = rows;
    src.kv_stride = (size_t)kv_heads * (size_t)head_dim;
    src.g_off = g * head_dim;
    src.slot_row = src.slot >= 0 ? (long long)src.slot * max_pages : -1;
    return src;
}

// One warp's online-softmax partial over logical keys [j0, j1) for one (row, query head). Lane l owns dims
// [l * DPL, l * DPL + DPL) (DPL = head_dim / 32): for each available key the warp loads the key's K and V vectors with one
// coalesced vector load per lane (a 128-dim vector is 32 x uint2 = 256 B contiguous = two cache lines; no per-key stride
// scatter), forms the score as the lane dot (dims in increasing order) reduced by the xor butterfly 16..1 times scale,
// and runs one sequential online-softmax update per key in increasing j order:
//   mn = max(m, s); c = exp(m - mn); p = exp(s - mn); l = l * c + p; acc = acc * c + p * v; m = mn.
// A range with no available key leaves m = -inf, l = 0, acc = 0 and contributes nothing to the merge.
template <typename Src, int DPL>
__device__ __forceinline__ void attn_range(const Src& src, int j0, int j1, float scale, int lane, const float (&qs)[DPL],
                                           float& m, float& l, float (&acc)[DPL]) {
    m = -INFINITY;
    l = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[i] = 0.f;
    for (int j = j0; j < j1; ++j) {
        const u16* kp = nullptr;
        const u16* vp = nullptr;
        if (!src.ptr(j, kp, vp)) continue;
        float kf[DPL], vf[DPL];
        load_nv<DPL>(kp + lane * DPL, kf);
        load_nv<DPL>(vp + lane * DPL, vf);
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) part = part + qs[i] * kf[i];
        const float s = warp_sum(part) * scale;
        const float mn = fmaxf(m, s);
        const float dm = m - mn;
        const float ds = s - mn;
        const float c = (dm == 0.f) ? 1.f : expf(dm);  // expf(0) == 1 exactly; skips one SFU call per key
        const float p = (ds == 0.f) ? 1.f : expf(ds);
        l = l * c + p;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[i] = acc[i] * c + p * vf[i];
        m = mn;
    }
}

// The same partial over [j0, j1) for all GRP query heads of one KV group from a single coalesced K/V load per key (the
// GQA-4 KV sharing of gb_lfm3_gqa_attn_split: 4x less KV traffic). Per head the arithmetic is attn_range's exactly.
// Software prefetch: the next key's raw K/V words are loaded while the current key's softmax updates run (the key
// stream is read-only and the loop's online-softmax chain is serial, so exposing the next load hides its latency);
// the four heads' warp butterflies are interleaved so the shuffle latency overlaps. Every head's reduction order is
// still the 16, 8, 4, 2, 1 xor butterfly, and each head's exponent skips the exact expf(0) == 1 case.
template <typename Src, int DPL, int GRP>
__device__ __forceinline__ void attn_range_grp(const Src& src, int j0, int j1, float scale, int lane,
                                               const float (&qs)[GRP][DPL], float (&m)[GRP], float (&l)[GRP],
                                               float (&acc)[GRP][DPL]) {
#pragma unroll
    for (int hl = 0; hl < GRP; ++hl) {
        m[hl] = -INFINITY;
        l[hl] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[hl][i] = 0.f;
    }
    const u16* kp = nullptr;
    const u16* vp = nullptr;
    bool ok = (j0 < j1) && src.ptr(j0, kp, vp);
    RawBf16<DPL> kcur{}, vcur{};
    if (ok) {
        kcur.load(kp + lane * DPL);
        vcur.load(vp + lane * DPL);
    }
    for (int j = j0; j < j1; ++j) {
        const u16* nkp = nullptr;
        const u16* nvp = nullptr;
        const bool nok = (j + 1 < j1) && src.ptr(j + 1, nkp, nvp);
        RawBf16<DPL> knxt{}, vnxt{};
        if (nok) {
            knxt.load(nkp + lane * DPL);
            vnxt.load(nvp + lane * DPL);
        }
        if (ok) {
            float kf[DPL], vf[DPL];
            kcur.unpack(kf);
            vcur.unpack(vf);
            float part[GRP];
#pragma unroll
            for (int hl = 0; hl < GRP; ++hl) {
                float pp = 0.f;
#pragma unroll
                for (int i = 0; i < DPL; ++i) pp = pp + qs[hl][i] * kf[i];
                part[hl] = pp;
            }
#pragma unroll
            for (int mm = 16; mm >= 1; mm >>= 1) {
#pragma unroll
                for (int hl = 0; hl < GRP; ++hl) part[hl] = part[hl] + __shfl_xor_sync(0xffffffffu, part[hl], mm);
            }
#pragma unroll
            for (int hl = 0; hl < GRP; ++hl) {
                const float s = part[hl] * scale;
                const float mn = fmaxf(m[hl], s);
                const float dm = m[hl] - mn;
                const float ds = s - mn;
                const float c = (dm == 0.f) ? 1.f : expf(dm);
                const float p = (ds == 0.f) ? 1.f : expf(ds);
                l[hl] = l[hl] * c + p;
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[hl][i] = acc[hl][i] * c + p * vf[i];
                m[hl] = mn;
            }
        }
        ok = nok;
        kcur = knxt;
        vcur = vnxt;
    }
}

// Merge one softmax partial (mw, lw, aw) into a running (M, L, A) in a fixed order: an empty partial (lw == 0) is
// skipped, otherwise mn = max(M, mw), c = exp(M - mn), cw = exp(mw - mn), L = L * c + lw * cw, A = A * c + aw * cw.
__device__ __forceinline__ void merge_partial(float& M, float& L, float& A, float mw, float lw, float aw) {
    if (!(lw > 0.f)) return;
    const float mn = fmaxf(M, mw);
    const float c = expf(M - mn);
    const float cw = expf(mw - mn);
    L = L * c + lw * cw;
    A = A * c + aw * cw;
    M = mn;
}

// One CTA owns one (row, query head). ATTN_WARPS warps split the row's logical key range [lo, hi] into contiguous chunks in
// warp order: warp w owns [lo + n * w / 8, lo + n * (w + 1) / 8) with n = hi - lo + 1; each warp computes its partial and
// the 8 partials merge in shared memory in fixed order 0..7. Both the partition and the merge depend only on [lo, hi] (a
// row's own key list), never on the grid or the row count: row invariant bit for bit.
template <typename Src, int DPL>
__device__ __forceinline__ void attn_cta(const Src& src, int lo, int hi, float scale, int lane, int warp,
                                         const u16* __restrict__ qrow, u16* __restrict__ orow, int head_dim,
                                         float (&sh_m)[ATTN_WARPS], float (&sh_l)[ATTN_WARPS],
                                         float (&sh_acc)[ATTN_WARPS][128]) {
    float qs[DPL];
    load_nv<DPL>(qrow + lane * DPL, qs);
    const int n = hi - lo + 1;
    const int j0 = lo + (int)(((long long)n * warp) / ATTN_WARPS);
    const int j1 = lo + (int)(((long long)n * (warp + 1)) / ATTN_WARPS);
    float m, l, acc[DPL];
    attn_range<Src, DPL>(src, j0, j1, scale, lane, qs, m, l, acc);
    sh_m[warp] = m;
    sh_l[warp] = l;
#pragma unroll
    for (int i = 0; i < DPL; ++i) sh_acc[warp][lane * DPL + i] = acc[i];
    __syncthreads();
    if ((int)threadIdx.x < head_dim) {
        const int d = (int)threadIdx.x;
        float M = -INFINITY, L = 0.f, A = 0.f;
#pragma unroll
        for (int w = 0; w < ATTN_WARPS; ++w) merge_partial(M, L, A, sh_m[w], sh_l[w], sh_acc[w][d]);
        orow[d] = L > 0.f ? f2bf(A / L) : (u16)0;
    }
}

// GQA attention: 16 query / 4 KV heads of 128 (groups of 4), full (window 0) or sliding (window 256), chain or tree.
// q bf16 [rows, heads, head_dim] (already QK-normed and roped at pos[row]); out bf16 [rows, heads, head_dim].
// Row r (logical position p = pos[row], p < 0 writes zeros) attends the logical positions [lo, p], lo = 0 or
// p - window + 1. Without tree_k every key comes from the committed KV cache (the rows of this call must already be written
// there, see gb_lfm3_qk_rope_kv_write): slot slots[row], paged (ring = 0) or ring (ring = 1). With tree_k / tree_v (tree
// verify window) the cache holds only the committed keys 0 .. ctx_len - 1 and the positions j >= ctx_len map to ancestor
// node path_table[row * PATH_STRIDE + (j - ctx_len)] of the node-indexed scratch tree_k / tree_v [rows, kv_heads,
// head_dim]. ctx_len < 0 (usize::MAX on the host) reads the committed length from device pos[0] (the root row, at
// first_position) so the launch carries no host scalar context length and captures into a CUDA graph. The chunk layout and
// every reduction follow the absolute logical position only, so a tree node's bits are the bits of serial decoding along
// its root path (docs/TREE_DRAFTING.md §2). Tree mode takes rows <= MAX_NODES; without tree, rows is any prompt chunk or
// decode batch. Grid: one CTA per (row, head) = rows * heads CTAs of ATTN_NT threads.
__global__ void __launch_bounds__(ATTN_NT) gqa_attn_k(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                                                      const u16* __restrict__ v_cache, const int* __restrict__ block_table,
                                                      const int* __restrict__ slots, const int* __restrict__ pos,
                                                      const u16* __restrict__ tree_k, const u16* __restrict__ tree_v,
                                                      const int* __restrict__ path_table, u16* __restrict__ out, int rows,
                                                      int heads, int kv_heads, int head_dim, int window, int max_pages,
                                                      int n_slots, int ctx_len, int ring, float scale) {
    __shared__ float sh_m[ATTN_WARPS];
    __shared__ float sh_l[ATTN_WARPS];
    __shared__ float sh_acc[ATTN_WARPS][128];
    const int bid = (int)blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = bid / heads, h = bid - row * heads;
    const int g = h / (heads / kv_heads);
    const size_t obase = (size_t)bid * head_dim;
    const int p = pos[row];
    if (p < 0) {
        for (int d = threadIdx.x; d < head_dim; d += ATTN_NT) out[obase + d] = 0;
        return;
    }
    int eff_ctx = ctx_len < 0 ? pos[0] : ctx_len;
    if (eff_ctx < 0) eff_ctx = 0;
    const int lo = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const CacheSrc src = make_cache_src(k_cache, v_cache, block_table, slots, tree_k, tree_v, path_table, row, rows,
                                        kv_heads, head_dim, g, max_pages, n_slots, eff_ctx, ring);
    if (head_dim == 128) {
        attn_cta<CacheSrc, 4>(src, lo, p, scale, lane, warp, q + obase, out + obase, head_dim, sh_m, sh_l, sh_acc);
    } else {
        attn_cta<CacheSrc, 2>(src, lo, p, scale, lane, warp, q + obase, out + obase, head_dim, sh_m, sh_l, sh_acc);
    }
}

// Split-K GQA-4 partials: one warp per (row, kv_head, split) tile (SPLIT_WARPS tiles per CTA); the warp loads each K and V
// vector ONCE with coalesced lane loads and computes the online-softmax partial of all GRP query heads of that KV group,
// writing (m, l, acc[head_dim]) per head into the float workspace: workspace[(row * heads + h) * splits + split] at
// offset 0 = m, 1 = l, 2 + d = acc[d], stride head_dim + 4 floats. Empty splits (or p < 0 rows) write (-inf, 0, zeros).
template <int DPL, int GRP>
__global__ void __launch_bounds__(SPLIT_NT) gqa_attn_split_k(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                                                             const u16* __restrict__ v_cache, const int* __restrict__ block_table,
                                                             const int* __restrict__ slots, const int* __restrict__ pos,
                                                             const u16* __restrict__ tree_k, const u16* __restrict__ tree_v,
                                                             const int* __restrict__ path_table, float* __restrict__ ws,
                                                             int rows, int heads, int kv_heads, int head_dim, int window,
                                                             int max_pages, int n_slots, int ctx_len, int ring, float scale,
                                                             int splits) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long tile = (long long)blockIdx.x * SPLIT_WARPS + warp;
    const long long total = (long long)rows * kv_heads * splits;
    if (tile >= total) return;
    const int s = (int)(tile % splits);
    const long long t = tile / splits;
    const int g = (int)(t % kv_heads), row = (int)(t / kv_heads);
    const int h0 = g * GRP;
    const size_t stride = (size_t)(head_dim + 4);
    const int p = pos[row];
    float m[GRP], l[GRP], acc[GRP][DPL];
    if (p < 0) {
#pragma unroll
        for (int hl = 0; hl < GRP; ++hl) {
            m[hl] = -INFINITY;
            l[hl] = 0.f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc[hl][i] = 0.f;
        }
    } else {
        int eff_ctx = ctx_len < 0 ? pos[0] : ctx_len;
        if (eff_ctx < 0) eff_ctx = 0;
        const int lo = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
        const CacheSrc src = make_cache_src(k_cache, v_cache, block_table, slots, tree_k, tree_v, path_table, row, rows,
                                            kv_heads, head_dim, g, max_pages, n_slots, eff_ctx, ring);
        const int n = p - lo + 1;
        const int j0 = lo + (int)(((long long)n * s) / splits);
        const int j1 = lo + (int)(((long long)n * (s + 1)) / splits);
        float qs[GRP][DPL];
#pragma unroll
        for (int hl = 0; hl < GRP; ++hl)
            load_nv<DPL>(q + (((size_t)row * heads + h0 + hl) * head_dim) + lane * DPL, qs[hl]);
        attn_range_grp<CacheSrc, DPL, GRP>(src, j0, j1, scale, lane, qs, m, l, acc);
    }
#pragma unroll
    for (int hl = 0; hl < GRP; ++hl) {
        const size_t idx = (((size_t)row * heads + h0 + hl) * splits + s) * stride;
        if (lane == 0) {
            ws[idx] = m[hl];
            ws[idx + 1] = l[hl];
        }
#pragma unroll
        for (int i = 0; i < DPL; ++i) ws[idx + 2 + lane * DPL + i] = acc[hl][i];
    }
}

// Deterministic split-order reduction of gb_lfm3_gqa_attn_split: one CTA per (row, head), thread d merges the splits
// 0..splits-1 sequentially with merge_partial and writes bf16(A / L) (zeros when no split had a key).
__global__ void __launch_bounds__(128) gqa_attn_reduce_k(const float* __restrict__ ws, u16* __restrict__ out, int head_dim,
                                                         int splits) {
    const int bid = (int)blockIdx.x;  // row * heads + head
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const size_t stride = (size_t)(head_dim + 4);
    float M = -INFINITY, L = 0.f, A = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float* sp = ws + (((size_t)bid * splits + s) * stride);
        merge_partial(M, L, A, sp[0], sp[1], sp[2 + d]);
    }
    out[(size_t)bid * head_dim + d] = L > 0.f ? f2bf(A / L) : (u16)0;
}

// ---------------------------------------------------------------------------------- shared-KV tree attention (GQA-4)

// K/V vector pointers (head_dim 128) of KV head g at logical key j of committed cache slot `slot` (the shared row-tile
// path: every row of the tile reads the same slot, so a K/V vector is loaded once per key).
__device__ __forceinline__ bool cache_slot_ptr(const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
                                               const int* __restrict__ block_table, int slot, int g, int kv_heads,
                                               int max_pages, int ring, int j, const u16*& kp, const u16*& vp) {
    long long tok;
    if (ring) {
        tok = (long long)slot * RING + (j & (RING - 1));
    } else {
        const int pi = j >> 8;
        if (pi >= max_pages || block_table == nullptr) return false;
        const int page = block_table[(size_t)slot * max_pages + pi];
        if (page < 0) return false;
        tok = (long long)page * PAGE + (j & (PAGE - 1));
    }
    kp = k_cache + ((size_t)tok * kv_heads + g) * 128;
    vp = v_cache + ((size_t)tok * kv_heads + g) * 128;
    return true;
}

// 16-byte chunk (swizzled) of a 128-dim bf16 row in shared memory: 16 chunks per row, XOR with (row & 7) so every
// ldmatrix's eight row addresses hit distinct bank groups.
__device__ __forceinline__ int mma_chunk(int r, int c) { return r * TREE_MMA_C + (c ^ (r & 7)); }

__device__ __forceinline__ uint32_t mma_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(mma_smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(mma_smem_u32(p)));
}

// Asynchronous 16-byte global -> shared copy (bypass L1, 128 B L2 prefetch). `src_bytes` may be 0: the destination is
// then zero-filled in hardware without touching global memory (out-of-range SWA keys).
__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(mma_smem_u32(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// d += a @ b, m16n8k16, bf16 operands, fp32 accumulate (row.col: A row-major, B column-major).
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Resolve the K/V vector of logical key `j` for query row `row` of the tile: committed cache of the row's slot
// (j < eff_ctx) or, in tree mode, the row's ancestor node path_table[row * PATH_STRIDE + (j - eff_ctx)] (j >= eff_ctx).
// The committed prefix and the tree rows are the same vectors a serial decode writes into the cache, so grouping
// every row's keys by absolute logical position alone makes tree bits == serial bits (see gqa_attn_tree_mma_k).
__device__ __forceinline__ bool key_ptr_row(const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
                                            const int* __restrict__ block_table, const int* __restrict__ slots,
                                            const u16* __restrict__ tree_k, const u16* __restrict__ tree_v,
                                            const int* __restrict__ path_table, int row, int rows, int g, int kv_heads,
                                            int max_pages, int n_slots, int ring, int j, int eff_ctx, bool tree_mode,
                                            const u16*& kp, const u16*& vp) {
    if (tree_mode && j >= eff_ctx) {
        if (tree_k == nullptr || path_table == nullptr || row < 0 || row >= rows) return false;
        const int d = j - eff_ctx;
        if (d < 0 || d >= PATH_STRIDE) return false;
        const int node = path_table[(size_t)row * PATH_STRIDE + d];
        if (node < 0 || node >= rows) return false;
        const size_t off = ((size_t)node * kv_heads + g) * 128;
        kp = tree_k + off;
        vp = tree_v + off;
        return true;
    }
    const int slot = slots != nullptr ? slots[row] : -1;
    if (slot < 0 || slot >= n_slots || j < 0) return false;
    return cache_slot_ptr(k_cache, v_cache, block_table, slot, g, kv_heads, max_pages, ring, j, kp, vp);
}

// One absolute 16-key block, shared across all query rows of the tile (uniform committed slot, every needed key < eff_ctx):
// the keys j = blk0 .. blk0+15 are loaded once from the committed cache.
__device__ __forceinline__ void tree_block_load_shared(
    uint4* __restrict__ sK, uint4* __restrict__ sV, int* __restrict__ s_kvalid,
    const u16* __restrict__ k_cache, const u16* __restrict__ v_cache, const int* __restrict__ block_table,
    int slot, int g, int kv_heads, int max_pages, int n_slots, int ring, int blk0, int cache_hi, int t) {
    const int chunk = t & 15;   // 16-byte chunk of the 128-dim vector
    const int colbase = t >> 4; // 0..7
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = colbase + pass * 8;
        const int j = blk0 + col;
        const u16* kp = nullptr;
        const u16* vp = nullptr;
        const bool ok = (slot >= 0 && slot < n_slots) && j >= 0 && j <= cache_hi &&
                        cache_slot_ptr(k_cache, v_cache, block_table, slot, g, kv_heads, max_pages, ring, j, kp, vp);
        uint4 kvK = make_uint4(0, 0, 0, 0);
        uint4 kvV = make_uint4(0, 0, 0, 0);
        if (ok) {
            kvK = *reinterpret_cast<const uint4*>(kp + chunk * 8);
            kvV = *reinterpret_cast<const uint4*>(vp + chunk * 8);
        }
        sK[mma_chunk(col, chunk)] = kvK;
        sV[mma_chunk(col, chunk)] = kvV;
        if (chunk == 0) s_kvalid[col] = ok ? 1 : 0;
    }
}

// One absolute 16-key block for a single query row `row` (tree keys or distinct-slot batches): column c holds the
// row's key at logical position blk0 + c (cache or tree path). Masked columns may hold anything; the tile mask bounds
// every row to its own [lo, p - TREE_MMA_TAIL] range.
__device__ __forceinline__ void tree_block_load_row(
    uint4* __restrict__ sK, uint4* __restrict__ sV, int* __restrict__ s_kvalid,
    const u16* __restrict__ k_cache, const u16* __restrict__ v_cache, const int* __restrict__ block_table,
    const int* __restrict__ slots, const u16* __restrict__ tree_k, const u16* __restrict__ tree_v,
    const int* __restrict__ path_table, int row, int rows, int g, int kv_heads, int max_pages, int n_slots, int ring,
    int blk0, int eff_ctx, int p_r, int lo_r, bool tree_mode, int t) {
    const int chunk = t & 15;
    const int colbase = t >> 4;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = colbase + pass * 8;
        const int j = blk0 + col;
        const u16* kp = nullptr;
        const u16* vp = nullptr;
        bool ok = false;
        if (j >= lo_r && j <= p_r)
            ok = key_ptr_row(k_cache, v_cache, block_table, slots, tree_k, tree_v, path_table, row, rows, g, kv_heads,
                             max_pages, n_slots, ring, j, eff_ctx, tree_mode, kp, vp);
        uint4 kvK = make_uint4(0, 0, 0, 0);
        uint4 kvV = make_uint4(0, 0, 0, 0);
        if (ok) {
            kvK = *reinterpret_cast<const uint4*>(kp + chunk * 8);
            kvV = *reinterpret_cast<const uint4*>(vp + chunk * 8);
        }
        sK[mma_chunk(col, chunk)] = kvK;
        sV[mma_chunk(col, chunk)] = kvV;
        if (chunk == 0) s_kvalid[col] = ok ? 1 : 0;
    }
}

// One logical key `j` for the whole row tile in diagonal form: column c holds query row r0+c's own key at logical
// position j (cache or tree path), or an invalid column; the diagonal mask then gives every row a single-key
// online-softmax update. Used for the trailing TREE_MMA_TAIL keys, whose grouping must not depend on whether the key
// came from the committed cache or from a tree node.
__device__ __forceinline__ void tree_tail_load_diag(
    uint4* __restrict__ sK, uint4* __restrict__ sV, int* __restrict__ s_kvalid,
    const u16* __restrict__ k_cache, const u16* __restrict__ v_cache, const int* __restrict__ block_table,
    const int* __restrict__ slots, const u16* __restrict__ tree_k, const u16* __restrict__ tree_v,
    const int* __restrict__ path_table, int r0, int rows, int g, int kv_heads, int max_pages, int n_slots, int ring,
    int j, int eff_ctx, bool tree_mode, const int* __restrict__ s_p, const int* __restrict__ s_tlo, int t) {
    const int chunk = t & 15;
    const int colbase = t >> 4;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = colbase + pass * 8;
        const int rr = r0 + col;
        const u16* kp = nullptr;
        const u16* vp = nullptr;
        bool ok = false;
        if (rr < rows && s_p[col] >= 0 && j >= s_tlo[col] && j <= s_p[col])
            ok = key_ptr_row(k_cache, v_cache, block_table, slots, tree_k, tree_v, path_table, rr, rows, g, kv_heads,
                             max_pages, n_slots, ring, j, eff_ctx, tree_mode, kp, vp);
        uint4 kvK = make_uint4(0, 0, 0, 0);
        uint4 kvV = make_uint4(0, 0, 0, 0);
        if (ok) {
            kvK = *reinterpret_cast<const uint4*>(kp + chunk * 8);
            kvV = *reinterpret_cast<const uint4*>(vp + chunk * 8);
        }
        sK[mma_chunk(col, chunk)] = kvK;
        sV[mma_chunk(col, chunk)] = kvV;
        if (chunk == 0) s_kvalid[col] = ok ? 1 : 0;
    }
}

// One 16-row x 16-key tile: QK^T on tensor cores, masked online softmax (rows independent), P rounded to bf16, PV on
// tensor cores into acc[16][4]. `mode` selects the column mask: 0 = shared committed keys at logical positions j0+col,
// 1/2 = diagonal (row r only column r, logical key j0). An all-masked row takes alpha = 1, p = 0: its state is
// bit-for-bit unchanged, so extra tiles never change a row's bits.
__device__ __forceinline__ void tree_mma_tile(const uint4* __restrict__ sQ, const uint4* __restrict__ sK,
                                              const uint4* __restrict__ sV, const int* __restrict__ s_kvalid, int j0,
                                              int mode, int rpA, int rloA, int rpB, int rloB, int rowA, int rowB,
                                              int lane, int mt, int tid, float scale, float& mA, float& lA, float& mB,
                                              float& lB, float (&acc)[16][4]) {
    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        uint32_t a[4];
        ldmatrix4(a, &sQ[mma_chunk(lane & 15, 2 * kk + (lane >> 4))]);
        uint32_t b[4];
        ldmatrix4(b, &sK[mma_chunk(8 * (mt >> 1) + (lane & 7), 2 * kk + (mt & 1))]);
        mma_m16n8k16(s0, a, b[0], b[1]);
        mma_m16n8k16(s1, a, b[2], b[3]);
    }
    const int c0 = 2 * tid, c1 = c0 + 1, c2 = 8 + 2 * tid, c3 = c2 + 1;
    unsigned maskA = 0u, maskB = 0u;
    if (mode == 0) {
        const int cols[4] = {c0, c1, c2, c3};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int c = cols[q];
            if (s_kvalid[c] && j0 + c >= rloA && j0 + c <= rpA) maskA |= 1u << c;
            if (s_kvalid[c] && j0 + c >= rloB && j0 + c <= rpB) maskB |= 1u << c;
        }
    } else {
        if (s_kvalid[rowA] && j0 >= rloA && j0 <= rpA) maskA = 1u << rowA;
        if (s_kvalid[rowB] && j0 >= rloB && j0 <= rpB) maskB = 1u << rowB;
    }
    const bool vA0 = ((maskA >> c0) & 1u) != 0u, vA1 = ((maskA >> c1) & 1u) != 0u;
    const bool vA2 = ((maskA >> c2) & 1u) != 0u, vA3 = ((maskA >> c3) & 1u) != 0u;
    const bool vB0 = ((maskB >> c0) & 1u) != 0u, vB1 = ((maskB >> c1) & 1u) != 0u;
    const bool vB2 = ((maskB >> c2) & 1u) != 0u, vB3 = ((maskB >> c3) & 1u) != 0u;
    s0[0] = vA0 ? s0[0] * scale : -INFINITY;
    s0[1] = vA1 ? s0[1] * scale : -INFINITY;
    s0[2] = vB0 ? s0[2] * scale : -INFINITY;
    s0[3] = vB1 ? s0[3] * scale : -INFINITY;
    s1[0] = vA2 ? s1[0] * scale : -INFINITY;
    s1[1] = vA3 ? s1[1] * scale : -INFINITY;
    s1[2] = vB2 ? s1[2] * scale : -INFINITY;
    s1[3] = vB3 ? s1[3] * scale : -INFINITY;

    float tmA = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    float tmB = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const bool actA = tmA != -INFINITY, actB = tmB != -INFINITY;
    const float nA = actA ? fmaxf(mA, tmA) : mA;
    const float nB = actB ? fmaxf(mB, tmB) : mB;
    const float aA = actA ? (mA == -INFINITY ? 0.f : expf(mA - nA)) : 1.f;
    const float aB = actB ? (mB == -INFINITY ? 0.f : expf(mB - nB)) : 1.f;

    const float pA0 = vA0 ? expf(s0[0] - nA) : 0.f;
    const float pA1 = vA1 ? expf(s0[1] - nA) : 0.f;
    const float pA2 = vA2 ? expf(s1[0] - nA) : 0.f;
    const float pA3 = vA3 ? expf(s1[1] - nA) : 0.f;
    const float pB0 = vB0 ? expf(s0[2] - nB) : 0.f;
    const float pB1 = vB1 ? expf(s0[3] - nB) : 0.f;
    const float pB2 = vB2 ? expf(s1[2] - nB) : 0.f;
    const float pB3 = vB3 ? expf(s1[3] - nB) : 0.f;
    // P is rounded to bf16 for the PV mma; l sums those same bf16-rounded weights so acc / l is consistent. The bf16
    // bits are computed once and reused for both the fp32 sum and the packed mma fragment (a bf16 round-trip is
    // idempotent: f2bf(rbf(x)) == f2bf(x) exactly).
    const u16 uA0 = f2bf(pA0), uA1 = f2bf(pA1), uA2 = f2bf(pA2), uA3 = f2bf(pA3);
    const u16 uB0 = f2bf(pB0), uB1 = f2bf(pB1), uB2 = f2bf(pB2), uB3 = f2bf(pB3);
    const float rA0 = bf2f(uA0), rA1 = bf2f(uA1), rA2 = bf2f(uA2), rA3 = bf2f(uA3);
    const float rB0 = bf2f(uB0), rB1 = bf2f(uB1), rB2 = bf2f(uB2), rB3 = bf2f(uB3);
    float qlA = (rA0 + rA1) + (rA2 + rA3);
    float qlB = (rB0 + rB1) + (rB2 + rB3);
    qlA = qlA + __shfl_xor_sync(0xffffffffu, qlA, 1);
    qlA = qlA + __shfl_xor_sync(0xffffffffu, qlA, 2);
    qlB = qlB + __shfl_xor_sync(0xffffffffu, qlB, 1);
    qlB = qlB + __shfl_xor_sync(0xffffffffu, qlB, 2);
    lA = lA * aA + qlA;
    lB = lB * aB + qlB;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i][0] *= aA;
        acc[i][1] *= aA;
        acc[i][2] *= aB;
        acc[i][3] *= aB;
    }
    uint32_t pa[4];
    pa[0] = pack_bf16x2(uA0, uA1);
    pa[1] = pack_bf16x2(uB0, uB1);
    pa[2] = pack_bf16x2(uA2, uA3);
    pa[3] = pack_bf16x2(uB2, uB3);
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        uint32_t b[4];
        ldmatrix4t(b, &sV[mma_chunk(8 * (mt & 1) + (lane & 7), i + (mt >> 1))]);
        mma_m16n8k16(acc[i], pa, b[0], b[1]);
        mma_m16n8k16(acc[i + 1], pa, b[2], b[3]);
    }
    mA = nA;
    mB = nB;
}

// Tensor-core shared-KV tree attention for the 16Q/4KV/head_dim-128 text layers (GQA-4). Grid = (TREE_MMA_SPLITS, kv_heads,
// ceil(rows/16)), 128 threads (4 warps, one query head of the KV group per warp). A CTA owns one 16-row tree tile, one
// KV head and one split of the key axis. Every row's logical key list [lo, p] is grouped ONLY by absolute logical
// position, never by where a key comes from (committed cache vs tree node):
//   * keys j <= p - TREE_MMA_TAIL (= p - 16) are grouped into absolute 16-key blocks [16b, 16b+15], block b owned by
//     split b % TREE_MMA_SPLITS: one mma.m16n8k16 QK^T tile + one masked block online-softmax update per block. A block
//     whose keys are all committed cache keys of a uniform slot is loaded ONCE into shared memory (swizzled, 16-byte
//     chunk XOR row) and shared by all 16 query rows (and all 4 query heads); a block containing tree keys (or distinct
//     slots) is loaded per query row, which gives that row the identical per-(row, column) mma dot and mask (the
//     tensor-core dot does not depend on other rows or columns of the B tile).
//   * the trailing TREE_MMA_TAIL logical keys j in [p - 15, p] are processed ONE KEY PER ONLINE-SOFTMAX UPDATE in
//     ascending j (key j owned by split j % TREE_MMA_SPLITS) with a diagonal column mask (column c = row r0+c's own key
//     at j). This block/tail grouping and the split ownership depend on absolute positions alone, so a tree node's bits
//     are the bits of serial decoding along its root path (the key vectors are the same committed cache / node vectors),
//     and every row's bits depend only on that row: serial == chain == tree == batched, row invariant, 0 ULP.
// Q of all four heads lives in 16 KiB of shared memory; each K/V tile is 4 KiB + 4 KiB (total 24 KiB, 3 CTAs/SM).
// Tree keys (j >= eff_ctx) are read from path_table[row * PATH_STRIDE + (j - eff_ctx)] over tree_k / tree_v; committed
// keys (j < eff_ctx) from the row's slot of k_cache / v_cache. Each row's partial (m, l, acc) is written to the float
// workspace as (m at 0, l at 1, acc at 4 + d) and merged in fixed split order 0..TREE_MMA_SPLITS-1 by
// `gqa_attn_tree_merge_k`.
__global__ void __launch_bounds__(TREE_MMA_NT, 3) gqa_attn_tree_mma_k(
    const u16* __restrict__ q, const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
    const int* __restrict__ block_table, const int* __restrict__ slots, const int* __restrict__ pos,
    const u16* __restrict__ tree_k, const u16* __restrict__ tree_v, const int* __restrict__ path_table,
    float* __restrict__ ws, int rows, int heads, int kv_heads, int head_dim, int window, int max_pages, int n_slots,
    int ctx_len, int ring, float scale) {
    constexpr int SPLITS = TREE_MMA_SPLITS;
    const int w = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    const int r0 = (int)blockIdx.z * TREE_MMA_TILE_ROWS;
    if (r0 >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3, mt = lane >> 3;
    const int h = g * 4 + warp;
    __shared__ __align__(16) uint4 sQ[4][16 * TREE_MMA_C];
    __shared__ __align__(16) uint4 sK[16 * TREE_MMA_C];
    __shared__ __align__(16) uint4 sV[16 * TREE_MMA_C];
    __shared__ int s_p[16];      // row logical position (-1 inactive)
    __shared__ int s_lo[16];     // row window low bound
    __shared__ int s_ub[16];     // row block-region upper bound p - TREE_MMA_TAIL
    __shared__ int s_tlo[16];    // row tail low bound max(lo, p - (TREE_MMA_TAIL - 1))
    __shared__ int s_kvalid[16];
    __shared__ int s_min_b;      // lowest absolute block with any row key
    __shared__ int s_max_b;      // highest absolute block with any row key
    __shared__ int s_tail_lo;    // lowest tail key of any row
    __shared__ int s_tail_hi;    // highest tail key (= max position)
    __shared__ int s_uniform_slot;
    const bool tree_mode = (tree_k != nullptr && path_table != nullptr);
    int eff_ctx = ctx_len < 0 ? pos[0] : ctx_len;
    if (eff_ctx < 0) eff_ctx = 0;

    if (t == 0) {
        int mnb = 0x7fffffff, mxb = -1, tlo = 0x7fffffff, thi = -1, mp = -1;
        bool same = (slots != nullptr && rows > 0);
        int s0 = same ? slots[0] : -1;
        if (same && (s0 < 0 || s0 >= n_slots)) same = false;
        for (int i = 0; i < 16; ++i) {
            const int r = r0 + i;
            const int p = (r < rows) ? pos[r] : -1;
            s_p[i] = p;
            const int lo = (p >= 0 && window > 0) ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
            s_lo[i] = lo;
            const int ub = p - TREE_MMA_TAIL;
            s_ub[i] = ub;
            const int tl = (p - (TREE_MMA_TAIL - 1)) > lo ? (p - (TREE_MMA_TAIL - 1)) : lo;
            s_tlo[i] = (p >= 0) ? tl : 0;
            if (p >= 0) {
                if (ub >= lo) {
                    const int b0 = lo >> 4, b1 = ub >> 4;
                    if (b0 < mnb) mnb = b0;
                    if (b1 > mxb) mxb = b1;
                }
                if (s_tlo[i] < tlo) tlo = s_tlo[i];
                if (p > thi) thi = p;
                if (p > mp) mp = p;
                if (same && r < rows && slots[r] != s0) same = false;
            }
        }
        s_min_b = mnb;
        s_max_b = mxb;
        s_tail_lo = tlo;
        s_tail_hi = thi;
        s_uniform_slot = same ? s0 : -1;
    }
    __syncthreads();

    const int min_b = s_min_b, max_b = s_max_b, max_p = s_tail_hi, tail_lo = s_tail_lo, tail_hi = s_tail_hi;
    const int uniform_slot = s_uniform_slot;
    const int rowA = group, rowB = group + 8;
    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i][0] = 0.f;
        acc[i][1] = 0.f;
        acc[i][2] = 0.f;
        acc[i][3] = 0.f;
    }

    // Whether this split owns any key of any row (an empty split skips the Q load and writes an empty partial).
    bool has_work = false;
    if (max_p >= 0) {
        if (min_b <= max_b) {
            const int bf = min_b + ((w - (min_b % SPLITS) + SPLITS) % SPLITS);
            if (bf <= max_b) has_work = true;
        }
        if (tail_lo <= tail_hi) {
            const int jf = tail_lo + ((w - (tail_lo % SPLITS) + SPLITS) % SPLITS);
            if (jf <= tail_hi) has_work = true;
        }
    }

    if (has_work) {
        // Q of this warp's head: one 16-row x 128-dim bf16 tile into swizzled shared memory (loaded once).
        for (int pass = 0; pass < 8; ++pass) {
            const int rr = (lane >> 4) + pass * 2;
            const int cc = lane & 15;
            const int gr = r0 + rr;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gr < rows && pos[gr] >= 0)
                v = *reinterpret_cast<const uint4*>(q + ((size_t)gr * heads + h) * head_dim + cc * 8);
            sQ[warp][mma_chunk(rr, cc)] = v;
        }

        // Absolute 16-key blocks j <= p - TREE_MMA_TAIL; block b owned by split b % TREE_MMA_SPLITS.
        if (min_b <= max_b) {
            int b = min_b + ((w - (min_b % SPLITS) + SPLITS) % SPLITS);
            for (; b <= max_b; b += SPLITS) {
                const int blk0 = b * TREE_MMA_BLOCK;
                int max_need = -1;
                bool any = false;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int r = r0 + i;
                    if (r < rows && s_p[i] >= 0 && s_lo[i] <= blk0 + TREE_MMA_BLOCK - 1 && s_ub[i] >= blk0) {
                        const int hi = s_ub[i] < blk0 + TREE_MMA_BLOCK - 1 ? s_ub[i] : blk0 + TREE_MMA_BLOCK - 1;
                        if (hi > max_need) max_need = hi;
                        any = true;
                    }
                }
                if (!any) continue;
                const bool shared = uniform_slot >= 0 && (!tree_mode || max_need < eff_ctx);
                if (shared) {
                    const int cache_hi = tree_mode ? (eff_ctx - 1) : max_p;
                    tree_block_load_shared(sK, sV, s_kvalid, k_cache, v_cache, block_table, uniform_slot, g, kv_heads,
                                           max_pages, n_slots, ring, blk0, cache_hi, t);
                    __syncthreads();
                    const bool useA = r0 + rowA < rows && s_p[rowA] >= 0 && s_lo[rowA] <= blk0 + TREE_MMA_BLOCK - 1 &&
                                      s_ub[rowA] >= blk0;
                    const bool useB = r0 + rowB < rows && s_p[rowB] >= 0 && s_lo[rowB] <= blk0 + TREE_MMA_BLOCK - 1 &&
                                      s_ub[rowB] >= blk0;
                    const int rloA = useA ? s_lo[rowA] : 1, rpA = useA ? s_ub[rowA] : 0;
                    const int rloB = useB ? s_lo[rowB] : 1, rpB = useB ? s_ub[rowB] : 0;
                    tree_mma_tile(sQ[warp], sK, sV, s_kvalid, blk0, 0, rpA, rloA, rpB, rloB, rowA, rowB, lane, mt, tid,
                                  scale, mA, lA, mB, lB, acc);
                    __syncthreads();
                } else {
                    // Fast shared-chain path for deep trees/copy chains (depth > 16): if all active rows in this
                    // 16-row tile share the exact same ancestor nodes across blk0..blk0+15 (e.g. a linear AnchorCopy
                    // chain), load sK/sV ONCE from the deepest active row and execute a single MMA tile instead of 16!
                    int deep_i = -1;
                    bool same_tree_blk = (uniform_slot >= 0 && tree_mode && path_table != nullptr);
                    if (same_tree_blk) {
                        int deep_ub = -1;
                        for (int i = 0; i < 16; ++i) {
                            const int r = r0 + i;
                            if (r < rows && s_p[i] >= 0 && s_lo[i] <= blk0 + TREE_MMA_BLOCK - 1 && s_ub[i] >= blk0) {
                                if (s_ub[i] > deep_ub) {
                                    deep_ub = s_ub[i];
                                    deep_i = i;
                                }
                            }
                        }
                        if (deep_i >= 0) {
                            const int* ref_path = path_table + (size_t)(r0 + deep_i) * PATH_STRIDE;
                            for (int i = 0; i < 16 && same_tree_blk; ++i) {
                                const int r = r0 + i;
                                if (i == deep_i || r >= rows || s_p[i] < 0 || s_lo[i] > blk0 + TREE_MMA_BLOCK - 1 ||
                                    s_ub[i] < blk0)
                                    continue;
                                const int* cur_path = path_table + (size_t)r * PATH_STRIDE;
                                const int j0 = blk0 > eff_ctx ? blk0 : eff_ctx;
                                const int j1 = s_ub[i] < blk0 + TREE_MMA_BLOCK - 1 ? s_ub[i] : blk0 + TREE_MMA_BLOCK - 1;
                                for (int j = j0; j <= j1; ++j) {
                                    const int d = j - eff_ctx;
                                    if (d >= PATH_STRIDE || cur_path[d] != ref_path[d]) {
                                        same_tree_blk = false;
                                        break;
                                    }
                                }
                            }
                        } else {
                            same_tree_blk = false;
                        }
                    }
                    if (same_tree_blk && deep_i >= 0) {
                        int min_lo = blk0 + TREE_MMA_BLOCK - 1;
                        for (int i = 0; i < 16; ++i) {
                            const int r = r0 + i;
                            if (r < rows && s_p[i] >= 0 && s_lo[i] <= blk0 + TREE_MMA_BLOCK - 1 && s_ub[i] >= blk0) {
                                if (s_lo[i] < min_lo) min_lo = s_lo[i];
                            }
                        }
                        tree_block_load_row(sK, sV, s_kvalid, k_cache, v_cache, block_table, slots, tree_k, tree_v,
                                            path_table, r0 + deep_i, rows, g, kv_heads, max_pages, n_slots, ring, blk0,
                                            eff_ctx, s_p[deep_i], min_lo, tree_mode, t);
                        __syncthreads();
                        const bool useA = r0 + rowA < rows && s_p[rowA] >= 0 && s_lo[rowA] <= blk0 + TREE_MMA_BLOCK - 1 &&
                                          s_ub[rowA] >= blk0;
                        const bool useB = r0 + rowB < rows && s_p[rowB] >= 0 && s_lo[rowB] <= blk0 + TREE_MMA_BLOCK - 1 &&
                                          s_ub[rowB] >= blk0;
                        const int rloA = useA ? s_lo[rowA] : 1, rpA = useA ? s_ub[rowA] : 0;
                        const int rloB = useB ? s_lo[rowB] : 1, rpB = useB ? s_ub[rowB] : 0;
                        tree_mma_tile(sQ[warp], sK, sV, s_kvalid, blk0, 0, rpA, rloA, rpB, rloB, rowA, rowB, lane, mt,
                                      tid, scale, mA, lA, mB, lB, acc);
                        __syncthreads();
                    } else {
                        for (int i = 0; i < 16; ++i) {
                            const int r = r0 + i;
                            if (r >= rows || s_p[i] < 0 || s_lo[i] > blk0 + TREE_MMA_BLOCK - 1 || s_ub[i] < blk0) continue;
                            tree_block_load_row(sK, sV, s_kvalid, k_cache, v_cache, block_table, slots, tree_k, tree_v,
                                                path_table, r, rows, g, kv_heads, max_pages, n_slots, ring, blk0, eff_ctx,
                                                s_p[i], s_lo[i], tree_mode, t);
                            __syncthreads();
                            const bool useA = (rowA == i);
                            const bool useB = (rowB == i);
                            const int rloA = useA ? s_lo[rowA] : 1, rpA = useA ? s_ub[rowA] : 0;
                            const int rloB = useB ? s_lo[rowB] : 1, rpB = useB ? s_ub[rowB] : 0;
                            tree_mma_tile(sQ[warp], sK, sV, s_kvalid, blk0, 0, rpA, rloA, rpB, rloB, rowA, rowB, lane, mt,
                                          tid, scale, mA, lA, mB, lB, acc);
                            __syncthreads();
                        }
                    }
                }
            }
        }

        // Trailing TREE_MMA_TAIL logical keys, one key per online-softmax update; key j owned by split j % TREE_MMA_SPLITS.
        if (tail_lo <= tail_hi) {
            int j = tail_lo + ((w - (tail_lo % SPLITS) + SPLITS) % SPLITS);
            for (; j <= tail_hi; j += SPLITS) {
                tree_tail_load_diag(sK, sV, s_kvalid, k_cache, v_cache, block_table, slots, tree_k, tree_v,
                                    path_table, r0, rows, g, kv_heads, max_pages, n_slots, ring, j, eff_ctx, tree_mode,
                                    s_p, s_tlo, t);
                __syncthreads();
                const bool useA = r0 + rowA < rows && s_p[rowA] >= 0 && j >= s_tlo[rowA] && j <= s_p[rowA];
                const bool useB = r0 + rowB < rows && s_p[rowB] >= 0 && j >= s_tlo[rowB] && j <= s_p[rowB];
                const int rloA = useA ? s_tlo[rowA] : 1, rpA = useA ? s_p[rowA] : 0;
                const int rloB = useB ? s_tlo[rowB] : 1, rpB = useB ? s_p[rowB] : 0;
                tree_mma_tile(sQ[warp], sK, sV, s_kvalid, j, 2, rpA, rloA, rpB, rloB, rowA, rowB, lane, mt, tid, scale,
                              mA, lA, mB, lB, acc);
                __syncthreads();
            }
        }
    }

    const size_t stride = (size_t)(head_dim + 4);
    const int grA = r0 + rowA, grB = r0 + rowB;
    float* pA = (grA < rows) ? ws + (((size_t)grA * heads + h) * SPLITS + w) * stride : nullptr;
    float* pB = (grB < rows) ? ws + (((size_t)grB * heads + h) * SPLITS + w) * stride : nullptr;
    if (tid == 0) {
        if (pA != nullptr) {
            pA[0] = mA;
            pA[1] = lA;
        }
        if (pB != nullptr) {
            pB[0] = mB;
            pB[1] = lB;
        }
    }
    // acc starts at float index 4 so the merge kernel reads it with 16-byte aligned float4 loads (the 132-float stride
    // is a multiple of 16 bytes).
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d0 = 8 * i + 2 * tid;
        if (pA != nullptr) {
            pA[4 + d0] = acc[i][0];
            pA[4 + d0 + 1] = acc[i][1];
        }
        if (pB != nullptr) {
            pB[4 + d0] = acc[i][2];
            pB[4 + d0 + 1] = acc[i][3];
        }
    }
}

// Deterministic split-order reduction of gb_lfm3_gqa_attn_tree_mma: one warp per (row, head), lane l owns the four
// contiguous output dims 4l..4l+3 of head_dim 128, so a warp merges all splits 0..splits-1 in fixed order, skipping
// empty splits (`l <= 0`), reading each partial's acc with a single 16-byte float4 load and writing four bf16 with one
// 8-byte uint2 store. No shared memory and no __syncthreads(). The merge arithmetic per dim is identical to
// merge_partial in order 0..splits-1 (M and L are updated once per split, not once per dim), so the bits equal the
// scalar merge path exactly; bf16(A / L) (zeros when no split had a key).
__global__ void __launch_bounds__(TREE_MERGE_WARPS * 32) gqa_attn_tree_merge_k(const float* __restrict__ ws, u16* __restrict__ out,
                                                                             int head_dim, int splits, int total) {
    const int wid = (int)blockIdx.x * TREE_MERGE_WARPS + (int)(threadIdx.x >> 5);
    if (wid >= total) return;
    const int lane = (int)threadIdx.x & 31;
    const size_t stride = (size_t)(head_dim + 4);
    const float* base = ws + (size_t)wid * splits * stride;
    if (head_dim == 128) {
        const int d = 4 * lane;
        float M = -INFINITY, L = 0.f;
        float A0 = 0.f, A1 = 0.f, A2 = 0.f, A3 = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float* sp = base + (size_t)s * stride;
            const float lw = sp[1];
            if (!(lw > 0.f)) continue;
            const float mw = sp[0];
            const float4 aw = *reinterpret_cast<const float4*>(sp + 4 + d);
            const float mn = fmaxf(M, mw);
            const float c = expf(M - mn);
            const float cw = expf(mw - mn);
            A0 = A0 * c + aw.x * cw;
            A1 = A1 * c + aw.y * cw;
            A2 = A2 * c + aw.z * cw;
            A3 = A3 * c + aw.w * cw;
            L = L * c + lw * cw;
            M = mn;
        }
        uint2 v = make_uint2(0u, 0u);
        if (L > 0.f) {
            v = make_uint2(pack_bf16x2(f2bf(A0 / L), f2bf(A1 / L)), pack_bf16x2(f2bf(A2 / L), f2bf(A3 / L)));
        }
        *reinterpret_cast<uint2*>(out + (size_t)wid * head_dim + d) = v;
    } else {
        for (int d = lane; d < head_dim; d += 32) {
            float M = -INFINITY, L = 0.f, A = 0.f;
            for (int s = 0; s < splits; ++s) {
                const float* sp = base + (size_t)s * stride;
                merge_partial(M, L, A, sp[0], sp[1], sp[4 + d]);
            }
            out[(size_t)wid * head_dim + d] = L > 0.f ? f2bf(A / L) : (u16)0;
        }
    }
}

// Copy the winning path's K/V rows into the committed cache: k_rows / v_rows are the row-indexed [rows, kv_heads,
// head_dim] vectors of gb_lfm3_qk_rope_kv_write; for j in 0 .. keep - 1 row path[j] is written at logical position
// base_pos + j for slot `slot` (paged when ring = 0, the 512-token ring when ring = 1).
// Each thread owns one group of NV contiguous head_dim elements (8 with uint4, 4 with uint2, 1 scalar; the kernel falls
// back to narrower / scalar accesses if a pointer is not aligned), so a 128-dim head vector is 16 coalesced threads.
__host__ __device__ inline int kv_commit_width(int head_dim) {
    return (head_dim & 7) == 0 ? 8 : ((head_dim & 3) == 0 ? 4 : 1);
}

template <int NV>
__device__ __forceinline__ void kv_commit_nv(const u16* __restrict__ k_rows, const u16* __restrict__ v_rows,
                                             u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                                             const int* __restrict__ path, int base_pos, int slot,
                                             const int* __restrict__ block_table, int kv_heads, int head_dim,
                                             int max_pages, int n_slots, int ring, int j, int g, int d0) {
    if (ring) {
        if (slot < 0 || slot >= n_slots) return;
    }
    const long long tok = kv_tok(block_table, slot, base_pos + j, max_pages, n_slots, ring ? 1 : 0, 0);
    if (tok < 0) return;
    const int node = path[j];
    const size_t src = ((size_t)node * kv_heads + g) * head_dim + d0;
    const size_t dst = ((size_t)tok * kv_heads + g) * head_dim + d0;
    const bool a16 = aligned_to(k_rows + src, 16) && aligned_to(v_rows + src, 16) &&
                     (k_cache == nullptr || aligned_to(k_cache + dst, 16)) &&
                     (v_cache == nullptr || aligned_to(v_cache + dst, 16));
    const bool a8 = aligned_to(k_rows + src, 8) && aligned_to(v_rows + src, 8) &&
                    (k_cache == nullptr || aligned_to(k_cache + dst, 8)) &&
                    (v_cache == nullptr || aligned_to(v_cache + dst, 8));
    if (NV == 8 && a16) {
        if (k_cache != nullptr)
            *reinterpret_cast<uint4*>(k_cache + dst) = *reinterpret_cast<const uint4*>(k_rows + src);
        if (v_cache != nullptr)
            *reinterpret_cast<uint4*>(v_cache + dst) = *reinterpret_cast<const uint4*>(v_rows + src);
    } else if ((NV & 3) == 0 && a8) {
#pragma unroll
        for (int o = 0; o < NV; o += 4) {
            if (k_cache != nullptr)
                *reinterpret_cast<uint2*>(k_cache + dst + o) = *reinterpret_cast<const uint2*>(k_rows + src + o);
            if (v_cache != nullptr)
                *reinterpret_cast<uint2*>(v_cache + dst + o) = *reinterpret_cast<const uint2*>(v_rows + src + o);
        }
    } else {
#pragma unroll
        for (int o = 0; o < NV; ++o) {
            if (k_cache != nullptr) k_cache[dst + o] = k_rows[src + o];
            if (v_cache != nullptr) v_cache[dst + o] = v_rows[src + o];
        }
    }
}

__device__ __forceinline__ void kv_commit_path_body(const u16* __restrict__ k_rows, const u16* __restrict__ v_rows,
                                                    const int* __restrict__ path, int keep, int base_pos, int slot,
                                                    const int* __restrict__ block_table, u16* __restrict__ k_cache,
                                                    u16* __restrict__ v_cache, int kv_heads, int head_dim, int max_pages,
                                                    int n_slots, int ring) {
    const int nv = kv_commit_width(head_dim);
    const int ng = head_dim / nv;
    const long long per_row = (long long)kv_heads * ng;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)keep * per_row) return;
    const int j = (int)(i / per_row);
    const int rem = (int)(i - (long long)j * per_row);
    const int g = rem / ng, d0 = (rem - g * ng) * nv;
    if (nv == 8) {
        kv_commit_nv<8>(k_rows, v_rows, k_cache, v_cache, path, base_pos, slot, block_table, kv_heads, head_dim, max_pages,
                        n_slots, ring, j, g, d0);
    } else if (nv == 4) {
        kv_commit_nv<4>(k_rows, v_rows, k_cache, v_cache, path, base_pos, slot, block_table, kv_heads, head_dim, max_pages,
                        n_slots, ring, j, g, d0);
    } else {
        kv_commit_nv<1>(k_rows, v_rows, k_cache, v_cache, path, base_pos, slot, block_table, kv_heads, head_dim, max_pages,
                        n_slots, ring, j, g, d0);
    }
}

__global__ void __launch_bounds__(KV_COMMIT_NT) kv_commit_path_k(const u16* __restrict__ k_rows, const u16* __restrict__ v_rows,
                                                                const int* __restrict__ path, int keep, int base_pos, int slot,
                                                                const int* __restrict__ block_table, u16* __restrict__ k_cache,
                                                                u16* __restrict__ v_cache, int kv_heads, int head_dim,
                                                                int max_pages, int n_slots, int ring) {
    kv_commit_path_body(k_rows, v_rows, path, keep, base_pos, slot, block_table, k_cache, v_cache, kv_heads, head_dim,
                        max_pages, n_slots, ring);
}

// All attention layers in ONE launch: the pointer tables are device arrays of n_layers u64 pointers, is_ring is i32
// [n_layers] (0 = paged full cache via block_table, 1 = 512-token sliding ring); blockIdx.y picks the layer.
__global__ void __launch_bounds__(KV_COMMIT_NT) kv_commit_path_all_k(
    const uint64_t* __restrict__ k_row_ptrs, const uint64_t* __restrict__ v_row_ptrs,
    const uint64_t* __restrict__ k_cache_ptrs, const uint64_t* __restrict__ v_cache_ptrs,
    const int* __restrict__ is_ring, int n_layers, const int* __restrict__ path, int keep, int base_pos, int slot,
    const int* __restrict__ block_table, int kv_heads, int head_dim, int max_pages, int n_slots) {
    const int li = (int)blockIdx.y;
    if (li >= n_layers) return;
    const u16* k_rows = (const u16*)(uintptr_t)k_row_ptrs[li];
    const u16* v_rows = (const u16*)(uintptr_t)v_row_ptrs[li];
    u16* k_cache = (u16*)(uintptr_t)k_cache_ptrs[li];
    u16* v_cache = (u16*)(uintptr_t)v_cache_ptrs[li];
    kv_commit_path_body(k_rows, v_rows, path, keep, base_pos, slot, block_table, k_cache, v_cache, kv_heads, head_dim,
                        max_pages, n_slots, is_ring[li]);
}

// ---------------------------------------------------------------------------------------- greedy argmax (top-1)

// Ordered top-1 key of one bf16 logit (bits `u`) and column id: glue.cu's topk make_key
//   key = (ordered16(bf16) << 32) | ~id
// (NaN -> -inf, -0 -> +0), so "larger key is better" is glue::topk's strict total order: value DESC, then lower id.
__device__ __forceinline__ unsigned long long argmax_key(u16 u, u32 id) {
    if ((u & 0x7FFFu) > 0x7F80u) u = 0xFF80u;  // NaN -> -inf
    else if ((u & 0x7FFFu) == 0u) u = 0u;      // -0 -> +0
    const u32 t = (u & 0x8000u) ? (~(u32)u & 0xFFFFu) : ((u32)u | 0x8000u);
    return ((unsigned long long)t << 32) | (unsigned long long)(~id);
}

// Inverse of argmax_key's value half: id and the canonical fp32 value (NaN -> -inf, -0 -> +0), as topk_stage2_k decodes.
__device__ __forceinline__ void argmax_decode(unsigned long long key, int& id, float& val) {
    if (key == 0) {
        id = -1;
        val = -INFINITY;
        return;
    }
    const u32 t = (u32)(key >> 32);
    const u32 ub = (t & 0x8000u) ? (t & 0x7FFFu) : (~t & 0xFFFFu);
    id = (int)~(u32)key;
    val = __uint_as_float(ub << 16);
}

__device__ __forceinline__ unsigned long long shfl_xor_u64(unsigned long long v, int m) {
    const u32 lo = (u32)v, hi = (u32)(v >> 32);
    const u32 rlo = __shfl_xor_sync(0xffffffffu, lo, m);
    const u32 rhi = __shfl_xor_sync(0xffffffffu, hi, m);
    return ((unsigned long long)rhi << 32) | (unsigned long long)rlo;
}

// Greedy argmax of one bf16 logits row: per row the maximum value and, on ties, the lowest token id — the exact
// top-1 of glue::topk (same u64 key: NaN -> -inf, -0 -> +0, id ASC on equal values). One CTA of ARGMAX_NT threads
// per row: each thread takes the max key of its uint4 (8 bf16) blocks, then an xor-butterfly warp max and a 16-warp
// shared-memory max; no workspace, one launch, row invariant (a row's bits do not depend on the row count).
constexpr int ARGMAX_NT = 512;
constexpr int ARGMAX_SPLITS = 4;     // split-K CTAs per row in the two-stage argmax (4 x rows CTAs: 96 at 24 rows on 48 SMs)
constexpr int ARGMAX_PART_NT = 256;  // threads per (row, split) CTA of argmax_bf16_part_k

__global__ void __launch_bounds__(ARGMAX_NT) argmax_bf16_k(const u16* __restrict__ logits, int* __restrict__ out_ids,
                                                           float* __restrict__ out_vals, int vocab) {
    __shared__ unsigned long long skey[ARGMAX_NT / 32];
    const int row = (int)blockIdx.x;
    const u16* rowp = logits + (size_t)row * vocab;
    unsigned long long best = 0;
    if (((vocab & 7) == 0) && aligned_to(rowp, 16)) {
        const int nb = vocab >> 3;
        for (int b = (int)threadIdx.x; b < nb; b += ARGMAX_NT) {
            const uint4 raw = *reinterpret_cast<const uint4*>(rowp + 8 * b);
            const u32 base = (u32)(8 * b);
            const u16 e[8] = {
                (u16)(raw.x & 0xFFFFu),
                (u16)(raw.x >> 16),
                (u16)(raw.y & 0xFFFFu),
                (u16)(raw.y >> 16),
                (u16)(raw.z & 0xFFFFu),
                (u16)(raw.z >> 16),
                (u16)(raw.w & 0xFFFFu),
                (u16)(raw.w >> 16),
            };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned long long key = argmax_key(e[k], base + (u32)k);
                if (key > best) best = key;
            }
        }
    } else {
        for (int i = (int)threadIdx.x; i < vocab; i += ARGMAX_NT) {
            const unsigned long long key = argmax_key(rowp[i], (u32)i);
            if (key > best) best = key;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const unsigned long long o = shfl_xor_u64(best, m);
        if (o > best) best = o;
    }
    const int lane = (int)threadIdx.x & 31, wid = (int)threadIdx.x >> 5;
    if (lane == 0) skey[wid] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long top = skey[0];
#pragma unroll
        for (int w = 1; w < ARGMAX_NT / 32; ++w) {
            if (skey[w] > top) top = skey[w];
        }
        int id = -1;
        float v = -INFINITY;
        argmax_decode(top, id, v);
        out_ids[row] = id;
        out_vals[row] = v;
    }
}

// Two-stage argmax: split each row's vocab across ARGMAX_SPLITS CTAs (grid = (ARGMAX_SPLITS, rows), 4 x rows CTAs so a
// 24-row logits tensor fills 2 exact waves of a 48-SM part instead of 24 CTAs) writing one u64 ordered key per
// (row, split) to `part` (rows * ARGMAX_SPLITS bytes of 8); argmax_bf16_reduce_k then maxes the 4 keys per row and
// decodes identically to argmax_bf16_k. Because argmax_key packs the token id into the low 32 bits (lower id wins
// ties) and integer max is associative and commutative, splitting the id range changes no bit of the result.
__global__ void __launch_bounds__(ARGMAX_PART_NT) argmax_bf16_part_k(const u16* __restrict__ logits,
                                                                     unsigned long long* __restrict__ part, int vocab) {
    __shared__ unsigned long long skey[ARGMAX_PART_NT / 32];
    const int s = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const u16* rowp = logits + (size_t)row * vocab;
    unsigned long long best = 0;
    if (((vocab & 7) == 0) && aligned_to(rowp, 16)) {
        const int nb = vocab >> 3;
        const int b0 = (int)(((long long)nb * s) / ARGMAX_SPLITS);
        const int b1 = (int)(((long long)nb * (s + 1)) / ARGMAX_SPLITS);
        for (int b = b0 + (int)threadIdx.x; b < b1; b += ARGMAX_PART_NT) {
            const uint4 raw = *reinterpret_cast<const uint4*>(rowp + 8 * b);
            const u32 base = (u32)(8 * b);
            const u16 e[8] = {
                (u16)(raw.x & 0xFFFFu),
                (u16)(raw.x >> 16),
                (u16)(raw.y & 0xFFFFu),
                (u16)(raw.y >> 16),
                (u16)(raw.z & 0xFFFFu),
                (u16)(raw.z >> 16),
                (u16)(raw.w & 0xFFFFu),
                (u16)(raw.w >> 16),
            };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned long long key = argmax_key(e[k], base + (u32)k);
                if (key > best) best = key;
            }
        }
    } else {
        const int i0 = (int)(((long long)vocab * s) / ARGMAX_SPLITS);
        const int i1 = (int)(((long long)vocab * (s + 1)) / ARGMAX_SPLITS);
        for (int i = i0 + (int)threadIdx.x; i < i1; i += ARGMAX_PART_NT) {
            const unsigned long long key = argmax_key(rowp[i], (u32)i);
            if (key > best) best = key;
        }
    }
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const unsigned long long o = shfl_xor_u64(best, m);
        if (o > best) best = o;
    }
    const int lane = (int)threadIdx.x & 31, wid = (int)threadIdx.x >> 5;
    if (lane == 0) skey[wid] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long top = skey[0];
#pragma unroll
        for (int w = 1; w < ARGMAX_PART_NT / 32; ++w) {
            if (skey[w] > top) top = skey[w];
        }
        part[(size_t)row * ARGMAX_SPLITS + s] = top;
    }
}

__global__ void argmax_bf16_reduce_k(const unsigned long long* __restrict__ part, int* __restrict__ out_ids,
                                     float* __restrict__ out_vals, int splits) {
    const int row = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    unsigned long long top = 0;
    for (int s = 0; s < splits; ++s) {
        const unsigned long long k = part[(size_t)row * splits + s];
        if (k > top) top = k;
    }
    int id = -1;
    float v = -INFINITY;
    argmax_decode(top, id, v);
    out_ids[row] = id;
    out_vals[row] = v;
}

// --------------------------------------------------------------------------------------- attention output head gate

// g[r, h] = sigmoid(dot(h_in[r], gate_proj[h])) with the dot in fp32 (lane partials: lane l owns the 8-element blocks
// b = l, l + 32, ... with one uint4 load of h_in and one of gate_proj per block, elements in increasing order; then a
// warp butterfly), sigmoid in fp32 rounded to bf16 (the reference's bf16 gate tensor); attn_out[r, h, 0..head_dim) is
// scaled in place: bf16(bf16(attn_out) * g). One warp per (row, head); h_in bf16 [rows, hidden], gate_proj bf16
// [heads, hidden], attn_out bf16 [rows, heads, head_dim] (head_dim a multiple of 32).
__global__ void __launch_bounds__(WARP_NT) attn_head_gate_k(const u16* __restrict__ h_in, const u16* __restrict__ gate_proj,
                                                            u16* __restrict__ attn_out, int rows, int heads, int hidden,
                                                            int head_dim) {
    const int wid = blockIdx.x * HEADS_PER_CTA + (threadIdx.x >> 5);
    if (wid >= rows * heads) return;  // warp-uniform
    const int row = wid / heads, h = wid - row * heads;
    const int lane = threadIdx.x & 31;
    const u16* hr = h_in + (size_t)row * hidden;
    const u16* gr = gate_proj + (size_t)h * hidden;
    float acc = 0.f;
    if (((hidden & 7) == 0) && aligned_to(hr, 16) && aligned_to(gr, 16)) {
        const int nb = hidden >> 3;
        for (int b = lane; b < nb; b += 32) {
            float f[8], gv[8];
            load_bf16x8(hr + 8 * b, f);
            load_bf16x8(gr + 8 * b, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = acc + f[k] * gv[k];
        }
    } else {
        for (int d = lane; d < hidden; d += 32) acc = acc + bf2f(hr[d]) * bf2f(gr[d]);
    }
    acc = warp_sum(acc);
    const float g = rbf(sigmoid_f(acc));
    u16* o = attn_out + (size_t)wid * head_dim;
    if (head_dim == 128 && aligned_to(o, 8)) {
        float v[4];
        load_nv<4>(o + lane * 4, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = v[i] * g;
        store_nv<4>(o + lane * 4, v);
    } else {
        const int dpl = head_dim / 32;
        for (int i = 0; i < dpl; ++i) {
            const int d = lane * dpl + i;
            if (d < head_dim) o[d] = f2bf(bf2f(o[d]) * g);
        }
    }
}

// --------------------------------------------------------------------------------------------------- vision tower

// Gated 3x3 depthwise spatial conv over the 2x2 merge grid. bcx bf16 [rows, 3 * channels] ([B, C, x] of the layer's
// in_proj); weight bf16 [channels, 3, 3] (Conv2d weight [C, 1, 3, 3]); y bf16 [rows, channels].
// Frame f owns rows frame_off[f] .. frame_off[f + 1) - 1, a (frame_h[f], frame_w[f]) raster in merge-block order: merge
// cell (i, j), sub-cell (a, b) is row ((i * (W / 2) + j) * 4 + a * 2 + b) (modeling_lfm3_vl.py Lfm3VlVisionConv2d: view
// (H/2, W/2, 2, 2, C) -> permute to raster (H, W) -> conv -> permute back). One thread per (row, channel): the 9 taps are
// summed in (kh, kw) order, u = bf16(B * x) of the neighbor row, out-of-grid taps are zero padding, the conv sum is rounded
// to bf16 and gated y = bf16(C * bf16(conv)).
__global__ void __launch_bounds__(NORM_NT) vision_conv2d_k(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                           u16* __restrict__ y, const int* __restrict__ frame_off,
                                                           const int* __restrict__ frame_h, const int* __restrict__ frame_w,
                                                           int channels) {
    const int f = blockIdx.y;
    const int off = frame_off[f];
    const int len = frame_off[f + 1] - off;
    const int H = frame_h[f], W = frame_w[f];
    const int W2 = W / 2;
    const long long total = (long long)len * channels;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int tl = (int)(i / channels), c = (int)(i % channels);
    const int blk = tl / 4;
    const int a = (tl % 4) / 2, b = tl % 2;
    const int gi = blk / W2, gj = blk % W2;
    const int h = 2 * gi + a, ww = 2 * gj + b;
    float acc = 0.f;
    for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
            const int nh = h + kh - 1, nw = ww + kw - 1;
            float u = 0.f;
            if (nh >= 0 && nh < H && nw >= 0 && nw < W) {
                const int i2 = nh / 2, a2 = nh % 2, j2 = nw / 2, b2 = nw % 2;
                const int t2 = (i2 * W2 + j2) * 4 + a2 * 2 + b2;
                u = conv7_u(bcx, off + t2, c, channels);
            }
            acc = acc + bf2f(w[c * 9 + kh * 3 + kw]) * u;
        }
    }
    const float conv = rbf(acc);
    y[(size_t)(off + tl) * channels + c] = f2bf(bf2f(bcx[((size_t)(off + tl) * 3 + 1) * channels + c]) * conv);
}

// Axial 2D RoPE + QK RMSNorm for the vision tower: 16 query / 8 KV heads of head_dim 64. RMSNorm over 64 with raw gamma
// (eps 1e-5, fp32 variance, one bf16 rounding at the end); the rotation is the whole 64 dims (split-half pairs d and
// d + 32): freq index p = d & 31, p < 16 is the h axis with inv_freq = 1 / theta^(2p / 32), p >= 16 the w axis with
// inv_freq = 1 / theta^(2 (p - 16) / 32); angle = pos_axis * inv_freq (modeling_lfm3_vl.py Lfm3VlVisionRotaryEmbedding,
// recomposition_frequencies doubles cat(freq_h, freq_w)). One warp per (row, head); pos_h / pos_w i32 [rows].
__global__ void __launch_bounds__(WARP_NT) vision_qk_axial_rope_k(const u16* __restrict__ q_in, const u16* __restrict__ k_in,
                                                                  const u16* __restrict__ q_gamma, const u16* __restrict__ k_gamma,
                                                                  u16* __restrict__ q_out, u16* __restrict__ k_out,
                                                                  const int* __restrict__ pos_h, const int* __restrict__ pos_w,
                                                                  int rows, int heads, int kv_heads, int head_dim,
                                                                  float eps, float theta) {
    const int wid = blockIdx.x * HEADS_PER_CTA + (threadIdx.x >> 5);
    const int nq = rows * heads, ntot = nq + rows * kv_heads;
    if (wid >= ntot) return;  // warp-uniform
    const int lane = threadIdx.x & 31;
    const int is_k = wid >= nq;
    const int local = is_k ? wid - nq : wid;
    const int nh = is_k ? kv_heads : heads;
    const int row = local / nh;
    const u16* src = (is_k ? k_in : q_in) + (size_t)local * head_dim;
    const u16* gamma = is_k ? k_gamma : q_gamma;
    u16* dst = (is_k ? k_out : q_out) + (size_t)local * head_dim;
    constexpr int DPL = 2;  // 64 / 32
    const int d0 = lane * DPL;
    const int half = head_dim / 2;  // 32
    float v[DPL];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        v[i] = bf2f(src[d0 + i]);
        ss = ss + v[i] * v[i];
    }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)head_dim + eps);
#pragma unroll
    for (int i = 0; i < DPL; ++i) v[i] = (v[i] * inv) * bf2f(gamma[d0 + i]);
    float partner[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 16);
    const float ph = (float)pos_h[row], pw = (float)pos_w[row];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        const int d = d0 + i;
        const int p = d & (half - 1);  // 0 .. 31: 0..15 h axis, 16..31 w axis
        const int af = p & 15;
        const float invf = 1.0f / powf(theta, (float)(2 * af) / (float)half);
        const float ang = (p < 16 ? ph : pw) * invf;
        const float cs = cosf(ang), sn = sinf(ang);
        const float r = (d < half) ? (v[i] * cs - partner[i] * sn) : (v[i] * cs + partner[i] * sn);
        dst[d] = f2bf(r);
    }
}

// Per-frame bidirectional GQA: 16 query / 8 KV heads of 64, scale 64^-0.5, no gate. q, k, v, out bf16 [rows, heads (or
// kv_heads), head_dim]; frame f owns rows frame_off[f] .. frame_off[f + 1) - 1 and every row of the frame attends every
// key of the frame. One CTA per (row, head), 8 warps splitting the frame's key range (same coalesced attn_cta as
// gqa_attn_k: at head_dim 64 a lane loads one u32 = 2 bf16, 128 B contiguous per key vector).
__global__ void __launch_bounds__(ATTN_NT) vision_bidir_attn_k(const u16* __restrict__ q, const u16* __restrict__ k,
                                                               const u16* __restrict__ v, const int* __restrict__ frame_off,
                                                               u16* __restrict__ out, int rows, int n_frames, int heads,
                                                               int kv_heads, int head_dim, float scale) {
    (void)rows;
    __shared__ float sh_m[ATTN_WARPS];
    __shared__ float sh_l[ATTN_WARPS];
    __shared__ float sh_acc[ATTN_WARPS][128];
    const int bid = (int)blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = bid / heads, h = bid - row * heads;
    const int g = h / (heads / kv_heads);
    int f = 0;
    while (f + 1 < n_frames && row >= frame_off[f + 1]) ++f;
    const int lo = frame_off[f], hi = frame_off[f + 1] - 1;
    FrameSrc src;
    src.k = k;
    src.v = v;
    src.kv_heads = kv_heads;
    src.hd = head_dim;
    src.g = g;
    const size_t obase = (size_t)bid * head_dim;
    if (head_dim == 128) {
        attn_cta<FrameSrc, 4>(src, lo, hi, scale, lane, warp, q + obase, out + obase, head_dim, sh_m, sh_l, sh_acc);
    } else {
        attn_cta<FrameSrc, 2>(src, lo, hi, scale, lane, warp, q + obase, out + obase, head_dim, sh_m, sh_l, sh_acc);
    }
}

// Tensor-core bidirectional vision attention for the LFM3-VL-2B geometry (head_dim == 64, heads == 2 * kv_heads:
// 16 query / 8 KV heads of 64). Grid = (ceil(rows / 32), kv_heads), 128 threads = 4 warps (2 query heads of the GQA-2
// group x 2 16-row query halves). A CTA owns a 32-row query tile and one KV head; Q lives in registers (4 mma A
// fragments = 16 u32 per warp), the 16 x 64 output accumulator is 32 fp32 registers, K/V share 16 KiB of swizzled
// shared memory (TILE_K = 64 keys loaded once per tile by all 128 threads with 4 coalesced uint4 passes, reused by
// both query heads and both query halves = 64 query vectors per KV load). Keys are walked in 64-key tiles aligned to
// each frame's start (`frame_off[f]`, so frame f's arithmetic depends only on frame f's key list: frame isolation is
// bit-exact), rows of the CTA spanning several frames are masked to their own frame per row, and the online softmax
// is `vision_mma_tile64`: exponential in base 2 on `scale * log2(e)` (hardware SFU), 32-key blocks (two 16-key mma
// tiles per update), bf16-rounded P and the same 4-lane row-sum order as prefill_mma_tile64. Full-tile fast path
// skips all masking (a 768-row VL image is 12 full tiles for 6 layers -> ~0.25-0.9 ms instead of 12.5 ms).
__device__ __forceinline__ int vis_chunk(int r, int c) { return r * VIS_C + (c ^ (r & 7)); }

__device__ __forceinline__ void vision_mma_tile64(const uint32_t (&aq)[4][4], const uint4* __restrict__ sK,
                                                  const uint4* __restrict__ sV, const int* __restrict__ s_kvalid,
                                                  int k0, int k_end, bool tile_valid, int rloA, int rhiA, int rloB,
                                                  int rhiB, int lane, int mt, int tid, float scale2, float& mA,
                                                  float& lA, float& mB, float& lB, float (&acc)[8][4]) {
    for (int sb = 0; sb < 2; ++sb) {
        const int j0 = k0 + sb * 32;
        if (j0 >= k_end) break;
        const uint4* sK0 = sK + sb * 256;
        const uint4* sK1 = sK0 + 128;
        const uint4* sV0 = sV + sb * 256;
        const uint4* sV1 = sV0 + 128;
        const int* sk = s_kvalid + sb * 32;
        float s00[4] = {0.f, 0.f, 0.f, 0.f};
        float s01[4] = {0.f, 0.f, 0.f, 0.f};
        float s10[4] = {0.f, 0.f, 0.f, 0.f};
        float s11[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b[4];
            ldmatrix4(b, &sK0[vis_chunk(8 * (mt >> 1) + (lane & 7), 2 * kk + (mt & 1))]);
            mma_m16n8k16(s00, aq[kk], b[0], b[1]);
            mma_m16n8k16(s01, aq[kk], b[2], b[3]);
            ldmatrix4(b, &sK1[vis_chunk(8 * (mt >> 1) + (lane & 7), 2 * kk + (mt & 1))]);
            mma_m16n8k16(s10, aq[kk], b[0], b[1]);
            mma_m16n8k16(s11, aq[kk], b[2], b[3]);
        }
        const int c0 = 2 * tid, c1 = c0 + 1, c2 = 8 + c0, c3 = c2 + 1;
        const int cols[8] = {c0, c1, c2, c3, 16 + c0, 16 + c1, 16 + c2, 16 + c3};
        bool vA[8], vB[8];
        {
            const bool fullA = tile_valid && rloA <= j0 && j0 + 31 < rhiA;
            if (fullA) {
#pragma unroll
                for (int q = 0; q < 8; ++q) vA[q] = true;
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int c = cols[q], key = j0 + c;
                    vA[q] = (tile_valid || sk[c] != 0) && key >= rloA && key < rhiA;
                }
            }
            const bool fullB = tile_valid && rloB <= j0 && j0 + 31 < rhiB;
            if (fullB) {
#pragma unroll
                for (int q = 0; q < 8; ++q) vB[q] = true;
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int c = cols[q], key = j0 + c;
                    vB[q] = (tile_valid || sk[c] != 0) && key >= rloB && key < rhiB;
                }
            }
        }
        float sA[8], sB[8];
        sA[0] = vA[0] ? s00[0] * scale2 : -INFINITY;
        sA[1] = vA[1] ? s00[1] * scale2 : -INFINITY;
        sA[2] = vA[2] ? s01[0] * scale2 : -INFINITY;
        sA[3] = vA[3] ? s01[1] * scale2 : -INFINITY;
        sA[4] = vA[4] ? s10[0] * scale2 : -INFINITY;
        sA[5] = vA[5] ? s10[1] * scale2 : -INFINITY;
        sA[6] = vA[6] ? s11[0] * scale2 : -INFINITY;
        sA[7] = vA[7] ? s11[1] * scale2 : -INFINITY;
        sB[0] = vB[0] ? s00[2] * scale2 : -INFINITY;
        sB[1] = vB[1] ? s00[3] * scale2 : -INFINITY;
        sB[2] = vB[2] ? s01[2] * scale2 : -INFINITY;
        sB[3] = vB[3] ? s01[3] * scale2 : -INFINITY;
        sB[4] = vB[4] ? s10[2] * scale2 : -INFINITY;
        sB[5] = vB[5] ? s10[3] * scale2 : -INFINITY;
        sB[6] = vB[6] ? s11[2] * scale2 : -INFINITY;
        sB[7] = vB[7] ? s11[3] * scale2 : -INFINITY;
        float tmA = fmaxf(fmaxf(fmaxf(sA[0], sA[1]), fmaxf(sA[2], sA[3])),
                          fmaxf(fmaxf(sA[4], sA[5]), fmaxf(sA[6], sA[7])));
        float tmB = fmaxf(fmaxf(fmaxf(sB[0], sB[1]), fmaxf(sB[2], sB[3])),
                          fmaxf(fmaxf(sB[4], sB[5]), fmaxf(sB[6], sB[7])));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
        const bool actA = tmA != -INFINITY, actB = tmB != -INFINITY;
        const float nA = actA ? fmaxf(mA, tmA) : mA;
        const float nB = actB ? fmaxf(mB, tmB) : mB;
        const float aA = actA ? (mA == -INFINITY ? 0.f : exp2f(mA - nA)) : 1.f;
        const float aB = actB ? (mB == -INFINITY ? 0.f : exp2f(mB - nB)) : 1.f;
        u16 uA[8], uB[8];
        float rA[8], rB[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uA[q] = vA[q] ? f2bf(exp2f(sA[q] - nA)) : (u16)0;
            uB[q] = vB[q] ? f2bf(exp2f(sB[q] - nB)) : (u16)0;
            rA[q] = bf2f(uA[q]);
            rB[q] = bf2f(uB[q]);
        }
        float qlA = ((rA[0] + rA[1]) + (rA[2] + rA[3])) + ((rA[4] + rA[5]) + (rA[6] + rA[7]));
        float qlB = ((rB[0] + rB[1]) + (rB[2] + rB[3])) + ((rB[4] + rB[5]) + (rB[6] + rB[7]));
        qlA = qlA + __shfl_xor_sync(0xffffffffu, qlA, 1);
        qlA = qlA + __shfl_xor_sync(0xffffffffu, qlA, 2);
        qlB = qlB + __shfl_xor_sync(0xffffffffu, qlB, 1);
        qlB = qlB + __shfl_xor_sync(0xffffffffu, qlB, 2);
        lA = lA * aA + qlA;
        lB = lB * aB + qlB;
        if (aA != 1.f) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] *= aA;
                acc[i][1] *= aA;
            }
        }
        if (aB != 1.f) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][2] *= aB;
                acc[i][3] *= aB;
            }
        }
        uint32_t pa[4];
        pa[0] = pack_bf16x2(uA[0], uA[1]);
        pa[1] = pack_bf16x2(uB[0], uB[1]);
        pa[2] = pack_bf16x2(uA[2], uA[3]);
        pa[3] = pack_bf16x2(uB[2], uB[3]);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, &sV0[vis_chunk(8 * (mt & 1) + (lane & 7), i + (mt >> 1))]);
            mma_m16n8k16(acc[i], pa, b[0], b[1]);
            mma_m16n8k16(acc[i + 1], pa, b[2], b[3]);
        }
        pa[0] = pack_bf16x2(uA[4], uA[5]);
        pa[1] = pack_bf16x2(uB[4], uB[5]);
        pa[2] = pack_bf16x2(uA[6], uA[7]);
        pa[3] = pack_bf16x2(uB[6], uB[7]);
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint32_t b[4];
            ldmatrix4t(b, &sV1[vis_chunk(8 * (mt & 1) + (lane & 7), i + (mt >> 1))]);
            mma_m16n8k16(acc[i], pa, b[0], b[1]);
            mma_m16n8k16(acc[i + 1], pa, b[2], b[3]);
        }
        mA = nA;
        mB = nB;
    }
}

__global__ void __launch_bounds__(VIS_NT, 4) vision_bidir_attn_mma_k(const u16* __restrict__ q, const u16* __restrict__ k,
                                                                    const u16* __restrict__ v,
                                                                    const int* __restrict__ frame_off,
                                                                    u16* __restrict__ out, int rows, int n_frames,
                                                                    int heads, int kv_heads, int head_dim, float scale) {
    const int r0 = (int)blockIdx.x * VIS_TILE_Q;
    const int g = (int)blockIdx.y;
    if (r0 >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3, mt = lane >> 3;
    const int q_half = warp >> 1;      // 0: rows r0..r0+15, 1: rows r0+16..r0+31
    const int h = g * 2 + (warp & 1);  // 2 query heads of the GQA-2 group
    const int n_rows = rows - r0 < VIS_TILE_Q ? rows - r0 : VIS_TILE_Q;
    const int rowA = q_half * 16 + group, rowB = rowA + 8;
    const bool okA = rowA < n_rows, okB = rowB < n_rows;
    const int pA = r0 + rowA, pB = r0 + rowB;
    // frames of the CTA's row span (contiguous) and of the two rows this lane owns
    int f0 = 0;
    while (f0 + 1 < n_frames && r0 >= frame_off[f0 + 1]) ++f0;
    int f1 = f0;
    while (f1 + 1 < n_frames && r0 + n_rows - 1 >= frame_off[f1 + 1]) ++f1;
    int frA = f0, frB = f0;
    if (okA) {
        while (frA + 1 < n_frames && pA >= frame_off[frA + 1]) ++frA;
    }
    if (okB) {
        while (frB + 1 < n_frames && pB >= frame_off[frB + 1]) ++frB;
    }
    uint32_t aq[4][4];
    const size_t hoff = (size_t)h * head_dim;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const size_t baseA = (size_t)(r0 + rowA) * heads * head_dim + hoff + (size_t)kk * 16;
        const size_t baseB = (size_t)(r0 + rowB) * heads * head_dim + hoff + (size_t)kk * 16;
        aq[kk][0] = okA ? *reinterpret_cast<const u32*>(q + baseA + 2 * tid) : 0u;
        aq[kk][1] = okB ? *reinterpret_cast<const u32*>(q + baseB + 2 * tid) : 0u;
        aq[kk][2] = okA ? *reinterpret_cast<const u32*>(q + baseA + 2 * tid + 8) : 0u;
        aq[kk][3] = okB ? *reinterpret_cast<const u32*>(q + baseB + 2 * tid + 8) : 0u;
    }
    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i][0] = 0.f;
        acc[i][1] = 0.f;
        acc[i][2] = 0.f;
        acc[i][3] = 0.f;
    }
    __shared__ __align__(16) uint4 sK[VIS_TILE_K * VIS_C];
    __shared__ __align__(16) uint4 sV[VIS_TILE_K * VIS_C];
    __shared__ int s_kvalid[VIS_TILE_K];
    const float scale2 = scale * LOG2E;
    const int chunk = t & 7;     // 16-byte chunk of the 64-dim vector (8 chunks = 64 bf16 per key row)
    const int rowbase = t >> 3;  // 0..15: 128 threads = 16 keys x 8 chunks; 4 passes cover the 64-key tile
    for (int f = f0; f <= f1; ++f) {
        const int flo = frame_off[f], fhi = frame_off[f + 1];
        const int rloA = (okA && frA == f) ? flo : 1, rhiA = (okA && frA == f) ? fhi : 0;
        const int rloB = (okB && frB == f) ? flo : 1, rhiB = (okB && frB == f) ? fhi : 0;
        for (int k0 = flo; k0 < fhi; k0 += VIS_TILE_K) {
            int local_ok = 1;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int col = rowbase + pass * 16;
                const int j = k0 + col;
                const bool ok = j >= 0 && j < rows;
                uint4 kvK = make_uint4(0u, 0u, 0u, 0u);
                uint4 kvV = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const size_t off = ((size_t)j * kv_heads + g) * head_dim + chunk * 8;
                    kvK = *reinterpret_cast<const uint4*>(k + off);
                    kvV = *reinterpret_cast<const uint4*>(v + off);
                }
                sK[vis_chunk(col, chunk)] = kvK;
                sV[vis_chunk(col, chunk)] = kvV;
                if (chunk == 0) s_kvalid[col] = ok ? 1 : 0;
                if (!ok) local_ok = 0;
            }
            const bool tv = __syncthreads_and(local_ok) != 0;
            vision_mma_tile64(aq, sK, sV, s_kvalid, k0, fhi, tv, rloA, rhiA, rloB, rhiB, lane, mt, tid, scale2, mA, lA,
                               mB, lB, acc);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d0 = 8 * i + 2 * tid;
        if (okA) {
            u16* oA = out + (size_t)(r0 + rowA) * heads * head_dim + hoff + d0;
            *reinterpret_cast<u32*>(oA) =
                lA > 0.f ? pack_bf16x2(f2bf(acc[i][0] / lA), f2bf(acc[i][1] / lA)) : 0u;
        }
        if (okB) {
            u16* oB = out + (size_t)(r0 + rowB) * heads * head_dim + hoff + d0;
            *reinterpret_cast<u32*>(oB) =
                lB > 0.f ? pack_bf16x2(f2bf(acc[i][2] / lB), f2bf(acc[i][3] / lB)) : 0u;
        }
    }
}

// ------------------------------------------------------------------------------------- projector LayerNorm + GELU

// LayerNorm over one row (bf16 in, bf16 out): mean and population variance in fp32 with the block reduction order,
// y = bf16((x - mean) * inv * w + b) (+ the exact GELU when `gelu` is 1). weight / bias are bf16 [dim].
__global__ void __launch_bounds__(NORM_NT) layernorm_k(const u16* __restrict__ x, const u16* __restrict__ w,
                                                       const u16* __restrict__ b, u16* __restrict__ y, int dim, float eps,
                                                       int gelu) {
    __shared__ float sm[NORM_NT / 32];
    const size_t base = (size_t)blockIdx.x * dim;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += NORM_NT) s = s + bf2f(x[base + i]);
    s = block_sum<NORM_NT>(s, sm);
    const float mean = s / (float)dim;
    float sv = 0.f;
    for (int i = threadIdx.x; i < dim; i += NORM_NT) {
        const float d = bf2f(x[base + i]) - mean;
        sv = sv + d * d;
    }
    sv = block_sum<NORM_NT>(sv, sm);
    const float inv = 1.0f / sqrtf(sv / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += NORM_NT) {
        const float xn = (bf2f(x[base + i]) - mean) * inv;
        float o = (xn * bf2f(w[i])) + bf2f(b[i]);
        if (gelu) o = gelu_f(o);
        y[base + i] = f2bf(o);
    }
}

// Exact GELU over n elements: bf16(0.5 * x * (1 + erf(x / sqrt(2))) * ... ) in fp32, one bf16 rounding; y may alias x.
__global__ void __launch_bounds__(NORM_NT) gelu_k(const u16* __restrict__ x, u16* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = f2bf(gelu_f(bf2f(x[i])));
}

// Fused SwiGLU + rotate-in of the FFN down projection (`w2`): out = bf16(silu(gate) * up) is fed straight into
// EXL3's Hadamard input rotation (x * suh) H / sqrt(128) as fp16, with no intermediate bf16 buffer and no second launch.
// One warp per (row, 128-column block), the exact lane ownership of exl3_linear.cu's rot_in_kernel / rot_in_frag_kernel:
// lane l owns columns k .. k+3 (k = blk*128 + 4*lane), multiplies the bf16-rounded swiglu value by the fp16 `suh`
// scale, runs gbx::fwht128 and scales by gbx::HAD_SCALE, then stores as fp16. The bits equal glue::swiglu followed by
// `gb_exl3_rotate_in` / `gb_exl3_rotate_in_frag` (and therefore `forward_plan`'s input) bit for bit.
// frag = 0: xh_out is [rows, hidden] fp16 row-major (rot_in's layout, 1..16 rows);
// frag = 1: xh_out is the mma A-fragment layout of ceil(rows/16) 16-row tiles (rot_in_frag_kernel's layout, 17..32
// rows; rows past `rows` repeat row rows-1, whose decoded outputs are dropped).
__global__ void __launch_bounds__(WARP_NT) swiglu_rot_in_frag_kernel(
    const u16* __restrict__ gate, const u16* __restrict__ up, const half* __restrict__ suh, half* __restrict__ xh,
    int rows, int hidden, int frag) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= hidden) return;
    const int k = blk * 128 + 4 * lane;
    const int src_row = (frag && row > rows - 1) ? (rows - 1) : row;
    const size_t at = (size_t)src_row * hidden + k;
    // gate / up: 4 bf16 each (one uint2); suh: 4 fp16 (one uint2 of half2 pairs)
    const uint2 gb = __ldg(reinterpret_cast<const uint2*>(gate + at));
    const uint2 ub = __ldg(reinterpret_cast<const uint2*>(up + at));
    const uint2 sb = __ldg(reinterpret_cast<const uint2*>(suh + k));
    float g[4], u[4], s[4];
    g[0] = bf2f((u16)(gb.x & 0xffffu));
    g[1] = bf2f((u16)(gb.x >> 16));
    g[2] = bf2f((u16)(gb.y & 0xffffu));
    g[3] = bf2f((u16)(gb.y >> 16));
    u[0] = bf2f((u16)(ub.x & 0xffffu));
    u[1] = bf2f((u16)(ub.x >> 16));
    u[2] = bf2f((u16)(ub.y & 0xffffu));
    u[3] = bf2f((u16)(ub.y >> 16));
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sb.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sb.y));
    s[0] = s01.x;
    s[1] = s01.y;
    s[2] = s23.x;
    s[3] = s23.y;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = rbf(silu_f(g[j]) * u[j]) * s[j];  // swiglu bf16 value, then * suh
    gbx::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    if (!frag) {
        uint2 o;
        o.x = *reinterpret_cast<const uint32_t*>(&pair[0]);
        o.y = *reinterpret_cast<const uint32_t*>(&pair[1]);
        *reinterpret_cast<uint2*>(xh + (size_t)row * hidden + k) = o;
    } else {
        const int mt = row >> 4, g8 = row & 7, rh = (row >> 3) & 1, KT = hidden >> 4;
        uint32_t* xf = reinterpret_cast<uint32_t*>(xh);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            xf[(((size_t)mt * KT + kt) * 32 + g8 * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
                *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}

// Shared rotate-in helpers: lane l of a 128-wide block owns columns k .. k+3 (k = blk*128 + 4*lane), the exact lane
// ownership of exl3_linear.cu's rot_in_kernel / rot_in_frag_kernel and of swiglu_rot_in_frag_kernel above.
__device__ __forceinline__ void load_suh4(const half* __restrict__ suh, int k, float (&s)[4]) {
    const uint2 sb = __ldg(reinterpret_cast<const uint2*>(suh + k));
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sb.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sb.y));
    s[0] = s01.x;
    s[1] = s01.y;
    s[2] = s23.x;
    s[3] = s23.y;
}

__device__ __forceinline__ void rot_in_pair(float (&v)[4], int lane, half2 (&pair)[2]) {
    gbx::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
    pair[0] = __floats2half2_rn(v[0], v[1]);
    pair[1] = __floats2half2_rn(v[2], v[3]);
}

__device__ __forceinline__ void rot_in_store_pair(const half2 (&pair)[2], int row, int k, int hidden, int frag,
                                                  half* __restrict__ xh) {
    if (!frag) {
        uint2 o;
        o.x = *reinterpret_cast<const uint32_t*>(&pair[0]);
        o.y = *reinterpret_cast<const uint32_t*>(&pair[1]);
        *reinterpret_cast<uint2*>(xh + (size_t)row * hidden + k) = o;
    } else {
        const int mt = row >> 4, g8 = row & 7, rh = (row >> 3) & 1, KT = hidden >> 4;
        uint32_t* xf = reinterpret_cast<uint32_t*>(xh);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            xf[(((size_t)mt * KT + kt) * 32 + g8 * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] =
                *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}

// Fused RMSNorm (+ optional residual add + optional second norm) + EXL3 rotate-in for n_out = 1..3 weight inputs.
// One CTA per row: the first (and second) reductions are rmsnorm_add_norm_k's exact block ownership, load order and
// block_sum order; the normalized bf16 row is staged in shared memory and each warp rotates 128-wide chunks into the
// fp16 row-major (frag = 0, rows <= 16) or mma A-fragment (frag = 1, 17..32 rows; padded rows repeat row rows-1)
// layout of gb_exl3_rotate_in / gb_exl3_rotate_in_frag, bit for bit. ADD = true:
//   resid = bf16(bf16(resid) + bf16(rmsnorm(x, gamma1))), normed = bf16((resid * inv2) * gamma2),
//   xh[o] = rot_in(bf16((normed * suh[o])))  (normed written to DRAM only when the pointer is non-null).
// ADD = false: normed = bf16((x * inv) * gamma1), xh[o] = rot_in(bf16(normed * suh[o])) (gamma2 unused).
template <bool ADD>
__global__ void __launch_bounds__(NORM_NT) rmsnorm_norm_rot_in_k(
    const u16* __restrict__ x, const u16* __restrict__ gamma1, u16* __restrict__ resid,
    const u16* __restrict__ gamma2, u16* __restrict__ normed, int n_out,
    const half* __restrict__ suh0, const half* __restrict__ suh1, const half* __restrict__ suh2,
    half* __restrict__ xh0, half* __restrict__ xh1, half* __restrict__ xh2,
    int rows, int dim, float eps, int frag) {
    extern __shared__ u16 sn[];
    __shared__ float sm[NORM_NT / 32];
    const int row = (int)blockIdx.x;
    const int src_row = (frag && row > rows - 1) ? (rows - 1) : row;
    const u16* xr = x + (size_t)src_row * dim;
    u16* rr = resid + (size_t)src_row * dim;
    const int nb = dim >> 3;
    float ss = 0.f;
    for (int b = threadIdx.x; b < nb; b += NORM_NT) {
        float v[8];
        load_bf16x8(xr + 8 * b, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss = ss + v[k] * v[k];
    }
    ss = block_sum<NORM_NT>(ss, sm);
    const float inv1 = 1.0f / sqrtf(ss / (float)dim + eps);
    if (ADD) {
        float ss2 = 0.f;
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8], g[8], r[8], h[8];
            load_bf16x8(xr + 8 * b, v);
            load_bf16x8(gamma1 + 8 * b, g);
            load_bf16x8(rr + 8 * b, r);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float n = rbf((v[k] * inv1) * g[k]);
                h[k] = rbf(r[k] + n);
                ss2 = ss2 + h[k] * h[k];
            }
            if (row < rows) store_bf16x8(rr + 8 * b, h);
            store_bf16x8(sn + 8 * b, h);
        }
        ss2 = block_sum<NORM_NT>(ss2, sm);
        const float inv2 = 1.0f / sqrtf(ss2 / (float)dim + eps);
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float h[8], g[8];
            load_bf16x8(sn + 8 * b, h);
            load_bf16x8(gamma2 + 8 * b, g);
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = (h[k] * inv2) * g[k];
            store_bf16x8(sn + 8 * b, h);
            if (normed != nullptr && row < rows) store_bf16x8(normed + (size_t)row * dim + 8 * b, h);
        }
    } else {
        for (int b = threadIdx.x; b < nb; b += NORM_NT) {
            float v[8], g[8];
            load_bf16x8(xr + 8 * b, v);
            load_bf16x8(gamma1 + 8 * b, g);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = (v[k] * inv1) * g[k];
            store_bf16x8(sn + 8 * b, v);
            if (normed != nullptr && row < rows) store_bf16x8(normed + (size_t)row * dim + 8 * b, v);
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nblk = dim >> 7;
    const half* suhs[3] = {suh0, suh1, suh2};
    half* xhs[3] = {xh0, xh1, xh2};
    for (int blk = warp; blk < nblk; blk += NORM_NT / 32) {
        const int kcol = blk * 128 + 4 * lane;
        const uint2 nb2 = *reinterpret_cast<const uint2*>(sn + kcol);
        float base[4];
        base[0] = bf2f((u16)(nb2.x & 0xffffu));
        base[1] = bf2f((u16)(nb2.x >> 16));
        base[2] = bf2f((u16)(nb2.y & 0xffffu));
        base[3] = bf2f((u16)(nb2.y >> 16));
        for (int o = 0; o < n_out; ++o) {
            float s[4], v[4];
            load_suh4(suhs[o], kcol, s);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = base[j] * s[j];
            half2 pair[2];
            rot_in_pair(v, lane, pair);
            rot_in_store_pair(pair, row, kcol, dim, frag, xhs[o]);
        }
    }
}

// Fused attention output gate + EXL3 rotate-in for o_proj: one warp per (row, head) computes the head's sigmoid gate
// exactly as attn_head_gate_k (same 8-element lane blocks and warp_sum), scales head_dim = 128 columns by it with the
// bf16 rounding of attn_head_gate_k, and rotates the 128-column chunk with suh into xh_out (frag = 0 row-major, 1 mma
// A-fragment 16-row tiles). Bits equal attn_head_gate followed by gb_exl3_rotate_in(_frag) bit for bit.
__global__ void __launch_bounds__(WARP_NT) gate_mul_rot_in_k(
    const u16* __restrict__ h_in, const u16* __restrict__ gate_proj, const u16* __restrict__ attn_out,
    const half* __restrict__ suh, half* __restrict__ xh, int rows, int heads, int hidden, int head_dim, int frag) {
    const int row = (int)blockIdx.x;
    const int src_row = (frag && row > rows - 1) ? (rows - 1) : row;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = (int)blockIdx.y * (WARP_NT / 32) + warp;
    if (head >= heads) return;
    const u16* hr = h_in + (size_t)src_row * hidden;
    const u16* gr = gate_proj + (size_t)head * hidden;
    float acc = 0.f;
    if (((hidden & 7) == 0) && aligned_to(hr, 16) && aligned_to(gr, 16)) {
        const int nb = hidden >> 3;
        for (int b = lane; b < nb; b += 32) {
            float f[8], gv[8];
            load_bf16x8(hr + 8 * b, f);
            load_bf16x8(gr + 8 * b, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = acc + f[k] * gv[k];
        }
    } else {
        for (int d = lane; d < hidden; d += 32) acc = acc + bf2f(hr[d]) * bf2f(gr[d]);
    }
    acc = warp_sum(acc);
    const float g = rbf(sigmoid_f(acc));
    const int q_dim = heads * head_dim;
    const int kcol = head * head_dim + 4 * lane;
    const u16* o = attn_out + ((size_t)src_row * heads + head) * head_dim;
    const uint2 ab = __ldg(reinterpret_cast<const uint2*>(o + 4 * lane));
    float s[4], v[4];
    load_suh4(suh, kcol, s);
    const float a0 = bf2f((u16)(ab.x & 0xffffu)), a1 = bf2f((u16)(ab.x >> 16));
    const float a2 = bf2f((u16)(ab.y & 0xffffu)), a3 = bf2f((u16)(ab.y >> 16));
    v[0] = rbf(a0 * g) * s[0];
    v[1] = rbf(a1 * g) * s[1];
    v[2] = rbf(a2 * g) * s[2];
    v[3] = rbf(a3 * g) * s[3];
    half2 pair[2];
    rot_in_pair(v, lane, pair);
    rot_in_store_pair(pair, row, kcol, q_dim, frag, xh);
}

// Exact tree conv output for one 4-channel group (NV = 4): the scalar arithmetic of conv7_tree_nv<4> without the y
// store; out[j] = bf2f(C) * bf16(conv), which the caller rounds to bf16 like the store then feeds the rotate-in.
__device__ __forceinline__ void conv7_tree_out4(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                const u16* __restrict__ cstate, const int* __restrict__ parents,
                                                int rows, int channels, int slot, int state_slots, int r, int c0,
                                                float (&out)[4]) {
    if (slot < 0 || slot >= state_slots) {
        out[0] = out[1] = out[2] = out[3] = 0.f;
        return;
    }
    int dep = 0;
    int q = parents[r];
    while (q >= 0 && q < rows && dep < rows) {
        ++dep;
        q = parents[q];
    }
    float uval[4][CONV_K];
    int cur = r;
#pragma unroll
    for (int lag = 0; lag < CONV_K; ++lag) {
        float v[4];
        if (lag <= dep) {
            const size_t bbase = (size_t)cur * 3 * channels + c0;
            float bf[4], xf[4];
            load_nv<4>(bcx + bbase, bf);
            load_nv<4>(bcx + bbase + 2 * channels, xf);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = conv7_u_bf(bf[j], xf[j]);
            if (lag < CONV_STATE) cur = parents[cur];
        } else {
            const int srow = CONV_STATE - (lag - dep);
            load_nv<4>(cstate + ((size_t)slot * CONV_STATE + srow) * channels + c0, v);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) uval[j][CONV_STATE - lag] = v[j];
    }
    float cg[4];
    load_nv<4>(bcx + (size_t)r * 3 * channels + channels + c0, cg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float wt[CONV_K];
#pragma unroll
        for (int k = 0; k < CONV_K; ++k) wt[k] = bf2f(w[(c0 + j) * CONV_K + k]);
        out[j] = cg[j] * rbf(conv7_taps(wt, uval[j]));
    }
}

// Fused EXACT tree conv + EXL3 rotate-in for out_proj: one warp per (row, 128-channel chunk), lane l owning 4
// channels (uint2 loads) and the 4 values of a rot_in lane, so the 128-point FWHT stays inside the warp (no shared
// memory, no y DRAM round trip). Bits equal gb_lfm3_conv7_tree followed by gb_exl3_rotate_in(_frag) bit for bit.
__global__ void __launch_bounds__(WARP_NT) conv7_tree_rot_in_k(
    const u16* __restrict__ bcx, const u16* __restrict__ w, const u16* __restrict__ cstate,
    const int* __restrict__ parents, const half* __restrict__ suh, half* __restrict__ xh, int rows, int channels,
    int slot, int state_slots, int frag) {
    const int row = (int)blockIdx.x;
    const int r = (frag && row > rows - 1) ? (rows - 1) : row;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = (int)blockIdx.y * (WARP_NT / 32) + warp;
    if (blk * 128 >= channels) return;
    const int c0 = blk * 128 + 4 * lane;
    float out[4];
    conv7_tree_out4(bcx, w, cstate, parents, rows, channels, slot, state_slots, r, c0, out);
    float s[4], v[4];
    load_suh4(suh, c0, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = rbf(out[j]) * s[j];
    half2 pair[2];
    rot_in_pair(v, lane, pair);
    rot_in_store_pair(pair, row, c0, channels, frag, xh);
}

// Fused chain conv (conv7_forward_k, one sequence, uint2 4-channel path) + EXL3 rotate-in for out_proj: one warp per
// (128-channel chunk); the state/undo arithmetic is conv7_forward_nv<4>'s, and each row's bf16 conv output is rotated
// in-register into xh (frag = 0 row-major up to 16 rows, 1 mma A-fragment tiles with rows past rows repeating row
// rows-1). channels must be a multiple of 512 (every warp owns an aligned 128-channel chunk and every block is full).
__global__ void __launch_bounds__(WARP_NT) conv7_forward_rot_in_k(
    const u16* __restrict__ bcx, const u16* __restrict__ w, u16* __restrict__ state, u16* __restrict__ undo,
    const int* __restrict__ slots, const int* __restrict__ row_off, const int* __restrict__ row_len,
    const half* __restrict__ suh, half* __restrict__ xh, int rows, int channels, int state_slots, int frag) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int chunk = (int)blockIdx.x * 4 + warp;
    const int c0 = chunk * 128 + 4 * lane;
    const int slot = slots[0];
    if (slot < 0 || slot >= state_slots) return;
    float wt[4][CONV_K];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < CONV_K; ++k) wt[j][k] = bf2f(w[(c0 + j) * CONV_K + k]);
    float s[4];
    load_suh4(suh, c0, s);
    float h[4][CONV_STATE];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < CONV_STATE; ++k) h[j][k] = bf2f(state[((size_t)slot * CONV_STATE + k) * channels + c0 + j]);
    if (undo != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < CONV_STATE; ++k) undo[((size_t)k) * channels + c0 + j] = f2bf(h[j][k]);
    }
    const int off = row_off[0], len = row_len[0];
    half2 last_pair[2];
    bool have_last = false;
    for (int t = 0; t < len; ++t) {
        const int row = off + t;
        const size_t bbase = (size_t)row * 3 * channels + c0;
        float bf[4], cf[4], xf[4];
        load_nv<4>(bcx + bbase, bf);
        load_nv<4>(bcx + bbase + channels, cf);
        load_nv<4>(bcx + bbase + 2 * channels, xf);
        float u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = conv7_u_bf(bf[j], xf[j]);
        if (undo != nullptr) store_nv<4>(undo + ((size_t)(CONV_STATE + row)) * channels + c0, u);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float uv[CONV_K];
#pragma unroll
            for (int k = 0; k < CONV_STATE; ++k) uv[k] = h[j][k];
            uv[CONV_STATE] = u[j];
            const float conv = rbf(conv7_taps(wt[j], uv));
            out[j] = cf[j] * conv;
        }
        float vv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) vv[j] = rbf(out[j]) * s[j];
        half2 pair[2];
        rot_in_pair(vv, lane, pair);
        rot_in_store_pair(pair, row, c0, channels, frag, xh);
        last_pair[0] = pair[0];
        last_pair[1] = pair[1];
        have_last = true;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int k = 0; k < CONV_STATE - 1; ++k) h[j][k] = h[j][k + 1];
            h[j][CONV_STATE - 1] = u[j];
        }
    }
    if (frag && have_last) {
        const int m_pad = (rows + 15) & ~15;
        for (int r = rows; r < m_pad; ++r) rot_in_store_pair(last_pair, r, c0, channels, 1, xh);
    }
#pragma unroll
    for (int k = 0; k < CONV_STATE; ++k) {
        float rowv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) rowv[j] = h[j][k];
        store_nv<4>(state + ((size_t)slot * CONV_STATE + k) * channels + c0, rowv);
    }
}

// ------------------------------------------------------------------------- 2D parallel prefill short convolution

// 2D parallel prefill form of conv7_forward_k (single sequence, undo = nullptr): row r's output depends only on the six
// historical taps of state[slot] and bcx[max(0, r - 6) .. r], so every output row is independent. NV channels per thread:
// NV = 4 is the uint2 (8 B) path (channels a multiple of 4, 8 B aligned -> grid (ceil(channels / 512), ceil(rows / 32)),
// 512 channels per CTA, 4x fewer global load/store instructions and 128 B coalesced cache-line transactions per warp),
// NV = 1 is the scalar fallback with the same ownership (grid (ceil(channels / 128), ceil(rows / 32))). Each thread
// owns a strip of up to 32 rows (r0 = blockIdx.y * 32). Per channel the arithmetic is conv7_forward_k's bit for bit:
// u = bf16(B * x), the 7 taps in tap order k = 0..6 (conv7_taps), bf16(conv), y = bf16(C * bf16(conv)). The state is
// READ-ONLY here; conv7_state_commit_k writes it after every strip has read the old state (no CTA race).
template <int NV>
__global__ void __launch_bounds__(128) conv7_prefill_k(const u16* __restrict__ bcx, const u16* __restrict__ w,
                                                       const u16* __restrict__ state, u16* __restrict__ y, int slot,
                                                       int rows, int channels) {
    const int c0 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * NV;
    if (c0 >= channels) return;
    const int r0 = (int)blockIdx.y * 32;
    if (r0 >= rows) return;
    const int r1 = r0 + 32 < rows ? r0 + 32 : rows;
    float wt[NV][CONV_K];
#pragma unroll
    for (int j = 0; j < NV; ++j)
#pragma unroll
        for (int k = 0; k < CONV_K; ++k) wt[j][k] = bf2f(w[(size_t)(c0 + j) * CONV_K + k]);
    // win[j][k] holds U[r0 - 6 + k] for channel c0 + j (U[t] = bf16(B * x) of row t, old state row t + 6 for t < 0):
    // the 6 taps that precede the strip's first row.
    float win[NV][CONV_STATE];
#pragma unroll
    for (int k = 0; k < CONV_STATE; ++k) {
        const int t = r0 - CONV_STATE + k;
        float v[NV];
        if (t >= 0) {
            const size_t bi = (size_t)t * 3 * channels + c0;
            float bf[NV], xf[NV];
            load_nv<NV>(bcx + bi, bf);
            load_nv<NV>(bcx + bi + 2 * channels, xf);
#pragma unroll
            for (int j = 0; j < NV; ++j) v[j] = conv7_u_bf(bf[j], xf[j]);
        } else {
            load_nv<NV>(state + ((size_t)slot * CONV_STATE + (t + CONV_STATE)) * channels + c0, v);
        }
#pragma unroll
        for (int j = 0; j < NV; ++j) win[j][k] = v[j];
    }
    for (int r = r0; r < r1; ++r) {
        const size_t bi = (size_t)r * 3 * channels + c0;
        float bf[NV], cf[NV], xf[NV];
        load_nv<NV>(bcx + bi, bf);
        load_nv<NV>(bcx + bi + channels, cf);
        load_nv<NV>(bcx + bi + 2 * channels, xf);
        float out[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const float u = conv7_u_bf(bf[j], xf[j]);
            float uv[CONV_K];
#pragma unroll
            for (int k = 0; k < CONV_STATE; ++k) uv[k] = win[j][k];
            uv[CONV_STATE] = u;
            const float conv = rbf(conv7_taps(wt[j], uv));
            out[j] = cf[j] * conv;
#pragma unroll
            for (int k = 0; k < CONV_STATE - 1; ++k) win[j][k] = win[j][k + 1];
            win[j][CONV_STATE - 1] = u;
        }
        store_nv<NV>(y + (size_t)r * channels + c0, out);
    }
}

// Second half of gb_lfm3_conv7_prefill: state[slot, 0..5, c] = the last six gated inputs U[rows - 6 + j] (old state row
// rows + j when rows - 6 + j < 0). Stages its six values in registers before any store, so an old state row read for
// rows < 6 is never clobbered. Grid ceil(channels / 256), 256 threads (one channel each).
__global__ void __launch_bounds__(256) conv7_state_commit_k(const u16* __restrict__ bcx, u16* __restrict__ state, int slot,
                                                            int rows, int channels) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= channels) return;
    u16 nv[CONV_STATE];
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) {
        const int t = rows - CONV_STATE + j;
        if (t >= 0) {
            const size_t bi = (size_t)t * 3 * channels + c;
            nv[j] = f2bf(conv7_u_bf(bf2f(bcx[bi]), bf2f(bcx[bi + 2 * channels])));
        } else {
            nv[j] = state[((size_t)slot * CONV_STATE + (t + CONV_STATE)) * channels + c];
        }
    }
#pragma unroll
    for (int j = 0; j < CONV_STATE; ++j) state[((size_t)slot * CONV_STATE + j) * channels + c] = nv[j];
}

// --------------------------------------------------------------------------- SWA ring tail commit (prefill helper)

// Copy the last n_keep = min(rows, RING) rows of the row-indexed chunk K/V (k_rows / v_rows bf16 [rows, kv_heads,
// head_dim], e.g. qk_rope_kv_write mode 3 outputs) into the sliding ring at logical position start_pos + r (ring row
// (start_pos + r) % RING). Used after a SWA prefill attention so the ring keeps its intact history during attention and
// receives only the tail afterwards. One thread per (row, kv head, 8-dim chunk); coalesced uint4 copies when the
// pointers are 16 B aligned, scalar otherwise. head_dim 128 or 64.
__global__ void __launch_bounds__(KV_COMMIT_NT) swa_ring_commit_tail_k(const u16* __restrict__ k_rows, const u16* __restrict__ v_rows,
                                                                       u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                                                                       int slot, int start_pos, int rows, int kv_heads,
                                                                       int head_dim) {
    const int n_keep = rows < RING ? rows : RING;
    const int r_first = rows - n_keep;
    const int ng = head_dim >> 3;
    const long long total = (long long)n_keep * kv_heads * ng;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ch = (int)(i % ng);
    const long long t = i / ng;
    const int g = (int)(t % kv_heads);
    const int r = r_first + (int)(t / kv_heads);
    const int dst_tok = slot * RING + (int)(((long long)start_pos + r) & (RING - 1));
    const size_t src = ((size_t)r * kv_heads + g) * head_dim + (size_t)ch * 8;
    const size_t dst = ((size_t)dst_tok * kv_heads + g) * head_dim + (size_t)ch * 8;
    if (aligned_to(k_rows, 16) && aligned_to(v_rows, 16) && aligned_to(k_cache, 16) && aligned_to(v_cache, 16)) {
        const uint4 kq = *reinterpret_cast<const uint4*>(k_rows + src);
        const uint4 vq = *reinterpret_cast<const uint4*>(v_rows + src);
        *reinterpret_cast<uint4*>(k_cache + dst) = kq;
        *reinterpret_cast<uint4*>(v_cache + dst) = vq;
    } else {
        for (int q = 0; q < 8; ++q) {
            k_cache[dst + q] = k_rows[src + q];
            v_cache[dst + q] = v_rows[src + q];
        }
    }
}

// -------------------------------------------------------------------- causal FlashAttention-2 prefill (GQA-4, MMA)

// Stage one 32-key tile of K or V into XOR-swizzled shared memory with cp.async.cg (16 B per thread-piece, two pieces
// per thread: 256 threads cover 32 keys x 16 chunks). Returns the uniform tile validity (paged: the page is allocated;
// ring: always true — keys outside the chunk are zero-filled via src_bytes = 0 and masked per row).
template <bool SLIDING>
__device__ __forceinline__ bool prefill_load_stage(
    uint4* __restrict__ dst, const u16* __restrict__ cache, const u16* __restrict__ chunk_buf,
    const int* __restrict__ block_table, int slot, int start_pos, int rows, int g, int kv_heads, int head_dim,
    int max_pages, int k0, int t) {
    const int chunk = t & 15;
    const int rowbase = t >> 4;  // 0..15: 256 threads = 16 keys x 16 chunks; 2 passes cover the 32-key tile
    if (!SLIDING) {
        const int pg = k0 >> 8;
        const int phys = pg < max_pages ? block_table[(size_t)slot * max_pages + pg] : -1;
        const bool ok = phys >= 0;
        const size_t tokbase = ok ? (size_t)phys * PAGE + (size_t)(k0 & (PAGE - 1)) : 0;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col = rowbase + pass * 16;
            const size_t off = ((tokbase + (size_t)col) * kv_heads + g) * head_dim + (size_t)chunk * 8;
            const u16* src = ok ? cache + off : cache;
            cp_async_cg_16(&dst[mma_chunk(col, chunk)], src, ok ? 16 : 0);
        }
        return ok;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int col = rowbase + pass * 16;
        const int j = k0 + col;
        const u16* src = cache;
        bool ok;
        if (j >= start_pos) {
            const int ri = j - start_pos;
            ok = ri < rows;
            if (ok) src = chunk_buf + ((size_t)ri * kv_heads + g) * head_dim + (size_t)chunk * 8;
        } else {
            ok = j >= 0;
            // (k0 >> 31) is always 0; the dead dependency keeps this ring base inside the tile loop (no prologue spill).
            if (ok)
                src = cache + (((size_t)(k0 >> 31) + (size_t)(slot * RING + (j & (RING - 1)))) * kv_heads + g) * head_dim +
                      (size_t)chunk * 8;
        }
        cp_async_cg_16(&dst[mma_chunk(col, chunk)], src, ok ? 16 : 0);
    }
    return true;
}

// One-cycle hardware SFU base-2 exponential (ex2.approx.ftz.f32). Inline PTX is not rewritten by --fmad=false, so this
// replaces the libdevice exp2f call sequence (multi-instruction range reduction / polynomial) with a single SFU op.
__device__ __forceinline__ float prefill_ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Online-softmax update of one 16-row query half (HALF 0 = rows A, columns 0..1 of acc; HALF 1 = rows B, columns 2..3):
// max over the 8 masked scores (4-lane butterfly), hardware ex2.approx.ftz rescale of the running max / l, bf16-rounded
// P packed into the half's slots of pa0 / pa1, and acc rescale only when a != 1. The unrounded fp32 exponentials drive
// the row sum ql (no bf1622float2 conversions), while PV consumes the bf16-rounded P. FULL_VALID is the compile-time
// interior-tile fast path: all 8 keys of the tile are in range for every row, so there are no masks, no -INFINITY
// selects and no `act` checks (straight-line mma -> fmaxf -> fma -> ex2.approx.ftz -> cvt.rn.bf16x2 -> mma). Run A
// then B so only 8 scores + 8 fp32 P are live at once (keeps the 128-register 2-CTA/SM bound with 0 spills).
template <int HALF, bool FULL_VALID, bool M_INIT>
__device__ __forceinline__ void prefill_softmax_half(const float (&s)[8], unsigned mask, float scale2,
                                                     uint32_t (&pa0)[4], uint32_t (&pa1)[4], float& m, float& l,
                                                     float (&acc)[16][4]) {
    (void)mask;
    float tm = -INFINITY;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        bool v = true;
        if constexpr (!FULL_VALID) v = (mask & (1u << q)) != 0;
        const float sc = v ? s[q] * scale2 : -INFINITY;
        tm = fmaxf(tm, sc);
    }
    tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
    tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
    float n, a;
    if constexpr (FULL_VALID) {
        n = fmaxf(m, tm);
        // M_INIT == true: a previous FULL_VALID tile ran, so every row's running max is finite (never -INFINITY) and
        // the first-tile `m == -INFINITY ? 0.f : ...` guard is dead on the interior loop's tiles 1..N.
        if constexpr (M_INIT)
            a = prefill_ex2_fast(m - n);
        else
            a = (m == -INFINITY) ? 0.f : prefill_ex2_fast(m - n);
    } else {
        const bool act = tm != -INFINITY;
        n = act ? fmaxf(m, tm) : m;
        a = act ? (m == -INFINITY ? 0.f : prefill_ex2_fast(m - n)) : 1.f;
    }
    float lo_sum = 0.f, hi_sum = 0.f, pair_sum = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q += 2) {
        bool v0 = true, v1 = true;
        if constexpr (!FULL_VALID) {
            v0 = (mask & (1u << q)) != 0;
            v1 = (mask & (1u << (q + 1))) != 0;
        }
        // __fmaf_rn(raw_score, scale2, -n) is the scaled-score-minus-max in one instruction (--fmad=false does not
        // split an explicit _rn intrinsic), then one-cycle ex2.approx.ftz.f32.
        const float e0 = prefill_ex2_fast(__fmaf_rn(s[q], scale2, -n));
        const float e1 = prefill_ex2_fast(__fmaf_rn(s[q + 1], scale2, -n));
        const float p0 = v0 ? e0 : 0.f;
        const float p1 = v1 ? e1 : 0.f;
        // ql reduction order ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7)) with only two live pair sums (no p[8] array).
        const float ps = p0 + p1;
        if (q == 0) {
            pair_sum = ps;
        } else if (q == 2) {
            lo_sum = pair_sum + ps;
        } else if (q == 4) {
            pair_sum = ps;
        } else {
            hi_sum = pair_sum + ps;
        }
        const u16 u0 = v0 ? f2bf(e0) : (u16)0;
        const u16 u1 = v1 ? f2bf(e1) : (u16)0;
        if (q == 0) {
            pa0[0 + HALF] = pack_bf16x2(u0, u1);
        } else if (q == 2) {
            pa0[2 + HALF] = pack_bf16x2(u0, u1);
        } else if (q == 4) {
            pa1[0 + HALF] = pack_bf16x2(u0, u1);
        } else {
            pa1[2 + HALF] = pack_bf16x2(u0, u1);
        }
    }
    float ql = lo_sum + hi_sum;
    ql = ql + __shfl_xor_sync(0xffffffffu, ql, 1);
    ql = ql + __shfl_xor_sync(0xffffffffu, ql, 2);
    l = __fmaf_rn(l, a, ql);
    if (a != 1.f) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i][2 * HALF] *= a;
            acc[i][2 * HALF + 1] *= a;
        }
    }
    m = n;
}

// QK^T + online softmax of one 32-key tile (two 16-key mma blocks): one `ldmatrix4` of the Q fragment from sQ per
// kk step is reused for BOTH 16-key halves (sK0 and sK1), halving sQ shared-memory traffic (8 ldmatrix4 of sQ per
// tile instead of 16). Softmax uses the hardware ex2.approx.ftz SFU. FULL_VALID == true is the zero-branch interior
// path (all rows/keys in range); false computes the per-row masks and all-masked blocks are exact no-ops.
template <bool FULL_VALID, bool M_INIT>
__device__ __forceinline__ void prefill_mma_qk_softmax(
    const uint4* __restrict__ sQh, const uint4* __restrict__ sK, bool tile_ok, int j0, int rpA, int rloA, int rpB,
    int rloB, int lane, int mt, int tid, float scale2, int qz, float& mA, float& lA, float& mB, float& lB,
    float (&acc)[16][4], uint32_t (&pa0)[4], uint32_t (&pa1)[4]) {
    (void)tile_ok;
    (void)j0;
    (void)rpA;
    (void)rloA;
    (void)rpB;
    (void)rloB;
    float s00[4] = {0.f, 0.f, 0.f, 0.f};
    float s01[4] = {0.f, 0.f, 0.f, 0.f};
    float s10[4] = {0.f, 0.f, 0.f, 0.f};
    float s11[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4* sK0 = sK;
    const uint4* sK1 = sK0 + 256;
    const uint4* sQ0 = sQh;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        uint32_t a[4], b[4];
        ldmatrix4(a, &sQ0[mma_chunk(lane & 15, 2 * kk + (lane >> 4) + qz)]);
        ldmatrix4(b, &sK0[mma_chunk(8 * (mt >> 1) + (lane & 7), 2 * kk + (mt & 1))]);
        mma_m16n8k16(s00, a, b[0], b[1]);
        mma_m16n8k16(s01, a, b[2], b[3]);
        ldmatrix4(b, &sK1[mma_chunk(8 * (mt >> 1) + (lane & 7), 2 * kk + (mt & 1))]);
        mma_m16n8k16(s10, a, b[0], b[1]);
        mma_m16n8k16(s11, a, b[2], b[3]);
    }
    const int c0 = 2 * tid;
    unsigned maskA = 0xffu, maskB = 0xffu;
    if constexpr (!FULL_VALID) {
        // q index -> column slot: {c0, c0+1, c0+8, c0+9, c0+16, c0+17, c0+24, c0+25}
        maskA = 0u;
        if (tile_ok) {
            if (rloA <= j0 && j0 + 31 <= rpA) {
                maskA = 0xffu;
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int key = j0 + ((q >> 1) << 3) + c0 + (q & 1);
                    if (key >= rloA && key <= rpA) maskA |= 1u << q;
                }
            }
        }
        maskB = 0u;
        if (tile_ok) {
            if (rloB <= j0 && j0 + 31 <= rpB) {
                maskB = 0xffu;
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int key = j0 + ((q >> 1) << 3) + c0 + (q & 1);
                    if (key >= rloB && key <= rpB) maskB |= 1u << q;
                }
            }
        }
    }
    const float sA[8] = {s00[0], s00[1], s01[0], s01[1], s10[0], s10[1], s11[0], s11[1]};
    prefill_softmax_half<0, FULL_VALID, M_INIT>(sA, maskA, scale2, pa0, pa1, mA, lA, acc);
    const float sB[8] = {s00[2], s00[3], s01[2], s01[3], s10[2], s10[3], s11[2], s11[3]};
    prefill_softmax_half<1, FULL_VALID, M_INIT>(sB, maskB, scale2, pa0, pa1, mB, lB, acc);
}

// PV of one 32-key tile into acc[16][4]: pa0 (keys 0..15) with sV first 16 rows, pa1 (keys 16..31) with the next 16.
__device__ __forceinline__ void prefill_mma_pv(const uint4* __restrict__ sV, const uint32_t (&pa0)[4],
                                               const uint32_t (&pa1)[4], int lane, int mt, float (&acc)[16][4]) {
    const uint4* sV0 = sV;
    const uint4* sV1 = sV0 + 256;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        uint32_t b[4];
        ldmatrix4t(b, &sV0[mma_chunk(8 * (mt & 1) + (lane & 7), i + (mt >> 1))]);
        mma_m16n8k16(acc[i], pa0, b[0], b[1]);
        mma_m16n8k16(acc[i + 1], pa0, b[2], b[3]);
        ldmatrix4t(b, &sV1[mma_chunk(8 * (mt & 1) + (lane & 7), i + (mt >> 1))]);
        mma_m16n8k16(acc[i], pa1, b[0], b[1]);
        mma_m16n8k16(acc[i + 1], pa1, b[2], b[3]);
    }
}

// Causal FlashAttention-2 prefill for the 16Q / 4KV / head_dim-128 LFM3 text layers. Grid = (ceil(rows / 32), kv_heads),
// 256 threads = 8 warps (4 query heads of the GQA-4 group x 2 16-row query halves). A CTA owns one 32-row query tile
// and one KV head:
//   * 48 KiB shared memory per CTA -> 2 CTAs/SM on GB10: sQ [4 heads][32 rows, 128 dims] bf16 (32 KiB, XOR-swizzled,
//     staged ONCE before the key loop and read on the fly by ldmatrix4 during QK^T, freeing the 32-register Q fragment)
//     plus a ping-pong cp.async buffer sKV[2] of [32 keys, 128 dims] bf16 (16 KiB total: sKV[0] = K, sKV[1] = V).
//   * cp.async.cg pipeline per 32-key tile: K of tile t+1 is fetched into sKV[0] while PV of tile t runs from sKV[1],
//     and V of tile t+1 is fetched into sKV[1] while QK^T of tile t+1 runs from sKV[0]; wait_group<1> / wait_group<0>
//     plus __syncthreads() order the stages. __launch_bounds__(256, 2) caps registers at 128 (2 CTAs/SM occupancy).
//   * Keys are processed in absolute 32-aligned tiles ascending; each tile is one 32-key online softmax block (two
//     16-key mma tiles, exp2f on scale * log2(e), bf16-rounded P, `acc *= alpha` skipped when alpha == 1). Query row r
//     has absolute position p = start_pos + r and attends [lo, p], lo = window > 0 ? max(0, p - window + 1) : 0;
//     columns outside [lo, p] (or keys without a source) are masked to -INFINITY per row and an all-masked block is an
//     exact no-op. For SWA (window 256) the key range is at most 271 keys whatever the prompt length.
//   * ring == 0: keys come from the paged full cache (block_table [state_slots, max_pages], pages of PAGE = 256
//     tokens). Because 32 divides 256, a 32-key tile lies in ONE page: the block table is read once per tile and an
//     unallocated page zero-fills the stage (hardware src_bytes = 0) and is an exact no-op. ring == 1 (SWA): keys
//     j < start_pos come from the 512-token ring, keys j >= start_pos from the row-indexed chunk k_chunk / v_chunk
//     [rows, kv_heads, head_dim] (out-of-chunk keys zero-filled via src_bytes = 0), so no extra ring bytes.
//     The kernel is instantiated per RING (false = full paged, true = sliding ring) so each variant has a single
//     load path with no runtime branch and fits 128 registers (2 CTAs/SM) with 0 spills.
//   * CHUNK INVARIANCE: the 32-aligned tile grid, absolute 32-key softmax blocks, per-row masks and ascending block
//     order depend only on absolute logical positions and the key vectors, never on start_pos / rows boundaries;
//     all-masked leading / trailing blocks are exact no-ops. A row's output bits are therefore identical for any chunk
//     split (128 .. 4096) and for prefix-cache splits (0-ULP, proven by gqa_attn_prefill_mma_host and lfm3_exact.rs).
//   * No split-K workspace, no merge kernel: the final out = bf16(acc / l) is written directly.
template <bool SLIDING>
__global__ void __launch_bounds__(PREFILL_NT, 2) gqa_attn_prefill_mma_k(
    const u16* __restrict__ q, const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
    const u16* __restrict__ k_chunk, const u16* __restrict__ v_chunk, const int* __restrict__ block_table,
    u16* __restrict__ out, int slot, int start_pos, int rows, int heads, int kv_heads, int head_dim, int window,
    int max_pages, int ring, float scale) {
    (void)ring;  // the ring mode is the template parameter SLIDING; kept in the launcher signature for compatibility
    // Reverse causal tile scheduling: blockIdx.x = 0 owns the LAST (longest causal) 32-row query tile and the CTA
    // schedule sweeps down to the shortest rows at the end of the grid, so the long tiles front-load all SMs and the
    // short causal tiles backfill the final wave instead of straggling. Purely a grid remap: every row's arithmetic,
    // key-tile order and masks depend only on its absolute position, so outputs are bit-identical (0-ULP).
    const int r0 = ((int)gridDim.x - 1 - (int)blockIdx.x) * PREFILL_TILE_Q;
    const int g = (int)blockIdx.y;
    if (r0 >= rows) return;
    const int t = (int)threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3, mt = lane >> 3;
    const int q_half = warp >> 2;      // 0: rows r0..r0+15, 1: rows r0+16..r0+31
    const int hl = warp & 3;           // query head within the GQA-4 group
    const int h = g * 4 + hl;
    const int n_rows = rows - r0 < PREFILL_TILE_Q ? rows - r0 : PREFILL_TILE_Q;
    const int p_first = start_pos + r0;
    const int p_last = start_pos + r0 + n_rows - 1;
    const int lo_first = window > 0 ? (p_first - window + 1 > 0 ? p_first - window + 1 : 0) : 0;
    const int lo_last = window > 0 ? (p_last - window + 1 > 0 ? p_last - window + 1 : 0) : 0;
    const bool full_rows = n_rows == PREFILL_TILE_Q;

    // Shared memory: 32 KiB Q (4 heads x 32 rows x 128 bf16, XOR-swizzled) + 16 KiB cp.async K/V ping-pong = 48 KiB.
    __shared__ __align__(16) uint4 sQ[4 * PREFILL_TILE_Q * PREFILL_C];
    __shared__ __align__(16) uint4 sKV[2][PREFILL_TILE_K * PREFILL_C];

    const int k_start = (lo_first >> 5) << 5;

    // Prologue: start fetching K of the first tile with cp.async before staging Q (overlaps the two).
    bool cur_ok = prefill_load_stage<SLIDING>(sKV[0], k_cache, k_chunk, block_table, slot, start_pos, rows, g, kv_heads,
                                              head_dim, max_pages, k_start, t);
    cp_async_commit();

    // Stage Q for all 4 heads x 32 rows into sQ (8 coalesced uint4 loads per thread; tail rows zero).
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int idx = pass * PREFILL_NT + t;
        const int chunk = idx & 15;
        const int qrow = (idx >> 4) & 31;
        const int qhl = idx >> 9;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (qrow < n_rows) {
            const size_t off = (size_t)(r0 + qrow) * heads * head_dim + (size_t)(g * 4 + qhl) * head_dim + chunk * 8;
            v = *reinterpret_cast<const uint4*>(q + off);
        }
        sQ[qhl * (PREFILL_TILE_Q * PREFILL_C) + mma_chunk(qrow, chunk)] = v;
    }

    // Per-lane row bounds (rows rowA / rowB of the tile; inactive rows get the empty range [1, 0]).
    const int rowA = q_half * 16 + group, rowB = rowA + 8;
    const bool okA = rowA < n_rows, okB = rowB < n_rows;
    const int pA = start_pos + r0 + rowA, pB = start_pos + r0 + rowB;
    const int loA = window > 0 ? (pA - window + 1 > 0 ? pA - window + 1 : 0) : 0;
    const int loB = window > 0 ? (pB - window + 1 > 0 ? pB - window + 1 : 0) : 0;
    const int rloA = okA ? loA : 1, rpA = okA ? pA : 0;
    const int rloB = okB ? loB : 1, rpB = okB ? pB : 0;

    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i][0] = 0.f;
        acc[i][1] = 0.f;
        acc[i][2] = 0.f;
        acc[i][3] = 0.f;
    }

    const float scale2 = scale * LOG2E;
    const uint4* sQh = &sQ[hl * (PREFILL_TILE_Q * PREFILL_C) + q_half * 16 * PREFILL_C];
    bool full_prev = false;  // CTA-uniform: a FULL_VALID tile has run, so mA / mB are finite from here on
    for (int k0 = k_start; k0 <= p_last; k0 += PREFILL_TILE_K) {
        // k0 is always in [0, 2^31) so kz is 0; the otherwise-dead dependency on k0 keeps ptxas from hoisting the 8
        // swizzled ldmatrix addresses out of the key loop (which spilled 24 B under the 128-register 2-CTA/SM bound).
        const int kz = k0 >> 31;
        // qz is always 0 (k0 >= 0) but is loop-variant, so folding it into the XOR swizzle keeps ptxas from hoisting
        // the 8 sQ ldmatrix addresses out of the key loop (which spilled 28 B in the SLIDING=true 128-reg variant).
        const int qz = kz;
        // V of the current tile into sKV[1] (in flight while QK^T runs on sKV[0]).
        prefill_load_stage<SLIDING>(sKV[1] + kz, v_cache, v_chunk, block_table, slot, start_pos, rows, g, kv_heads,
                                    head_dim, max_pages, k0, t);
        cp_async_commit();
        cp_async_wait<1>();  // K of k0 ready in sKV[0]
        __syncthreads();
        uint32_t pa0[4], pa1[4];
        // Uniform CTA-wide interior-tile test: every row in the 32-row tile has all 32 keys of this tile in its
        // causal [lo, p] range (98% of the 32K full-attention tiles). The fast path has no per-row mask build, no
        // -INFINITY selects and no all-masked `act` checks.
        const bool tile_full = cur_ok && full_rows && k0 >= lo_last && k0 + (PREFILL_TILE_K - 1) <= p_first;
        if (tile_full) {
            if (full_prev)
                prefill_mma_qk_softmax<true, true>(sQh + kz, sKV[0] + kz, cur_ok, k0, rpA, rloA, rpB, rloB, lane, mt, tid,
                                                   scale2, qz, mA, lA, mB, lB, acc, pa0, pa1);
            else
                prefill_mma_qk_softmax<true, false>(sQh + kz, sKV[0] + kz, cur_ok, k0, rpA, rloA, rpB, rloB, lane, mt, tid,
                                                    scale2, qz, mA, lA, mB, lB, acc, pa0, pa1);
            full_prev = true;
        } else {
            prefill_mma_qk_softmax<false, false>(sQh + kz, sKV[0] + kz, cur_ok, k0, rpA, rloA, rpB, rloB, lane, mt, tid,
                                                 scale2, qz, mA, lA, mB, lB, acc, pa0, pa1);
        }
        cp_async_wait<0>();  // V of k0 ready in sKV[1]
        __syncthreads();
        const int k_next = k0 + PREFILL_TILE_K;
        bool next_ok = cur_ok;
        if (k_next <= p_last) {
            next_ok = prefill_load_stage<SLIDING>(sKV[0] + kz, k_cache, k_chunk, block_table, slot, start_pos, rows, g,
                                                  kv_heads, head_dim, max_pages, k_next, t);
            cp_async_commit();
        }
        // PV runs from sKV[1] while K of the next tile streams into sKV[0].
        prefill_mma_pv(sKV[1] + kz, pa0, pa1, lane, mt, acc);
        __syncthreads();  // all warps done reading sKV[1] before the next V cp.async overwrites it
        cur_ok = next_ok;
    }

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d0 = 8 * i + 2 * tid;
        if (okA) {
            u16* oA = out + (size_t)(r0 + rowA) * heads * head_dim + (size_t)h * head_dim + d0;
            *reinterpret_cast<u32*>(oA) =
                lA > 0.f ? pack_bf16x2(f2bf(acc[i][0] / lA), f2bf(acc[i][1] / lA)) : 0u;
        }
        if (okB) {
            u16* oB = out + (size_t)(r0 + rowB) * heads * head_dim + (size_t)h * head_dim + d0;
            *reinterpret_cast<u32*>(oB) =
                lB > 0.f ? pack_bf16x2(f2bf(acc[i][2] / lB), f2bf(acc[i][3] / lB)) : 0u;
        }
    }
}

inline bool bad_ptr(const void* p, int rows) { return rows > 0 && p == nullptr; }

inline unsigned blocks_for(long long n, int nt) { return (unsigned)((n + nt - 1) / nt); }

template <int DPL, int GRP>
void launch_gqa_split(const void* q, const void* k_cache, const void* v_cache, const void* block_table, const void* slots,
                      const void* pos, const void* tree_k, const void* tree_v, const void* path_table, void* ws, int rows,
                      int heads, int kv_heads, int head_dim, int window, int max_pages, int n_slots, int ctx_len, int ring,
                      float scale, int splits, cudaStream_t st) {
    const long long tiles = (long long)rows * kv_heads * splits;
    gqa_attn_split_k<DPL, GRP><<<blocks_for(tiles, SPLIT_WARPS), SPLIT_NT, 0, st>>>(
        (const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const int*)block_table, (const int*)slots, (const int*)pos,
        (const u16*)tree_k, (const u16*)tree_v, (const int*)path_table, (float*)ws, rows, heads, kv_heads, head_dim, window,
        max_pages, n_slots, ctx_len, ring, scale, splits);
}

}  // namespace

// ------------------------------------------------------------------------------------------------- launchers

// y = bf16((x * inv) * gamma), inv = 1 / sqrt(mean(x^2) + eps): x, y bf16 [rows, dim] (y may alias x), gamma bf16 [dim].
GB_EXPORT int gb_lfm3_rmsnorm(const void* x, const void* gamma, void* y, int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0 || !(eps > 0.0f)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows) || gamma == nullptr) return ERR_INVALID;
    rmsnorm_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)gamma, (u16*)y, dim, eps);
    return GB_CHECK_LAUNCH();
}

// resid[r] = bf16(bf16(resid[r]) + bf16(rmsnorm(x[r], gamma))): x bf16 [rows, dim], gamma bf16 [dim], resid bf16 [rows, dim].
GB_EXPORT int gb_lfm3_rmsnorm_add(const void* x, const void* gamma, void* resid, int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0 || !(eps > 0.0f)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(resid, rows) || gamma == nullptr) return ERR_INVALID;
    rmsnorm_add_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)gamma, (u16*)resid, dim, eps);
    return GB_CHECK_LAUNCH();
}

// resid[r] = bf16(bf16(resid[r]) + bf16(rmsnorm(x[r], gamma1))); normed[r] = bf16((resid[r] * inv) * gamma2[r]):
// bit for bit gb_lfm3_rmsnorm_add then gb_lfm3_rmsnorm on the new residual, in one launch. normed must not alias resid.
GB_EXPORT int gb_lfm3_rmsnorm_add_norm(const void* x, const void* gamma1, void* resid, const void* gamma2, void* normed,
                                       int rows, int dim, float eps, void* stream) {
    if (rows < 0 || dim <= 0 || !(eps > 0.0f)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(resid, rows) || bad_ptr(normed, rows) || gamma1 == nullptr || gamma2 == nullptr) return ERR_INVALID;
    rmsnorm_add_norm_k<<<rows, NORM_NT, 0, gb_stream(stream)>>>((const u16*)x, (const u16*)gamma1, (u16*)resid,
                                                               (const u16*)gamma2, (u16*)normed, dim, eps);
    return GB_CHECK_LAUNCH();
}

// 7-tap causal depthwise short conv (chain). n_seq sequences: sequence i owns rows row_seq_off[i] .. + row_seq_len[i] - 1
// and state row slots[i] of state [state_slots, 6, channels]. undo_buf (optional) bf16 [n_seq * 6 + rows, channels]:
// old state rows seq * 6 + k, then u rows n_seq * 6 + row. y bf16 [rows, channels].
GB_EXPORT int gb_lfm3_conv7_forward(const void* bcx, const void* weight, void* state, void* y, void* undo_buf, const void* slots,
                                    const void* row_seq_off, const void* row_seq_len, int n_seq, int channels, int state_slots,
                                    void* stream) {
    if (n_seq < 0 || channels <= 0 || state_slots < 0) return ERR_INVALID;
    if (n_seq == 0) return 0;
    if (bcx == nullptr || weight == nullptr || state == nullptr || y == nullptr || slots == nullptr || row_seq_off == nullptr ||
        row_seq_len == nullptr)
        return ERR_INVALID;
    const int wgroups = conv7_vec4_ok(channels, bcx, state, y, undo_buf) ? (channels >> 2) : channels;
    conv7_forward_k<<<dim3(blocks_for(wgroups, WARP_NT), (unsigned)n_seq), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (const u16*)weight, (u16*)state, (u16*)y, (u16*)undo_buf, (const int*)slots, (const int*)row_seq_off,
        (const int*)row_seq_len, n_seq, channels, state_slots);
    return GB_CHECK_LAUNCH();
}

// 2D parallel prefill short conv: bcx bf16 [rows, 3 * channels], w bf16 [channels, 7], state bf16 [state_slots, 6,
// channels] (read by every tile, rewritten after the grid by conv7_state_commit_k), y bf16 [rows, channels], slot the
// single sequence slot. 0-ULP bit-identical to gb_lfm3_conv7_forward with n_seq = 1 and undo = nullptr (see
// conv7_prefill_k); the uint2 path (channels % 4 == 0, 8 B aligned) uses grid (ceil(channels / 512), ceil(rows / 32))
// (4 x 128 = 512 CTAs at 4096 rows), the scalar fallback grid (ceil(channels / 128), ceil(rows / 32)).
GB_EXPORT int gb_lfm3_conv7_prefill(const void* bcx, const void* weight, void* state, void* y, int slot, int rows,
                                    int channels, int state_slots, void* stream) {
    if (rows < 0 || channels <= 0 || state_slots <= 0 || slot < 0 || slot >= state_slots) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(bcx, rows) || bad_ptr(y, rows) || weight == nullptr || state == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    if (conv7_vec4_ok(channels, bcx, state, y, nullptr))
        conv7_prefill_k<4><<<dim3(blocks_for(channels, 512), blocks_for(rows, 32)), 128, 0, st>>>(
            (const u16*)bcx, (const u16*)weight, (const u16*)state, (u16*)y, slot, rows, channels);
    else
        conv7_prefill_k<1><<<dim3(blocks_for(channels, 128), blocks_for(rows, 32)), 128, 0, st>>>(
            (const u16*)bcx, (const u16*)weight, (const u16*)state, (u16*)y, slot, rows, channels);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    conv7_state_commit_k<<<blocks_for(channels, 256), 256, 0, st>>>((const u16*)bcx, (u16*)state, slot, rows, channels);
    return GB_CHECK_LAUNCH();
}

// Zero-replay prefix rewind: state[slots[i]] becomes the undo window rows [seq_keep[i], seq_keep[i] + 6).
GB_EXPORT int gb_lfm3_conv7_rewind(const void* undo_buf, void* state, const void* slots, const void* row_seq_off,
                                   const void* seq_keep, int n_seq, int channels, int state_slots, void* stream) {
    if (n_seq < 0 || channels <= 0 || state_slots < 0) return ERR_INVALID;
    if (n_seq == 0) return 0;
    if (undo_buf == nullptr || state == nullptr || slots == nullptr || row_seq_off == nullptr || seq_keep == nullptr) return ERR_INVALID;
    conv7_rewind_k<<<dim3(blocks_for((long long)CONV_STATE * channels, NORM_NT), (unsigned)n_seq), NORM_NT, 0, gb_stream(stream)>>>(
        (const u16*)undo_buf, (u16*)state, (const int*)slots, (const int*)row_seq_off, (const int*)seq_keep, n_seq, channels,
        state_slots);
    return GB_CHECK_LAUNCH();
}

// Exact tree-verify 7-tap causal depthwise short conv: bcx bf16 [rows, 3 * channels], weight bf16 [channels, 7],
// committed_state bf16 [state_slots, 6, channels] (read-only), parents i32 [rows] (-1 root), y bf16 [rows, channels].
GB_EXPORT int gb_lfm3_conv7_tree(const void* bcx, const void* weight, const void* committed_state, const void* parents, void* y,
                                 int rows, int channels, int slot, int state_slots, void* stream) {
    if (rows < 0 || rows > MAX_NODES || channels <= 0 || state_slots < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(bcx, rows) || bad_ptr(y, rows) || weight == nullptr || committed_state == nullptr || parents == nullptr) return ERR_INVALID;
    const int wgroups = conv7_vec4_ok(channels, bcx, committed_state, y, nullptr) ? (channels >> 2) : channels;
    conv7_tree_k<<<blocks_for((long long)rows * wgroups, NORM_NT), NORM_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (const u16*)weight, (const u16*)committed_state, (const int*)parents, (u16*)y, rows, channels, slot,
        state_slots);
    return GB_CHECK_LAUNCH();
}

// Shift committed_state[slot] by the winning root-to-leaf path (bcx row indices, root first).
GB_EXPORT int gb_lfm3_conv7_commit_path(const void* bcx, void* committed_state, const void* path, int keep, int slot, int channels,
                                        int state_slots, void* stream) {
    if (keep < 0 || channels <= 0 || channels > COMMIT_MAX_CH || state_slots < 0) return ERR_INVALID;
    if (state_slots == 0) return 0;
    if (bcx == nullptr || committed_state == nullptr || (keep > 0 && path == nullptr)) return ERR_INVALID;
    const int ng = ((channels & 3) == 0) ? (channels >> 2) : channels;
    conv7_commit_path_k<<<blocks_for(ng, COMMIT_NT), COMMIT_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (u16*)committed_state, (const int*)path, keep, slot, channels, state_slots);
    return GB_CHECK_LAUNCH();
}

// All conv layers' path shift in ONE launch: bcx_ptrs / cstate_ptrs are device arrays of n_layers u64 pointers
// (`const u16*` and `u16*`); grid (blocks_for(channels / 4 or channels, COMMIT_NT), n_layers).
GB_EXPORT int gb_lfm3_conv7_commit_path_all(const void* bcx_ptrs, const void* cstate_ptrs, int n_layers, const void* path,
                                            int keep, int slot, int channels, int state_slots, void* stream) {
    if (n_layers < 0 || keep < 0 || channels <= 0 || channels > COMMIT_MAX_CH || state_slots < 0) return ERR_INVALID;
    if (n_layers == 0 || state_slots == 0) return 0;
    if (bcx_ptrs == nullptr || cstate_ptrs == nullptr || (keep > 0 && path == nullptr)) return ERR_INVALID;
    const int ng = ((channels & 3) == 0) ? (channels >> 2) : channels;
    conv7_commit_path_all_k<<<dim3(blocks_for(ng, COMMIT_NT), (unsigned)n_layers), COMMIT_NT, 0, gb_stream(stream)>>>(
        (const uint64_t*)bcx_ptrs, (const uint64_t*)cstate_ptrs, n_layers, (const int*)path, keep, slot, channels,
        state_slots);
    return GB_CHECK_LAUNCH();
}

// QK RMSNorm + RoPE + KV write. q_in bf16 [rows, heads, head_dim], k_in / v_in bf16 [rows, kv_heads, head_dim],
// q_gamma / k_gamma bf16 [head_dim]; q_out / k_out / v_out row-indexed copies (may alias q_in / k_in / v_in). pos i32
// [rows] logical positions (a negative position copies the raw input). mode 0 paged (block_table [n_slots, max_pages],
// k_cache / v_cache bf16 [pages, 256, kv_heads, head_dim]), mode 1 ring (k_cache / v_cache bf16 [n_slots, 512, kv_heads,
// head_dim]), mode 2 tree scratch (k_cache / v_cache bf16 [rows, kv_heads, head_dim]); slots i32 [rows] (unused at mode 2).
// rotary_pairs = 32, theta = 1e6 for full_attention (zero-tail partial RoPE); 64, 1e4 for sliding_attention.
GB_EXPORT int gb_lfm3_qk_rope_kv_write(const void* q_in, const void* k_in, const void* v_in, const void* q_gamma,
                                       const void* k_gamma, void* q_out, void* k_out, void* v_out, const void* pos,
                                       const void* slots, const void* block_table, void* k_cache, void* v_cache, int rows,
                                       int heads, int kv_heads, int head_dim, int max_pages, int n_slots, int rotary_pairs,
                                       float theta, float eps, int mode, void* stream) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || (head_dim != 128 && head_dim != 64)) return ERR_INVALID;
    if (rotary_pairs < 0 || rotary_pairs > head_dim / 2 || !(theta > 0.0f) || !(eps > 0.0f) || mode < 0 || mode > 3) return ERR_INVALID;
    if (mode == 0 && block_table == nullptr) return ERR_INVALID;
    if (mode != 2 && mode != 3 && slots == nullptr) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(q_in, rows) || bad_ptr(k_in, rows) || bad_ptr(v_in, rows) || q_gamma == nullptr || k_gamma == nullptr ||
        bad_ptr(q_out, rows) || bad_ptr(k_out, rows) || bad_ptr(v_out, rows) || pos == nullptr)
        return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    qk_rope_q_k<<<blocks_for((long long)rows * heads, HEADS_PER_CTA), WARP_NT, 0, st>>>(
        (const u16*)q_in, (const u16*)q_gamma, (u16*)q_out, (const int*)pos, rows, heads, head_dim, rotary_pairs, theta, eps);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    qk_rope_kv_k<<<blocks_for((long long)rows * kv_heads, HEADS_PER_CTA), WARP_NT, 0, st>>>(
        (const u16*)k_in, (const u16*)v_in, (const u16*)k_gamma, (u16*)k_out, (u16*)v_out, (const int*)pos, (const int*)slots,
        (const int*)block_table, mode == 3 ? nullptr : (u16*)k_cache, mode == 3 ? nullptr : (u16*)v_cache, rows, kv_heads,
        head_dim, max_pages, n_slots, rotary_pairs, theta, eps, mode);
    return GB_CHECK_LAUNCH();
}

// SWA prefill ring tail commit: copy the last n_keep = min(rows, RING) rows of k_rows / v_rows bf16 [rows, kv_heads,
// head_dim] (qk_rope_kv_write mode 3 outputs) into the sliding ring k_cache / v_cache [n_slots, 512, kv_heads,
// head_dim] of `slot` at logical positions start_pos + r (ring row (start_pos + r) % 512). Coalesced uint4 copies.
GB_EXPORT int gb_lfm3_swa_ring_commit_tail(const void* k_rows, const void* v_rows, void* k_cache, void* v_cache, int slot,
                                           int start_pos, int rows, int kv_heads, int head_dim, int n_slots, void* stream) {
    if (rows < 0 || start_pos < 0 || kv_heads <= 0 || (head_dim != 128 && head_dim != 64) || n_slots <= 0 || slot < 0 ||
        slot >= n_slots)
        return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(k_rows, rows) || bad_ptr(v_rows, rows) || k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    const int n_keep = rows < RING ? rows : RING;
    const long long total = (long long)n_keep * kv_heads * (head_dim >> 3);
    swa_ring_commit_tail_k<<<blocks_for(total, KV_COMMIT_NT), KV_COMMIT_NT, 0, gb_stream(stream)>>>(
        (const u16*)k_rows, (const u16*)v_rows, (u16*)k_cache, (u16*)v_cache, slot, start_pos, rows, kv_heads, head_dim);
    return GB_CHECK_LAUNCH();
}

// GQA attention: q bf16 [rows, heads, head_dim], out bf16 [rows, heads, head_dim]. Committed KV in k_cache / v_cache
// (ring = 0: paged with block_table [n_slots, max_pages], pages of 256 tokens; ring = 1: [n_slots, 512, kv_heads,
// head_dim]), slots i32 [rows] or null (tree mode only), pos i32 [rows]. Tree mode: tree_k / tree_v bf16 [rows, kv_heads,
// head_dim] node-indexed scratch, path_table i32 [rows * 128] (root-to-row paths, -1 padded), ctx_len the committed length;
// ctx_len == -1 (Rust usize::MAX) reads the committed length on device from pos[0], so the launch is position-independent
// and CUDA-graphable. window 0 = full causal, 256 = sliding. scale = head_dim^-0.5. Grid: rows * heads CTAs (one per
// (row, head), 8 warps splitting the key range).
GB_EXPORT int gb_lfm3_gqa_attn(const void* q, const void* k_cache, const void* v_cache, const void* block_table, const void* slots,
                               const void* pos, const void* tree_k, const void* tree_v, const void* path_table, void* out, int rows,
                               int heads, int kv_heads, int head_dim, int window, int max_pages, int n_slots, int ctx_len, int ring,
                               float scale, void* stream) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0) return ERR_INVALID;
    if (head_dim != 128 && head_dim != 64) return ERR_INVALID;
    if (window < 0 || max_pages < 0 || n_slots < 0 || ctx_len < -1 || (ring != 0 && ring != 1)) return ERR_INVALID;
    if (ring == 0 && block_table == nullptr) return ERR_INVALID;
    if (tree_k != nullptr || tree_v != nullptr) {
        if (tree_k == nullptr || tree_v == nullptr || path_table == nullptr) return ERR_INVALID;
        if (rows > MAX_NODES) return ERR_INVALID;  // tree windows hold at most MAX_NODES rows
    }
    if (rows == 0) return 0;
    if (bad_ptr(q, rows) || bad_ptr(out, rows) || pos == nullptr) return ERR_INVALID;
    if (k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    // Per-(row, head) fast kernel (8 warps splitting the row's key range): the Wave-14 serial/short path and the
    // REXL3_LFM3_ATTN_MODE=legacy fallback (115.6 tok/s serial); the 16Q/4KV/head_dim-128 model's tensor-core
    // shared-KV kernel is gb_lfm3_gqa_attn_tree_mma (needs a float workspace).
    const unsigned grid = (unsigned)((long long)rows * heads);
    gqa_attn_k<<<grid, ATTN_NT, 0, st>>>(
        (const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const int*)block_table, (const int*)slots,
        (const int*)pos, (const u16*)tree_k, (const u16*)tree_v, (const int*)path_table, (u16*)out, rows, heads,
        kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale);
    return GB_CHECK_LAUNCH();
}

// Causal FlashAttention-2 prefill (GQA-4, mma.m16n8k16): q bf16 [rows, heads, head_dim] (QK-normed + roped), out bf16
// [rows, heads, head_dim]. head_dim == 128 and heads == 4 * kv_heads. Single slot `slot` (< state_slots), logical
// positions start_pos .. start_pos + rows - 1, causal (window = 0) or sliding (window = 256; lo = max(0, p - window + 1)).
// ring == 0: keys come from the paged full cache k_cache / v_cache via block_table [state_slots, max_pages] (pages of
// 256 tokens, k_chunk / v_chunk ignored). ring == 1: sliding ring [state_slots, 512, kv_heads, head_dim] holding the
// history j < start_pos and the row-indexed chunk k_chunk / v_chunk [rows, kv_heads, head_dim] for j >= start_pos (no
// extra KV bytes; commit the tail afterwards with gb_lfm3_swa_ring_commit_tail). Grid = (ceil(rows / 32), kv_heads),
// 256 threads (8 warps = 4 query heads x 2 16-row query halves), 48 KiB shared memory (32 KiB XOR-swizzled Q read on
// the fly by ldmatrix4 + 16 KiB cp.async K/V ping-pong, TILE_K = 32 keys, one 32-key exp2 softmax block per tile),
// __launch_bounds__(256, 2) -> 2 CTAs/SM, no workspace. Outputs are 0-ULP identical across any chunk split of the same
// token stream.
GB_EXPORT int gb_lfm3_gqa_attn_prefill_mma(const void* q, const void* k_cache, const void* v_cache, const void* k_chunk,
                                           const void* v_chunk, const void* block_table, void* out, int slot, int start_pos,
                                           int rows, int heads, int kv_heads, int head_dim, int window, int max_pages,
                                           int state_slots, int ring, float scale, void* stream) {
    if (rows < 0 || start_pos < 0 || heads <= 0 || kv_heads <= 0 || head_dim != 128 || heads != 4 * kv_heads) return ERR_INVALID;
    if (window < 0 || max_pages < 0 || state_slots <= 0 || slot < 0 || slot >= state_slots || (ring != 0 && ring != 1))
        return ERR_INVALID;
    if (ring == 0 && block_table == nullptr) return ERR_INVALID;
    if (ring == 1 && (k_chunk == nullptr || v_chunk == nullptr)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(q, rows) || bad_ptr(out, rows) || k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    if (ring)
        gqa_attn_prefill_mma_k<true><<<dim3(blocks_for(rows, PREFILL_TILE_Q), (unsigned)kv_heads), PREFILL_NT, 0,
                                         gb_stream(stream)>>>(
            (const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const u16*)k_chunk, (const u16*)v_chunk,
            (const int*)block_table, (u16*)out, slot, start_pos, rows, heads, kv_heads, head_dim, window, max_pages,
            ring, scale);
    else
        gqa_attn_prefill_mma_k<false><<<dim3(blocks_for(rows, PREFILL_TILE_Q), (unsigned)kv_heads), PREFILL_NT, 0,
                                          gb_stream(stream)>>>(
            (const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const u16*)k_chunk, (const u16*)v_chunk,
            (const int*)block_table, (u16*)out, slot, start_pos, rows, heads, kv_heads, head_dim, window, max_pages,
            ring, scale);
    return GB_CHECK_LAUNCH();
}

// Tensor-core shared-KV split-K GQA-4 tree attention: the same contract as gb_lfm3_gqa_attn (including ctx_len == -1
// reading the committed length from device pos[0]) for the 16Q/4KV/head_dim-128 layers (heads == 4 * kv_heads,
// head_dim == 128). Absolute 16-key blocks, block b owned by split b % 12, plus a trailing 16-key tail (key j owned by
// split j % 12); 16-row tiles share each committed-prefix K/V load in shared memory and run mma.m16n8k16 on tensor
// cores, with partials merged in fixed split order 0..11. workspace float [rows * heads * 12 * (head_dim + 4)] (see
// gqa_attn_tree_mma_workspace_bytes on the Rust side); slot layout per split is (m, l, pad, pad, acc[0..head_dim]).
GB_EXPORT int gb_lfm3_gqa_attn_tree_mma(const void* q, const void* k_cache, const void* v_cache, const void* block_table,
                                        const void* slots, const void* pos, const void* tree_k, const void* tree_v,
                                        const void* path_table, void* out, int rows, int heads, int kv_heads, int head_dim,
                                        int window, int max_pages, int n_slots, int ctx_len, int ring, float scale,
                                        void* workspace, void* stream) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || head_dim != 128 || heads != 4 * kv_heads) return ERR_INVALID;
    if (window < 0 || max_pages < 0 || n_slots < 0 || ctx_len < -1 || (ring != 0 && ring != 1)) return ERR_INVALID;
    if (workspace == nullptr) return ERR_INVALID;
    if (ring == 0 && block_table == nullptr) return ERR_INVALID;
    if (tree_k != nullptr || tree_v != nullptr) {
        if (tree_k == nullptr || tree_v == nullptr || path_table == nullptr) return ERR_INVALID;
        if (rows > MAX_NODES) return ERR_INVALID;
    }
    if (rows == 0) return 0;
    if (bad_ptr(q, rows) || bad_ptr(out, rows) || pos == nullptr) return ERR_INVALID;
    if (k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    const unsigned row_tiles = (unsigned)((rows + TREE_MMA_TILE_ROWS - 1) / TREE_MMA_TILE_ROWS);
    gqa_attn_tree_mma_k<<<dim3((unsigned)TREE_MMA_SPLITS, (unsigned)kv_heads, row_tiles), TREE_MMA_NT, 0, st>>>(
        (const u16*)q, (const u16*)k_cache, (const u16*)v_cache, (const int*)block_table, (const int*)slots,
        (const int*)pos, (const u16*)tree_k, (const u16*)tree_v, (const int*)path_table, (float*)workspace, rows, heads,
        kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    gqa_attn_tree_merge_k<<<(unsigned)(((long long)rows * heads + TREE_MERGE_WARPS - 1) / TREE_MERGE_WARPS),
                             TREE_MERGE_WARPS * 32, 0, st>>>((const float*)workspace, (u16*)out, head_dim, TREE_MMA_SPLITS,
                                                             (int)((long long)rows * heads));
    return GB_CHECK_LAUNCH();
}

// Split-K GQA attention: the same contract as gb_lfm3_gqa_attn (including ctx_len == -1 from pos[0]) with the key range of
// each row split into `splits` contiguous pieces (split s owns [lo + n * s / splits, lo + n * (s + 1) / splits)); one warp
// per (row, kv_head, split) reads each K/V vector once for all query heads of the KV group, and a second kernel merges the
// splits in deterministic s = 0..splits-1 order. workspace float [rows * heads * splits * (head_dim + 4)] (see
// gb_lfm3_gqa_attn_split workspace size = gqa_attn_split_workspace_bytes on the Rust side). heads / kv_heads must be 1, 2, 4
// or 8.
GB_EXPORT int gb_lfm3_gqa_attn_split(const void* q, const void* k_cache, const void* v_cache, const void* block_table,
                                     const void* slots, const void* pos, const void* tree_k, const void* tree_v,
                                     const void* path_table, void* out, int rows, int heads, int kv_heads, int head_dim, int window,
                                     int max_pages, int n_slots, int ctx_len, int ring, float scale, int splits, void* workspace,
                                     void* stream) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0) return ERR_INVALID;
    if (head_dim != 128 && head_dim != 64) return ERR_INVALID;
    if (window < 0 || max_pages < 0 || n_slots < 0 || ctx_len < -1 || (ring != 0 && ring != 1)) return ERR_INVALID;
    if (splits <= 0 || workspace == nullptr) return ERR_INVALID;
    if (ring == 0 && block_table == nullptr) return ERR_INVALID;
    if (tree_k != nullptr || tree_v != nullptr) {
        if (tree_k == nullptr || tree_v == nullptr || path_table == nullptr) return ERR_INVALID;
        if (rows > MAX_NODES) return ERR_INVALID;
    }
    const int grp = heads / kv_heads;
    if (grp != 1 && grp != 2 && grp != 4 && grp != 8) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(q, rows) || bad_ptr(out, rows) || pos == nullptr) return ERR_INVALID;
    if (k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    if (head_dim == 128) {
        if (grp == 1) launch_gqa_split<4, 1>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else if (grp == 2) launch_gqa_split<4, 2>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else if (grp == 4) launch_gqa_split<4, 4>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else launch_gqa_split<4, 8>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
    } else {
        if (grp == 1) launch_gqa_split<2, 1>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else if (grp == 2) launch_gqa_split<2, 2>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else if (grp == 4) launch_gqa_split<2, 4>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
        else launch_gqa_split<2, 8>(q, k_cache, v_cache, block_table, slots, pos, tree_k, tree_v, path_table, workspace, rows, heads, kv_heads, head_dim, window, max_pages, n_slots, ctx_len, ring, scale, splits, st);
    }
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    gqa_attn_reduce_k<<<(unsigned)((long long)rows * heads), 128, 0, st>>>((const float*)workspace, (u16*)out, head_dim, splits);
    return GB_CHECK_LAUNCH();
}

// Copy the winning path's K/V rows (k_rows / v_rows [rows, kv_heads, head_dim]) into the committed cache: for j in
// 0 .. keep - 1, row path[j] goes to logical position base_pos + j of slot `slot` (ring = 0 paged, 1 ring).
GB_EXPORT int gb_lfm3_kv_commit_path(const void* k_rows, const void* v_rows, const void* path, int keep, int base_pos, int slot,
                                     const void* block_table, void* k_cache, void* v_cache, int kv_heads, int head_dim, int max_pages,
                                     int n_slots, int ring, void* stream) {
    if (keep < 0 || kv_heads <= 0 || (head_dim != 128 && head_dim != 64) || max_pages < 0 || n_slots < 0 ||
        (ring != 0 && ring != 1))
        return ERR_INVALID;
    if (ring == 0 && block_table == nullptr) return ERR_INVALID;
    if (keep == 0) return 0;
    if (k_rows == nullptr || v_rows == nullptr || path == nullptr || k_cache == nullptr || v_cache == nullptr) return ERR_INVALID;
    const int ng = head_dim / kv_commit_width(head_dim);
    kv_commit_path_k<<<blocks_for((long long)keep * kv_heads * ng, KV_COMMIT_NT), KV_COMMIT_NT, 0, gb_stream(stream)>>>(
        (const u16*)k_rows, (const u16*)v_rows, (const int*)path, keep, base_pos, slot, (const int*)block_table, (u16*)k_cache,
        (u16*)v_cache, kv_heads, head_dim, max_pages, n_slots, ring);
    return GB_CHECK_LAUNCH();
}

// All attention layers' path copy in ONE launch: the four pointer tables are device arrays of n_layers u64 pointers,
// is_ring is i32 [n_layers] (0 = paged full cache via block_table, 1 = 512-token sliding ring); grid
// (blocks_for(keep * kv_heads * head_dim / width, KV_COMMIT_NT), n_layers).
GB_EXPORT int gb_lfm3_kv_commit_path_all(const void* k_row_ptrs, const void* v_row_ptrs, const void* k_cache_ptrs,
                                         const void* v_cache_ptrs, const void* is_ring, int n_layers, const void* path,
                                         int keep, int base_pos, int slot, const void* block_table, int kv_heads,
                                         int head_dim, int max_pages, int state_slots, void* stream) {
    if (n_layers < 0 || keep < 0 || kv_heads <= 0 || (head_dim != 128 && head_dim != 64) || max_pages < 0 ||
        state_slots < 0)
        return ERR_INVALID;
    if (n_layers == 0 || keep == 0 || state_slots == 0) return 0;
    if (k_row_ptrs == nullptr || v_row_ptrs == nullptr || k_cache_ptrs == nullptr || v_cache_ptrs == nullptr ||
        is_ring == nullptr || path == nullptr || block_table == nullptr)
        return ERR_INVALID;
    const int ng = head_dim / kv_commit_width(head_dim);
    kv_commit_path_all_k<<<dim3(blocks_for((long long)keep * kv_heads * ng, KV_COMMIT_NT), (unsigned)n_layers),
                           KV_COMMIT_NT, 0, gb_stream(stream)>>>(
        (const uint64_t*)k_row_ptrs, (const uint64_t*)v_row_ptrs, (const uint64_t*)k_cache_ptrs,
        (const uint64_t*)v_cache_ptrs, (const int*)is_ring, n_layers, (const int*)path, keep, base_pos, slot,
        (const int*)block_table, kv_heads, head_dim, max_pages, state_slots);
    return GB_CHECK_LAUNCH();
}

// Fused SwiGLU + EXL3 rotate-in: out = rot_in(bf16(silu(gate) * up)) in the layout `forward_plan_prerotated` reads.
// gate / up bf16 [rows, hidden], suh fp16 [hidden] (the w2 layer's scale vector), hidden a multiple of 128.
// frag_layout 0: xh_out fp16 [rows, hidden] row-major (1..16 rows); 1: xh_out fp16 in rot_in_frag's mma A-fragment
// layout, ceil(rows/16) 16-row tiles (rows <= 64). Bit-for-bit glue::swiglu followed by gb_exl3_rotate_in(_frag).
GB_EXPORT int gb_lfm3_swiglu_rot_in_frag(const void* gate, const void* up, const void* suh, void* xh_out, int rows,
                                         int hidden, int frag_layout, void* stream) {
    if (rows < 0 || hidden <= 0 || (hidden & 127) != 0 || (frag_layout != 0 && frag_layout != 1)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (gate == nullptr || up == nullptr || suh == nullptr || xh_out == nullptr) return ERR_INVALID;
    if (frag_layout != 0 && rows > 64) return ERR_INVALID;
    const int m_rows = frag_layout != 0 ? ((rows + 15) & ~15) : rows;
    const int nblk = hidden / 128;
    const dim3 grid((unsigned)m_rows, (unsigned)((nblk + 3) / 4));
    swiglu_rot_in_frag_kernel<<<grid, WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)gate, (const u16*)up, (const half*)suh, (half*)xh_out, rows, hidden, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Fused RMSNorm (no residual add) + EXL3 rotate-in for n_out = 1: normed = bf16((x * inv) * gamma),
// xh_out = rot_in(bf16(normed * suh)) in frag_layout's layout (0: row-major, rows <= 16; 1: mma A-fragment, rows <= 64).
// Bits equal gb_lfm3_rmsnorm followed by gb_exl3_rotate_in(_frag) bit for bit. dim a multiple of 128, dim <= 16384.
GB_EXPORT int gb_lfm3_rmsnorm_rot_in(const void* x, const void* gamma, const void* suh, void* xh_out, int rows, int dim,
                                     float eps, int frag_layout, void* stream) {
    if (rows <= 0 || rows > 64 || dim <= 0 || (dim & 127) != 0 || dim > 16384 || !(eps > 0.0f) ||
        (frag_layout != 0 && frag_layout != 1))
        return ERR_INVALID;
    if (x == nullptr || gamma == nullptr || suh == nullptr || xh_out == nullptr) return ERR_INVALID;
    const int m_rows = frag_layout != 0 ? ((rows + 15) & ~15) : rows;
    rmsnorm_norm_rot_in_k<false><<<(unsigned)m_rows, NORM_NT, (size_t)dim * 2, gb_stream(stream)>>>(
        (const u16*)x, (const u16*)gamma, nullptr, nullptr, nullptr, 1, (const half*)suh, nullptr, nullptr,
        (half*)xh_out, nullptr, nullptr, rows, dim, eps, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Fused post-norm residual add + RMSNorm + EXL3 rotate-in for n_out = 1..3 weight inputs (in_proj / (w1, w3) / (q, k, v)
// / lm_head). resid = bf16(bf16(resid) + bf16(rmsnorm(x, gamma1))); normed = bf16((resid * inv2) * gamma2) (written to
// `normed` when non-null); xh[o] = rot_in(bf16(normed * suh[o])). Bit for bit gb_lfm3_rmsnorm_add_norm followed by
// gb_exl3_rotate_in(_frag) for each suh. dim a multiple of 128, dim <= 16384; rows 1..64.
GB_EXPORT int gb_lfm3_rmsnorm_add_norm_rot_in(const void* x, const void* gamma1, void* resid, const void* gamma2,
                                              void* normed, int n_out, const void* suh0, const void* suh1, const void* suh2,
                                              void* xh0, void* xh1, void* xh2, int rows, int dim, float eps,
                                              int frag_layout, void* stream) {
    if (rows <= 0 || rows > 64 || dim <= 0 || (dim & 127) != 0 || dim > 16384 || !(eps > 0.0f) || n_out < 1 ||
        n_out > 3 || (frag_layout != 0 && frag_layout != 1))
        return ERR_INVALID;
    if (x == nullptr || gamma1 == nullptr || resid == nullptr || gamma2 == nullptr) return ERR_INVALID;
    const void* suhs[3] = {suh0, suh1, suh2};
    void* xhs[3] = {xh0, xh1, xh2};
    for (int o = 0; o < n_out; ++o)
        if (suhs[o] == nullptr || xhs[o] == nullptr) return ERR_INVALID;
    const int m_rows = frag_layout != 0 ? ((rows + 15) & ~15) : rows;
    rmsnorm_norm_rot_in_k<true><<<(unsigned)m_rows, NORM_NT, (size_t)dim * 2, gb_stream(stream)>>>(
        (const u16*)x, (const u16*)gamma1, (u16*)resid, (const u16*)gamma2, (u16*)normed, n_out, (const half*)suh0,
        (const half*)suh1, (const half*)suh2, (half*)xh0, (half*)xh1, (half*)xh2, rows, dim, eps, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Fused attention output gate + EXL3 rotate-in for o_proj: attn_out bf16 [rows, heads, 128] scaled per head by
// bf16(sigmoid(dot(h_in[r], gate_proj[h]))) (identical to gb_lfm3_attn_head_gate), then rotated with suh into xh_out
// (frag_layout 0: row-major, rows <= 16; 1: mma A-fragment, rows <= 64). head_dim must be 128.
GB_EXPORT int gb_lfm3_gate_mul_rot_in(const void* h_in, const void* gate_proj, const void* attn_out, const void* suh,
                                      void* xh_out, int rows, int heads, int hidden, int head_dim, int frag_layout,
                                      void* stream) {
    if (rows <= 0 || rows > 64 || heads <= 0 || hidden <= 0 || head_dim != 128 || (frag_layout != 0 && frag_layout != 1))
        return ERR_INVALID;
    if (h_in == nullptr || gate_proj == nullptr || attn_out == nullptr || suh == nullptr || xh_out == nullptr) return ERR_INVALID;
    const int m_rows = frag_layout != 0 ? ((rows + 15) & ~15) : rows;
    const dim3 grid((unsigned)m_rows, (unsigned)((heads + 3) / 4));
    gate_mul_rot_in_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)h_in, (const u16*)gate_proj, (const u16*)attn_out, (const half*)suh, (half*)xh_out, rows, heads, hidden,
        head_dim, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Fused exact tree conv + EXL3 rotate-in for out_proj: bits equal gb_lfm3_conv7_tree followed by
// gb_exl3_rotate_in(_frag) on y with `suh`. channels a multiple of 128; rows 1..64; frag_layout as above.
GB_EXPORT int gb_lfm3_conv7_tree_rot_in(const void* bcx, const void* weight, const void* committed_state, const void* parents,
                                        const void* suh, void* xh_out, int rows, int channels, int slot, int state_slots,
                                        int frag_layout, void* stream) {
    if (rows <= 0 || rows > 64 || channels <= 0 || (channels & 127) != 0 || state_slots <= 0 ||
        (frag_layout != 0 && frag_layout != 1))
        return ERR_INVALID;
    if (bcx == nullptr || weight == nullptr || committed_state == nullptr || parents == nullptr || suh == nullptr ||
        xh_out == nullptr)
        return ERR_INVALID;
    const int m_rows = frag_layout != 0 ? ((rows + 15) & ~15) : rows;
    const int nblk = channels / 128;
    const dim3 grid((unsigned)m_rows, (unsigned)((nblk + 3) / 4));
    conv7_tree_rot_in_k<<<grid, WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (const u16*)weight, (const u16*)committed_state, (const int*)parents, (const half*)suh,
        (half*)xh_out, rows, channels, slot, state_slots, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Fused chain conv (one sequence, uint2 path) + EXL3 rotate-in for out_proj: state / undo arithmetic bit for bit
// gb_lfm3_conv7_forward (n_seq = 1), y rotated in-register into xh_out. channels a multiple of 512; rows 1..64.
GB_EXPORT int gb_lfm3_conv7_forward_rot_in(const void* bcx, const void* weight, void* state, void* undo_buf,
                                           const void* slots, const void* row_seq_off, const void* row_seq_len,
                                           const void* suh, void* xh_out, int rows, int channels, int state_slots,
                                           int frag_layout, void* stream) {
    if (rows <= 0 || rows > 64 || channels <= 0 || (channels & 511) != 0 || state_slots <= 0 ||
        (frag_layout != 0 && frag_layout != 1))
        return ERR_INVALID;
    if (bcx == nullptr || weight == nullptr || state == nullptr || slots == nullptr || row_seq_off == nullptr ||
        row_seq_len == nullptr || suh == nullptr || xh_out == nullptr)
        return ERR_INVALID;
    conv7_forward_rot_in_k<<<dim3((unsigned)(channels / 512), 1), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (const u16*)weight, (u16*)state, (u16*)undo_buf, (const int*)slots, (const int*)row_seq_off,
        (const int*)row_seq_len, (const half*)suh, (half*)xh_out, rows, channels, state_slots, frag_layout);
    return GB_CHECK_LAUNCH();
}

// Greedy per-row argmax of bf16 logits [rows, vocab]: out_ids / out_vals i32 / f32 [rows]. One launch, no workspace;
// bit-identical to glue::topk with count 1 (value DESC, id ASC; NaN -> -inf, -0 -> +0).
GB_EXPORT int gb_lfm3_argmax_bf16(const void* logits, void* out_ids, void* out_vals, int rows, int vocab, void* stream) {
    if (rows < 0 || vocab <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(logits, rows) || bad_ptr(out_ids, rows) || bad_ptr(out_vals, rows)) return ERR_INVALID;
    argmax_bf16_k<<<rows, ARGMAX_NT, 0, gb_stream(stream)>>>((const u16*)logits, (int*)out_ids, (float*)out_vals, vocab);
    return GB_CHECK_LAUNCH();
}

// Same argmax via the 2-stage split-K path: `workspace` is at least rows * ARGMAX_SPLITS * 8 bytes (one u64 ordered key
// per (row, split)), grid = (ARGMAX_SPLITS, rows) + a one-warp-per-row reduce. Bit-identical to gb_lfm3_argmax_bf16.
GB_EXPORT int gb_lfm3_argmax_bf16_ws(const void* logits, void* out_ids, void* out_vals, void* workspace, int rows, int vocab,
                                     void* stream) {
    if (rows < 0 || vocab <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(logits, rows) || bad_ptr(out_ids, rows) || bad_ptr(out_vals, rows) || workspace == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    argmax_bf16_part_k<<<dim3((unsigned)ARGMAX_SPLITS, (unsigned)rows), ARGMAX_PART_NT, 0, st>>>(
        (const u16*)logits, (unsigned long long*)workspace, vocab);
    int rc = GB_CHECK_LAUNCH();
    if (rc != 0) return rc;
    argmax_bf16_reduce_k<<<(unsigned)rows, 32, 0, st>>>((const unsigned long long*)workspace, (int*)out_ids,
                                                        (float*)out_vals, ARGMAX_SPLITS);
    return GB_CHECK_LAUNCH();
}

// Per-head sigmoid attention output gate: attn_out[r, h, :] *= sigmoid(dot(h_in[r], gate_proj[h])) in place.
// h_in bf16 [rows, hidden], gate_proj bf16 [heads, hidden], attn_out bf16 [rows, heads, head_dim] (head_dim % 32 == 0).
GB_EXPORT int gb_lfm3_attn_head_gate(const void* h_in, const void* gate_proj, void* attn_out, int rows, int heads, int hidden,
                                     int head_dim, void* stream) {
    if (rows < 0 || heads <= 0 || hidden <= 0 || head_dim <= 0 || head_dim % 32 != 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(h_in, rows) || bad_ptr(attn_out, rows) || gate_proj == nullptr) return ERR_INVALID;
    attn_head_gate_k<<<blocks_for((long long)rows * heads, HEADS_PER_CTA), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)h_in, (const u16*)gate_proj, (u16*)attn_out, rows, heads, hidden, head_dim);
    return GB_CHECK_LAUNCH();
}

// Vision gated 3x3 depthwise spatial conv: bcx bf16 [rows, 3 * channels], weight bf16 [channels, 3, 3], y bf16
// [rows, channels]; frame_off i32 [n_frames + 1] token offsets, frame_h / frame_w i32 [n_frames] (even). rows total rows.
GB_EXPORT int gb_lfm3_vision_conv2d(const void* bcx, const void* weight, void* y, const void* frame_off, const void* frame_h,
                                    const void* frame_w, int rows, int n_frames, int channels, void* stream) {
    if (rows < 0 || n_frames < 0 || channels <= 0 || channels > 8192) return ERR_INVALID;
    if (n_frames == 0 || rows == 0) return 0;
    if (bad_ptr(bcx, rows) || bad_ptr(y, rows) || weight == nullptr || frame_off == nullptr || frame_h == nullptr ||
        frame_w == nullptr)
        return ERR_INVALID;
    vision_conv2d_k<<<dim3(blocks_for((long long)rows * channels, NORM_NT), (unsigned)n_frames), NORM_NT, 0, gb_stream(stream)>>>(
        (const u16*)bcx, (const u16*)weight, (u16*)y, (const int*)frame_off, (const int*)frame_h, (const int*)frame_w, channels);
    return GB_CHECK_LAUNCH();
}

// Vision QK RMSNorm + axial 2D RoPE: q_in bf16 [rows, heads, head_dim], k_in bf16 [rows, kv_heads, head_dim], gamma bf16
// [head_dim], pos_h / pos_w i32 [rows], head_dim 64 (or 128 for the same split-half layout).
GB_EXPORT int gb_lfm3_vision_qk_axial_rope(const void* q_in, const void* k_in, const void* q_gamma, const void* k_gamma, void* q_out,
                                           void* k_out, const void* pos_h, const void* pos_w, int rows, int heads, int kv_heads,
                                           int head_dim, float eps, float theta, void* stream) {
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || head_dim != VIS_HEAD_DIM || !(eps > 0.0f) || !(theta > 0.0f)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(q_in, rows) || bad_ptr(k_in, rows) || bad_ptr(q_out, rows) || bad_ptr(k_out, rows) || q_gamma == nullptr ||
        k_gamma == nullptr || pos_h == nullptr || pos_w == nullptr)
        return ERR_INVALID;
    const long long warps = (long long)rows * (heads + kv_heads);
    vision_qk_axial_rope_k<<<blocks_for(warps, HEADS_PER_CTA), WARP_NT, 0, gb_stream(stream)>>>(
        (const u16*)q_in, (const u16*)k_in, (const u16*)q_gamma, (const u16*)k_gamma, (u16*)q_out, (u16*)k_out,
        (const int*)pos_h, (const int*)pos_w, rows, heads, kv_heads, head_dim, eps, theta);
    return GB_CHECK_LAUNCH();
}

// Vision per-frame bidirectional GQA: q bf16 [rows, heads, head_dim], k / v bf16 [rows, kv_heads, head_dim], out bf16
// [rows, heads, head_dim]; frame_off i32 [n_frames + 1]; scale 64^-0.5. The LFM3-VL-2B geometry (head_dim == 64,
// heads == 2 * kv_heads) runs the tensor-core vision_bidir_attn_mma_k (32x64 tiles, mma.m16n8k16, exp2 softmax);
// every other shape falls back to the coalesced per-(row, head) vision_bidir_attn_k.
GB_EXPORT int gb_lfm3_vision_bidir_attn(const void* q, const void* k, const void* v, void* out, const void* frame_off, int rows,
                                        int n_frames, int heads, int kv_heads, int head_dim, float scale, void* stream) {
    if (rows < 0 || n_frames <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || (head_dim != 64 && head_dim != 128))
        return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(q, rows) || bad_ptr(k, rows) || bad_ptr(v, rows) || bad_ptr(out, rows) || frame_off == nullptr) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    if (head_dim == VIS_HEAD_DIM && heads == 2 * kv_heads) {
        vision_bidir_attn_mma_k<<<dim3(blocks_for(rows, VIS_TILE_Q), (unsigned)kv_heads), VIS_NT, 0, st>>>(
            (const u16*)q, (const u16*)k, (const u16*)v, (const int*)frame_off, (u16*)out, rows, n_frames, heads,
            kv_heads, head_dim, scale);
    } else {
        vision_bidir_attn_k<<<(unsigned)((long long)rows * heads), ATTN_NT, 0, st>>>(
            (const u16*)q, (const u16*)k, (const u16*)v, (const int*)frame_off, (u16*)out, rows, n_frames, heads, kv_heads,
            head_dim, scale);
    }
    return GB_CHECK_LAUNCH();
}

// Projector norm / activation. mode 0: LayerNorm (weight + bias, eps, bf16 out); 1: exact GELU (weight / bias ignored);
// 2: LayerNorm then exact GELU. x / y bf16 [rows, dim]; weight / bias bf16 [dim] (mode 1 may pass null).
GB_EXPORT int gb_lfm3_layernorm_gelu(const void* x, const void* weight, const void* bias, void* y, int rows, int dim, float eps,
                                     int mode, void* stream) {
    if (rows < 0 || dim <= 0 || mode < 0 || mode > 2) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(x, rows) || bad_ptr(y, rows)) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    if (mode == 1) {
        gelu_k<<<blocks_for((long long)rows * dim, NORM_NT), NORM_NT, 0, st>>>((const u16*)x, (u16*)y, (long long)rows * dim);
        return GB_CHECK_LAUNCH();
    }
    if (!(eps > 0.0f) || weight == nullptr || bias == nullptr) return ERR_INVALID;
    layernorm_k<<<rows, NORM_NT, 0, st>>>((const u16*)x, (const u16*)weight, (const u16*)bias, (u16*)y, dim, eps, mode == 2 ? 1 : 0);
    return GB_CHECK_LAUNCH();
}
