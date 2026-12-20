// gb-nvcc: --fmad=false
// Muse-Glimmer-1.5-30B (`muse_glimmer`) custom ops that the dense REXL3 kernels do not cover: the paged + sliding-window ring
// KV write over bf16 or q4 records, GQA causal attention (32 query / 2 KV heads of 128; general over heads % kv_heads == 0)
// with an optional sigmoid output gate, and the scaled logit softcap. The model's other ops reuse `glue.cu` (gb_embed,
// gb_rmsnorm, gb_attn_prep, gb_swiglu, gb_add, gb_topk_valid), `exl3_linear.cu` and `dflash2.cu`.
//
// The Rust host mirror and tests live in crates/cuda/src/muse_glimmer.rs and crates/cuda/tests/muse_glimmer_exact.rs; their
// formulas are the same as these kernels'. Compiled with --fmad=false: every `a * b + c` below is two separately rounded ops,
// so the host mirror with the same order reproduces the bits.
//
// ROW INVARIANCE: a row's output bits depend on that row's (q, gate, pos, slot) and its slot's K/V pages alone. One warp
// owns each (row, kv head) of the write and each (row, head, slice) / (row, head) of the attention in the legacy path;
// for heads / kv_heads == 16 (Muse-Glimmer 32Q/2KV) the split pass uses BF16 tensor cores (m16n8k16): a B-warp CTA
// (B in {4, 8, 16}, chosen from the row count and slice grid to fill the SMs; 16 rows for prefill and long-context decode)
// serves B rows of one (kv head, slice), each warp owns one row and all 16 query heads of the kv group as the 16 rows of
// the mma tile, and the warps share each absolute 32-key K/V tile staged once into shared memory (bf16 via cp.async, q4
// decoded once to exact bf16). B only changes how many rows share a staged tile, never a row's bits. Every reduction
// runs in a fixed order (xor butterfly inside a warp, keys walked in ascending absolute position in 32-key blocks); a
// tile staged for another row that holds no key of this row is masked to -inf and is an exact no-op. The visible key
// range [lo, p] is cut into slices by a rule of the row's own length (and of the layer's window, never of the batch):
// nsplit = min(ceil(len / SPLIT_CHUNK), SPLIT_MAX) where SPLIT_CHUNK is 512 for a global layer (window == 0) and 128 for
// a sliding-window layer (window > 0, so a 1024/2048-key window splits into 8/16 slices and the 128-SM decode fills the
// card instead of launching 2/4 slices per row block), for both paths (so the reduce pass is shared). Decode calls and
// prefill calls run the exact same two kernels (the prefill entry passes slots == nullptr and slot0), so a row's bits
// are identical across calls, batch sizes and chunkings. mg_attn_reduce_rot_in_k fuses the reduce pass with the EXL3
// rotate-in of the gated attention output; every kernel is PDL-instrumented (pdl.cuh).
//
// Q4 KV record (kv_fmt = 1): one (token, kv head) row of 128 dims is 68 bytes. Bytes 0..63 are nibbles, dim i in byte i/2
// (low nibble for even i), each nibble = sign bit 3 | E2M1 magnitude code. Bytes 64..67 are E8M0 group scales (one per 32
// dims), value = 2^(b - 127). A group's scale exponent is the smallest e with 2^e >= max(amax, 1e-4) / 6 (so |x| / 2^e <= 6);
// a magnitude exactly on a rounding midpoint takes the lower code.
//
// KV cache layout (both formats): pages of 256 tokens; page p of slot s is block_table[s * max_pages + p] (s < n_slots; a
// slot outside 0..n_slots writes nothing and reads no keys). With `ring_pages > 0` (the sliding-window ring) the page index
// of an absolute position is (pos / 256) % ring_pages before the block-table lookup; with ring_pages == 0 it is pos / 256.
// A token's row is [kv_heads] records: bf16 [page][256][kv_heads][128] for kv_fmt 0, bytes [page][256][kv_heads][68] for
// kv_fmt 1. A page that is past max_pages or has block_table < 0 is skipped.
#include "common.cuh"
#include "pdl.cuh"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

using gbp_pdl::pdl_trigger;
using gbp_pdl::pdl_wait;

// Programmatic dependent launch (pdl.cuh): every kernel here waits at entry before reading its predecessor's buffers and
// triggers after its own outputs are written, so a launch with the programmatic-stream-serialization attribute is a
// no-op on pre-Hopper and overlaps kernel boundaries inside a CUDA graph on sm_121. Masked with the EXL3 family.
inline bool mg_pdl() { return gbp_pdl::on(gbp_pdl::kExl3); }

typedef uint16_t u16;
typedef uint32_t u32;
typedef uint8_t u8;

constexpr int ERR_INVALID = 1;   // cudaErrorInvalidValue
constexpr int WARP_NT = 128;     // 4 warps per CTA; one (row, kv head) or (row, head) pair per warp
constexpr int PAGE = 256;        // tokens per KV page
constexpr int HEAD_DIM = 128;    // attention head dim (fixed by the record layout)
constexpr int Q4_REC = 68;       // bytes per (token, kv head) q4 record
constexpr int HEADS_PER_CTA = WARP_NT / 32;
constexpr int SPLIT_MAX = 64;      // slices per (row, head): ceil(len / chunk), capped here
constexpr int SPLIT_CHUNK = 512;   // keys per slice of a global layer (window == 0)
constexpr int SWA_SPLIT_CHUNK = 128; // keys per slice of a sliding-window layer (window > 0): 1024/2048 keys -> 8/16 slices
constexpr int SC_NT = 256;       // threads per block of scale_softcap_k

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }  // round to bf16 precision
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// Warp max that keeps a NaN honest (`fmaxf` drops it): a NaN in any lane makes the whole butterfly NaN.
__device__ __forceinline__ float nan_max(float a, float b) {
    if (a != a || b != b) return __int_as_float(0x7fc00000);
    return fmaxf(a, b);
}

// Sum over a warp with the fixed xor butterfly 16, 8, 4, 2, 1; every lane ends with the same bits.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// ------------------------------------------------------------------------------------------- fused-op building blocks
// The exact arithmetic units of glue.cu / exl3_linear_decode.cuh that the two fused kernels below reproduce bit for bit:
// bf16 pack/unpack (glue.cu's unpack8/pack8), fp32 silu with the accurate expf, block sum over 256 threads in the
// warp-butterfly + warp-0..7 order, the 16-byte alignment check, and the 128-point FWHT + HAD_SCALE of rot_in_kernel.

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
    f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xFFFF0000u);
}
__device__ __forceinline__ u32 pack2(float a, float b) { return (u32)f2bf(a) | ((u32)f2bf(b) << 16); }
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
    uint4 u;
    u.x = pack2(f[0], f[1]); u.y = pack2(f[2], f[3]); u.z = pack2(f[4], f[5]); u.w = pack2(f[6], f[7]);
    return u;
}

static inline __host__ __device__ bool aligned16(const void* p) { return ((uintptr_t)p & 15) == 0; }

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

// Unscaled Walsh-Hadamard transform of 128 fp32 values, 4 a lane, in the fixed butterfly order of exl3_linear_decode.cuh.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}
constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128), identical bits to exl3_linear_decode.cuh

// 2^(b - 127) from an E8M0 byte (b = 0 gives 0; the reference never stores 0xFF here).
__device__ __forceinline__ float e8m0_scale(u8 b) { return __int_as_float((u32)b << 23); }

// The E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 for codes 0..7, as arithmetic (no per-lane table lookup).
__device__ __forceinline__ float e2m1_mag(int c) {
    const float e = __int_as_float(((c >> 1) + 126) << 23);  // 2^((c >> 1) - 1)
    const float v = (1.0f + 0.5f * (float)(c & 1)) * e;
    return (c < 2) ? (0.5f * (float)c) : v;
}

// The nibble of an already-scaled value q (|q| <= 6): nearest E2M1 magnitude, ties to the lower code, sign in bit 3.
__device__ __forceinline__ int e2m1_nibble(float q) {
    const float a = fabsf(q);
    const int code = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
    return code | (q < 0.0f ? 8 : 0);
}

// The E8M0 byte of a q4 group: e = smallest integer with 2^e >= max(amax, 1e-4) / 6, read from the bits of m (exact, no log2).
__device__ __forceinline__ int q4_scale_byte(float amax) {
    const float m = __fdiv_rn(fmaxf(amax, 1e-4f), 6.0f);
    const u32 bits = __float_as_uint(m);
    int e = (int)((bits >> 23) & 0xFFu) - 127 + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    e = e < -126 ? -126 : (e > 127 ? 127 : e);
    return e + 127;
}

// ------------------------------------------------------------------------------------------------ KV record helpers

// dims [4 lane, 4 lane + 4) of a bf16 record (4 bf16 per lane: one aligned 8-byte load).
__device__ __forceinline__ void load4_bf16(const u16* rec, int lane, float (&v)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(rec + 4 * lane);
    v[0] = __uint_as_float(w.x << 16);
    v[1] = __uint_as_float(w.x & 0xFFFF0000u);
    v[2] = __uint_as_float(w.y << 16);
    v[3] = __uint_as_float(w.y & 0xFFFF0000u);
}

// dims [4 lane, 4 lane + 4) of a q4 record: bytes 2 lane and 2 lane + 1, and group scale byte 64 + lane / 8.
__device__ __forceinline__ void load4_q4(const u8* rec, int lane, float (&v)[4]) {
    const u8 b0 = rec[2 * lane], b1 = rec[2 * lane + 1];
    const float sc = e8m0_scale(rec[64 + (lane >> 3)]);
    const int n[4] = {b0 & 15, b0 >> 4, b1 & 15, b1 >> 4};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mag = e2m1_mag(n[i] & 7) * sc;
        v[i] = (n[i] & 8) ? -mag : mag;
    }
}

// One (token, kv head) record of a cache, in the format fmt: 0 bf16 (128 values), 1 q4 (68 bytes).
__device__ __forceinline__ void load_rec4(const u8* cache, size_t tok, int fmt, int lane, float (&v)[4]) {
    if (fmt == 0) {
        load4_bf16((const u16*)cache + tok * HEAD_DIM, lane, v);
    } else {
        load4_q4(cache + tok * Q4_REC, lane, v);
    }
}

// Stores 4 values of one lane into a record of format fmt. Format 1 quantises the group of 32 dims (lanes 8g .. 8g + 7)
// with the same scale; the group amax is an xor reduction over lanes 4, 2, 1 (all within the group).
__device__ __forceinline__ void store_rec4(const u16* src, u8* cache, size_t tok, int fmt, int lane) {
    if (fmt == 0) {
        uint2 w;
        w.x = (u32)src[4 * lane] | ((u32)src[4 * lane + 1] << 16);
        w.y = (u32)src[4 * lane + 2] | ((u32)src[4 * lane + 3] << 16);
        *reinterpret_cast<uint2*>((u16*)cache + tok * HEAD_DIM + 4 * lane) = w;
        return;
    }
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = bf2f(src[4 * lane + i]);
    float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const int b = q4_scale_byte(am);
    const int e = b - 127;
    int nib[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) nib[i] = e2m1_nibble(ldexpf(x[i], -e));
    u8* rec = cache + tok * Q4_REC;
    rec[2 * lane] = (u8)(nib[0] | (nib[1] << 4));
    rec[2 * lane + 1] = (u8)(nib[2] | (nib[3] << 4));
    if ((lane & 7) == 0) rec[64 + (lane >> 3)] = (u8)b;
}

// ------------------------------------------------------------------------------------------------ KV write

// One warp per (row, kv head): writes that row's K and V records into the pages of slots[row] at position pos[row]. A row
// with a negative position, an invalid slot, a page index past max_pages or an unallocated page (block_table < 0) writes
// nothing. With ring_pages > 0 the page index of pos p is (p / PAGE) % ring_pages; otherwise p / PAGE.
__global__ void __launch_bounds__(WARP_NT) mg_kv_write_k(const u16* __restrict__ k, const u16* __restrict__ v,
                                                         const int* __restrict__ slots, const int* __restrict__ pos,
                                                         const int* __restrict__ block_table, u8* __restrict__ k_cache,
                                                         u8* __restrict__ v_cache, int rows, int kv_heads, int max_pages,
                                                         int n_slots, int kv_fmt, int ring_pages) {
    pdl_wait();
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * kv_heads) return;  // warp-uniform
    const int row = wid / kv_heads, g = wid - row * kv_heads;
    const int lane = threadIdx.x & 31;
    const int p = pos[row];
    const int slot = slots[row];
    if (p < 0 || slot < 0 || slot >= n_slots) return;  // warp-uniform
    int page_idx = p / PAGE;
    if (ring_pages > 0) page_idx = page_idx % ring_pages;
    if (page_idx < 0 || page_idx >= max_pages) return;  // warp-uniform
    const int page = block_table[(size_t)slot * max_pages + page_idx];
    if (page < 0) return;
    const size_t tok = ((size_t)page * PAGE + (p % PAGE)) * kv_heads + g;
    const size_t src = ((size_t)row * kv_heads + g) * HEAD_DIM;
    store_rec4(k + src, k_cache, tok, kv_fmt, lane);
    store_rec4(v + src, v_cache, tok, kv_fmt, lane);
    pdl_trigger();
}

// ----------------------------------------------------------------------------------------------------- attention

// First visible key of a row at position p (window 0 = full causal).
__device__ __forceinline__ int row_lo(int p, int window) {
    return window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
}

// Keys per slice of a layer: a sliding-window layer uses SWA_SPLIT_CHUNK (8 splits for 1024, 16 for 2048, so the split CTAs
// fill a 128-SM card), a global layer SPLIT_CHUNK. A function of the layer's window alone, never of the batch or the rows.
__host__ __device__ __forceinline__ int split_chunk_size(int window) { return window > 0 ? SWA_SPLIT_CHUNK : SPLIT_CHUNK; }

// Slices of a split row of `len` visible keys, and the keys per slice (slice s covers [lo + s * chunk, lo + (s + 1) * chunk),
// clipped to p; the last slice takes the rest). Both depend on the row's own len and the layer's window only, so a row's
// bits never depend on the other rows of its call or on how a prompt was chunked.
__device__ __forceinline__ int split_count(int len, int window) {
    const int chunk = split_chunk_size(window);
    const int n = (len + chunk - 1) / chunk;
    return n > SPLIT_MAX ? SPLIT_MAX : (n < 1 ? 1 : n);
}
__device__ __forceinline__ int split_chunk(int len, int n) {
    return (len + n - 1) / n;
}

// Dot product of the query (fp32, bf16-valued, in shared memory `qs`) with one whole (token, kv head) record, in a fixed
// order (bf16: four chains interleaved by dim pair, then (d0 + d1) + (d2 + d3); q4: one chain over dims 0..127), built
// --fmad=false (two rounded ops a term). One lane owns one key.
__device__ __forceinline__ float dot_rec(const u8* __restrict__ cache, size_t tok, int fmt, const float* __restrict__ qs) {
    float dot = 0.f;
    if (fmt == 0) {
        const uint4* rec = reinterpret_cast<const uint4*>((const u16*)cache + tok * HEAD_DIM);
        float dd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < HEAD_DIM / 8; ++c) {
            const uint4 w = rec[c];
            const u32 ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dd[i] = dd[i] + qs[8 * c + 2 * i] * __uint_as_float(ws[i] << 16);
                dd[i] = dd[i] + qs[8 * c + 2 * i + 1] * __uint_as_float(ws[i] & 0xFFFF0000u);
            }
        }
        dot = (dd[0] + dd[1]) + (dd[2] + dd[3]);
    } else {
        const u8* rec = cache + tok * Q4_REC;
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const float sc = e8m0_scale(rec[64 + grp]);
            // 32 nibbles: dims 32 grp .. 32 grp + 31, as four 4-byte loads (a 68-byte record is 4-byte aligned, not 16)
            const u32* w = reinterpret_cast<const u32*>(rec + 16 * grp);
            const u32 ws[4] = {w[0], w[1], w[2], w[3]};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    const int n = (ws[i] >> (4 * nb)) & 15;
                    const float mag = e2m1_mag(n & 7) * sc;
                    dot = dot + qs[32 * grp + 8 * i + nb] * ((n & 8) ? -mag : mag);
                }
            }
        }
    }
    return dot;
}

// Online-softmax scan of keys [j0, j1) for one (row, head), key-parallel. Keys go in blocks of 32 starting at j0 (lane =
// key): each lane forms its key's token record and score s_j = dot(q, k_j) * scale; a key whose page is unallocated
// (block table < 0, or page index past max_pages) or past j1 scores -inf. Then, per block: M = max over the block (xor
// butterfly of nan_max, exact), m' = max(m, M), c = exp(m - m'), p_j = exp(s_j - m'), l = l * c + (butterfly sum of p_j),
// acc = acc * c, then acc += p_j * v_j for the block's keys in increasing position (lane owns dims 4 lane .. 4 lane + 3).
// A block with no visible key changes nothing. NaN in any score is propagated honestly (nan_max keeps it; the sums follow).
__device__ __forceinline__ void attn_scan(float& m, float& l, float (&acc)[4], int j0, int j1, const float (&qv)[4],
                                          int slot, const int* __restrict__ block_table, int max_pages, int ring_pages,
                                          const u8* __restrict__ k_cache, const u8* __restrict__ v_cache, int kv_heads,
                                          int g, int kv_fmt, float scale, float* bsh, unsigned long long* tsh, float* qs,
                                          int lane) {
    constexpr unsigned long long NONE = ~0ull;
#pragma unroll
    for (int i = 0; i < 4; ++i) qs[4 * lane + i] = qv[i];
    __syncwarp();
    for (int jb = j0; jb < j1; jb += 32) {
        const int j = jb + lane;
        unsigned long long tok = NONE;
        float s = -INFINITY;
        if (j < j1) {
            int pi = j / PAGE;
            if (ring_pages > 0) pi = pi % ring_pages;
            if (pi >= 0 && pi < max_pages) {
                const int page = block_table[(size_t)slot * max_pages + pi];
                if (page >= 0) {
                    tok = ((unsigned long long)page * PAGE + (unsigned long long)(j % PAGE)) * kv_heads + g;
                    s = dot_rec(k_cache, tok, kv_fmt, qs) * scale;
                }
            }
        }
        float mb = s;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) mb = nan_max(mb, __shfl_xor_sync(0xffffffffu, mb, o));
        if (mb == -INFINITY) continue;  // warp-uniform: no visible key in this block
        const float mn = nan_max(m, mb);
        const float c = expf(m - mn);  // 0 when m is -inf (an empty slice so far), 1 when the max did not move
        const float pj = (tok != NONE) ? expf(s - mn) : 0.f;
        l = l * c + warp_sum(pj);
        m = mn;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] = acc[d] * c;
        tsh[lane] = tok;
        bsh[lane] = pj;
        __syncwarp();
        const int n = jb + 32 <= j1 ? 32 : (j1 - jb);
        int i = 0;
        for (; i + 4 <= n; i += 4) {  // four keys' value loads in flight, then folded in key order
            float vv[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned long long t = tsh[i + u];
                if (t != NONE) {
                    load_rec4(v_cache, t, kv_fmt, lane, vv[u]);
                } else {
#pragma unroll
                    for (int d = 0; d < 4; ++d) vv[u][d] = 0.f;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (tsh[i + u] == NONE) continue;
                const float pw = bsh[i + u];
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[d] = acc[d] + pw * vv[u][d];
            }
        }
        for (; i < n; ++i) {
            const unsigned long long t = tsh[i];
            if (t == NONE) continue;
            float vv[4];
            load_rec4(v_cache, t, kv_fmt, lane, vv);
            const float pw = bsh[i];
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] = acc[d] + pw * vv[d];
        }
        __syncwarp();  // the next block overwrites the shared rows
    }
}

// ------------------------------------------------------------------------------------ tensor-core attention helpers

// Heads / kv_heads == 16 (Muse-Glimmer 32Q / 2KV) matches one m16n8k16 mma M-tile exactly: the 16 query heads of a kv
// group are the 16 rows of the tile, a 32-key block of the KV cache is the N=32 (four n8 blocks) of the score mma and
// the K=32 (two k16 steps) of the PV mma. 128 threads (4 warps) per CTA; each warp owns one row of a 4-row block and
// all 16 heads of the kv group; the four warps share each staged 32-key K/V tile.
constexpr int MG_C = HEAD_DIM / 8;     // 16-byte pieces per 128-dim bf16 row
constexpr int MG_K16 = HEAD_DIM / 16;  // 8 k16 steps of a q.k dot
constexpr int MG_NB = HEAD_DIM / 8;    // 16 n8 blocks of the output row
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// 16 bytes, or zeros without reading when `read` is false
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool read) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(read ? 16 : 0));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
// 16-byte piece c of row r, XOR-swizzled so ldmatrix's eight rows hit eight bank groups
__device__ __forceinline__ int sw(int r, int c) { return r * MG_C + (c ^ (r & 7)); }

// 16 query heads x 32 keys of scores from the shared Q and K tiles (4 n8 blocks, one k16 chain over D=128)
__device__ __forceinline__ void scores_slot(float (*s)[4], const uint4* qw, const uint4* kt, int lane) {
    const int mt = lane >> 3;
#pragma unroll
    for (int k = 0; k < MG_K16; ++k) {
        uint32_t a[4];
        ldmatrix4(a, qw + sw(lane & 15, 2 * k + (lane >> 4)));
#pragma unroll
        for (int n = 0; n < 4; n += 2) {
            uint32_t b[4];
            ldmatrix4(b, kt + sw(8 * (n + (mt >> 1)) + (lane & 7), 2 * k + (mt & 1)));
            if (k == 0) {
                mma0(s[n], a, b[0], b[1]);
                mma0(s[n + 1], a, b[2], b[3]);
            } else {
                mma(s[n], a, b[0], b[1]);
                mma(s[n + 1], a, b[2], b[3]);
            }
        }
    }
}

// 32 keys x 128 dims of values into the 16-head output accumulators; pa0 = keys 0..15, pa1 = keys 16..31
__device__ __forceinline__ void values_slot(float (&o)[MG_NB][4], const uint32_t (&pa0)[4], const uint32_t (&pa1)[4],
                                            const uint4* vt, int lane) {
    const int mt = lane >> 3;
#pragma unroll
    for (int i = 0; i < MG_NB; i += 2) {
        uint32_t b[4];
        ldmatrix4t(b, vt + sw(8 * (mt & 1) + (lane & 7), i + (mt >> 1)));
        mma(o[i], pa0, b[0], b[1]);
        mma(o[i + 1], pa0, b[2], b[3]);
    }
#pragma unroll
    for (int i = 0; i < MG_NB; i += 2) {
        uint32_t b[4];
        ldmatrix4t(b, vt + sw(16 + 8 * (mt & 1) + (lane & 7), i + (mt >> 1)));
        mma(o[i], pa1, b[0], b[1]);
        mma(o[i + 1], pa1, b[2], b[3]);
    }
}

// Online-softmax state of the two rows (query heads gq and gq + 8 of the warp's 16-head tile) a thread holds. m is in
// the log2 domain; l is this thread's partial over its columns (reduced across the quad at the end).
struct Soft {
    float m0, m1, l0, l1;
};

// Folds one 32-key score tile (4 n8 blocks) into the state, in the log2 domain. Masks keys outside [j0, j1) (the warp's
// slice range); a tile with no visible key leaves the state exactly unchanged (alpha = 1, p = 0, o untouched), so tiles
// staged only because another row of the CTA needs them never change this row's bits. `kb` = this thread's first column
// in the tile (tile start + 2 * qd); sc2 = scale * log2(e).
__device__ __forceinline__ void fold_tile32(float (&sc)[4][4], int kb, int j0, int j1, float sc2, float* st_sh,
                                            int nt, float (&o)[MG_NB][4], uint32_t* __restrict__ pa_sh) {
    const int tid = threadIdx.x;
    const float sm0 = st_sh[tid], sm1 = st_sh[nt + tid];
    float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = kb + 8 * n;
        const bool in0 = c >= j0 && c < j1, in1 = c + 1 >= j0 && c + 1 < j1;
        sc[n][0] = in0 ? __fmul_rn(sc[n][0], sc2) : -INFINITY;
        sc[n][1] = in1 ? __fmul_rn(sc[n][1], sc2) : -INFINITY;
        sc[n][2] = in0 ? __fmul_rn(sc[n][2], sc2) : -INFINITY;
        sc[n][3] = in1 ? __fmul_rn(sc[n][3], sc2) : -INFINITY;
        tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
    }
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
    }
    const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
    const float n0 = act0 ? fmaxf(sm0, tm0) : sm0, n1 = act1 ? fmaxf(sm1, tm1) : sm1;
    const float a0 = act0 ? (sm0 == -INFINITY ? 0.0f : ex2(__fsub_rn(sm0, n0))) : 1.0f;
    const float a1 = act1 ? (sm1 == -INFINITY ? 0.0f : ex2(__fsub_rn(sm1, n1))) : 1.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = kb + 8 * n;
        const bool in0 = c >= j0 && c < j1, in1 = c + 1 >= j0 && c + 1 < j1;
        sc[n][0] = act0 && in0 ? ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
        sc[n][1] = act0 && in1 ? ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
        sc[n][2] = act1 && in0 ? ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
        sc[n][3] = act1 && in1 ? ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        pa_sh[(2 * n) * nt + tid] = pack_bf16(sc[n][0], sc[n][1]);
        pa_sh[(2 * n + 1) * nt + tid] = pack_bf16(sc[n][2], sc[n][3]);
    }
    // l sums the bf16-rounded probabilities the PV mma consumes, so the weights o is built from sum to l exactly
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const uint32_t w0 = pa_sh[(2 * n) * nt + tid], w1 = pa_sh[(2 * n + 1) * nt + tid];
        s0 = __fadd_rn(s0, __fadd_rn(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u)));
        s1 = __fadd_rn(s1, __fadd_rn(__uint_as_float(w1 << 16), __uint_as_float(w1 & 0xffff0000u)));
    }
    st_sh[tid] = n0;
    st_sh[nt + tid] = n1;
    st_sh[2 * nt + tid] = __fmaf_rn(st_sh[2 * nt + tid], a0, s0);
    st_sh[3 * nt + tid] = __fmaf_rn(st_sh[3 * nt + tid], a1, s1);
#pragma unroll
    for (int i = 0; i < MG_NB; ++i) {
        o[i][0] = __fmul_rn(o[i][0], a0);
        o[i][1] = __fmul_rn(o[i][1], a0);
        o[i][2] = __fmul_rn(o[i][2], a1);
        o[i][3] = __fmul_rn(o[i][3], a1);
    }
}

// l reduced over the quad that shares a row: lanes xor 1, then xor 2 (every lane ends with the same bits)
__device__ __forceinline__ float quad_sum(float x) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

// Shared-KV tensor-core split pass for heads / kv_heads == 16 (Muse-Glimmer 32Q/2KV): B rows per CTA (B in {4, 8, 16}),
// 32 * B threads. Each warp owns one row (row = blockIdx.x * B + warp) and all 16 query heads of the kv group as the 16
// rows of the m16n8k16 tile; the B warps share each 32-key absolute K/V tile staged once into dynamic shared memory
// (B * 4 KiB of XOR-swizzled Q, the 8 KiB 32-key K/V tile and B * 512 B of softmax state: 30 / 52 / 96 KiB for B =
// 4 / 8 / 16; B = 8 and 16 opt into >48 KiB dynamic shared memory). Picking B changes
// only how many rows share a staged tile, never a row's bits: every warp runs the identical inner loop over the same
// absolute 32-key tiles and masks keys outside its own [j0, j1) to -inf, and rows of different slots never share a tile
// (per-slot grouping inside the CTA). So B = 4, 8 and 16 produce bit-identical outputs for every row, and decode bits
// equal prefill bits.
template <int B>
__global__ void __launch_bounds__(32 * B, B >= 16 ? 1 : 2) mg_attn_split_tc_k(
    const u16* __restrict__ q, const int* __restrict__ slots, int slot0, const int* __restrict__ pos,
    const int* __restrict__ block_table, const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
    float* __restrict__ part, int rows, int heads, int kv_heads, int window, int ring_pages, int kv_fmt, int max_pages,
    int n_slots, float scale) {
    pdl_wait();
    extern __shared__ __align__(16) uint4 smem_dyn[];
    __shared__ int msh_ok[16], msh_slot[16], msh_j0[16], msh_j1[16];
    uint4* qs = smem_dyn;
    uint4* kvt = smem_dyn + B * 256;
    float* st_sh = reinterpret_cast<float*>(smem_dyn + B * 256 + 512);  // [4][32 * B] softmax state
    uint32_t* pa_sh = reinterpret_cast<uint32_t*>(st_sh + 4 * 32 * B);  // [8][32 * B] packed PV probabilities
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rb = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
    {
        const int row = rb * B + warp;
        bool ok = false;
        int slot_w = 0, j0_w = 0, j1_w = 0;
        if (row < rows && g < kv_heads && s < SPLIT_MAX) {
            const int p = pos[row];
            const int slot = slots != nullptr ? slots[row] : slot0;
            if (p >= 0 && slot >= 0 && slot < n_slots) {
                const int lo = row_lo(p, window);
                const int len = p - lo + 1;
                const int nsplit = split_count(len, window);
                if (s < nsplit) {
                    const int chunk = split_chunk(len, nsplit);
                    j0_w = lo + s * chunk;
                    const int e = lo + (s + 1) * chunk;
                    j1_w = e < p + 1 ? e : (p + 1);
                    slot_w = slot;
                    ok = true;
                }
            }
        }
        if (lane == 0) {
            msh_ok[warp] = ok ? 1 : 0;
            msh_slot[warp] = slot_w;
            msh_j0[warp] = j0_w;
            msh_j1[warp] = j1_w;
        }
    }
    __syncthreads();
    unsigned full = 0u;
#pragma unroll 1
    for (int i = 0; i < B; ++i) full |= (msh_ok[i] ? 1u : 0u) << i;
    if (full == 0u) return;  // CTA-uniform
    // Stage the 16 query rows of kv group g for each warp's row, XOR-swizzled, zeros past `rows`.
    {
        const uint4* qu = reinterpret_cast<const uint4*>(q);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int flat = it * (32 * B) + tid;
            const int rtot = flat >> 4, piece = flat & 15;
            const int wq = rtot >> 4, ri = rtot & 15;
            const int r = rb * B + wq;
            const bool in = r < rows;
            const size_t srcrow = (size_t)(in ? r : 0) * heads + (size_t)g * 16 + ri;
            cp16z(qs + wq * 256 + sw(ri, piece), qu + srcrow * 16 + piece, in);
        }
        commit();
        wait_group<0>();
    }
    __syncthreads();
    const uint4* qw = qs + warp * 256;
    const int gq = lane >> 2, qd = lane & 3;
    const float sc2 = __fmul_rn(scale, LOG2E);
    float o[MG_NB][4];
#pragma unroll
    for (int i = 0; i < MG_NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[4][4];
    st_sh[tid] = -INFINITY;
    st_sh[32 * B + tid] = -INFINITY;
    st_sh[2 * 32 * B + tid] = 0.0f;
    st_sh[3 * 32 * B + tid] = 0.0f;
    // Stage one 32-key K or V tile (absolute keys [t, t+32), all inside page `blk`, kv head g) into kvt.
    // Keys outside the group's union range [gmin, gmax) are written as zeros without reading the cache.
    auto stage_tile = [&](const u8* cache, int t, int blk, int gmin, int gmax) {
        if (kv_fmt == 0) {
            const uint4* cu = reinterpret_cast<const uint4*>(cache);
#pragma unroll
            for (int it = 0; it < 16 / B; ++it) {
                const int r = it * (2 * B) + (tid >> 4);
                const int piece = tid & 15;
                const int key = t + r;
                const bool in = key >= gmin && key < gmax;
                const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                cp16z(kvt + sw(r, piece), cu + tok * 16 + piece, in);
            }
            commit();
        } else {
#pragma unroll
            for (int it = 0; it < 16 / B; ++it) {
                const int r = it * (2 * B) + (tid >> 4);
                const int piece = tid & 15;
                const int key = t + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (key >= gmin && key < gmax) {
                    const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                    const u8* rec = cache + tok * Q4_REC;
                    const u32 w32 = *reinterpret_cast<const u32*>(rec + 4 * piece);
                    const float scl = e8m0_scale(rec[64 + (piece >> 2)]);
                    u16 h[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int n = (int)((w32 >> (4 * i)) & 15u);
                        const float mag = e2m1_mag(n & 7) * scl;
                        h[i] = f2bf((n & 8) ? -mag : mag);
                    }
                    v.x = (u32)h[0] | ((u32)h[1] << 16);
                    v.y = (u32)h[2] | ((u32)h[3] << 16);
                    v.z = (u32)h[4] | ((u32)h[5] << 16);
                    v.w = (u32)h[6] | ((u32)h[7] << 16);
                }
                kvt[sw(r, piece)] = v;
            }
        }
    };
    unsigned handled = 0u;
    while (handled != full) {
        // ---- the next slot group: the first unhandled row and every later row of its slot
        const int leader = __ffs((int)(~handled & full)) - 1;
        const int gslot = msh_slot[leader];
        unsigned gmask = 0u;
#pragma unroll 1
        for (int i = 0; i < B; ++i)
            if (((full >> i) & 1u) && msh_slot[i] == gslot && !((handled >> i) & 1u)) gmask |= 1u << i;
        handled |= gmask;
        int gmin = 0x7fffffff, gmax = -1;
#pragma unroll 1
        for (int i = 0; i < B; ++i)
            if ((gmask >> i) & 1u) {
                gmin = min(gmin, msh_j0[i]);
                gmax = max(gmax, msh_j1[i]);
            }
        const bool in_group = ((gmask >> warp) & 1u) != 0u;  // warp-uniform
        // Absolute 32-key tiles covering the group's union range; a tile is inside one page (256 % 32 == 0).
        for (int t = gmin & ~31; t < gmax; t += 32) {
            int pi = t / PAGE;
            if (ring_pages > 0) pi %= ring_pages;
            if (pi < 0 || pi >= max_pages) continue;  // CTA-uniform
            const int blk = block_table[(size_t)gslot * max_pages + pi];
            if (blk < 0) continue;  // CTA-uniform: the whole tile's page is unallocated
            stage_tile(k_cache, t, blk, gmin, gmax);
            if (kv_fmt == 0) wait_group<0>();
            __syncthreads();
            if (in_group) scores_slot(&sc[0], qw, kvt, lane);
            if (in_group) fold_tile32(sc, t + 2 * qd, msh_j0[warp], msh_j1[warp], sc2, st_sh, 32 * B, o, pa_sh);
            __syncthreads();  // all warps done with the K tile; kvt is free for V
            stage_tile(v_cache, t, blk, gmin, gmax);
            if (kv_fmt == 0) wait_group<0>();
            __syncthreads();
            if (in_group) {
                uint32_t pa[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int k = 0; k < 4; ++k) pa[j][k] = pa_sh[(4 * j + k) * (32 * B) + tid];
                values_slot(o, pa[0], pa[1], kvt, lane);
            }
            __syncthreads();  // next tile overwrites kvt
        }
    }
    if (msh_ok[warp]) {  // warp-uniform
        const int row = rb * B + warp;
        const size_t plane = (size_t)rows * heads * SPLIT_MAX;
        const float l0 = quad_sum(st_sh[2 * 32 * B + tid]), l1 = quad_sum(st_sh[3 * 32 * B + tid]);
        const float m0 = __fmul_rn(st_sh[tid], LN2), m1 = __fmul_rn(st_sh[32 * B + tid], LN2);
        const int head0 = g * 16 + gq, head1 = head0 + 8;
        const size_t idx0 = ((size_t)row * heads + head0) * SPLIT_MAX + s;
        const size_t idx1 = ((size_t)row * heads + head1) * SPLIT_MAX + s;
        if (qd == 0) {
            part[idx0] = m0;
            part[plane + idx0] = l0;
            part[idx1] = m1;
            part[plane + idx1] = l1;
        }
#pragma unroll
        for (int i = 0; i < MG_NB; ++i) {
            const int d = 8 * i + 2 * qd;
            *reinterpret_cast<float2*>(part + 2 * plane + idx0 * HEAD_DIM + d) = make_float2(o[i][0], o[i][1]);
            *reinterpret_cast<float2*>(part + 2 * plane + idx1 * HEAD_DIM + d) = make_float2(o[i][2], o[i][3]);
        }
    }
    pdl_trigger();
}

// Split pair, pass 1 (legacy path: any heads / kv_heads except the 16x KV-group tensor-core case above; 128 threads,
// grid (nsplit_grid, ceil(heads/4), rows)): one warp per (row, slice s, head), the exact scalar attn_scan arithmetic
// (bit-identical to the host mirror in muse_glimmer.rs). Writes each active slice's online-softmax state (m, l, acc[128])
// into `part`; slices past the row's count do nothing; a row with p < 0, an invalid slot or a slot past n_slots does
// nothing (the reduce pass writes its zeros).
__global__ void __launch_bounds__(WARP_NT) mg_attn_split_k(const u16* __restrict__ q, const int* __restrict__ slots,
                                                           int slot0, const int* __restrict__ pos,
                                                           const int* __restrict__ block_table,
                                                           const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
                                                           float* __restrict__ part, int rows, int heads, int kv_heads,
                                                           int window, int ring_pages, int kv_fmt, int max_pages,
                                                           int n_slots, float scale) {
    pdl_wait();
    // Static shared memory: kvsh/tsh/qsh scratch (3,584 B) of the scalar scan.
    __shared__ __align__(16) uint4 smem_buf[224];
    const size_t plane = (size_t)rows * heads * SPLIT_MAX;

    float* kvsh = reinterpret_cast<float*>(smem_buf);
    float* bsh = kvsh;                                                            // [4][32]
    unsigned long long* tsh = reinterpret_cast<unsigned long long*>(kvsh + 128);  // [4][32]
    float* qsh = kvsh + 384;                                                      // [4][128]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = blockIdx.x;
    const int h = blockIdx.y * HEADS_PER_CTA + warp;
    const int row = blockIdx.z;
    if (row >= rows || h >= heads || s >= SPLIT_MAX) return;  // warp-uniform
    const int p = pos[row];
    if (p < 0) return;
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (slot < 0 || slot >= n_slots) return;
    const int lo = row_lo(p, window);
    const int len = p - lo + 1;
    const int nsplit = split_count(len, window);
    if (s >= nsplit) return;  // warp-uniform
    const int chunk = split_chunk(len, nsplit);
    const int j0 = lo + s * chunk;
    const int j1 = (lo + (s + 1) * chunk < p + 1) ? (lo + (s + 1) * chunk) : (p + 1);
    const int grp = heads / kv_heads;
    const int g = h / grp;
    const size_t hrow = (size_t)row * heads + h;
    float qv[4];
    load4_bf16(q + hrow * HEAD_DIM, lane, qv);
    float m = -INFINITY, l = 0.0f;  // an empty slice (no allocated page) contributes nothing
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    attn_scan(m, l, acc, j0, j1, qv, slot, block_table, max_pages, ring_pages, k_cache, v_cache, kv_heads, g, kv_fmt, scale,
              bsh + warp * 32, tsh + warp * 32, qsh + warp * HEAD_DIM, lane);
    const size_t idx = hrow * SPLIT_MAX + s;
    if (lane == 0) {
        part[idx] = m;
        part[plane + idx] = l;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) part[2 * plane + idx * HEAD_DIM + 4 * lane + i] = acc[i];
    pdl_trigger();
}

// Split pair, pass 2: one warp per (row, head) combines the row's slices by the exact log-sum-exp:
// M = max_s m_s (nan_max), L = sum_s l_s exp(m_s - M), A = sum_s acc_s exp(m_s - M), attn = bf16(A / L), and with `gate`
// non-null out = bf16(bf16(attn) * sigmoid(bf16(gate))). A row with p < 0, an invalid slot or no visible allocated key
// writes zeros. With `gate == nullptr` out = bf16(bf16(attn)).
__global__ void __launch_bounds__(WARP_NT) mg_attn_reduce_k(const u16* __restrict__ gate, const int* __restrict__ slots, int slot0,
                                                            const int* __restrict__ pos, const float* __restrict__ part,
                                                            u16* __restrict__ out, int rows, int heads, int window,
                                                            int n_slots) {
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * HEADS_PER_CTA + warp;
    const int row = blockIdx.y;
    if (row >= rows || h >= heads) return;  // warp-uniform
    const size_t hrow = (size_t)row * heads + h;
    const int p = pos[row];
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (p < 0 || slot < 0 || slot >= n_slots) {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[hrow * HEAD_DIM + 4 * lane + i] = 0;
        return;
    }
    const int lo = row_lo(p, window);
    const int len = p - lo + 1;
    const int nsplit = split_count(len, window);
    const size_t plane = (size_t)rows * heads * SPLIT_MAX;
    const float* pm = part;
    const float* pl = part + plane;
    const float* pa = part + 2 * plane;
    float mx = -INFINITY;
    for (int s = 0; s < nsplit; ++s) mx = nan_max(mx, pm[hrow * SPLIT_MAX + s]);
    if (mx == -INFINITY) {  // no visible allocated key: zeros
#pragma unroll
        for (int i = 0; i < 4; ++i) out[hrow * HEAD_DIM + 4 * lane + i] = 0;
        return;
    }
    float L = 0.f;
    float A[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < nsplit; ++s) {
        const size_t idx = hrow * SPLIT_MAX + s;
        const float w = expf(pm[idx] - mx);  // 0 for an empty slice
        L = L + pl[idx] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) A[i] = A[i] + pa[idx * HEAD_DIM + 4 * lane + i] * w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t o = hrow * HEAD_DIM + 4 * lane + i;
        float a = rbf(A[i] / L);
        if (gate != nullptr) a = a * sigmoid_f(bf2f(gate[o]));
        out[o] = f2bf(a);
    }
    pdl_trigger();
}

// Fused reduce + EXL3 rotate-in: the exact arithmetic of mg_attn_reduce_k followed by exl3_linear.cu's rot_in_kernel
// (xh fp16 = (attn_bf16 * suh) H / sqrt(128)), one warp per (row, head) of 128 dims (the head is the 128-wide rotation
// block). `suh` is fp16 [heads * 128] and `xh` fp16 [rows, heads * 128] (out). Bit-identical to the unfused pair.
__global__ void __launch_bounds__(WARP_NT) mg_attn_reduce_rot_in_k(const u16* __restrict__ gate,
                                                                   const int* __restrict__ slots, int slot0,
                                                                   const int* __restrict__ pos, const float* __restrict__ part,
                                                                   const half* __restrict__ suh, half* __restrict__ xh,
                                                                   int rows, int heads, int window, int n_slots) {
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * HEADS_PER_CTA + warp;
    const int row = blockIdx.y;
    if (row >= rows || h >= heads) return;  // warp-uniform
    const size_t hrow = (size_t)row * heads + h;
    const int p = pos[row];
    const int slot = slots != nullptr ? slots[row] : slot0;
    if (p < 0 || slot < 0 || slot >= n_slots) {
        *reinterpret_cast<uint2*>(xh + hrow * HEAD_DIM + 4 * lane) = make_uint2(0u, 0u);
        return;
    }
    const int lo = row_lo(p, window);
    const int len = p - lo + 1;
    const int nsplit = split_count(len, window);
    const size_t plane = (size_t)rows * heads * SPLIT_MAX;
    const float* pm = part;
    const float* pl = part + plane;
    const float* pa = part + 2 * plane;
    float mx = -INFINITY;
    for (int s = 0; s < nsplit; ++s) mx = nan_max(mx, pm[hrow * SPLIT_MAX + s]);
    if (mx == -INFINITY) {  // no visible allocated key: zeros
        *reinterpret_cast<uint2*>(xh + hrow * HEAD_DIM + 4 * lane) = make_uint2(0u, 0u);
        return;
    }
    float L = 0.f;
    float A[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < nsplit; ++s) {
        const size_t idx = hrow * SPLIT_MAX + s;
        const float w = expf(pm[idx] - mx);  // 0 for an empty slice
        L = L + pl[idx] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) A[i] = A[i] + pa[idx * HEAD_DIM + 4 * lane + i] * w;
    }
    const size_t col = hrow * HEAD_DIM + 4 * lane;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t o = col + i;
        float a = rbf(A[i] / L);
        if (gate != nullptr) a = a * sigmoid_f(bf2f(gate[o]));
        // exact bf16 boundary of mg_attn_reduce_k's output, then rot_in_kernel's v[j] *= suh[block * 128 + j] (suh is
        // [heads * 128], indexed by the column within a row, not by the output element offset)
        v[i] = bf2f(f2bf(a)) * __half2float(suh[(size_t)h * HEAD_DIM + 4 * lane + i]);
    }
    fwht128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= HAD_SCALE;
    const half2 p0 = __floats2half2_rn(v[0], v[1]);
    const half2 p1 = __floats2half2_rn(v[2], v[3]);
    uint2 pk;
    pk.x = *reinterpret_cast<const u32*>(&p0);
    pk.y = *reinterpret_cast<const u32*>(&p1);
    *reinterpret_cast<uint2*>(xh + col) = pk;
    pdl_trigger();
}

// ---------------------------------------------------------------------------------------------------- logit softcap

// In-place scaled softcap over f32 [rows, stride]: columns [0, valid) -> cap * tanh((x * scale) / cap); the padded tail
// [valid, stride) is masked to -inf (never a sampling candidate). NaN input propagates through tanh honestly.
__global__ void __launch_bounds__(SC_NT) mg_scale_softcap_k(float* __restrict__ logits, long long total, int stride, int valid,
                                                            float scale, float cap) {
    pdl_wait();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int col = (int)(i % stride);
        const float x = logits[i];
        logits[i] = col < valid ? tanhf((x * scale) / cap) * cap : -INFINITY;
    }
    pdl_trigger();
}

// ------------------------------------------------------------------------------------------ fused postnorm + prenorm

constexpr int FUSED_NT = 256;         // threads per row of mg_postnorm_add_prenorm_k
constexpr int MG_SH_RNEW_MAX = 8192;  // hidden size up to which the bf16 residual is kept in shared memory

// Fuses the pair
//   glue::rmsnorm(x, post_w, x, rows, h, post_eps, st)
//   glue::add_rmsnorm(x, residual, next_w, residual, normed, rows, h, eps, st)
// into one CTA per row (grid (rows,), block 256): x is read only (never written); residual is updated in place to
// h = bf16(bf16(x * inv_x * post_w) + residual) and normed = bf16(h * inv_r * next_w). Every intermediate is the exact
// bf16 boundary of the two glue kernels, the sums of squares use glue's thread ownership (8-element vectors t, t+256,
// ...) and its block_sum order, and the kernel relies on --fmad=false, so `residual` and `normed` are bit-identical to
// the unfused pair. For hidden <= MG_SH_RNEW_MAX the bf16 residual is kept in shared memory (13,312 B for h = 6656) so
// pass 3 does not re-read it from global memory. One independent CTA per row: row bits never depend on `rows`.
__global__ void __launch_bounds__(FUSED_NT) mg_postnorm_add_prenorm_k(const u16* __restrict__ x,
                                                                     const float* __restrict__ post_w,
                                                                     u16* __restrict__ res,
                                                                     const float* __restrict__ next_w,
                                                                     u16* __restrict__ normed, int hidden, float post_eps,
                                                                     float eps) {
    pdl_wait();
    __shared__ __align__(16) u16 sh_r[MG_SH_RNEW_MAX];
    __shared__ float sm[FUSED_NT / 32];
    const size_t base = (size_t)blockIdx.x * hidden;
    const int nvec = hidden / 8;

    // Pass 1: ss_x = sum x^2 in glue::rmsnorm's order.
    float ss_x = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8];
        unpack8(*(const uint4*)(x + base + (size_t)v * 8), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss_x = ss_x + f[i] * f[i];
    }
    ss_x = block_sum<FUSED_NT>(ss_x, sm);
    const float inv_x = 1.0f / sqrtf(ss_x / (float)hidden + post_eps);

    // Pass 2: post-norm x -> xn (bf16 boundary of glue::rmsnorm), residual add -> r_new (bf16 boundary of
    // glue::add_rmsnorm), store r_new to res (and shared), accumulate ss_r in glue::add_rmsnorm's order.
    const bool use_sh = hidden <= MG_SH_RNEW_MAX;
    float ss_r = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float xf[8], rf[8];
        unpack8(*(const uint4*)(x + base + (size_t)v * 8), xf);
        unpack8(*(const uint4*)(res + base + (size_t)v * 8), rf);
        const float4 pw0 = *(const float4*)(post_w + (size_t)v * 8);
        const float4 pw1 = *(const float4*)(post_w + (size_t)v * 8 + 4);
        const float pw[8] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
        float rn[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xn = rbf((xf[i] * inv_x) * pw[i]);
            rn[i] = rbf(xn + rf[i]);
            ss_r = ss_r + rn[i] * rn[i];
        }
        const uint4 pk = pack8(rn);
        *(uint4*)(res + base + (size_t)v * 8) = pk;
        if (use_sh) *(uint4*)(sh_r + (size_t)v * 8) = pk;
    }
    ss_r = block_sum<FUSED_NT>(ss_r, sm);
    const float inv_r = 1.0f / sqrtf(ss_r / (float)hidden + eps);

    // Pass 3: pre-norm of r_new with next_w -> normed (glue::add_rmsnorm's output).
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8], o[8];
        if (use_sh)
            unpack8(*(const uint4*)(sh_r + (size_t)v * 8), f);
        else
            unpack8(*(const uint4*)(res + base + (size_t)v * 8), f);
        const float4 nw0 = *(const float4*)(next_w + (size_t)v * 8);
        const float4 nw1 = *(const float4*)(next_w + (size_t)v * 8 + 4);
        const float wv[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (f[i] * inv_r) * wv[i];
        *(uint4*)(normed + base + (size_t)v * 8) = pack8(o);
    }
    pdl_trigger();
}

// ------------------------------------------------------------------------------------------ fused swiglu + rotate_in

// Fuses
//   glue::swiglu(gate, up, mlp_act, rows * k, st)
//   gb_exl3_rotate_in(mlp_act, BF16, suh, xh, rows, k, st)
// into one warp per (row, 128-wide block) (grid (k / 128, rows), block 32), dropping the 2 * rows * k * 2 bytes of
// intermediate bf16 traffic. Each lane owns 4 columns: act = bf16(silu(gate) * up) is exactly glue::swiglu's output,
// then (act * suh) goes through the verbatim 128-point FWHT and HAD_SCALE of rot_in_kernel (exl3_linear.cu) and is
// stored as fp16, so xh is bit-identical to gb_exl3_rotate_in. Blocks are (row, column-block) independent: row invariant.
__global__ void __launch_bounds__(32) mg_swiglu_rot_in_k(const u16* __restrict__ gate, const u16* __restrict__ up,
                                                         const half* __restrict__ suh, half* __restrict__ xh, int k) {
    pdl_wait();
    const int blk = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;  // k % 128 == 0 -> col + 3 < k
    const size_t at = (size_t)row * k + col;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = bf2f(gate[at + j]);
        const float u = bf2f(up[at + j]);
        const float a = rbf(silu_f(g) * u);            // exact bf16 boundary of glue::swiglu
        v[j] = a * __half2float(suh[col + j]);         // rot_in_kernel: v[j] *= s[j]
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 p0 = __floats2half2_rn(v[0], v[1]);
    const half2 p1 = __floats2half2_rn(v[2], v[3]);
    uint2 out;
    out.x = *reinterpret_cast<const u32*>(&p0);
    out.y = *reinterpret_cast<const u32*>(&p1);
    *reinterpret_cast<uint2*>(xh + at) = out;
    pdl_trigger();
}

// ------------------------------------------------------------------------------------------------------- launch helpers

inline bool bad_ptr(const void* p, int rows) { return rows > 0 && p == nullptr; }

inline unsigned blocks_for(long long n, int nt) {
    long long b = (n + nt - 1) / nt;
    if (b > (1LL << 30)) b = 1LL << 30;
    return (unsigned)(b < 1 ? 1 : b);
}

// SM count, and the device's opt-in dynamic shared-memory limit (cached; 0 when unavailable).
inline int mg_sm_count() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int n = cached[dev];
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) return 0;
        cached[dev] = n;
    }
    return n;
}
inline int mg_optin_smem() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int n = cached[dev];
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || n <= 0) return 0;
        cached[dev] = n;
    }
    return n;
}

// Launch the shared-KV tensor-core split pass with B rows per CTA; B = 8 uses 52 KiB and B = 16 uses 96 KiB dynamic shared
// memory (both opt-in, plus 256 B of static `msh_*[16]` state).
template <int B>
inline int mg_launch_tc(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                        const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                        int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                        long long nsplit_grid, cudaStream_t st) {
    const size_t smem = (size_t)(B * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * B * sizeof(float);
    if (smem > 48 * 1024) {
        static int set_dev = 0;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32 || !((set_dev >> dev) & 1)) {
            const cudaError_t e = cudaFuncSetAttribute(mg_attn_split_tc_k<B>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       (int)smem);
            if (e != cudaSuccess) return (int)e;
            if (dev >= 0 && dev < 32) set_dev |= 1 << dev;
        }
    }
    const dim3 grid((unsigned)((rows + B - 1) / B), (unsigned)kv_heads, (unsigned)nsplit_grid);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_split_tc_k<B>, grid, dim3(32 * B), smem, st,
                               (const u16*)q, (const int*)slots, slot0, (const int*)pos, (const int*)block_table,
                               (const u8*)k_cache, (const u8*)v_cache, (float*)part, rows, heads, kv_heads, window,
                               ring_pages, kv_fmt, max_pages, n_slots, scale);
}

inline int mg_attn_split_launch(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                                const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                                int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                                int max_pos_hint, int force_b, void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || window < 0 || ring_pages < 0 ||
        (kv_fmt != 0 && kv_fmt != 1) || max_pages <= 0 || n_slots < 0 || !(scale > 0.0f) || !isfinite(scale))
        return ERR_INVALID;
    if (force_b != 0 && force_b != 4 && force_b != 8 && force_b != 16) return ERR_INVALID;
    if (rows == 0) return 0;
    if (q == nullptr || pos == nullptr || block_table == nullptr || k_cache == nullptr || v_cache == nullptr || part == nullptr)
        return ERR_INVALID;
    // grid.z is the slice bound: the largest len a row of this call can hold is min(window (if any), max_pages * PAGE,
    // max_pos_hint + 1 (if given)), cut by the layer's own chunk (128 keys for a sliding-window layer, 512 for global) and
    // SPLIT_MAX. That launches exactly the slices any row can own: 8/16 slices on a 1024/2048 SWA layer, and as many
    // global slices as the call's context can reach. The part stride stays SPLIT_MAX, and a slice past a row's own count
    // is never launched and never read by the reduce pass.
    const int chunk = split_chunk_size(window);
    long long len_cap = (long long)max_pages * (long long)PAGE;
    if (window > 0 && (long long)window < len_cap) len_cap = window;
    if (max_pos_hint > 0 && (long long)max_pos_hint + 1 < len_cap) len_cap = (long long)max_pos_hint + 1;
    long long nsplit_grid = (len_cap + chunk - 1) / chunk;
    if (nsplit_grid > SPLIT_MAX) nsplit_grid = SPLIT_MAX;
    if (nsplit_grid < 1) nsplit_grid = 1;
    const cudaStream_t st = gb_stream(stream);
    if (heads / kv_heads == 16) {
        // 16x KV-group tensor-core path: B rows per CTA (B in {4, 8, 16}; adaptive when force_b == 0), one warp per row,
        // grid (ceil(rows / B), kv_heads, nsplit_grid). Pick the largest B whose row-block grid still fills the device's
        // SMs (at least 96 when the SM count is unknown) and whose B <= rows (so idle warps are never launched): long
        // contexts (nsplit 32..64) and prefill (rows >= 32) select B = 16 for 4x fewer KV reads, short sliding-window
        // decode falls back to B = 8 or 4 to keep the card full. B never changes a row's bits.
        int b = force_b;
        if (b == 0) {
            const int sm = mg_sm_count();
            const long long target = sm > 0 ? sm : 96;
            const long long work = (long long)kv_heads * nsplit_grid;
            const int lim = mg_optin_smem();
            const size_t msh_smem = 4 * 16 * sizeof(int);  // static msh_ok/slot/j0/j1[16], counts against the SM budget
            const size_t smem16 = (size_t)(16 * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 16 * sizeof(float);
            const size_t smem8 = (size_t)(8 * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 8 * sizeof(float);
            b = 4;
            if (rows >= 16 && (long long)((rows + 15) / 16) * work >= target &&
                (lim == 0 || lim >= (int)(smem16 + msh_smem)))
                b = 16;
            else if (rows >= 8 && (long long)((rows + 7) / 8) * work >= target && (lim == 0 || lim >= (int)(smem8 + msh_smem)))
                b = 8;
        }
        if (b == 16) {
            const int lim = mg_optin_smem();
            const size_t smem16 = (size_t)(16 * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 16 * sizeof(float);
            if (lim > 0 && lim < (int)(smem16 + 4 * 16 * sizeof(int))) return ERR_INVALID;
            return mg_launch_tc<16>(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads,
                                    window, ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, st);
        }
        if (b == 8) {
            const int lim = mg_optin_smem();
            const size_t smem8 = (size_t)(8 * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 8 * sizeof(float);
            if (lim > 0 && lim < (int)(smem8 + 4 * 16 * sizeof(int))) return ERR_INVALID;
            return mg_launch_tc<8>(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads,
                                   window, ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, st);
        }
        return mg_launch_tc<4>(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                               ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, st);
    }
    const dim3 grid((unsigned)nsplit_grid, (unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_split_k, grid, dim3(WARP_NT), 0, st, (const u16*)q,
                               (const int*)slots, slot0, (const int*)pos, (const int*)block_table, (const u8*)k_cache,
                               (const u8*)v_cache, (float*)part, rows, heads, kv_heads, window, ring_pages, kv_fmt,
                               max_pages, n_slots, scale);
}

}  // namespace

// The KV write. k, v bf16 [rows, kv_heads, 128]; slots, pos i32 [rows] (absolute position); block_table i32
// [n_slots, max_pages]; k_cache, v_cache the page pool, bf16 (kv_fmt 0) or 68-byte q4 records (kv_fmt 1). ring_pages > 0
// selects the sliding-window ring: page_idx = (pos / 256) % ring_pages; 0 maps position p to page p / 256.
GB_EXPORT int gb_mg_kv_write(const void* k, const void* v, const void* slots, const void* pos, const void* block_table,
                             void* k_cache, void* v_cache, int rows, int kv_heads, int max_pages, int n_slots, int kv_fmt,
                             int ring_pages, void* stream) {
    if (rows < 0 || kv_heads <= 0 || max_pages <= 0 || n_slots < 0 || (kv_fmt != 0 && kv_fmt != 1) || ring_pages < 0)
        return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(k, rows) || bad_ptr(v, rows) || slots == nullptr || pos == nullptr || block_table == nullptr ||
        k_cache == nullptr || v_cache == nullptr)
        return ERR_INVALID;
    const long long warps = (long long)rows * kv_heads;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_kv_write_k, blocks_for(warps, WARP_NT / 32), dim3(WARP_NT), 0,
                               gb_stream(stream), (const u16*)k, (const u16*)v, (const int*)slots, (const int*)pos,
                               (const int*)block_table, (u8*)k_cache, (u8*)v_cache, rows, kv_heads, max_pages, n_slots,
                               kv_fmt, ring_pages);
}

// Attention split pass (see mg_attn_split_k). q bf16 [rows, heads, 128]; slots i32 [rows] (or nullptr: slot0 for every row);
// pos i32 [rows]; block_table i32 [n_slots, max_pages]; k_cache, v_cache the page pool; `part` f32 scratch of
// rows * heads * 64 * (2 + 128) * 4 bytes. window 0 = full causal, else key_pos >= max(0, p - window + 1). ring_pages 0 =
// global paging, > 0 = (key_pos / 256) % ring_pages. `kv_fmt` 0 bf16, 1 q4. `max_pos_hint` is an optional upper bound on
// the largest `pos` of the call (0 = unknown): it only trims the slice grid (no slice past the bound is launched), never
// changes a row's bits or which boxes its slices hold. Every row runs this pass (no short-row path), so a row's bits do
// not depend on the other rows, the batch size or decode-vs-prefill.
GB_EXPORT int gb_mg_attn_split(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                               const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                               int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                               int max_pos_hint, void* stream) {
    return mg_attn_split_launch(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                                ring_pages, kv_fmt, max_pages, n_slots, scale, max_pos_hint, 0, stream);
}

// gb_mg_attn_split with an explicit rows-per-CTA for the 16x KV-group tensor-core path (0 = adaptive): 4, 8 or 16. B
// never changes a row's bits (mg_attn_split_tc_k), so this is a test hook for B = 4 / 8 / 16 bit-identity.
GB_EXPORT int gb_mg_attn_split_b(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                                 const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                                 int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                                 int max_pos_hint, int rows_per_cta, void* stream) {
    return mg_attn_split_launch(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                                ring_pages, kv_fmt, max_pages, n_slots, scale, max_pos_hint, rows_per_cta, stream);
}

// Attention reduce pass (see mg_attn_reduce_k). gate bf16 [rows, heads, 128] or nullptr (no sigmoid gate); out bf16
// [rows, heads, 128]. Same slots/slot0/pos/window/n_slots as the split pass.
GB_EXPORT int gb_mg_attn_reduce(const void* gate, const void* slots, int slot0, const void* pos, const void* part, void* out,
                                int rows, int heads, int window, int n_slots, void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || window < 0 || n_slots < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (pos == nullptr || part == nullptr || out == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_reduce_k, grid, dim3(WARP_NT), 0, gb_stream(stream), (const u16*)gate,
                               (const int*)slots, slot0, (const int*)pos, (const float*)part, (u16*)out, rows, heads,
                               window, n_slots);
}

// Fused attention reduce + EXL3 rotate-in (see mg_attn_reduce_rot_in_k): the same inputs as gb_mg_attn_reduce plus
// `suh` fp16 [heads * 128], writing fp16 xh [rows, heads * 128] directly. Bit-identical to running gb_mg_attn_reduce
// and then gb_exl3_rotate_in(out, BF16, suh, xh, rows, heads * 128).
GB_EXPORT int gb_mg_attn_reduce_rot_in(const void* gate, const void* slots, int slot0, const void* pos, const void* part,
                                       const void* suh, void* xh, int rows, int heads, int window, int n_slots,
                                       void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || window < 0 || n_slots < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (pos == nullptr || part == nullptr || suh == nullptr || xh == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_reduce_rot_in_k, grid, dim3(WARP_NT), 0, gb_stream(stream),
                               (const u16*)gate, (const int*)slots, slot0, (const int*)pos, (const float*)part,
                               (const half*)suh, (half*)xh, rows, heads, window, n_slots);
}

// Scaled logit softcap in place: logits f32 [rows, stride]; columns [0, valid) -> cap * tanh((x * scale) / cap); columns
// [valid, stride) -> -inf.
GB_EXPORT int gb_mg_scale_softcap(void* logits, long long rows, int stride, int valid, float scale, float cap, void* stream) {
    if (rows < 0 || stride <= 0 || valid < 0 || valid > stride || !isfinite(scale) || !(cap > 0.0f) || !isfinite(cap))
        return ERR_INVALID;
    const long long total = rows * (long long)stride;
    if (total == 0) return 0;
    if (logits == nullptr) return ERR_INVALID;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_scale_softcap_k, blocks_for(total, SC_NT), dim3(SC_NT), 0, gb_stream(stream),
                               (float*)logits, total, stride, valid, scale, cap);
}

// Fused post-attention RMSNorm + residual add + pre-feedforward RMSNorm (see mg_postnorm_add_prenorm_k). x bf16
// [rows, hidden] (read only), post_w f32 [hidden], res bf16 [rows, hidden] (updated in place), next_w f32 [hidden],
// normed bf16 [rows, hidden] (out). hidden % 8 == 0; all pointers 16-byte aligned. Bit-identical to
// glue::rmsnorm(x, post_w, x, ...) followed by glue::add_rmsnorm(x, res, next_w, res, normed, ...).
GB_EXPORT int gb_mg_postnorm_add_prenorm(const void* x, const void* post_w, void* res, const void* next_w, void* normed,
                                         int rows, int hidden, float post_eps, float eps, void* stream) {
    if (rows < 0 || hidden <= 0 || hidden % 8 != 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (x == nullptr || post_w == nullptr || res == nullptr || next_w == nullptr || normed == nullptr) return ERR_INVALID;
    if (!aligned16(x) || !aligned16(post_w) || !aligned16(res) || !aligned16(next_w) || !aligned16(normed))
        return ERR_INVALID;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_postnorm_add_prenorm_k, dim3((unsigned)rows), dim3(FUSED_NT), 0,
                               gb_stream(stream), (const u16*)x, (const float*)post_w, (u16*)res, (const float*)next_w,
                               (u16*)normed, hidden, post_eps, eps);
}

// Fused SwiGLU + EXL3 rotate-in (see mg_swiglu_rot_in_k). gate, up bf16 [rows, k]; suh fp16 [k]; xh fp16 [rows, k] (out).
// k % 128 == 0; 0 <= rows <= 65535. Bit-identical to glue::swiglu(gate, up, act, rows * k) followed by
// gb_exl3_rotate_in(act, BF16, suh, xh, rows, k), without the intermediate bf16 buffer.
GB_EXPORT int gb_mg_swiglu_rot_in(const void* gate, const void* up, const void* suh, void* xh, int rows, int k,
                                  void* stream) {
    if (rows < 0 || rows > 65535 || k <= 0 || k % 128 != 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (gate == nullptr || up == nullptr || suh == nullptr || xh == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)(k / 128), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_swiglu_rot_in_k, grid, dim3(32), 0, gb_stream(stream), (const u16*)gate,
                               (const u16*)up, (const half*)suh, (half*)xh, k);
}
