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
#include <cublas_v2.h>
#include <cublasLt.h>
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
constexpr int SWA_SPLIT_CHUNK = 128;   // decode (rows < SWA_PREFILL_MIN_ROWS) keys per slice of a sliding-window layer
constexpr int SWA_PREFILL_CHUNK = 512; // prefill (rows >= SWA_PREFILL_MIN_ROWS) keys per slice of a sliding-window layer
constexpr int SWA_PREFILL_MIN_ROWS = 512; // call row count separating the decode chunk from the prefill chunk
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

// Keys per slice of a layer: a sliding-window layer uses `swa_chunk` (128 on decode rows < 512, 512 on prefill rows >= 512),
// a global layer SPLIT_CHUNK. The chunk is passed in from the launcher, which picks it from the call's row count only.
__host__ __device__ __forceinline__ int split_chunk_size(int window, int swa_chunk) { return window > 0 ? swa_chunk : SPLIT_CHUNK; }
__host__ inline int split_chunk_for_call(int window, int prefill_mode) {
    return window > 0 ? (prefill_mode ? SWA_PREFILL_CHUNK : SWA_SPLIT_CHUNK) : SPLIT_CHUNK;
}
__host__ inline int swa_chunk_for_call(int prefill_mode) {
    return prefill_mode ? SWA_PREFILL_CHUNK : SWA_SPLIT_CHUNK;
}

// Slices of a split row of `len` visible keys, and the keys per slice (slice s covers [lo + s * chunk, lo + (s + 1) * chunk),
// clipped to p; the last slice takes the rest). Both depend on the row's own len and the layer's window only, so a row's
// bits never depend on the other rows of its call or on how a prompt was chunked.
__device__ __forceinline__ int split_count(int len, int window, int swa_chunk) {
    const int chunk = split_chunk_size(window, swa_chunk);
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

// FA2 variant: Q fragments preloaded once per warp (`qa[8][4]` from ldmatrix4 of qw), same k order / mma ops as
// scores_slot so the score bits are identical.
__device__ __forceinline__ void scores_slot_q(float (*s)[4], const uint32_t (&qa)[8][4], const uint4* kt, int lane) {
    const int mt = lane >> 3;
#pragma unroll
    for (int k = 0; k < MG_K16; ++k) {
#pragma unroll
        for (int n = 0; n < 4; n += 2) {
            uint32_t b[4];
            ldmatrix4(b, kt + sw(8 * (n + (mt >> 1)) + (lane & 7), 2 * k + (mt & 1)));
            if (k == 0) {
                mma0(s[n], qa[k], b[0], b[1]);
                mma0(s[n + 1], qa[k], b[2], b[3]);
            } else {
                mma(s[n], qa[k], b[0], b[1]);
                mma(s[n + 1], qa[k], b[2], b[3]);
            }
        }
    }
}

// FA2 pipelined twin of scores_slot: identical mma order and operands, but the ldmatrix of step t+1 is issued before the
// two mma of step t (16 k/n steps per 32-key tile), hiding shared-memory latency behind the tensor pipe.
__device__ __forceinline__ void scores_slot_p(float (*s)[4], const uint4* qw, const uint4* kt, int lane) {
    const int mt = lane >> 3;
    uint32_t b[2][4];
    auto ld_b = [&](int step, uint32_t (&dst)[4]) {
        const int k = step >> 1, n = 2 * (step & 1);
        ldmatrix4(dst, kt + sw(8 * (n + (mt >> 1)) + (lane & 7), 2 * k + (mt & 1)));
    };
    ld_b(0, b[0]);
#pragma unroll
    for (int k = 0; k < MG_K16; ++k) {
        uint32_t a[4];
        ldmatrix4(a, qw + sw(lane & 15, 2 * k + (lane >> 4)));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int step = 2 * k + j;
            if (step + 1 < 16) ld_b(step + 1, b[(step + 1) & 1]);
            const int n = 2 * j;
            if (k == 0) {
                mma0(s[n], a, b[step & 1][0], b[step & 1][1]);
                mma0(s[n + 1], a, b[step & 1][2], b[step & 1][3]);
            } else {
                mma(s[n], a, b[step & 1][0], b[step & 1][1]);
                mma(s[n + 1], a, b[step & 1][2], b[step & 1][3]);
            }
        }
    }
}

// FA2 pipelined twin of values_slot: prefetch the next i's V fragment before the two mma of the current one.
__device__ __forceinline__ void values_slot_p(float (&o)[MG_NB][4], const uint32_t (&pa0)[4],
                                              const uint32_t (&pa1)[4], const uint4* vt, int lane) {
    const int mt = lane >> 3;
    uint32_t b[2][4];
    auto ld_v = [&](int step, uint32_t (&dst)[4]) {
        const int half = step >> 3, i = 2 * (step & 7);
        ldmatrix4t(dst, vt + sw(16 * half + 8 * (mt & 1) + (lane & 7), i + (mt >> 1)));
    };
    ld_v(0, b[0]);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t(&pa)[4] = half == 0 ? pa0 : pa1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int step = half * 8 + j;
            if (step + 1 < 16) ld_v(step + 1, b[(step + 1) & 1]);
            mma(o[2 * j], pa, b[step & 1][0], b[step & 1][1]);
            mma(o[2 * j + 1], pa, b[step & 1][2], b[step & 1][3]);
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

// FA2 variant of fold_tile32: identical arithmetic (masks, maxes, ex2, bf16 rounding, l sum, o rescale) with the
// warp-row softmax state (m0, m1, l0, l1) held in thread registers (no shared state array: B = 16 fits the 99 KiB
// dynamic-shared ceiling) and the packed bf16 probabilities returned in registers (pa[0] = keys 0..15, pa[1] = 16..31).
__device__ __forceinline__ void fold_tile32_r(float (&sc)[4][4], int kb, int j0, int j1, float sc2, float& sm0,
                                              float& sm1, float& sl0, float& sl1, float (&o)[MG_NB][4],
                                              uint32_t (&pa)[2][4]) {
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
        pa[n >> 1][2 * (n & 1)] = pack_bf16(sc[n][0], sc[n][1]);
        pa[n >> 1][2 * (n & 1) + 1] = pack_bf16(sc[n][2], sc[n][3]);
    }
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const uint32_t w0 = pa[n >> 1][2 * (n & 1)], w1 = pa[n >> 1][2 * (n & 1) + 1];
        s0 = __fadd_rn(s0, __fadd_rn(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u)));
        s1 = __fadd_rn(s1, __fadd_rn(__uint_as_float(w1 << 16), __uint_as_float(w1 & 0xffff0000u)));
    }
    sm0 = n0;
    sm1 = n1;
    sl0 = __fmaf_rn(sl0, a0, s0);
    sl1 = __fmaf_rn(sl1, a1, s1);
    {
        // x * 1.0f is bit-preserving (NaN and signed zero included), so the rescale is skipped unless the row's max moved.
        if (a0 != 1.0f) {
#pragma unroll
            for (int i = 0; i < MG_NB; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
            }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int i = 0; i < MG_NB; ++i) {
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
        }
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
    int n_slots, float scale, int swa_chunk) {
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
                const int nsplit = split_count(len, window, swa_chunk);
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

// Wave 5D FA2 prefill (`mg_attn_prefill_fa2_k<B>`): the 16-Q-head/CTA single-pass GQA kernel with a 2-stage cp.async
// K/V ring, now with (a) the unmasked full-tile softmax fast path (`fold_tile32_r2<false>`: bit-identical to the masked
// fold with all range predicates true) and (b) an integer Q4 KV piece decoder (`decode_q4_piece`: E2M1 magnitude and E8M0
// group scale folded directly into bf16 bits instead of float multiplies + cvt per nibble). A 4-Q-head/CTA GQA variant
// (grid.y = 8, Q in registers) was also implemented and verified bit-identical against the split reference in Wave 5D,
// but benchmarked slower on GB10 (4x KV staging / Q4 decode per FLOP and fewer resident warps), so the 16-Q-head/CTA
// layout is kept. Per (row, head) arithmetic is unchanged: same 32-key tile order, same masked score fold, same bf16
// probability rounding, same fp32 online-softmax rescale and sigmoid-gate epilogue, so a row's bits depend only on its
// own (q, gate, pos, slot), window, kv_fmt and head.

// Per-row masked fold of one 32-key score tile into the online state. Row a of the M-tile is token `row0 + gk`
// (sc[n][0..1]) with key range [j0a, j1a); row b is token `row0 + gk + 8` (sc[n][2..3]) with [j0b, j1b). MASKED=false
// is the fast path when the whole tile is visible to every active row of the slot group (bit-identical arithmetic to
// the masked path with all four in-range predicates true).
template <bool MASKED>
__device__ __forceinline__ void fold_tile32_r2(float (&sc)[4][4], int kb, int j0a, int j1a, int j0b, int j1b,
                                               float sc2, float& sm0, float& sm1, float& sl0, float& sl1,
                                               float (&o)[MG_NB][4], uint32_t (&pa)[2][4]) {
    float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = kb + 8 * n;
        if constexpr (MASKED) {
            const bool in0a = c >= j0a && c < j1a, in1a = c + 1 >= j0a && c + 1 < j1a;
            const bool in0b = c >= j0b && c < j1b, in1b = c + 1 >= j0b && c + 1 < j1b;
            sc[n][0] = in0a ? __fmul_rn(sc[n][0], sc2) : -INFINITY;
            sc[n][1] = in1a ? __fmul_rn(sc[n][1], sc2) : -INFINITY;
            sc[n][2] = in0b ? __fmul_rn(sc[n][2], sc2) : -INFINITY;
            sc[n][3] = in1b ? __fmul_rn(sc[n][3], sc2) : -INFINITY;
        } else {
            sc[n][0] = __fmul_rn(sc[n][0], sc2);
            sc[n][1] = __fmul_rn(sc[n][1], sc2);
            sc[n][2] = __fmul_rn(sc[n][2], sc2);
            sc[n][3] = __fmul_rn(sc[n][3], sc2);
        }
        tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
    }
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
    }
    const bool act0 = MASKED ? (tm0 != -INFINITY) : true;
    const bool act1 = MASKED ? (tm1 != -INFINITY) : true;
    const float n0 = act0 ? fmaxf(sm0, tm0) : sm0, n1 = act1 ? fmaxf(sm1, tm1) : sm1;
    const float a0 = act0 ? (sm0 == -INFINITY ? 0.0f : ex2(__fsub_rn(sm0, n0))) : 1.0f;
    const float a1 = act1 ? (sm1 == -INFINITY ? 0.0f : ex2(__fsub_rn(sm1, n1))) : 1.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = kb + 8 * n;
        if constexpr (MASKED) {
            const bool in0a = c >= j0a && c < j1a, in1a = c + 1 >= j0a && c + 1 < j1a;
            const bool in0b = c >= j0b && c < j1b, in1b = c + 1 >= j0b && c + 1 < j1b;
            sc[n][0] = act0 && in0a ? ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = act0 && in1a ? ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = act1 && in0b ? ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = act1 && in1b ? ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        } else {
            sc[n][0] = act0 ? ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = act0 ? ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = act1 ? ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = act1 ? ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        pa[n >> 1][2 * (n & 1)] = pack_bf16(sc[n][0], sc[n][1]);
        pa[n >> 1][2 * (n & 1) + 1] = pack_bf16(sc[n][2], sc[n][3]);
    }
    // l sums the bf16-rounded probabilities the PV mma consumes, so the weights o is built from sum to l exactly
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const uint32_t w0 = pa[n >> 1][2 * (n & 1)], w1 = pa[n >> 1][2 * (n & 1) + 1];
        s0 = __fadd_rn(s0, __fadd_rn(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xffff0000u)));
        s1 = __fadd_rn(s1, __fadd_rn(__uint_as_float(w1 << 16), __uint_as_float(w1 & 0xffff0000u)));
    }
    sm0 = n0;
    sm1 = n1;
    sl0 = __fmaf_rn(sl0, a0, s0);
    sl1 = __fmaf_rn(sl1, a1, s1);
    {
        // x * 1.0f is bit-preserving (NaN and signed zero included), so the rescale is skipped unless the row's max moved.
        if (a0 != 1.0f) {
#pragma unroll
            for (int i = 0; i < MG_NB; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
            }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int i = 0; i < MG_NB; ++i) {
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
        }
    }
}

// Scores from Q A-fragments preloaded into registers (`qa[8][4]` for the 16-token M-tile) and the staged 32-key K tile;
// same ldmatrix order and mma sequence as scores_slot_p, so the score bits are identical.
__device__ __forceinline__ void scores_qa_p(float (*s)[4], const uint32_t (&qa)[8][4], const uint4* kt, int lane) {
    const int mt = lane >> 3;
    uint32_t b[2][4];
    auto ld_b = [&](int step, uint32_t (&dst)[4]) {
        const int k = step >> 1, n = 2 * (step & 1);
        ldmatrix4(dst, kt + sw(8 * (n + (mt >> 1)) + (lane & 7), 2 * k + (mt & 1)));
    };
    ld_b(0, b[0]);
#pragma unroll
    for (int k = 0; k < MG_K16; ++k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int step = 2 * k + j;
            if (step + 1 < 16) ld_b(step + 1, b[(step + 1) & 1]);
            const int n = 2 * j;
            if (k == 0) {
                mma0(s[n], qa[k], b[step & 1][0], b[step & 1][1]);
                mma0(s[n + 1], qa[k], b[step & 1][2], b[step & 1][3]);
            } else {
                mma(s[n], qa[k], b[step & 1][0], b[step & 1][1]);
                mma(s[n + 1], qa[k], b[step & 1][2], b[step & 1][3]);
            }
        }
    }
}

// Q4 KV piece decode into exact bf16 bits: nibble n (sign bit 3, E2M1 magnitude code n & 7) times the E8M0 group scale
// 2^(scale_byte - 127). The magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} are exact bf16 values (bit patterns
// (c>>1)<<7 + 0x3F00 + (c&1)<<6 for c >= 2, 0 for 0, 0x3F00 for 1), and the power-of-two group scale is an exact add to
// the bf16 exponent field, so this produces the same bits as the float `e2m1_mag(n&7) * e8m0_scale(byte)` path with
// integer ops only (no float multiplies or cvt per nibble).
__device__ __forceinline__ uint4 decode_q4_piece(const u8* __restrict__ rec, int piece) {
    const u32 w32 = *reinterpret_cast<const u32*>(rec + 4 * piece);
    const int e = (int)rec[64 + (piece >> 2)] - 127;
    u16 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned n = (w32 >> (4 * i)) & 15u;
        const unsigned c = n & 7u;
        unsigned mag = ((c >> 1) << 7) + 0x3F00u + ((c & 1u) << 6);
        if (c < 2u) mag = (c == 0u) ? 0u : 0x3F00u;
        const unsigned sb = mag ? (mag + ((unsigned)e << 7)) : 0u;
        h[i] = (u16)(sb | ((n & 8u) << 12));
    }
    uint4 r;
    r.x = (u32)h[0] | ((u32)h[1] << 16);
    r.y = (u32)h[2] | ((u32)h[3] << 16);
    r.z = (u32)h[4] | ((u32)h[5] << 16);
    r.w = (u32)h[6] | ((u32)h[7] << 16);
    return r;
}

// P-3: single-pass 16:1 GQA BF16 FlashAttention-2 prefill kernel. B rows per CTA (B in {4, 8}), 32*B threads. Each warp
// owns one row and all 16 query heads of the kv group (the m16n8k16 M-tile); the B warps share each 32-key K/V tile.
// Online softmax over the whole [j0, j1) range with double-buffered K/V tiles (two buffers of 32-key K + 32-key V):
// zero split-K partials and zero reduce launch, the sigmoid output gate folded into the epilogue. Per-row arithmetic is
// tile-ascending and identical to mg_attn_split_tc_k + mg_attn_reduce_k up to the fp32 softmax rescale grouping, so a
// row's bits depend only on its own [lo, p], window and kv_fmt (row invariant; B never changes a row's bits).
template <int B>
__global__ void __launch_bounds__(32 * B, 1) mg_attn_prefill_fa2_k(
    const u16* __restrict__ q, const int* __restrict__ slots, int slot0, const int* __restrict__ pos,
    const int* __restrict__ block_table, const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
    u16* __restrict__ out, const u16* __restrict__ gate, int rows, int heads, int kv_heads, int window, int ring_pages,
    int kv_fmt, int max_pages, int n_slots, float scale) {
    pdl_wait();
    extern __shared__ __align__(16) uint4 smem_dyn[];
    __shared__ int msh_ok[16], msh_slot[16], msh_j0[16], msh_j1[16];
    uint4* qs = smem_dyn;                                   // [B][256] XOR-swizzled Q
    uint4* kvt = smem_dyn + B * 256;                        // [2 stages][2 (K,V)][512]
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rb = blockIdx.x, g = blockIdx.y;
    const int gq = lane >> 2, qd = lane & 3;
    {
        const int row = rb * B + warp;
        bool ok = false;
        int slot_w = 0, j0_w = 0, j1_w = 0;
        if (row < rows && g < kv_heads) {
            const int p = pos[row];
            const int slot = slots != nullptr ? slots[row] : slot0;
            if (p >= 0 && slot >= 0 && slot < n_slots) {
                j0_w = row_lo(p, window);
                j1_w = p + 1;
                slot_w = slot;
                ok = true;
            }
        }
        if (lane == 0) {
            msh_ok[warp] = ok ? 1 : 0;
            msh_slot[warp] = slot_w;
            msh_j0[warp] = j0_w;
            msh_j0[warp] = j0_w;
            msh_j1[warp] = j1_w;
        }
    }
    __syncthreads();
    unsigned full = 0u;
#pragma unroll 1
    for (int i = 0; i < B; ++i) full |= (msh_ok[i] ? 1u : 0u) << i;
    auto zero_row = [&](int row) {
        if (row >= rows || g >= kv_heads) return;
        const int head0 = g * 16 + gq, head1 = head0 + 8;
#pragma unroll
        for (int i = 0; i < MG_NB; ++i) {
            const int d = 8 * i + 2 * qd;
            const size_t o0 = ((size_t)row * heads + head0) * HEAD_DIM + d;
            const size_t o1 = ((size_t)row * heads + head1) * HEAD_DIM + d;
            out[o0] = 0; out[o0 + 1] = 0; out[o1] = 0; out[o1 + 1] = 0;
        }
    };
    if (full == 0u) {
        zero_row(rb * B + warp);
        pdl_trigger();
        return;
    }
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
    const float sc2 = __fmul_rn(scale, LOG2E);
    float o[MG_NB][4];
#pragma unroll
    for (int i = 0; i < MG_NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[4][4];
    float sm0 = -INFINITY, sm1 = -INFINITY, sl0 = 0.0f, sl1 = 0.0f;
    auto stage_kv = [&](int t, int blk, int gmin, int gmax, uint4* stage) {
        if (kv_fmt == 0) {
            const uint4* cu = reinterpret_cast<const uint4*>(k_cache);
            const uint4* cv = reinterpret_cast<const uint4*>(v_cache);
#pragma unroll
            for (int idx = tid; idx < 512; idx += 32 * B) {
                const int r = idx >> 4;
                const int piece = idx & 15;
                const int key = t + r;
                const bool in = key >= gmin && key < gmax;
                const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                cp16z(stage + sw(r, piece), cu + tok * 16 + piece, in);
                cp16z(stage + 512 + sw(r, piece), cv + tok * 16 + piece, in);
            }
            commit();
        } else {
#pragma unroll
            for (int idx = tid; idx < 512; idx += 32 * B) {
                const int r = idx >> 4;
                const int piece = idx & 15;
                const int key = t + r;
                uint4 vk = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
                if (key >= gmin && key < gmax) {
                    const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                    vk = decode_q4_piece(k_cache + tok * Q4_REC, piece);
                    vv = decode_q4_piece(v_cache + tok * Q4_REC, piece);
                }
                stage[sw(r, piece)] = vk;
                stage[512 + sw(r, piece)] = vv;
            }
        }
    };
    unsigned handled = 0u;
    while (handled != full) {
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
        auto tile_blk = [&](int t) -> int {
            int pi = t / PAGE;
            if (ring_pages > 0) pi %= ring_pages;
            if (pi < 0 || pi >= max_pages) return -1;
            return block_table[(size_t)gslot * max_pages + pi];
        };
        int t = gmin & ~31, blk = -1;
        while (t < gmax) {
            blk = tile_blk(t);
            if (blk >= 0) break;
            t += 32;
        }
        if (t < gmax) {
            int cur = 0;
            stage_kv(t, blk, gmin, gmax, kvt + cur * 1024);
            while (t < gmax) {
                int tn = t + 32, blkn = -1;
                while (tn < gmax) {
                    blkn = tile_blk(tn);
                    if (blkn >= 0) break;
                    tn += 32;
                }
                const int nxt = cur ^ 1;
                const bool staged_next = tn < gmax;
                if (staged_next) stage_kv(tn, blkn, gmin, gmax, kvt + nxt * 1024);
                if (kv_fmt == 0) {
                    if (staged_next) wait_group<1>();
                    else wait_group<0>();
                }
                __syncthreads();
                if (in_group) {
                    uint32_t pa[2][4];
                    scores_slot_p(&sc[0], qw, kvt + cur * 1024, lane);
                    const int j0w = msh_j0[warp], j1w = msh_j1[warp];
                    if (t >= j0w && t + 32 <= j1w)
                        fold_tile32_r2<false>(sc, t + 2 * qd, j0w, j1w, j0w, j1w, sc2, sm0, sm1, sl0, sl1, o, pa);
                    else
                        fold_tile32_r2<true>(sc, t + 2 * qd, j0w, j1w, j0w, j1w, sc2, sm0, sm1, sl0, sl1, o, pa);
                    values_slot_p(o, pa[0], pa[1], kvt + cur * 1024 + 512, lane);
                }
                __syncthreads();
                t = tn;
                blk = blkn;
                cur = nxt;
            }
        }
    }
    if (msh_ok[warp]) {
        const int row = rb * B + warp;
        const float l0 = quad_sum(sl0), l1 = quad_sum(sl1);
        const bool empty = !(l0 > 0.0f || l1 > 0.0f);
        const int head0 = g * 16 + gq, head1 = head0 + 8;
#pragma unroll
        for (int i = 0; i < MG_NB; ++i) {
            const int d = 8 * i + 2 * qd;
            const size_t o0 = ((size_t)row * heads + head0) * HEAD_DIM + d;
            const size_t o1 = ((size_t)row * heads + head1) * HEAD_DIM + d;
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            if (!empty) {
                a00 = rbf(o[i][0] / l0);
                a01 = rbf(o[i][1] / l0);
                a10 = rbf(o[i][2] / l1);
                a11 = rbf(o[i][3] / l1);
                if (gate != nullptr) {
                    a00 = a00 * sigmoid_f(bf2f(gate[o0]));
                    a01 = a01 * sigmoid_f(bf2f(gate[o0 + 1]));
                    a10 = a10 * sigmoid_f(bf2f(gate[o1]));
                    a11 = a11 * sigmoid_f(bf2f(gate[o1 + 1]));
                }
            }
            out[o0] = f2bf(a00);
            out[o0 + 1] = f2bf(a01);
            out[o1] = f2bf(a10);
            out[o1 + 1] = f2bf(a11);
        }
    } else {
        zero_row(rb * B + warp);
    }
    pdl_trigger();
}


// --------------------------------------------------------------------------------- draft-tree kernels (mg tree windows)
// Node buffers: one window's K / V rows in the layer's cache format (bf16 records or 68-byte q4 records), laid out
// [rows][kv_heads][record_bytes] (record index = row * kv_heads + kv_head). One warp per (row, kv head), the exact
// quantisation of mg_kv_write_k (store_rec4), so a node record is bit-identical to the cache record the same row would
// write at its position in a chain step.
__global__ void __launch_bounds__(WARP_NT) mg_node_write_k(const u16* __restrict__ k, const u16* __restrict__ v,
                                                           u8* __restrict__ node_k, u8* __restrict__ node_v, int rows,
                                                           int kv_heads, int kv_fmt) {
    pdl_wait();
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= rows * kv_heads) return;  // warp-uniform
    const int row = wid / kv_heads, g = wid - row * kv_heads;
    const int lane = threadIdx.x & 31;
    const size_t tok = (size_t)row * kv_heads + g;
    const size_t src = ((size_t)row * kv_heads + g) * HEAD_DIM;
    store_rec4(k + src, node_k, tok, kv_fmt, lane);
    store_rec4(v + src, node_v, tok, kv_fmt, lane);
    pdl_trigger();
}

// Tree attention split pass (16x KV-group tensor-core path; 32Q / 2KV). One CTA = (block of B rows, kv head, slice s).
// A row's visible keys are the committed prefix positions [0, base) read from the paged/ring cache (base = the root's
// logical position = the slot's committed length) followed by its ancestors' keys at logical positions base .. p, read
// from the node buffers through `paths[row][key - base]` (row 0 of the path is the root). Key positions in a slice are
// partitioned exactly as a chain row's are (`split_count` / `split_chunk` of the row's own len), and every tile folds
// through the same mma / fold_tile32 / values_slot arithmetic in the same ascending key order as mg_attn_split_tc_k, so
// a row's slice state is bit-identical to the chain decode of its root path. Tiles wholly below every row's base are
// staged once for the slot group from the cache (shared, as in the chain kernel); tiles touching or above the base are
// staged per row: keys below base come from the cache, keys at/above it from that row's ancestors' node records.
// Siblings that share a logical key position never share a tile, so cross-branch keys cannot leak.
template <int B>
__global__ void __launch_bounds__(32 * B, B >= 16 ? 1 : 2) mg_attn_split_tree_tc_k(
    const u16* __restrict__ q, const int* __restrict__ slots, int slot0, const int* __restrict__ pos,
    const int* __restrict__ row_base, const int* __restrict__ paths, int path_stride,
    const u8* __restrict__ node_k, const u8* __restrict__ node_v,
    const int* __restrict__ block_table, const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
    float* __restrict__ part, int rows, int heads, int kv_heads, int window, int ring_pages, int kv_fmt, int max_pages,
    int n_slots, float scale, int swa_chunk) {
    pdl_wait();
    extern __shared__ __align__(16) uint4 smem_dyn[];
    __shared__ int msh_ok[16], msh_slot[16], msh_j0[16], msh_j1[16], msh_base[16];
    uint4* qs = smem_dyn;
    uint4* kvt = smem_dyn + B * 256;        // 32-key K tile
    uint4* kvt_v = smem_dyn + B * 256 + 512;  // 32-key V tile (staged with K: one wait, one barrier phase)
    float* st_sh = reinterpret_cast<float*>(smem_dyn + B * 256 + 1024);  // [4][32 * B] softmax state
    uint32_t* pa_sh = reinterpret_cast<uint32_t*>(st_sh + 4 * 32 * B);  // [8][32 * B] packed PV probabilities
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int rb = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
    {
        const int row = rb * B + warp;
        bool ok = false;
        int slot_w = 0, j0_w = 0, j1_w = 0, base_w = 0;
        if (row < rows && g < kv_heads && s < SPLIT_MAX) {
            const int p = pos[row];
            const int slot = slots != nullptr ? slots[row] : slot0;
            if (p >= 0 && slot >= 0 && slot < n_slots) {
                const int lo = row_lo(p, window);
                const int len = p - lo + 1;
                const int nsplit = split_count(len, window, swa_chunk);
                if (s < nsplit) {
                    const int chunk = split_chunk(len, nsplit);
                    j0_w = lo + s * chunk;
                    const int e = lo + (s + 1) * chunk;
                    j1_w = e < p + 1 ? e : (p + 1);
                    slot_w = slot;
                    base_w = row_base[row];
                    ok = true;
                }
            }
        }
        if (lane == 0) {
            msh_ok[warp] = ok ? 1 : 0;
            msh_slot[warp] = slot_w;
            msh_j0[warp] = j0_w;
            msh_j1[warp] = j1_w;
            msh_base[warp] = base_w;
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
    // Shared prefix tile (keys wholly below base): staged from the cache for the group's union range [gmin, gmax).
    auto stage_cache = [&](const u8* cache, int t, int blk, int gmin, int gmax, uint4* dst) {
        if (kv_fmt == 0) {
            const uint4* cu = reinterpret_cast<const uint4*>(cache);
#pragma unroll
            for (int it = 0; it < 16 / B; ++it) {
                const int r = it * (2 * B) + (tid >> 4);
                const int piece = tid & 15;
                const int key = t + r;
                const bool in = key >= gmin && key < gmax;
                const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                cp16z(dst + sw(r, piece), cu + tok * 16 + piece, in);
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
                dst[sw(r, piece)] = v;
            }
        }
    };
    // Per-row tile: keys in the row's slice [j0r, j1r); keys < base from the cache, keys >= base from the node rows of
    // the row's path table (path_stride entries: root at level 0, -1 past the row).
    auto stage_row = [&](const u8* cache, const u8* node, int t, int gslot, int j0r, int j1r, int base, const int* pth,
                         uint4* dst) {
        if (kv_fmt == 0) {
            const uint4* cu = reinterpret_cast<const uint4*>(cache);
            const uint4* nu = reinterpret_cast<const uint4*>(node);
#pragma unroll
            for (int it = 0; it < 16 / B; ++it) {
                const int r = it * (2 * B) + (tid >> 4);
                const int piece = tid & 15;
                const int key = t + r;
                const bool in = key >= j0r && key < j1r;
                const uint4* srcp = nu;
                bool read = false;
                if (in) {
                    if (key < base) {
                        int pi = key / PAGE;
                        if (ring_pages > 0) pi %= ring_pages;
                        if (pi >= 0 && pi < max_pages) {
                            const int blk = block_table[(size_t)gslot * max_pages + pi];
                            if (blk >= 0) {
                                const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                                srcp = cu + tok * 16;
                                read = true;
                            }
                        }
                    } else {
                        const int lvl = key - base;
                        const int srow = (lvl >= 0 && lvl < path_stride) ? pth[lvl] : -1;
                        if (srow >= 0) {
                            const size_t tok = (size_t)srow * kv_heads + g;
                            srcp = nu + tok * 16;
                            read = true;
                        }
                    }
                }
                cp16z(dst + sw(r, piece), read ? srcp + piece : nu, read);
            }
            commit();
        } else {
#pragma unroll
            for (int it = 0; it < 16 / B; ++it) {
                const int r = it * (2 * B) + (tid >> 4);
                const int piece = tid & 15;
                const int key = t + r;
                const bool in = key >= j0r && key < j1r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (in) {
                    const u8* rec = nullptr;
                    if (key < base) {
                        int pi = key / PAGE;
                        if (ring_pages > 0) pi %= ring_pages;
                        if (pi >= 0 && pi < max_pages) {
                            const int blk = block_table[(size_t)gslot * max_pages + pi];
                            if (blk >= 0) {
                                const size_t tok = ((size_t)blk * PAGE + (size_t)(key % PAGE)) * kv_heads + g;
                                rec = cache + tok * Q4_REC;
                            }
                        }
                    } else {
                        const int lvl = key - base;
                        const int srow = (lvl >= 0 && lvl < path_stride) ? pth[lvl] : -1;
                        if (srow >= 0) rec = node + ((size_t)srow * kv_heads + g) * Q4_REC;
                    }
                    if (rec != nullptr) {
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
                }
                dst[sw(r, piece)] = v;
            }
        }
    };
    unsigned handled = 0u;
    while (handled != full) {
        // ---- the next slot group: the first unhandled row and every later row of the same (slot, base)
        const int leader = __ffs((int)(~handled & full)) - 1;
        const int gslot = msh_slot[leader];
        const int gbase = msh_base[leader];
        unsigned gmask = 0u;
#pragma unroll 1
        for (int i = 0; i < B; ++i)
            if (((full >> i) & 1u) && msh_slot[i] == gslot && msh_base[i] == gbase && !((handled >> i) & 1u)) gmask |= 1u << i;
        handled |= gmask;
        int gmin = 0x7fffffff, gmax = -1;
#pragma unroll 1
        for (int i = 0; i < B; ++i)
            if ((gmask >> i) & 1u) {
                gmin = min(gmin, msh_j0[i]);
                gmax = max(gmax, msh_j1[i]);
            }
        const bool in_group = ((gmask >> warp) & 1u) != 0u;  // warp-uniform
        for (int t = gmin & ~31; t < gmax; t += 32) {
            if (t + 32 <= gbase) {
                // a tile wholly below the root position: shared prefix keys, staged once for the slot group
                int pi = t / PAGE;
                if (ring_pages > 0) pi %= ring_pages;
                if (pi < 0 || pi >= max_pages) continue;  // CTA-uniform
                const int blk = block_table[(size_t)gslot * max_pages + pi];
                if (blk < 0) continue;  // CTA-uniform
                stage_cache(k_cache, t, blk, gmin, gmax, kvt);
                stage_cache(v_cache, t, blk, gmin, gmax, kvt_v);
                if (kv_fmt == 0) wait_group<0>();
                __syncthreads();
                if (in_group) {
                    scores_slot(&sc[0], qw, kvt, lane);
                    fold_tile32(sc, t + 2 * qd, msh_j0[warp], msh_j1[warp], sc2, st_sh, 32 * B, o, pa_sh);
                    uint32_t pa[2][4];
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k) pa[j][k] = pa_sh[(4 * j + k) * (32 * B) + tid];
                    values_slot(o, pa[0], pa[1], kvt_v, lane);
                }
                __syncthreads();
            } else {
                // tiles touching or above the root: one row at a time, its keys staged by logical position
                for (int i = 0; i < B; ++i) {
                    if (!((gmask >> i) & 1u)) continue;
                    const int j0r = msh_j0[i], j1r = msh_j1[i];
                    if (j1r <= t || j0r >= t + 32) continue;
                    const int rowi = rb * B + i;
                    const int* pth = paths + (size_t)rowi * path_stride;
                    stage_row(k_cache, node_k, t, gslot, j0r, j1r, gbase, pth, kvt);
                    stage_row(v_cache, node_v, t, gslot, j0r, j1r, gbase, pth, kvt_v);
                    if (kv_fmt == 0) wait_group<0>();
                    __syncthreads();
                    const bool me = (warp == i);
                    if (me) {
                        scores_slot(&sc[0], qw, kvt, lane);
                        fold_tile32(sc, t + 2 * qd, j0r, j1r, sc2, st_sh, 32 * B, o, pa_sh);
                        uint32_t pa[2][4];
#pragma unroll
                        for (int j = 0; j < 2; ++j)
#pragma unroll
                            for (int k = 0; k < 4; ++k) pa[j][k] = pa_sh[(4 * j + k) * (32 * B) + tid];
                        values_slot(o, pa[0], pa[1], kvt_v, lane);
                    }
                    __syncthreads();
                }
            }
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

// Copy n node-buffer rows (record of kv_fmt per kv head) into the paged/ring cache at pos[e] of slots[e]: the commit of
// an accepted tree path. Node records are already in the cache's format (quantised by mg_node_write_k).
__global__ void __launch_bounds__(WARP_NT) mg_kv_write_rows_k(
    const u8* __restrict__ node_k, const u8* __restrict__ node_v, const int* __restrict__ src_row,
    const int* __restrict__ slots, const int* __restrict__ pos, const int* __restrict__ block_table, u8* __restrict__ k_cache,
    u8* __restrict__ v_cache, int n, int kv_heads, int max_pages, int n_slots, int kv_fmt, int ring_pages) {
    pdl_wait();
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wid >= n * kv_heads) return;  // warp-uniform
    const int e = wid / kv_heads, g = wid - e * kv_heads;
    const int lane = threadIdx.x & 31;
    const int p = pos[e];
    const int slot = slots[e];
    const int srow = src_row[e];
    if (p < 0 || slot < 0 || slot >= n_slots || srow < 0) return;  // warp-uniform
    int page_idx = p / PAGE;
    if (ring_pages > 0) page_idx = page_idx % ring_pages;
    if (page_idx < 0 || page_idx >= max_pages) return;  // warp-uniform
    const int page = block_table[(size_t)slot * max_pages + page_idx];
    if (page < 0) return;
    const size_t dst = ((size_t)page * PAGE + (size_t)(p % PAGE)) * kv_heads + g;
    const size_t src = (size_t)srow * kv_heads + g;
    if (kv_fmt == 0) {
        const uint2 wk = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(node_k) + src * HEAD_DIM + 4 * lane);
        const uint2 wv = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(node_v) + src * HEAD_DIM + 4 * lane);
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(k_cache) + dst * HEAD_DIM + 4 * lane) = wk;
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(v_cache) + dst * HEAD_DIM + 4 * lane) = wv;
    } else if (lane < 17) {
        const u32 wk = *reinterpret_cast<const u32*>(node_k + src * Q4_REC + 4 * lane);
        const u32 wv = *reinterpret_cast<const u32*>(node_v + src * Q4_REC + 4 * lane);
        *reinterpret_cast<u32*>(k_cache + dst * Q4_REC + 4 * lane) = wk;
        *reinterpret_cast<u32*>(v_cache + dst * Q4_REC + 4 * lane) = wv;
    }
    pdl_trigger();
}

// Gather n rows (row_elems bf16 each) of src[src_row[e]] into dst[e]: the accepted path's DFlash-2 taps for the absorb.
__global__ void __launch_bounds__(256) mg_gather_rows_k(u16* __restrict__ dst, const u16* __restrict__ src,
                                                        const int* __restrict__ src_row, int n, int row_elems) {
    const int e = blockIdx.x;
    if (e >= n) return;
    const int srow = src_row[e];
    if (srow < 0) return;
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)srow * row_elems);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)e * row_elems);
    const int chunks = row_elems / 8;  // 8 bf16 per uint4
    for (int i = threadIdx.x; i < chunks; i += blockDim.x) d[i] = s[i];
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
                                                           int n_slots, float scale, int swa_chunk) {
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
    const int nsplit = split_count(len, window, swa_chunk);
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
                                                            int n_slots, int swa_chunk) {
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
    const int nsplit = split_count(len, window, swa_chunk);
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
                                                                   int rows, int heads, int window, int n_slots, int swa_chunk) {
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
    const int nsplit = split_count(len, window, swa_chunk);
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

// ------------------------------------------------------------------------------------------ fused rotate-out + postnorm

// The EXL3 rotate-out epilogue's per-lane finish (exl3_linear.cu's finish()): 128-point Hadamard / sqrt(128) * svh + bias,
// spelled with the same explicit rounding intrinsics and the same sm_120/121 contraction split, so the bits match
// rot_out_kernel / rot_out_wide_kernel on every arch.
__device__ __forceinline__ void rot_out_finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
    if (bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        constexpr int first_fma = 0;             // sm_120 / sm_121: every lane contracts
#else
        constexpr int first_fma = 1;             // sm_86 / sm_89 / sm_90: lane 0 mul-mul-add, lanes 1..3 fma
        v[0] = __fadd_rn(__fmul_rn(__fmul_rn(v[0], HAD_SCALE), __half2float(__ldg(svh + col))), __half2float(bias[col]));
#endif
#pragma unroll
        for (int j = first_fma; j < 4; ++j)
            v[j] = __fmaf_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)), __half2float(bias[col + j]));
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE), __half2float(__ldg(svh + col + j)));
    }
}

// Fuses the EXL3 rotate-out epilogue of an o_proj / down_proj with mg_postnorm_add_prenorm_k: instead of rotate_out
// writing the bf16 projection to DRAM and postnorm reading it back (and a second launch), the epilogue computes the bf16
// row into shared memory and the three postnorm passes read it from there. The epilogue is rot_out_wide_kernel<float>'s
// source (ldcg4 partial loads, split sums in order, finish(), bf16 RN pair round), and the postnorm passes are
// mg_postnorm_add_prenorm_k's with `x` in shared memory, so `residual` and `normed` are bit-identical to the pair.
// One CTA per row, grid (rows,), block FUSED_NT: row-invariant like both kernels it merges. `c` is the [sk][rows][hidden]
// fp32 partials (sk >= 1; sk == 1 is a plain fp32 GEMM output). hidden must be a multiple of 128 and <= MG_SH_RNEW_MAX.
__global__ void __launch_bounds__(FUSED_NT) mg_postnorm_rot_out_k(const float* __restrict__ c,
                                                                  const half* __restrict__ svh,
                                                                  const half* __restrict__ bias,
                                                                  const float* __restrict__ post_w, u16* __restrict__ res,
                                                                  const float* __restrict__ next_w,
                                                                  u16* __restrict__ normed, int hidden, int sk,
                                                                  float post_eps, float eps) {
    pdl_wait();
    __shared__ __align__(16) u16 sh_x[MG_SH_RNEW_MAX];
    __shared__ __align__(16) u16 sh_r[MG_SH_RNEW_MAX];
    __shared__ float sm[FUSED_NT / 32];
    const int row = blockIdx.x;
    const size_t base = (size_t)row * hidden;
    const int nvec = hidden / 8;
    const int sk_i = sk;
    // 1. Rotate-out epilogue: one warp per 128-column block (32 lanes x 4 columns), the same lane->column map, partial
    // read order, finish() and bf16 rounding as rot_out_wide_kernel<float> with a bf16 `y` (store4_cs).
    {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nblk = hidden / 128;
        const size_t M = (size_t)gridDim.x;
        for (int blk = warp; blk < nblk; blk += FUSED_NT / 32) {
            const int col = blk * 128 + 4 * lane;
            const size_t at = base + (size_t)col;
            float4 s = __ldcg(reinterpret_cast<const float4*>(c + at));
            for (int q0 = 1; q0 < sk_i; q0 += 8) {
                float4 u[8];
#pragma unroll
                for (int d = 0; d < 8; ++d)
                    if (q0 + d < sk_i)
                        u[d] = __ldcg(reinterpret_cast<const float4*>(c + (size_t)(q0 + d) * M * (size_t)hidden + at));
#pragma unroll
                for (int d = 0; d < 8; ++d)
                    if (q0 + d < sk_i) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
            }
            float v[4] = {s.x, s.y, s.z, s.w};
            rot_out_finish(v, lane, svh, bias, col);
            uint2 pk;
            pk.x = pack2(v[0], v[1]);
            pk.y = pack2(v[2], v[3]);
            *reinterpret_cast<uint2*>(sh_x + col) = pk;
        }
    }
    __syncthreads();
    // Pass 1: ss_x = sum x^2 in glue::rmsnorm's order (x = the bf16 projection, now in shared memory).
    float ss_x = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8];
        unpack8(*(const uint4*)(sh_x + (size_t)v * 8), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss_x = ss_x + f[i] * f[i];
    }
    ss_x = block_sum<FUSED_NT>(ss_x, sm);
    const float inv_x = 1.0f / sqrtf(ss_x / (float)hidden + post_eps);
    // Pass 2 + 3: mg_postnorm_add_prenorm_k's passes with the residual kept in shared memory (hidden <= MG_SH_RNEW_MAX).
    float ss_r = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float xf[8], rf[8];
        unpack8(*(const uint4*)(sh_x + (size_t)v * 8), xf);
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
        *(uint4*)(sh_r + (size_t)v * 8) = pk;
    }
    ss_r = block_sum<FUSED_NT>(ss_r, sm);
    const float inv_r = 1.0f / sqrtf(ss_r / (float)hidden + eps);
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8], o[8];
        unpack8(*(const uint4*)(sh_r + (size_t)v * 8), f);
        const float4 nw0 = *(const float4*)(next_w + (size_t)v * 8);
        const float4 nw1 = *(const float4*)(next_w + (size_t)v * 8 + 4);
        const float wv[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (f[i] * inv_r) * wv[i];
        *(uint4*)(normed + base + (size_t)v * 8) = pack8(o);
    }
    pdl_trigger();
}

// P-2(b): prefill twin of `mg_postnorm_rot_out_k` for the FP8 arm's bf16 GEMM output `c` ([rows, hidden], row-major).
// `rs` is the FP8 input row scale, `wscale` the folded dequantization factor (`fp8_weight_scale / 448`), so the rotate-out
// epilogue is `rotate_out_wide_kernel<bf16>`'s finish_scaled(rs[row] * wscale) and bf16 rounding; the three post-norm
// passes are mg_postnorm_add_prenorm_k's verbatim. One CTA per row, grid (rows,), 256 threads, row invariant.
__global__ void __launch_bounds__(FUSED_NT) mg_postnorm_rot_out_bf16_k(
    const u16* __restrict__ c, const half* __restrict__ svh, const half* __restrict__ bias, const float* __restrict__ rs,
    float wscale, const float* __restrict__ post_w, u16* __restrict__ res, const float* __restrict__ next_w,
    u16* __restrict__ normed, int hidden, float post_eps, float eps) {
    pdl_wait();
    __shared__ __align__(16) u16 sh_x[MG_SH_RNEW_MAX];
    __shared__ __align__(16) u16 sh_r[MG_SH_RNEW_MAX];
    __shared__ float sm[FUSED_NT / 32];
    const int row = blockIdx.x;
    const size_t base = (size_t)row * hidden;
    const int nvec = hidden / 8;
    {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nblk = hidden / 128;
        const float s = rs ? rs[row] * wscale : 1.0f;
        for (int blk = warp; blk < nblk; blk += FUSED_NT / 32) {
            const int col = blk * 128 + 4 * lane;
            const size_t at = base + (size_t)col;
            const uint2 u = __ldcg(reinterpret_cast<const uint2*>(c + at));
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float v[4] = {a.x, a.y, b.x, b.y};
            fwht128(v, lane);
            if (bias) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[j] = __fmaf_rn(__fmul_rn(v[j], HAD_SCALE * s), __half2float(__ldg(svh + col + j)),
                                     __half2float(bias[col + j]));
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[j] = __fmul_rn(__fmul_rn(v[j], HAD_SCALE * s), __half2float(__ldg(svh + col + j)));
            }
            uint2 pk;
            pk.x = pack2(v[0], v[1]);
            pk.y = pack2(v[2], v[3]);
            *reinterpret_cast<uint2*>(sh_x + col) = pk;
        }
    }
    __syncthreads();
    // Pass 1: ss_x = sum x^2 in glue::rmsnorm's order (x = the bf16 projection in shared memory).
    float ss_x = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8];
        unpack8(*(const uint4*)(sh_x + (size_t)v * 8), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss_x = ss_x + f[i] * f[i];
    }
    ss_x = block_sum<FUSED_NT>(ss_x, sm);
    const float inv_x = 1.0f / sqrtf(ss_x / (float)hidden + post_eps);
    // Pass 2 + 3: mg_postnorm_add_prenorm_k's passes with the residual kept in shared memory (hidden <= MG_SH_RNEW_MAX).
    float ss_r = 0.f;
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float xf[8], rf[8];
        unpack8(*(const uint4*)(sh_x + (size_t)v * 8), xf);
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
        *(uint4*)(sh_r + (size_t)v * 8) = pk;
    }
    ss_r = block_sum<FUSED_NT>(ss_r, sm);
    const float inv_r = 1.0f / sqrtf(ss_r / (float)hidden + eps);
    for (int v = threadIdx.x; v < nvec; v += FUSED_NT) {
        float f[8], o[8];
        unpack8(*(const uint4*)(sh_r + (size_t)v * 8), f);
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
__global__ void __launch_bounds__(128) mg_swiglu_rot_in_k(const u16* __restrict__ gate, const u16* __restrict__ up,
                                                          const half* __restrict__ suh, half* __restrict__ xh, int k) {
    pdl_wait();
    // 4 warps per CTA, each a 128-column rotation block of the same row (128-thread blocks let the SM hold enough warps
    // to hide the activation loads: the 32-thread blocks capped occupancy at 32 warps/SM).
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 128 >= k) return;  // warp-uniform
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
                        long long nsplit_grid, int swa_chunk, cudaStream_t st) {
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
                               ring_pages, kv_fmt, max_pages, n_slots, scale, swa_chunk);
}

inline int mg_attn_split_launch(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                                const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                                int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                                int max_pos_hint, int force_b, int prefill_mode, void* stream) {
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
    const int chunk = split_chunk_for_call(window, prefill_mode);
    long long len_cap = (long long)max_pages * (long long)PAGE;
    if (window > 0 && (long long)window < len_cap) len_cap = window;
    if (max_pos_hint > 0 && (long long)max_pos_hint + 1 < len_cap) len_cap = (long long)max_pos_hint + 1;
    long long nsplit_grid = (len_cap + chunk - 1) / chunk;
    if (nsplit_grid > SPLIT_MAX) nsplit_grid = SPLIT_MAX;
    if (nsplit_grid < 1) nsplit_grid = 1;
    const cudaStream_t st = gb_stream(stream);
    const int swa_chunk = swa_chunk_for_call(prefill_mode);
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
                                    window, ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, swa_chunk, st);
        }
        if (b == 8) {
            const int lim = mg_optin_smem();
            const size_t smem8 = (size_t)(8 * 256 + 512) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 8 * sizeof(float);
            if (lim > 0 && lim < (int)(smem8 + 4 * 16 * sizeof(int))) return ERR_INVALID;
            return mg_launch_tc<8>(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads,
                                   window, ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, swa_chunk, st);
        }
        return mg_launch_tc<4>(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                               ring_pages, kv_fmt, max_pages, n_slots, scale, nsplit_grid, swa_chunk, st);
    }
    const dim3 grid((unsigned)nsplit_grid, (unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_split_k, grid, dim3(WARP_NT), 0, st, (const u16*)q,
                               (const int*)slots, slot0, (const int*)pos, (const int*)block_table, (const u8*)k_cache,
                               (const u8*)v_cache, (float*)part, rows, heads, kv_heads, window, ring_pages, kv_fmt,
                               max_pages, n_slots, scale, swa_chunk);
}


// P-3 launcher: single-pass FA2 prefill attention (`mg_attn_prefill_fa2_k<B>`, B = 4 for <= 512 rows, 8 above).
template <int B>
inline int mg_launch_fa2(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                         const void* k_cache, const void* v_cache, void* out, const void* gate, int rows, int heads,
                         int kv_heads, int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                         cudaStream_t st) {
    const size_t smem = (size_t)(B * 256 + 2048) * sizeof(uint4);
    if (smem > 48 * 1024) {
        static int set_dev = 0;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32 || !((set_dev >> dev) & 1)) {
            const cudaError_t e = cudaFuncSetAttribute(mg_attn_prefill_fa2_k<B>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess) return (int)e;
            if (dev >= 0 && dev < 32) set_dev |= 1 << dev;
        }
    }
    const dim3 grid((unsigned)((rows + B - 1) / B), (unsigned)kv_heads);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_prefill_fa2_k<B>, grid, dim3(32 * B), smem, st, (const u16*)q,
                               (const int*)slots, slot0, (const int*)pos, (const int*)block_table, (const u8*)k_cache,
                               (const u8*)v_cache, (u16*)out, (const u16*)gate, rows, heads, kv_heads, window, ring_pages,
                               kv_fmt, max_pages, n_slots, scale);
}

inline int mg_attn_prefill_fa2_launch(const void* q, const void* slots, int slot0, const void* pos,
                                      const void* block_table, const void* k_cache, const void* v_cache, void* out,
                                      const void* gate, int rows, int heads, int kv_heads, int window, int ring_pages,
                                      int kv_fmt, int max_pages, int n_slots, float scale, void* stream) {
    if (rows < 0 || rows > 65535 || heads != 32 || kv_heads != 2 || window < 0 || ring_pages < 0 ||
        (kv_fmt != 0 && kv_fmt != 1) || max_pages <= 0 || n_slots < 0 || !(scale > 0.0f) || !isfinite(scale))
        return ERR_INVALID;
    if (rows == 0) return 0;
    if (q == nullptr || pos == nullptr || block_table == nullptr || k_cache == nullptr || v_cache == nullptr ||
        out == nullptr)
        return ERR_INVALID;
    const cudaStream_t st = gb_stream(stream);
    // One CTA per SM (GB10: 100 KiB smem/SM; B = 8 uses 68 KiB, B = 12 uses 88 KiB). Wider passes use B = 12
    // (384 threads = 12 warps/SM, 1.5x the warps of B = 8); narrow passes (<= 512 rows, e.g. 256-row SWA slices) stay
    // B = 8 so the 2-D grid keeps >= 64 CTAs.
    if (rows >= 1024)
        return mg_launch_fa2<16>(q, slots, slot0, pos, block_table, k_cache, v_cache, out, gate, rows, heads, kv_heads,
                                 window, ring_pages, kv_fmt, max_pages, n_slots, scale, st);
    if (rows > 512)
        return mg_launch_fa2<12>(q, slots, slot0, pos, block_table, k_cache, v_cache, out, gate, rows, heads, kv_heads,
                                 window, ring_pages, kv_fmt, max_pages, n_slots, scale, st);
    return mg_launch_fa2<8>(q, slots, slot0, pos, block_table, k_cache, v_cache, out, gate, rows, heads, kv_heads,
                            window, ring_pages, kv_fmt, max_pages, n_slots, scale, st);
}

// Launcher for the tree tensor-core split pass: B rows per CTA as in mg_attn_split_launch (adaptive B, never changes a
// row's bits), grid (ceil(rows / B), kv_heads, nsplit_grid). 16x KV-group shapes only (32Q / 2KV).
template <int B>
inline int mg_launch_tc_tree(const void* q, const void* slots, int slot0, const void* pos, const void* row_base,
                             const void* paths, int path_stride, const void* node_k, const void* node_v,
                             const void* block_table, const void* k_cache, const void* v_cache, void* part, int rows,
                             int heads, int kv_heads, int window, int ring_pages, int kv_fmt, int max_pages,
                             int n_slots, float scale, long long nsplit_grid, cudaStream_t st) {
    const size_t smem = (size_t)(B * 256 + 1024) * sizeof(uint4) + (size_t)(4 + 8) * 32 * B * sizeof(float);
    if (smem > 48 * 1024) {
        static int set_dev = 0;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32 || !((set_dev >> dev) & 1)) {
            const cudaError_t e = cudaFuncSetAttribute(mg_attn_split_tree_tc_k<B>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess) return (int)e;
            if (dev >= 0 && dev < 32) set_dev |= 1 << dev;
        }
    }
    const dim3 grid((unsigned)((rows + B - 1) / B), (unsigned)kv_heads, (unsigned)nsplit_grid);
    const int swa_chunk = swa_chunk_for_call(0);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_split_tree_tc_k<B>, grid, dim3(32 * B), smem, st,
                               (const u16*)q, (const int*)slots, slot0, (const int*)pos, (const int*)row_base,
                               (const int*)paths, path_stride, (const u8*)node_k, (const u8*)node_v,
                               (const int*)block_table, (const u8*)k_cache, (const u8*)v_cache, (float*)part, rows,
                               heads, kv_heads, window, ring_pages, kv_fmt, max_pages, n_slots, scale, swa_chunk);
}

inline int mg_attn_split_tree_launch(const void* q, const void* slots, int slot0, const void* pos, const void* row_base,
                                     const void* paths, int path_stride, const void* node_k, const void* node_v,
                                     const void* block_table, const void* k_cache, const void* v_cache, void* part,
                                     int rows, int heads, int kv_heads, int window, int ring_pages, int kv_fmt,
                                     int max_pages, int n_slots, float scale, int max_pos_hint, void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || window < 0 || ring_pages < 0 ||
        (kv_fmt != 0 && kv_fmt != 1) || max_pages <= 0 || n_slots < 0 || !(scale > 0.0f) || !isfinite(scale) ||
        path_stride < 1 || row_base == nullptr || paths == nullptr || node_k == nullptr || node_v == nullptr)
        return ERR_INVALID;
    if (rows == 0) return 0;
    if (heads != 32 || kv_heads != 2) return ERR_INVALID;  // the tree kernel is the 16x KV-group tensor-core shape
    if (q == nullptr || pos == nullptr || block_table == nullptr || k_cache == nullptr || v_cache == nullptr || part == nullptr)
        return ERR_INVALID;
    const int chunk = split_chunk_for_call(window, 0);
    long long len_cap = (long long)max_pages * (long long)PAGE;
    if (window > 0 && (long long)window < len_cap) len_cap = window;
    if (max_pos_hint > 0 && (long long)max_pos_hint + 1 < len_cap) len_cap = (long long)max_pos_hint + 1;
    long long nsplit_grid = (len_cap + chunk - 1) / chunk;
    if (nsplit_grid > SPLIT_MAX) nsplit_grid = SPLIT_MAX;
    if (nsplit_grid < 1) nsplit_grid = 1;
    const cudaStream_t st = gb_stream(stream);
    const int sm = mg_sm_count();
    const long long target = sm > 0 ? sm : 96;
    const long long work = (long long)kv_heads * nsplit_grid;
    const int lim = mg_optin_smem();
    const size_t msh_smem = 5 * 16 * sizeof(int);
    const size_t smem8 = (size_t)(8 * 256 + 1024) * sizeof(uint4) + (size_t)(4 + 8) * 32 * 8 * sizeof(float);
    int b = 4;
    if (rows >= 8 && (long long)((rows + 7) / 8) * work >= target && (lim == 0 || lim >= (int)(smem8 + msh_smem)))
        b = 8;
    if (b == 8) {
        if (lim > 0 && lim < (int)(smem8 + msh_smem)) return ERR_INVALID;
        return mg_launch_tc_tree<8>(q, slots, slot0, pos, row_base, paths, path_stride, node_k, node_v, block_table,
                                    k_cache, v_cache, part, rows, heads, kv_heads, window, ring_pages, kv_fmt,
                                    max_pages, n_slots, scale, nsplit_grid, st);
    }
    return mg_launch_tc_tree<4>(q, slots, slot0, pos, row_base, paths, path_stride, node_k, node_v, block_table,
                                k_cache, v_cache, part, rows, heads, kv_heads, window, ring_pages, kv_fmt, max_pages,
                                n_slots, scale, nsplit_grid, st);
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
                               int max_pos_hint, int prefill_mode, void* stream) {
    return mg_attn_split_launch(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                                ring_pages, kv_fmt, max_pages, n_slots, scale, max_pos_hint, 0, prefill_mode, stream);
}

// gb_mg_attn_split with an explicit rows-per-CTA for the 16x KV-group tensor-core path (0 = adaptive): 4, 8 or 16. B
// never changes a row's bits (mg_attn_split_tc_k), so this is a test hook for B = 4 / 8 / 16 bit-identity.
GB_EXPORT int gb_mg_attn_split_b(const void* q, const void* slots, int slot0, const void* pos, const void* block_table,
                                 const void* k_cache, const void* v_cache, void* part, int rows, int heads, int kv_heads,
                                 int window, int ring_pages, int kv_fmt, int max_pages, int n_slots, float scale,
                                 int max_pos_hint, int rows_per_cta, void* stream) {
    return mg_attn_split_launch(q, slots, slot0, pos, block_table, k_cache, v_cache, part, rows, heads, kv_heads, window,
                                ring_pages, kv_fmt, max_pages, n_slots, scale, max_pos_hint, rows_per_cta, 0, stream);
}

// P-3: single-pass FA2 prefill attention (see mg_attn_prefill_fa2_k), now with the unmasked full-tile softmax fast path. Same inputs as gb_mg_attn_split plus `out` and
// `gate` (bf16 [rows, heads, 128] or null), 32Q/2KV (GQA 16:1) only; no split scratch and no reduce launch.
GB_EXPORT int gb_mg_attn_prefill_fa2(const void* q, const void* slots, int slot0, const void* pos,
                                     const void* block_table, const void* k_cache, const void* v_cache, void* out,
                                     const void* gate, int rows, int heads, int kv_heads, int window, int ring_pages,
                                     int kv_fmt, int max_pages, int n_slots, float scale, void* stream) {
    return mg_attn_prefill_fa2_launch(q, slots, slot0, pos, block_table, k_cache, v_cache, out, gate, rows, heads,
                                      kv_heads, window, ring_pages, kv_fmt, max_pages, n_slots, scale, stream);
}

// Attention reduce pass (see mg_attn_reduce_k). gate bf16 [rows, heads, 128] or nullptr (no sigmoid gate); out bf16
// [rows, heads, 128]. Same slots/slot0/pos/window/n_slots as the split pass.
GB_EXPORT int gb_mg_attn_reduce(const void* gate, const void* slots, int slot0, const void* pos, const void* part, void* out,
                                int rows, int heads, int window, int n_slots, int prefill_mode, void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || window < 0 || n_slots < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (pos == nullptr || part == nullptr || out == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    const int swa_chunk = swa_chunk_for_call(prefill_mode);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_reduce_k, grid, dim3(WARP_NT), 0, gb_stream(stream), (const u16*)gate,
                               (const int*)slots, slot0, (const int*)pos, (const float*)part, (u16*)out, rows, heads,
                               window, n_slots, swa_chunk);
}

// Fused attention reduce + EXL3 rotate-in (see mg_attn_reduce_rot_in_k): the same inputs as gb_mg_attn_reduce plus
// `suh` fp16 [heads * 128], writing fp16 xh [rows, heads * 128] directly. Bit-identical to running gb_mg_attn_reduce
// and then gb_exl3_rotate_in(out, BF16, suh, xh, rows, heads * 128).
GB_EXPORT int gb_mg_attn_reduce_rot_in(const void* gate, const void* slots, int slot0, const void* pos, const void* part,
                                       const void* suh, void* xh, int rows, int heads, int window, int n_slots,
                                       int prefill_mode, void* stream) {
    if (rows < 0 || rows > 65535 || heads <= 0 || window < 0 || n_slots < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (pos == nullptr || part == nullptr || suh == nullptr || xh == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)((heads + HEADS_PER_CTA - 1) / HEADS_PER_CTA), (unsigned)rows);
    const int swa_chunk = swa_chunk_for_call(prefill_mode);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_attn_reduce_rot_in_k, grid, dim3(WARP_NT), 0, gb_stream(stream),
                               (const u16*)gate, (const int*)slots, slot0, (const int*)pos, (const float*)part,
                               (const half*)suh, (half*)xh, rows, heads, window, n_slots, swa_chunk);
}

// Node-buffer write: k, v bf16 [rows, kv_heads, 128] -> node buffers in the layer's cache format (kv_fmt), one warp per
// (row, kv head); the exact quantisation of gb_mg_kv_write.
GB_EXPORT int gb_mg_node_write(const void* k, const void* v, void* node_k, void* node_v, int rows, int kv_heads, int kv_fmt,
                               void* stream) {
    if (rows < 0 || kv_heads <= 0 || (kv_fmt != 0 && kv_fmt != 1)) return ERR_INVALID;
    if (rows == 0) return 0;
    if (bad_ptr(k, rows) || bad_ptr(v, rows) || node_k == nullptr || node_v == nullptr) return ERR_INVALID;
    const long long warps = (long long)rows * kv_heads;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_node_write_k, blocks_for(warps, WARP_NT / 32), dim3(WARP_NT), 0,
                               gb_stream(stream), (const u16*)k, (const u16*)v, (u8*)node_k, (u8*)node_v, rows, kv_heads,
                               kv_fmt);
}

// Tree attention split pass (see mg_attn_split_tree_tc_k): the same inputs as gb_mg_attn_split plus the tree's node
// buffers, per-row logical base (row_base) and path table (paths[row * path_stride + level] = node row of the row's
// ancestor at level `level`, root at level 0, -1 past the row). max_pos_hint trims the slice grid (0 = unknown).
GB_EXPORT int gb_mg_attn_split_tree(const void* q, const void* slots, int slot0, const void* pos, const void* row_base,
                                    const void* paths, int path_stride, const void* node_k, const void* node_v,
                                    const void* block_table, const void* k_cache, const void* v_cache, void* part,
                                    int rows, int heads, int kv_heads, int window, int ring_pages, int kv_fmt,
                                    int max_pages, int n_slots, float scale, int max_pos_hint, void* stream) {
    return mg_attn_split_tree_launch(q, slots, slot0, pos, row_base, paths, path_stride, node_k, node_v, block_table,
                                     k_cache, v_cache, part, rows, heads, kv_heads, window, ring_pages, kv_fmt, max_pages,
                                     n_slots, scale, max_pos_hint, stream);
}

// Copy node-buffer records into the page pool for the accepted tree path (see mg_kv_write_rows_k): entry e writes node
// row src_row[e] at position pos[e] of slot slots[e].
GB_EXPORT int gb_mg_kv_write_rows(const void* node_k, const void* node_v, const void* src_row, const void* slots,
                                  const void* pos, const void* block_table, void* k_cache, void* v_cache, int n,
                                  int kv_heads, int max_pages, int n_slots, int kv_fmt, int ring_pages, void* stream) {
    if (n < 0 || kv_heads <= 0 || max_pages <= 0 || n_slots < 0 || (kv_fmt != 0 && kv_fmt != 1) || ring_pages < 0)
        return ERR_INVALID;
    if (n == 0) return 0;
    if (node_k == nullptr || node_v == nullptr || src_row == nullptr || slots == nullptr || pos == nullptr ||
        block_table == nullptr || k_cache == nullptr || v_cache == nullptr)
        return ERR_INVALID;
    const long long warps = (long long)n * kv_heads;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_kv_write_rows_k, blocks_for(warps, WARP_NT / 32), dim3(WARP_NT), 0,
                               gb_stream(stream), (const u8*)node_k, (const u8*)node_v, (const int*)src_row,
                               (const int*)slots, (const int*)pos, (const int*)block_table, (u8*)k_cache, (u8*)v_cache,
                               n, kv_heads, max_pages, n_slots, kv_fmt, ring_pages);
}

// Gather n rows of row_elems bf16 from src[src_row[e]] into dst[e] (DFlash-2 taps of an accepted tree path).
GB_EXPORT int gb_mg_gather_rows(void* dst, const void* src, const void* src_row, int n, int row_elems, void* stream) {
    if (n < 0 || row_elems <= 0 || row_elems % 8 != 0) return ERR_INVALID;
    if (n == 0) return 0;
    if (dst == nullptr || src == nullptr || src_row == nullptr) return ERR_INVALID;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_gather_rows_k, dim3((unsigned)n), dim3(256), 0, gb_stream(stream), (u16*)dst,
                               (const u16*)src, (const int*)src_row, n, row_elems);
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

// Fused EXL3 rotate-out + post-attention RMSNorm + residual add + pre-feedforward RMSNorm (see mg_postnorm_rot_out_k).
// c f32 [sk][rows][hidden] partials (sk >= 1); svh fp16 [hidden]; bias fp16 [hidden] or null; post_w f32 [hidden];
// res bf16 [rows, hidden] (updated in place); next_w f32 [hidden]; normed bf16 [rows, hidden] (out). hidden % 128 == 0
// and <= 8192; all pointers 16-byte aligned. Bit-identical to gb_exl3_rotate_out(c, svh, bias, y, BF16, rows, hidden, sk)
// (or the same partials through rotate_out) followed by gb_mg_postnorm_add_prenorm(y, post_w, res, next_w, normed, ...).
GB_EXPORT int gb_mg_postnorm_rot_out(const void* c, const void* svh, const void* bias, const void* post_w, void* res,
                                     const void* next_w, void* normed, int rows, int hidden, int sk, float post_eps,
                                     float eps, void* stream) {
    if (rows <= 0 || rows > 65535 || hidden < 128 || hidden % 128 != 0 || hidden > MG_SH_RNEW_MAX || sk < 1 || sk > 64)
        return ERR_INVALID;
    if (!isfinite(post_eps) || post_eps < 0.f || !isfinite(eps) || eps < 0.f) return ERR_INVALID;
    if (c == nullptr || svh == nullptr || post_w == nullptr || res == nullptr || next_w == nullptr || normed == nullptr)
        return ERR_INVALID;
    if (!aligned16(c) || !aligned16(svh) || !aligned16(post_w) || !aligned16(res) || !aligned16(next_w) ||
        !aligned16(normed))
        return ERR_INVALID;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_postnorm_rot_out_k, dim3((unsigned)rows), dim3(FUSED_NT), 0,
                               gb_stream(stream), (const float*)c, (const half*)svh, (const half*)bias,
                               (const float*)post_w, (u16*)res, (const float*)next_w, (u16*)normed, hidden, sk, post_eps,
                               eps);
}

// Fused SwiGLU + EXL3 rotate-in (see mg_swiglu_rot_in_k). gate, up bf16 [rows, k]; suh fp16 [k]; xh fp16 [rows, k] (out).
// k % 128 == 0; 0 <= rows <= 65535. Bit-identical to glue::swiglu(gate, up, act, rows * k) followed by
// gb_exl3_rotate_in(act, BF16, suh, xh, rows, k), without the intermediate bf16 buffer.
// P-2(b): fused bf16 rotate-out + post-norm + residual + pre-norm. `c` bf16 [rows, hidden] (row-major FP8 GEMM output),
// `rs` f32 [rows] its input row scale, `wscale` the folded dequantization factor. Bit-identical to
// gb_exl3_rotate_out_c(c, BF16, svh, bias, y, BF16, rows, hidden, 1, rs, wscale, stream) followed by
// gb_mg_postnorm_add_prenorm(y, post_w, res, next_w, normed, rows, hidden, post_eps, eps, stream).
GB_EXPORT int gb_mg_postnorm_rot_out_bf16(const void* c, const void* svh, const void* bias, const void* rs, float wscale,
                                          const void* post_w, void* res, const void* next_w, void* normed, int rows,
                                          int hidden, float post_eps, float eps, void* stream) {
    if (rows <= 0 || rows > 65535 || hidden < 128 || hidden % 128 != 0 || hidden > MG_SH_RNEW_MAX || c == nullptr ||
        svh == nullptr || post_w == nullptr || res == nullptr || next_w == nullptr || normed == nullptr)
        return ERR_INVALID;
    if (!isfinite(post_eps) || post_eps < 0.f || !isfinite(eps) || eps < 0.f) return ERR_INVALID;
    if (!aligned16(c) || !aligned16(svh) || (rs != nullptr && !aligned16(rs)) || !aligned16(post_w) ||
        !aligned16(res) || !aligned16(next_w) || !aligned16(normed))
        return ERR_INVALID;
    return gbp_pdl::launch_pdl(mg_pdl(), mg_postnorm_rot_out_bf16_k, dim3((unsigned)rows), dim3(FUSED_NT), 0,
                               gb_stream(stream), (const u16*)c, (const half*)svh, (const half*)bias, (const float*)rs,
                               wscale, (const float*)post_w, (u16*)res, (const float*)next_w, (u16*)normed, hidden,
                               post_eps, eps);
}

GB_EXPORT int gb_mg_swiglu_rot_in(const void* gate, const void* up, const void* suh, void* xh, int rows, int k,
                                  void* stream) {
    if (rows < 0 || rows > 65535 || k <= 0 || k % 128 != 0) return ERR_INVALID;
    if (rows == 0) return 0;
    if (gate == nullptr || up == nullptr || suh == nullptr || xh == nullptr) return ERR_INVALID;
    const dim3 grid((unsigned)((k / 128 + 3) / 4), (unsigned)rows);
    return gbp_pdl::launch_pdl(mg_pdl(), mg_swiglu_rot_in_k, grid, dim3(128), 0, gb_stream(stream), (const u16*)gate,
                               (const u16*)up, (const half*)suh, (half*)xh, k);
}

// ====================================================================================================================
// Muse-Glimmer vision tower (`MuseGlimmerVisionModel`, BF16): patch position add, LayerNorm, gather, axial 2-D RoPE,
// bidirectional segment flash attention (BF16 tensor cores, head_dim 96), exact GELU, bias+residual, pixel shuffle,
// RMSNorm without scale, the prefill image splice, and the BF16 cuBLAS GEMM.
// ====================================================================================================================
namespace mg_vis {

using bf16_t = __nv_bfloat16;
constexpr int VH = 1536;      // hidden width
constexpr int VQKV = 1536;    // q/k/v row stride (16 heads x 96)
constexpr int VHEADS = 16;
constexpr int VHD = 96;       // head dim
constexpr int VSTRIDE = 128;  // shared tile row stride in bf16 values (16 chunks of 16 bytes)
constexpr int VBN = 64;

__device__ __forceinline__ float vb2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t vf2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float vbf(float f) { return vb2f(vf2bf(f)); }
__device__ __forceinline__ uint32_t vpack2(float lo, float hi) {
    return (uint32_t)vf2bf(lo) | ((uint32_t)vf2bf(hi) << 16);
}
__device__ __forceinline__ float vwarp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint32_t vsmem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void vldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void vldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void vmma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void vmma8(float c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// gemm_f32 [rows, n] (FP32) + bilinear position embedding -> out bf16 [rows, H]. Taps/weights are 4 per row (raster order);
// the table is [1024, H] bf16. pos = bf16(sum_k table[tap_k] * w_k); out = bf16(gemm + pos), as upstream's
// `embeddings + pos_embeds.to(embeddings.dtype)`.
__global__ void __launch_bounds__(256)
    pos_add_k(const float* __restrict__ gemm, const uint16_t* __restrict__ table, const int* __restrict__ taps,
              const float* __restrict__ wts, uint16_t* __restrict__ out, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int* tp = taps + (size_t)r * 4;
    const float* wp = wts + (size_t)r * 4;
    for (int d = threadIdx.x; d < VH; d += blockDim.x) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) s += vb2f(table[(size_t)tp[k] * VH + d]) * wp[k];
        const float pos = vbf(s);
        const float emb = vbf(gemm[(size_t)r * VH + d]);
        out[(size_t)r * VH + d] = vf2bf(emb + pos);
    }
}

// The exact CUDA arithmetic of PyTorch's `vectorized_layer_norm_kernel` (aten layer_norm_kernel.cu) for a BF16 row of
// `dim` values divisible by 4: 128 threads (32 x 4 warps), vec_size 4, Welford per thread over vectors `thrx, thrx+128,
// ...`, intra-warp shfl-down Welford combine, inter-warp shared-memory tree, sigma2/N, rstd = rsqrt(sigma2 + eps), and
// `y = gamma * (rstd * (x - mean)) + beta` with the FMA contractions NVCC's default `--fmad=true` applies (we force them
// with __fmaf_rn because this file is compiled with `--fmad=false`). Matching PyTorch bit for bit matters: a single 1-ulp
// LayerNorm flip fans out across all 1536 outputs of every projection and the 50-layer tower amplifies it.
struct WelfordLN { float mean, sigma2, count; };

__device__ __forceinline__ void welford_online(float val, WelfordLN& w) {
    const float delta = val - w.mean;
    const float new_count = w.count + 1.f;
    const float new_mean = __fmaf_rn(delta, 1.0f / new_count, w.mean);
    w.sigma2 = __fmaf_rn(delta, val - new_mean, w.sigma2);
    w.mean = new_mean;
    w.count = new_count;
}

// cuWelfordCombine(dataB, dataA): dataB is the current lane/warp accumulator, dataA the one merged into it.
__device__ __forceinline__ WelfordLN welford_combine(WelfordLN dataB, WelfordLN dataA) {
    const float delta = dataB.mean - dataA.mean;
    const float count = dataA.count + dataB.count;
    WelfordLN r;
    if (count > 0.f) {
        const float coef = 1.0f / count;
        const float nA = dataA.count * coef;
        const float nB = dataB.count * coef;
        r.mean = __fmaf_rn(nA, dataA.mean, nB * dataB.mean);
        const float t = delta * delta * dataA.count;
        r.sigma2 = __fmaf_rn(t, nB, dataA.sigma2 + dataB.sigma2);
    } else {
        r.mean = 0.f;
        r.sigma2 = 0.f;
    }
    r.count = count;
    return r;
}

__global__ void __launch_bounds__(128)
    layernorm_k(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ b,
                uint16_t* __restrict__ y, int rows, int dim, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wy = tid >> 5;
    const uint16_t* xr = x + (size_t)row * dim;
    const int nvec = dim >> 2;
    WelfordLN wd{0.f, 0.f, 0.f};
    for (int i = tid; i < nvec; i += 128) {
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) welford_online(vb2f(xr[4 * i + ii]), wd);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordLN b2{__shfl_down_sync(0xffffffffu, wd.mean, offset), __shfl_down_sync(0xffffffffu, wd.sigma2, offset),
                     __shfl_down_sync(0xffffffffu, wd.count, offset)};
        wd = welford_combine(wd, b2);
    }
    __shared__ float msbuf[8];
    __shared__ float cntbuf[4];
    for (int offset = 2; offset > 0; offset >>= 1) {
        if (lane == 0 && wy >= offset && wy < 2 * offset) {
            const int wrt = wy - offset;
            msbuf[2 * wrt] = wd.mean;
            msbuf[2 * wrt + 1] = wd.sigma2;
            cntbuf[wrt] = wd.count;
        }
        __syncthreads();
        if (lane == 0 && wy < offset) {
            WelfordLN b2{msbuf[2 * wy], msbuf[2 * wy + 1], cntbuf[wy]};
            wd = welford_combine(wd, b2);
        }
        __syncthreads();
    }
    if (lane == 0 && wy == 0) {
        msbuf[0] = wd.mean;
        msbuf[1] = wd.sigma2 / (float)dim;
    }
    __syncthreads();
    const float mean = msbuf[0];
    const float rstd = rsqrtf(msbuf[1] + eps);
    uint16_t* yr = y + (size_t)row * dim;
    for (int i = tid; i < nvec; i += 128) {
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int c = 4 * i + ii;
            const float r = rstd * (vb2f(xr[c]) - mean);
            yr[c] = vf2bf(__fmaf_rn(vb2f(w[c]), r, vb2f(b[c])));
        }
    }
}

// Gather rows: dst[r] = src[idx[r]] (idx i32; out-of-range rows are zeroed when idx < 0).
__global__ void __launch_bounds__(256)
    gather_k(const uint16_t* __restrict__ src, const int* __restrict__ idx, uint16_t* __restrict__ dst, int rows,
             int dim) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int s = idx[r];
    uint16_t* drow = dst + (size_t)r * dim;
    if (s < 0) {
        for (int c = threadIdx.x; c < dim; c += blockDim.x) drow[c] = 0;
        return;
    }
    const uint16_t* srow = src + (size_t)s * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) drow[c] = srow[c];
}

// Axial 2-D RoPE on q and k in place, BF16 q/k [rows, 16, 96], per-row (w+1, h+1) positions and inv_freq[24] (FP32).
// cos/sin are computed in FP32 and rounded to BF16 before the BF16-rounded rotation, matching upstream's
// `rotary(...).to(bf16)` inside `apply_rotary_pos_emb_vision` (.float()).
__global__ void __launch_bounds__(64)
    rope_k(uint16_t* __restrict__ q, uint16_t* __restrict__ k, const int* __restrict__ pos0, const int* __restrict__ pos1,
           const float* __restrict__ inv_freq, int rows, int heads) {
    const int r = blockIdx.x;
    const int head = blockIdx.y;
    if (r >= rows || head >= heads) return;
    const int p = threadIdx.x;  // 0..47: paired dims (p, p + 48)
    if (p >= 48) return;
    const int col = head * VHD;
    const float pos = (float)(p < 24 ? pos0[r] : pos1[r]);
    const float ang = pos * inv_freq[p % 24];
    const float c = vbf(cosf(ang));
    const float s = vbf(sinf(ang));
    const size_t base = (size_t)r * VQKV + col;
    float q0 = vb2f(q[base + p]), q1 = vb2f(q[base + p + 48]);
    float k0 = vb2f(k[base + p]), k1 = vb2f(k[base + p + 48]);
    q[base + p] = vf2bf(q0 * c - q1 * s);
    q[base + p + 48] = vf2bf(q1 * c + q0 * s);
    k[base + p] = vf2bf(k0 * c - k1 * s);
    k[base + p + 48] = vf2bf(k1 * c + k0 * s);
}

// Bidirectional segment flash attention (head dim 96, BF16 tensor cores, FP32 online softmax, P rounded to BF16 for P*V).
// Grid: (ceil(P/64) query tiles, 16 heads); block 128 (4 warps x 16 query rows). Rows are segmented by cu_seqlens [0..nseg];
// every row attends to exactly its own segment [cu[i], cu[i+1]). Key tiles are scanned over the CTA's min..max segment bounds
// and masked per row, so ragged segment boundaries inside a 64-row tile are exact.
__global__ void __launch_bounds__(128)
    attn_k(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
           uint16_t* __restrict__ out, const int* __restrict__ cu, int nseg, int P) {
    __shared__ __align__(128) uint16_t Ks[VBN * VSTRIDE];
    __shared__ __align__(128) uint16_t Vs[VBN * VSTRIDE];
    __shared__ int sh_lo, sh_hi;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * 64 + warp * 16;
    const int r0 = q0 + g, r1 = q0 + g + 8;
    if (tid == 0) {
        sh_lo = 0x7fffffff;
        sh_hi = 0;
    }
    __syncthreads();
    int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    if (r0 < P) {
        for (int i = 0; i < nseg; ++i)
            if (r0 >= cu[i] && r0 < cu[i + 1]) {
                lo0 = cu[i];
                hi0 = cu[i + 1];
                break;
            }
        atomicMin(&sh_lo, lo0);
        atomicMax(&sh_hi, hi0);
    }
    if (r1 < P) {
        for (int i = 0; i < nseg; ++i)
            if (r1 >= cu[i] && r1 < cu[i + 1]) {
                lo1 = cu[i];
                hi1 = cu[i + 1];
                break;
            }
        atomicMin(&sh_lo, lo1);
        atomicMax(&sh_hi, hi1);
    }
    __syncthreads();
    if (sh_lo >= sh_hi) {
        for (int d = 0; d < VHD; ++d) {
            if (r0 < P) out[(size_t)r0 * VQKV + head * VHD + d] = 0;
            if (r1 < P) out[(size_t)r1 * VQKV + head * VHD + d] = 0;
        }
        return;
    }
    const float scale = 1.0f / sqrtf((float)VHD);

    uint32_t qa[6][4];
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        const int c0 = ks * 16 + 2 * t, c1 = c0 + 8;
        qa[ks][0] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c0) : 0u;
        qa[ks][1] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c0) : 0u;
        qa[ks][2] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c1) : 0u;
        qa[ks][3] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c1) : 0u;
    }

    // Three passes, matching PyTorch's eager attention arithmetic bit for bit:
    //   1. max over the row's segment (scores = bf16(bf16(q.k^T) * scaling)),
    //   2. sum of std::exp(s - max) accumulated in the exact key order of PyTorch's warp softmax (lane l owns keys
    //      l, l+32, l+64, ... of the segment, summed ascending, then a 32-lane xor/butterfly tree), written through
    //      shared row_sums[64][32] and reduced with the same tree,
    //   3. probability = float32 exp(s - max) / sum (PyTorch divides), rounded to bf16, then bf16(P) @ bf16(V) with f32
    //      accumulation and a bf16 output.
    __shared__ float row_sums[64][32];
    __shared__ float row_total[64];
    const int row0_local = warp * 16 + g;
    const int row1_local = row0_local + 8;
    float o[12][4];
#pragma unroll
    for (int i = 0; i < 12; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float sum0[4][2], sum1[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum0[j][0] = sum0[j][1] = 0.f;
        sum1[j][0] = sum1[j][1] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    const int kt0 = sh_lo / VBN;
    const int kt1 = (sh_hi + VBN - 1) / VBN;
    for (int pass = 0; pass < 3; ++pass) {
        for (int kt = kt0; kt < kt1; ++kt) {
            // stage K (and V on pass 2) [64 keys][96 dims]; row stride VSTRIDE bf16, 16-byte chunk c swizzled by row & 7
            for (int i = tid; i < VBN * 16; i += 128) {
                const int key = i >> 4, c = i & 15;
                const int gk = kt * VBN + key;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (c < 12 && gk < P) {
                    const size_t off = (size_t)gk * VQKV + head * VHD + c * 8;
                    kv = *reinterpret_cast<const uint4*>(k + off);
                    if (pass == 2) vv = *reinterpret_cast<const uint4*>(v + off);
                }
                const int chunk = c ^ (key & 7);
                *reinterpret_cast<uint4*>(Ks + key * VSTRIDE + chunk * 8) = kv;
                if (pass == 2) *reinterpret_cast<uint4*>(Vs + key * VSTRIDE + chunk * 8) = vv;
            }
            __syncthreads();
            const uint32_t kbase = vsmem_addr(&Ks[0]);
            const uint32_t vbase = vsmem_addr(&Vs[0]);

            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
                const int row = nt * 8 + (lane & 7);
#pragma unroll
                for (int kp = 0; kp < 3; ++kp) {
                    uint32_t b[4];
                    const int chunk = kp * 4 + (lane >> 3);
                    vldsm_x4(b, kbase + row * (VSTRIDE * 2) + ((chunk ^ (row & 7)) << 4));
                    vmma(s[nt], qa[2 * kp], b[0], b[1]);
                    vmma(s[nt], qa[2 * kp + 1], b[2], b[3]);
                }
            }
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key = kt * VBN + nt * 8 + 2 * t;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int kk = key + (e & 1);
                    const int rr = e < 2 ? r0 : r1;
                    const int lo = e < 2 ? lo0 : lo1;
                    const int hi = e < 2 ? hi0 : hi1;
                    const bool valid = rr < P && kk >= lo && kk < hi;
                    const float dot_bf = vbf(s[nt][e]);                 // torch matmul's bf16 output rounding
                    s[nt][e] = valid ? vbf(dot_bf * scale) : -INFINITY; // bf16 scores * python-float scaling
                }
                if (pass == 0) {
                    tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
                    tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
                }
            }
            if (pass == 0) {
#pragma unroll
                for (int o2 = 1; o2 <= 2; o2 <<= 1) {
                    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, o2));
                    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, o2));
                }
                m0 = fmaxf(m0, tm0);
                m1 = fmaxf(m1, tm1);
            } else if (pass == 1) {
                // Escaped probabilities summed per (row, key mod 32) in ascending key order (the warp-softmax lanes).
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int j = nt & 3;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = (s[nt][e] == -INFINITY) ? 0.f : expf(s[nt][e] - (e < 2 ? m0 : m1));
                        if (e < 2)
                            sum0[j][e] += v;
                        else
                            sum1[j][e & 1] += v;
                    }
                }
            } else {
                const float tot0 = row_total[row0_local], tot1 = row_total[row1_local];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s[nt][0] = (s[nt][0] == -INFINITY) ? 0.f : expf(s[nt][0] - m0) / tot0;
                    s[nt][1] = (s[nt][1] == -INFINITY) ? 0.f : expf(s[nt][1] - m0) / tot0;
                    s[nt][2] = (s[nt][2] == -INFINITY) ? 0.f : expf(s[nt][2] - m1) / tot1;
                    s[nt][3] = (s[nt][3] == -INFINITY) ? 0.f : expf(s[nt][3] - m1) / tot1;
                }
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    uint32_t pa[4];
                    pa[0] = vpack2(s[2 * kc][0], s[2 * kc][1]);
                    pa[1] = vpack2(s[2 * kc][2], s[2 * kc][3]);
                    pa[2] = vpack2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
                    pa[3] = vpack2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
                    const int row = kc * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                    for (int dp = 0; dp < 6; ++dp) {
                        uint32_t b[4];
                        const int chunk = dp * 2 + (lane >> 4);
                        vldsm_x4_t(b, vbase + row * (VSTRIDE * 2) + ((chunk ^ (row & 7)) << 4));
                        vmma(o[2 * dp], pa, b[0], b[1]);
                        vmma(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
        if (pass == 0) {
            if (m0 == -INFINITY) m0 = 0.f;
            if (m1 == -INFINITY) m1 = 0.f;
        } else if (pass == 1) {
            // store the 8 residues this lane owns per row, in segment-local residue order ((key - lo) mod 32)
            const int shift0 = lo0 & 31, shift1 = lo1 & 31;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int b2 = 0; b2 < 2; ++b2) {
                    const int abs_r = j * 8 + 2 * t + b2;
                    row_sums[row0_local][(abs_r - shift0) & 31] = sum0[j][b2];
                    row_sums[row1_local][(abs_r - shift1) & 31] = sum1[j][b2];
                }
            }
            __syncthreads();
            // PyTorch warp_reduce<Add>: xor tree offsets 16, 8, 4, 2, 1 over the 32 lane sums
            if (tid < 64) {
                float a[32];
#pragma unroll
                for (int l = 0; l < 32; ++l) a[l] = row_sums[tid][l];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int l = 0; l < 16; ++l)
                        if (l < off) a[l] = a[l] + a[l + off];
                }
                row_total[tid] = a[0];
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
        const int col = head * VHD + dn * 8 + 2 * t;
        if (r0 < P) *reinterpret_cast<uint32_t*>(out + (size_t)r0 * VQKV + col) = vpack2(o[dn][0], o[dn][1]);
        if (r1 < P) *reinterpret_cast<uint32_t*>(out + (size_t)r1 * VQKV + col) = vpack2(o[dn][2], o[dn][3]);
    }
}


// Attention for a single segment longer than 2048 keys (full attention on wide/OCR images): PyTorch's eager softmax
// (`dim > 2048`) dispatches to `cunn_SoftMaxForwardReg<float, float, float, SoftMaxForwardEpilogue, int64_t, RG>` with
// blockDim = 1024, RG = ceil(L/1024), each thread summing elements t, t+1024, t+2048, ... in that order, a warp shfl-down
// tree over 32 threads, a 32-warp tree over the block sums, std::exp, and `exp(x-max) / sum` (division). This 2-warp /
// 32-query-row kernel reproduces that arithmetic exactly with tensor-core QK and PV:
//   - pass 0: row max (exact maximum is order independent);
//   - pass 1: per-CTA global workspace wsr[row][1024] accumulates expf(score - max) by thread slot (local_key & 1023) in
//     ascending key order through a per-tile staging buffer, then the exact warp-32 + warp-32 trees give the row sum;
//   - pass 2: probability = expf(score - max) / sum, rounded to bf16, then bf16(P) @ bf16(V) (f32 accumulation).
// The workspace is a fixed pool of 512 CTA slots (a CTA takes a ticket with atomicAdd; at most ~144 CTAs are resident).
__global__ void __launch_bounds__(64)
    attn_large_k(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                 uint16_t* __restrict__ out, const int* __restrict__ cu, int nseg, int P, float* __restrict__ ws,
                 int* __restrict__ ticket) {
    constexpr int LSTRIDE = 96;  // bf16 per key row in shared (12 chunks of 16 bytes, no swizzle)
    constexpr int WSLOTS = 512;
    __shared__ __align__(128) uint16_t Ks[VBN * LSTRIDE];
    __shared__ __align__(128) uint16_t Vs[VBN * LSTRIDE];
    __shared__ float temp[32 * 64];
    __shared__ float row_sum[32];
    __shared__ int sh_lo, sh_hi, ws_slot;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * 32 + warp * 16;
    const int r0 = q0 + g, r1 = q0 + g + 8;
    const int row0_local = warp * 16 + g, row1_local = row0_local + 8;
    if (tid == 0) {
        sh_lo = 0x7fffffff;
        sh_hi = 0;
        ws_slot = atomicAdd(ticket, 1) & (WSLOTS - 1);
    }
    __syncthreads();
    float* wsr = ws + (size_t)ws_slot * (32 * 1024);
    for (int i = tid; i < 32 * 1024; i += 64) wsr[i] = 0.f;
    int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    if (r0 < P) {
        for (int i = 0; i < nseg; ++i)
            if (r0 >= cu[i] && r0 < cu[i + 1]) {
                lo0 = cu[i];
                hi0 = cu[i + 1];
                break;
            }
        atomicMin(&sh_lo, lo0);
        atomicMax(&sh_hi, hi0);
    }
    if (r1 < P) {
        for (int i = 0; i < nseg; ++i)
            if (r1 >= cu[i] && r1 < cu[i + 1]) {
                lo1 = cu[i];
                hi1 = cu[i + 1];
                break;
            }
        atomicMin(&sh_lo, lo1);
        atomicMax(&sh_hi, hi1);
    }
    __syncthreads();
    if (sh_lo >= sh_hi) {
        for (int d = 0; d < VHD; ++d) {
            if (r0 < P) out[(size_t)r0 * VQKV + head * VHD + d] = 0;
            if (r1 < P) out[(size_t)r1 * VQKV + head * VHD + d] = 0;
        }
        return;
    }
    const float scale = 1.0f / sqrtf((float)VHD);

    uint32_t qa[6][4];
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        const int c0 = ks * 16 + 2 * t, c1 = c0 + 8;
        qa[ks][0] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c0) : 0u;
        qa[ks][1] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c0) : 0u;
        qa[ks][2] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c1) : 0u;
        qa[ks][3] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c1) : 0u;
    }

    float o[12][4];
#pragma unroll
    for (int i = 0; i < 12; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY;
    const int kt0 = sh_lo / VBN;
    const int kt1 = (sh_hi + VBN - 1) / VBN;
    for (int pass = 0; pass < 3; ++pass) {
        for (int kt = kt0; kt < kt1; ++kt) {
            for (int i = tid; i < VBN * 12; i += 64) {
                const int key = i / 12, c = i % 12;
                const int gk = kt * VBN + key;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (gk < P) {
                    const size_t off = (size_t)gk * VQKV + head * VHD + c * 8;
                    kv = *reinterpret_cast<const uint4*>(k + off);
                    if (pass == 2) vv = *reinterpret_cast<const uint4*>(v + off);
                }
                *reinterpret_cast<uint4*>(Ks + key * LSTRIDE + c * 8) = kv;
                if (pass == 2) *reinterpret_cast<uint4*>(Vs + key * LSTRIDE + c * 8) = vv;
            }
            __syncthreads();
            const uint32_t kbase = vsmem_addr(&Ks[0]);
            const uint32_t vbase = vsmem_addr(&Vs[0]);

            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
                const int row = nt * 8 + (lane & 7);
#pragma unroll
                for (int kp = 0; kp < 3; ++kp) {
                    uint32_t b[4];
                    const int chunk = kp * 4 + (lane >> 3);
                    vldsm_x4(b, kbase + row * (LSTRIDE * 2) + (chunk << 4));
                    vmma(s[nt], qa[2 * kp], b[0], b[1]);
                    vmma(s[nt], qa[2 * kp + 1], b[2], b[3]);
                }
            }
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key = kt * VBN + nt * 8 + 2 * t;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int kk = key + (e & 1);
                    const int rr = e < 2 ? r0 : r1;
                    const int lo = e < 2 ? lo0 : lo1;
                    const int hi = e < 2 ? hi0 : hi1;
                    const bool valid = rr < P && kk >= lo && kk < hi;
                    const float dot_bf = vbf(s[nt][e]);
                    s[nt][e] = valid ? vbf(dot_bf * scale) : -INFINITY;
                }
                if (pass == 0) {
                    tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
                    tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
                }
            }
            if (pass == 0) {
#pragma unroll
                for (int o2 = 1; o2 <= 2; o2 <<= 1) {
                    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, o2));
                    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, o2));
                }
                m0 = fmaxf(m0, tm0);
                m1 = fmaxf(m1, tm1);
            } else if (pass == 1) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int key_in_tile = nt * 8 + 2 * t;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kk = kt * VBN + key_in_tile + (e & 1);
                        const int rr = e < 2 ? r0 : r1;
                        const int lo = e < 2 ? lo0 : lo1;
                        const int hi = e < 2 ? hi0 : hi1;
                        const bool valid = rr < P && kk >= lo && kk < hi;
                        const float val = valid ? expf(s[nt][e] - (e < 2 ? m0 : m1)) : 0.f;
                        const int rl = e < 2 ? row0_local : row1_local;
                        temp[rl * 64 + key_in_tile + (e & 1)] = val;
                    }
                }
                __syncthreads();
                // Gmem thread slot t = local key mod 1024; each key adds once to its slot (64 consecutive keys give
                // 64 distinct slots, so the updates are independent and per-slot order is ascending key order).
                for (int idx = tid; idx < 32 * 64; idx += 64) {
                    const int rl = idx >> 6, ki = idx & 63;
                    const int lkey = kt * 64 + ki - lo0;
                    if (lkey >= 0 && lkey < 1024 * 16) {
                        const int tslot = lkey & 1023;
                        wsr[rl * 1024 + tslot] += temp[rl * 64 + ki];
                    }
                }
            } else {
                const float tot0 = row_sum[row0_local], tot1 = row_sum[row1_local];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s[nt][0] = (s[nt][0] == -INFINITY) ? 0.f : expf(s[nt][0] - m0) / tot0;
                    s[nt][1] = (s[nt][1] == -INFINITY) ? 0.f : expf(s[nt][1] - m0) / tot0;
                    s[nt][2] = (s[nt][2] == -INFINITY) ? 0.f : expf(s[nt][2] - m1) / tot1;
                    s[nt][3] = (s[nt][3] == -INFINITY) ? 0.f : expf(s[nt][3] - m1) / tot1;
                }
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    const int chunk_start = kt * 64 + kc * 16;
                    if (chunk_start >= P) continue;
                    const bool tail8 = chunk_start + 8 == P;  // residual K=8 uses the m16n8k8 tensor op
                    uint32_t pa[4];
                    pa[0] = vpack2(s[2 * kc][0], s[2 * kc][1]);
                    pa[1] = vpack2(s[2 * kc][2], s[2 * kc][3]);
                    pa[2] = vpack2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
                    pa[3] = vpack2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
                    const int row = kc * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                    for (int dp = 0; dp < 6; ++dp) {
                        uint32_t b[4];
                        const int chunk = dp * 2 + (lane >> 4);
                        vldsm_x4_t(b, vbase + row * (LSTRIDE * 2) + (chunk << 4));
                        if (tail8) {
                            vmma8(o[2 * dp], pa[0], pa[1], b[0]);
                            vmma8(o[2 * dp + 1], pa[0], pa[1], b[2]);
                        } else {
                            vmma(o[2 * dp], pa, b[0], b[1]);
                            vmma(o[2 * dp + 1], pa, b[2], b[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (pass == 0) {
            if (m0 == -INFINITY) m0 = 0.f;
            if (m1 == -INFINITY) m1 = 0.f;
        } else if (pass == 1) {
            // exact Gmem reg kernel reduction: 32 warps x (shfl-down tree over 32 thread sums), then a 32-warp tree
            if (tid < 32) {
                const int rl = tid;
                const float* rowp = wsr + rl * 1024;
                float b[32];
#pragma unroll
                for (int w = 0; w < 32; ++w) {
                    float a[32];
#pragma unroll
                    for (int l = 0; l < 32; ++l) a[l] = rowp[w * 32 + l];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                        for (int l = 0; l < 16; ++l)
                            if (l < off) a[l] = a[l] + a[l + off];
                    }
                    b[w] = a[0];
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int l = 0; l < 16; ++l)
                        if (l < off) b[l] = b[l] + b[l + off];
                }
                row_sum[rl] = b[0];
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
        const int col = head * VHD + dn * 8 + 2 * t;
        if (r0 < P) *reinterpret_cast<uint32_t*>(out + (size_t)r0 * VQKV + col) = vpack2(o[dn][0], o[dn][1]);
        if (r1 < P) *reinterpret_cast<uint32_t*>(out + (size_t)r1 * VQKV + col) = vpack2(o[dn][2], o[dn][3]);
    }
}


// Probability-only variant of `attn_large_k` for one 32-row query block of one head (grid (1,16), block 64): runs the
// exact PyTorch Reg softmax (blockDim 1024, RG = ceil(P/1024), expf, warp/block trees, division) and writes the
// bf16 probabilities to `prob[head][row_local][P]` so the host can run the batched PV GEMM through cuBLASLt with the
// exact kernel selection PyTorch uses (this matters for K tails not divisible by 16).
__global__ void __launch_bounds__(64)
    attn_prob_k(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, int P, int qbase, float* __restrict__ ws,
                uint16_t* __restrict__ prob) {
    constexpr int LSTRIDE = 96;
    __shared__ __align__(128) uint16_t Ks[VBN * LSTRIDE];
    __shared__ float temp[32 * 64];
    __shared__ float row_sum[32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int q0 = qbase + warp * 16;
    const int r0 = q0 + g, r1 = q0 + g + 8;
    const int row0_local = warp * 16 + g, row1_local = row0_local + 8;
    float* wsr = ws + (size_t)head * (32 * 1024);
    for (int i = tid; i < 32 * 1024; i += 64) wsr[i] = 0.f;
    const float scale = 1.0f / sqrtf((float)VHD);

    uint32_t qa[6][4];
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        const int c0 = ks * 16 + 2 * t, c1 = c0 + 8;
        qa[ks][0] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c0) : 0u;
        qa[ks][1] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c0) : 0u;
        qa[ks][2] = r0 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * VQKV + head * VHD + c1) : 0u;
        qa[ks][3] = r1 < P ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * VQKV + head * VHD + c1) : 0u;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    const int kt0 = 0;
    const int kt1 = (P + VBN - 1) / VBN;
    for (int pass = 0; pass < 3; ++pass) {
        for (int kt = kt0; kt < kt1; ++kt) {
            for (int i = tid; i < VBN * 12; i += 64) {
                const int key = i / 12, c = i % 12;
                const int gk = kt * VBN + key;
                uint4 kv = make_uint4(0, 0, 0, 0);
                if (gk < P) kv = *reinterpret_cast<const uint4*>(k + (size_t)gk * VQKV + head * VHD + c * 8);
                *reinterpret_cast<uint4*>(Ks + key * LSTRIDE + c * 8) = kv;
            }
            __syncthreads();
            const uint32_t kbase = vsmem_addr(&Ks[0]);
            float s[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
                const int row = nt * 8 + (lane & 7);
#pragma unroll
                for (int kp = 0; kp < 3; ++kp) {
                    uint32_t b[4];
                    const int chunk = kp * 4 + (lane >> 3);
                    vldsm_x4(b, kbase + row * (LSTRIDE * 2) + (chunk << 4));
                    vmma(s[nt], qa[2 * kp], b[0], b[1]);
                    vmma(s[nt], qa[2 * kp + 1], b[2], b[3]);
                }
            }
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key = kt * VBN + nt * 8 + 2 * t;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int kk = key + (e & 1);
                    const int rr = e < 2 ? r0 : r1;
                    const bool valid = rr < P && kk < P;
                    const float dot_bf = vbf(s[nt][e]);
                    s[nt][e] = valid ? vbf(dot_bf * scale) : -INFINITY;
                }
                if (pass == 0) {
                    tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
                    tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
                }
            }
            if (pass == 0) {
#pragma unroll
                for (int o2 = 1; o2 <= 2; o2 <<= 1) {
                    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, o2));
                    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, o2));
                }
                m0 = fmaxf(m0, tm0);
                m1 = fmaxf(m1, tm1);
            } else if (pass == 1) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int key_in_tile = nt * 8 + 2 * t;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kk = kt * VBN + key_in_tile + (e & 1);
                        const int rr = e < 2 ? r0 : r1;
                        const bool valid = rr < P && kk < P;
                        const float val = valid ? expf(s[nt][e] - (e < 2 ? m0 : m1)) : 0.f;
                        const int rl = e < 2 ? row0_local : row1_local;
                        temp[rl * 64 + key_in_tile + (e & 1)] = val;
                    }
                }
                __syncthreads();
                for (int idx = tid; idx < 32 * 64; idx += 64) {
                    const int rl = idx >> 6, ki = idx & 63;
                    const int lkey = kt * 64 + ki;
                    if (lkey < P) wsr[rl * 1024 + (lkey & 1023)] += temp[rl * 64 + ki];
                }
            } else {
                const float tot0 = row_sum[row0_local], tot1 = row_sum[row1_local];
                uint16_t* ph0 = prob + (size_t)head * 32 * P;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int key = kt * VBN + nt * 8 + 2 * t;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kk = key + (e & 1);
                        if (kk >= P) continue;
                        const int rr = e < 2 ? r0 : r1;
                        if (rr >= P) continue;
                        const float m = e < 2 ? m0 : m1;
                        const float tot = e < 2 ? tot0 : tot1;
                        const int rl = e < 2 ? row0_local : row1_local;
                        const float pv = (s[nt][e] == -INFINITY) ? 0.f : expf(s[nt][e] - m) / tot;
                        ph0[(size_t)rl * P + kk] = vf2bf(pv);
                    }
                }
            }
            __syncthreads();
        }
        if (pass == 0) {
            if (m0 == -INFINITY) m0 = 0.f;
            if (m1 == -INFINITY) m1 = 0.f;
        } else if (pass == 1) {
            if (tid < 32) {
                const int rl = tid;
                const float* rowp = wsr + rl * 1024;
                float b[32];
#pragma unroll
                for (int w = 0; w < 32; ++w) {
                    float a[32];
#pragma unroll
                    for (int l = 0; l < 32; ++l) a[l] = rowp[w * 32 + l];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                        for (int l = 0; l < 16; ++l)
                            if (l < off) a[l] = a[l] + a[l + off];
                    }
                    b[w] = a[0];
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int l = 0; l < 16; ++l)
                        if (l < off) b[l] = b[l] + b[l + off];
                }
                row_sum[rl] = b[0];
            }
            __syncthreads();
        }
    }
}

// out[r, c] = bf16(in[r, c] + (bias ? bf16(bias[c]) : 0)) — the linear's BF16 output rounding with its bias added in FP32.
__global__ void __launch_bounds__(256)
    bias_round_k(const float* __restrict__ in, const uint16_t* __restrict__ bias, uint16_t* __restrict__ out, int rows,
                 int n) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float v = in[(size_t)r * n + c] + (bias ? vb2f(bias[c]) : 0.f);
        out[(size_t)r * n + c] = vf2bf(v);
    }
}

// Residual + linear + bias: res[r, c] = bf16(res[r, c] + bf16(in[r, c] + bias[c])).
__global__ void __launch_bounds__(256)
    bias_round_resid_k(const float* __restrict__ in, const uint16_t* __restrict__ bias, uint16_t* __restrict__ res,
                       int rows, int n) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float y = vbf(in[(size_t)r * n + c] + (bias ? vb2f(bias[c]) : 0.f));
        res[(size_t)r * n + c] = vf2bf(vb2f(res[(size_t)r * n + c]) + y);
    }
}

// Linear + bias -> exact-erf GELU -> BF16: fc1 / adapter fc1 / adapter fc2. `bias` may be null (adapter linears).
__global__ void __launch_bounds__(256)
    fc1_gelu_k(const float* __restrict__ in, const uint16_t* __restrict__ bias, uint16_t* __restrict__ out, int rows,
               int n) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float v = vbf(in[(size_t)r * n + c] + (bias ? vb2f(bias[c]) : 0.f));
        out[(size_t)r * n + c] = vf2bf(0.5f * v * (1.f + erff(v * 0.70710678118654752440f)));
    }
}

// Weightless RMSNorm (`perception_emb_norm`): out = bf16(x_f32 * pow(mean(x_f32^2) + eps, -0.5)), in place allowed.
__global__ void __launch_bounds__(256)
    rmsnorm_noscale_k(const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int rows, int dim, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t* xr = x + (size_t)row * dim;
    __shared__ float red[8];
    float s = 0.f;
    for (int c = threadIdx.x; c < dim; c += 256) {
        const float v = vb2f(xr[c]);
        s += v * v;
    }
    s = vwarp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = powf(tot / (float)dim + eps, -0.5f);
    for (int c = threadIdx.x; c < dim; c += 256) {
        y[(size_t)row * dim + c] = vf2bf(vb2f(xr[c]) * scale);
    }
}

// Pixel shuffle: hidden [P, 1536] raster order -> [P/4, 6144] (channel-major: for block b and channel c, 4 rows of the 2x2
// merge block at output columns 4c..4c+3). `shuffle` holds the P raster indices in block (row-major of the merged grid) order.
__global__ void __launch_bounds__(256)
    pixel_shuffle_k(const uint16_t* __restrict__ x, const int* __restrict__ shuffle, uint16_t* __restrict__ out,
                    int n_merged, int dim) {
    const int b = blockIdx.x;
    if (b >= n_merged) return;
    const int s0 = shuffle[4 * b], s1 = shuffle[4 * b + 1], s2 = shuffle[4 * b + 2], s3 = shuffle[4 * b + 3];
    const uint16_t* r0 = x + (size_t)s0 * dim;
    const uint16_t* r1 = x + (size_t)s1 * dim;
    const uint16_t* r2 = x + (size_t)s2 * dim;
    const uint16_t* r3 = x + (size_t)s3 * dim;
    uint16_t* o = out + (size_t)b * (dim * 4);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        o[4 * c + 0] = r0[c];
        o[4 * c + 1] = r1[c];
        o[4 * c + 2] = r2[c];
        o[4 * c + 3] = r3[c];
    }
}

// Prefill image splice: dst residual rows [dst_row, dst_row+n) <- feats rows [src_row, src_row+n) (BF16 overwrite).
__global__ void __launch_bounds__(256)
    splice_k(uint16_t* __restrict__ dst, const uint16_t* __restrict__ feats, int dst_row, int src_row, int n,
             int hidden) {
    const int r = blockIdx.x;
    if (r >= n) return;
    uint16_t* d = dst + (size_t)(dst_row + r) * hidden;
    const uint16_t* s = feats + (size_t)(src_row + r) * hidden;
    const int chunks = hidden / 8;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x)
        *reinterpret_cast<uint4*>(d + c * 8) = *reinterpret_cast<const uint4*>(s + c * 8);
}

}  // namespace mg_vis

// ------------------------------------------------------------------------------------------------------------------ launchers

// C [m, n] (FP32) = A [m, k] (BF16, row stride lda) @ W [n, k]^T (BF16, row-major). FP32 accumulate, cuBLAS Tensor Cores.
GB_EXPORT int gb_mgvis_gemm(const void* a, int lda, const void* w, void* c, int ldc, int m, int k, int n, void* ws,
                            size_t ws_bytes, void* stream) {
    if (m < 1 || k <= 0 || n <= 0 || lda < k || ldc < n || !a || !w || !c) return ERR_INVALID;
    static thread_local cublasHandle_t handle = nullptr;
    if (!handle && cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) handle = nullptr;
    if (!handle) return (int)cudaErrorUnknown;
    if (cublasSetStream(handle, gb_stream(stream)) != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
    if (ws && ws_bytes && cublasSetWorkspace(handle, ws, ws_bytes) != CUBLAS_STATUS_SUCCESS)
        return (int)cudaErrorUnknown;
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t s = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16BF, k, a,
                                          CUDA_R_16BF, lda, &zero, c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return s == CUBLAS_STATUS_SUCCESS ? 0 : (int)cudaErrorUnknown;
}

GB_EXPORT int gb_mgvis_pos_add(const void* gemm, const void* table, const void* taps, const void* wts, void* out,
                               int rows, void* stream) {
    if (!gemm || !table || !taps || !wts || !out || rows < 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::pos_add_k<<<rows, 256, 0, gb_stream(stream)>>>((const float*)gemm, (const uint16_t*)table,
                                                           (const int*)taps, (const float*)wts, (uint16_t*)out, rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_layernorm(const void* x, const void* w, const void* b, void* y, int rows, int dim, float eps,
                                 void* stream) {
    if (!x || !w || !b || !y || rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::layernorm_k<<<rows, 128, 0, gb_stream(stream)>>>((const uint16_t*)x, (const uint16_t*)w, (const uint16_t*)b,
                                                              (uint16_t*)y, rows, dim, eps);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_rmsnorm_noscale(const void* x, void* y, int rows, int dim, float eps, void* stream) {
    if (!x || !y || rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::rmsnorm_noscale_k<<<rows, 256, 0, gb_stream(stream)>>>((const uint16_t*)x, (uint16_t*)y, rows, dim, eps);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_gather(const void* src, const void* idx, void* dst, int rows, int dim, void* stream) {
    if (!src || !idx || !dst || rows < 0 || dim <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::gather_k<<<rows, 256, 0, gb_stream(stream)>>>((const uint16_t*)src, (const int*)idx, (uint16_t*)dst, rows,
                                                           dim);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_rope(void* q, void* k, const void* pos0, const void* pos1, const void* inv_freq, int rows,
                            int heads, void* stream) {
    if (!q || !k || !pos0 || !pos1 || !inv_freq || rows < 0 || heads <= 0 || heads != mg_vis::VHEADS)
        return ERR_INVALID;
    if (rows == 0) return 0;
    const dim3 grid((unsigned)rows, (unsigned)heads);
    mg_vis::rope_k<<<grid, 64, 0, gb_stream(stream)>>>((uint16_t*)q, (uint16_t*)k, (const int*)pos0, (const int*)pos1,
                                                       (const float*)inv_freq, rows, heads);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_attention(const void* q, const void* k, const void* v, void* out, const void* cu, int nseg,
                                 int P, void* ws, void* ticket, void* stream) {
    if (!q || !k || !v || !out || !cu || P < 0 || nseg <= 0) return ERR_INVALID;
    if (P == 0) return 0;
    if (nseg == 1 && P > 2048) {
        if (!ws || !ticket) return ERR_INVALID;
        cudaMemsetAsync(ticket, 0, sizeof(int), gb_stream(stream));
        const dim3 grid((unsigned)((P + 31) / 32), (unsigned)mg_vis::VHEADS);
        mg_vis::attn_large_k<<<grid, 64, 0, gb_stream(stream)>>>(
            (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)v, (uint16_t*)out, (const int*)cu, nseg, P,
            (float*)ws, (int*)ticket);
        return GB_CHECK_LAUNCH();
    }
    const dim3 grid((unsigned)((P + 63) / 64), (unsigned)mg_vis::VHEADS);
    mg_vis::attn_k<<<grid, 128, 0, gb_stream(stream)>>>((const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)v,
                                                         (uint16_t*)out, (const int*)cu, nseg, P);
    return GB_CHECK_LAUNCH();
}


static inline uint32_t mg_align256(const void* p) {
    uintptr_t a = (uintptr_t)p;
    uint32_t al = 256;
    for (;; al >>= 1)
        if (!(a % al)) return al;
}

GB_EXPORT int gb_mgvis_attention_tail(const void* q, const void* k, const void* v, void* out, const void* cu, int P,
                                      void* ws, void* prob, void* cws, size_t cws_bytes, void* stream) {
    if (!q || !k || !v || !out || !cu || P <= 2048 || (P & 15) == 0 || !ws || !prob || !cws) return ERR_INVALID;
    cudaStream_t cs = gb_stream(stream);
    static thread_local cublasLtHandle_t lt = nullptr;
    if (!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) lt = nullptr;
    if (!lt) return (int)cudaErrorUnknown;
    cublasLtMatmulDesc_t matmul = nullptr;
    cublasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    auto body = [&]() -> int {
        if (cublasLtMatmulDescCreate(&matmul, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        const cublasOperation_t opn = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(matmul, CUBLASLT_MATMUL_DESC_TRANSA, &opn, sizeof(opn)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulDescSetAttribute(matmul, CUBLASLT_MATMUL_DESC_TRANSB, &opn, sizeof(opn)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, 96, P, 1536) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, P, 32, P) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutCreate(&Cd, CUDA_R_16BF, 96, 32, 1536) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        const int nb = 16;
        const long long sa = 96, sb = 32LL * P, sc = 96;
        if (cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutSetAttribute(Bd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &nb, sizeof(nb)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutSetAttribute(Ad, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutSetAttribute(Bd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatrixLayoutSetAttribute(Cd, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)) !=
            CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_NONE;
        const uint32_t aa = mg_align256(v), ab = mg_align256(prob), ac = mg_align256(out);
        const size_t wsp = cws_bytes < (size_t)(4 << 20) ? cws_bytes : (size_t)(4 << 20);
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask,
                                                 sizeof(mask)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aa,
                                                 sizeof(aa)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &ab,
                                                 sizeof(ab)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &ac,
                                                 sizeof(ac)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsp,
                                                 sizeof(wsp)) != CUBLAS_STATUS_SUCCESS)
            return (int)cudaErrorUnknown;
        cublasLtMatmulHeuristicResult_t heur = {};
        int nr = 0;
        cublasStatus_t sth = cublasLtMatmulAlgoGetHeuristic(lt, matmul, Ad, Bd, Cd, Cd, pref, 1, &heur, &nr);
        if (sth != CUBLAS_STATUS_SUCCESS || nr == 0) return (int)cudaErrorUnknown;
        const float alpha = 1.f, beta = 0.f;
        for (int qbase = 0; qbase < P; qbase += 32) {
            mg_vis::attn_prob_k<<<dim3(1, 16), 64, 0, cs>>>((const uint16_t*)q, (const uint16_t*)k, P, qbase,
                                                            (float*)ws, (uint16_t*)prob);
            int e0 = (int)cudaGetLastError();
            if (e0) return e0;
            uint16_t* cptr = (uint16_t*)out + (size_t)qbase * 1536;
            cublasStatus_t st2 = cublasLtMatmul(lt, matmul, &alpha, v, Ad, prob, Bd, &beta, cptr, Cd, cptr, Cd,
                                                &heur.algo, cws, wsp, cs);
            if (st2 != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
        }
        return 0;
    };
    const int rc = body();
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (Ad) cublasLtMatrixLayoutDestroy(Ad);
    if (Bd) cublasLtMatrixLayoutDestroy(Bd);
    if (Cd) cublasLtMatrixLayoutDestroy(Cd);
    if (matmul) cublasLtMatmulDescDestroy(matmul);
    return rc;
}

GB_EXPORT int gb_mgvis_bias_round(const void* in, const void* bias, void* out, int rows, int n, void* stream) {
    if (!in || !out || rows < 0 || n <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::bias_round_k<<<rows, 256, 0, gb_stream(stream)>>>((const float*)in, (const uint16_t*)bias, (uint16_t*)out,
                                                               rows, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_bias_round_resid(const void* in, const void* bias, void* res, int rows, int n, void* stream) {
    if (!in || !res || rows < 0 || n <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::bias_round_resid_k<<<rows, 256, 0, gb_stream(stream)>>>((const float*)in, (const uint16_t*)bias,
                                                                     (uint16_t*)res, rows, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_fc1_gelu(const void* in, const void* bias, void* out, int rows, int n, void* stream) {
    if (!in || !out || rows < 0 || n <= 0) return ERR_INVALID;
    if (rows == 0) return 0;
    mg_vis::fc1_gelu_k<<<rows, 256, 0, gb_stream(stream)>>>((const float*)in, (const uint16_t*)bias, (uint16_t*)out,
                                                             rows, n);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_pixel_shuffle(const void* x, const void* shuffle, void* out, int n_merged, int dim,
                                     void* stream) {
    if (!x || !shuffle || !out || n_merged < 0 || dim <= 0) return ERR_INVALID;
    if (n_merged == 0) return 0;
    mg_vis::pixel_shuffle_k<<<n_merged, 256, 0, gb_stream(stream)>>>((const uint16_t*)x, (const int*)shuffle,
                                                                      (uint16_t*)out, n_merged, dim);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_mgvis_splice(void* dst, const void* feats, int dst_row, int src_row, int n, int hidden,
                              void* stream) {
    if (!dst || !feats || dst_row < 0 || src_row < 0 || n < 0 || hidden <= 0 || hidden % 8 != 0) return ERR_INVALID;
    if (n == 0) return 0;
    mg_vis::splice_k<<<n, 256, 0, gb_stream(stream)>>>((uint16_t*)dst, (const uint16_t*)feats, dst_row, src_row, n,
                                                        hidden);
    return GB_CHECK_LAUNCH();
}
