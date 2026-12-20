// gb-nvcc: --fmad=false
// MiniCPM5-15B-A2.5B dense causal GQA attention: 32 query heads, 2 KV heads, head dim 128, paged BF16 KV.
//
// The arithmetic is deliberately scalar and fixed-order: the Rust host mirror in minicpm5_attn.rs is a bit-for-bit
// transcription.  A 512-thread block owns one (row, KV head, 512-key chunk) partial.  Its 16 warps are the 16 query
// heads of that KV head.  Each lane first scores keys lane and lane+32 of a 64-key tile, then owns four contiguous
// output dimensions (lane*4..lane*4+3) of the value accumulation.  A second kernel merges chunks without atomics.
// --fmad=false on the nvcc command line stops silent contraction; explicit fmaf is mirrored with f32::mul_add.
#include "common.cuh"

namespace {

constexpr int NQ = 32;
constexpr int NKV = 2;
constexpr int D = 128;
constexpr int TILE = 64;
constexpr int CHUNK_KEYS = 512;
constexpr int PAGE_TOKENS = 256;
constexpr int KV_ROW = NKV * D;
constexpr int KS_STRIDE = D / 2 + 1; // u32 key words per tile row; the pad makes per-lane score reads bank-conflict-free
constexpr int THREADS = 512;
constexpr float SCALE = 0.08838834764831844055010554526311f; // 1/sqrt(128)

__host__ __device__ constexpr int ceil_div_i(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr size_t align256(size_t x) { return (x + 255) / 256 * 256; }

__device__ inline float bf2f(unsigned short x) {
    union { unsigned int u; float f; } v;
    v.u = (unsigned int)x << 16;
    return v.f;
}

__device__ inline unsigned short f2bf(float x) {
    union { float f; unsigned int u; } v;
    v.f = x;
    unsigned int rounding_bias = 0x00007fffu + ((v.u >> 16) & 1u);
    return (unsigned short)((v.u + rounding_bias) >> 16);
}

// Same fp32 e^x approximation as the shipped strict router kernels. The host mirror transcribes it exactly:
// round-to-nearest-even range reduction over ln2, then a degree-7 Taylor polynomial on the reduced interval.
// Every operation is written out and no implicit contraction is allowed, so CUDA and Rust round the same operations
// in the same order.
__device__ inline float m5_exp(float x) {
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

__device__ inline float warp_max32(float v) {
#pragma unroll
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ inline float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void m5_kv_write_k(const unsigned short* __restrict__ ki,
                              const unsigned short* __restrict__ vi,
                              unsigned short* __restrict__ ko,
                              unsigned short* __restrict__ vo,
                              const int* __restrict__ table,
                              const int* __restrict__ slots,
                              const int* __restrict__ positions,
                              int max_blocks) {
    const int r = blockIdx.x;
    const int e = threadIdx.x;
    const int p = positions[r];
    if (p < 0) return;
    const int slot = slots[r];
    const int blk = table[(size_t)slot * (size_t)max_blocks + (size_t)(p / PAGE_TOKENS)];
    if (blk < 0) return;
    const size_t dst = ((size_t)blk * PAGE_TOKENS + (size_t)(p % PAGE_TOKENS)) * KV_ROW + (size_t)e;
    const size_t src = (size_t)r * KV_ROW + (size_t)e;
    ko[dst] = ki[src];
    vo[dst] = vi[src];
}

// Load one 16-byte piece (8 bf16 values), or zeros when the key is invalid/masked.
__device__ inline uint4 cache_vec8(const unsigned short* cache, const int* table, int max_blocks,
                                   int slot, int key, int g, int piece) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    int blk = table[(size_t)slot * (size_t)max_blocks + (size_t)(key / PAGE_TOKENS)];
    if (blk < 0) return z;
    size_t at = ((size_t)blk * PAGE_TOKENS + (size_t)(key % PAGE_TOKENS)) * KV_ROW + (size_t)g * D + (size_t)piece * 8;
    return *reinterpret_cast<const uint4*>(cache + at);
}

// Load one 4-byte pair of bf16 key values, or zero when the key is invalid/masked.
__device__ inline unsigned int cache_word2(const unsigned short* cache, const int* table, int max_blocks,
                                           int slot, int key, int g, int word) {
    int blk = table[(size_t)slot * (size_t)max_blocks + (size_t)(key / PAGE_TOKENS)];
    if (blk < 0) return 0u;
    size_t at = ((size_t)blk * PAGE_TOKENS + (size_t)(key % PAGE_TOKENS)) * KV_ROW + (size_t)g * D + (size_t)word * 2;
    return *reinterpret_cast<const unsigned int*>(cache + at);
}

__global__ void __launch_bounds__(THREADS) m5_attn_partial_k(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ kc,
    const unsigned short* __restrict__ vc,
    const int* __restrict__ table,
    int max_blocks,
    const int* __restrict__ slots,
    const int* __restrict__ positions,
    int max_chunks,
    float* __restrict__ part_o,
    float* __restrict__ part_ml) {
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    const int chunk = blockIdx.z;
    const int pos = positions[row];
    const int key0 = chunk * CHUNK_KEYS;
    if (pos < 0 || key0 > pos) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = g * 16 + warp;
    const int slot = slots[row];

    __shared__ __align__(16) float qs[16][D];
    __shared__ __align__(16) unsigned int ks[TILE * KS_STRIDE];
    __shared__ __align__(16) unsigned short vs[TILE * D];
    __shared__ __align__(16) float ps[16][TILE];

    // Lane d-grouping is the same 4-wide grouping later used for the output dimensions.
    {
        const unsigned short* qrow = q + ((size_t)row * NQ + h) * D;
        uint2 packed = *reinterpret_cast<const uint2*>(qrow + lane * 4);
        unsigned int words[2] = {packed.x, packed.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            qs[warp][lane * 4 + j * 2] = bf2f((unsigned short)(words[j] & 0xffffu));
            qs[warp][lane * 4 + j * 2 + 1] = bf2f((unsigned short)(words[j] >> 16));
        }
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    const int nkeys = pos + 1;
    for (int ts = key0; ts < nkeys; ts += TILE) {
        const int w = min(TILE, min(pos - ts + 1, key0 + CHUNK_KEYS - ts));
        if (w <= 0) break;
        __syncthreads();

        // K is staged as padded rows of 64 packed bf16 pairs.  The 65-word row stride shifts each lane by one bank,
        // avoiding the 32-way same-bank sweep of an unpadded 128-element row while preserving ascending-dimension order.
        for (int idx = threadIdx.x; idx < TILE * (D / 2); idx += THREADS) {
            const int t = idx / (D / 2);
            const int word = idx % (D / 2);
            unsigned int kk = 0u;
            if (t < w) {
                kk = cache_word2(kc, table, max_blocks, slot, ts + t, g, word);
            }
            ks[t * KS_STRIDE + word] = kk;
        }
        for (int idx = threadIdx.x; idx < TILE * (D / 8); idx += THREADS) {
            const int t = idx / (D / 8);
            const int piece = idx % (D / 8);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (t < w) {
                vv = cache_vec8(vc, table, max_blocks, slot, ts + t, g, piece);
            }
            *reinterpret_cast<uint4*>(&vs[t * D + piece * 8]) = vv;
        }
        __syncthreads();

        // Scores for keys lane and lane+32.  The fixed ascending dot is what the Rust mirror repeats.
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll 4
        for (int word = 0; word < D / 2; ++word) {
            const unsigned int x0 = ks[lane * KS_STRIDE + word];
            const unsigned int x1 = ks[(lane + 32) * KS_STRIDE + word];
            const float qlo = qs[warp][word * 2];
            const float qhi = qs[warp][word * 2 + 1];
            a0 = fmaf(qlo, bf2f((unsigned short)(x0 & 0xffffu)), a0);
            a0 = fmaf(qhi, bf2f((unsigned short)(x0 >> 16)), a0);
            a1 = fmaf(qlo, bf2f((unsigned short)(x1 & 0xffffu)), a1);
            a1 = fmaf(qhi, bf2f((unsigned short)(x1 >> 16)), a1);
        }
        float s0 = lane < w ? a0 * SCALE : -INFINITY;
        float s1 = lane + 32 < w ? a1 * SCALE : -INFINITY;
        const float tile_max = warp_max32(fmaxf(s0, s1));
        const float m_new = fmaxf(m, tile_max);
        const float alpha = m == -INFINITY ? 0.0f : m5_exp(m - m_new);
        float p0 = lane < w ? m5_exp(s0 - m_new) : 0.0f;
        float p1 = lane + 32 < w ? m5_exp(s1 - m_new) : 0.0f;
        const float tile_l = warp_sum32(p0 + p1);
        // PV uses the bf16-rounded probabilities, exactly as a bf16 torch softmax output would.
        const float pb0 = bf2f(f2bf(p0));
        const float pb1 = bf2f(f2bf(p1));
        ps[warp][lane] = pb0;
        ps[warp][lane + 32] = pb1;
        __syncwarp();

        // Each lane owns output dimensions lane*4..lane*4+3.  The b accumulators iterate keys in ascending order.
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        const int outd = lane * 4;
        for (int t = 0; t < w; ++t) {
            const float p = ps[warp][t];
            // Four contiguous bf16 values are one aligned 8-byte shared-memory load; extraction preserves the
            // ascending-dimension fmaf order mirrored in Rust.
            const uint2 packed = *reinterpret_cast<const uint2*>(&vs[t * D + outd]);
            b0 = fmaf(p, bf2f((unsigned short)(packed.x & 0xffffu)), b0);
            b1 = fmaf(p, bf2f((unsigned short)(packed.x >> 16)), b1);
            b2 = fmaf(p, bf2f((unsigned short)(packed.y & 0xffffu)), b2);
            b3 = fmaf(p, bf2f((unsigned short)(packed.y >> 16)), b3);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float b = j == 0 ? b0 : j == 1 ? b1 : j == 2 ? b2 : b3;
            acc[j] = fmaf(acc[j], alpha, b);
        }
        l = fmaf(l, alpha, tile_l);
        m = m_new;
    }

    const size_t pair = ((size_t)row * (size_t)max_chunks + (size_t)chunk) * NQ + (size_t)h;
    float* dst = part_o + pair * D;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = acc[j];
    if (lane == 0) {
        part_ml[pair * 2] = m;
        part_ml[pair * 2 + 1] = l;
    }
}

__global__ void m5_attn_merge_k(const int* __restrict__ positions,
                                const float* __restrict__ part_o,
                                const float* __restrict__ part_ml,
                                int max_chunks,
                                unsigned short* __restrict__ out) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = positions[row];
    if (pos < 0) return;
    const int chunks = ceil_div_i(pos + 1, CHUNK_KEYS);
    float acc = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    bool first = true;
    for (int c = 0; c < chunks; ++c) {
        const size_t pair = ((size_t)row * (size_t)max_chunks + (size_t)c) * NQ + (size_t)h;
        const float mc = part_ml[pair * 2];
        const float lc = part_ml[pair * 2 + 1];
        const float oc = part_o[pair * D + d];
        if (first) {
            acc = oc;
            m = mc;
            l = lc;
            first = false;
        } else {
            const float mn = fmaxf(m, mc);
            const float alpha = m5_exp(m - mn);
            const float beta = m5_exp(mc - mn);
            acc = fmaf(acc, alpha, oc * beta);
            l = fmaf(l, alpha, lc * beta);
            m = mn;
        }
    }
    out[((size_t)row * NQ + h) * D + d] = f2bf(acc / l);
}

struct AttnPtrs {
    const unsigned short* q;
    const unsigned short* kc;
    const unsigned short* vc;
    const int* table;
    const int* slots;
    const int* positions;
    unsigned short* out;
    unsigned char* ws;
};

int launch_attention(const AttnPtrs& p, int n_rows, int max_blocks, int max_chunks, void* stream) {
    if (n_rows <= 0) return 0;
    if (!p.q || !p.kc || !p.vc || !p.table || !p.slots || !p.positions || !p.out || !p.ws || max_blocks <= 0 || max_chunks <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t pairs = (size_t)n_rows * (size_t)max_chunks * NQ;
    const size_t o_bytes = align256(pairs * D * sizeof(float));
    float* part_o = reinterpret_cast<float*>(p.ws);
    float* part_ml = reinterpret_cast<float*>(p.ws + o_bytes);
    cudaStream_t st = gb_stream(stream);
    dim3 pg((unsigned)n_rows, NKV, (unsigned)max_chunks);
    m5_attn_partial_k<<<pg, THREADS, 0, st>>>(p.q, p.kc, p.vc, p.table, max_blocks, p.slots, p.positions,
                                              max_chunks, part_o, part_ml);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    dim3 mg((unsigned)n_rows, NQ, 1);
    m5_attn_merge_k<<<mg, D, 0, st>>>(p.positions, part_o, part_ml, max_chunks, p.out);
    return GB_CHECK_LAUNCH();
}

} // namespace

GB_EXPORT int gb_m5_kv_write(const void* k, const void* v, void* k_cache, void* v_cache,
                             const void* block_tables, const void* seq_ids, const void* positions,
                             int n_rows, int max_blocks_per_seq, void* stream) {
    if (n_rows <= 0) return 0;
    if (!k || !v || !k_cache || !v_cache || !block_tables || !seq_ids || !positions || max_blocks_per_seq <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    m5_kv_write_k<<<dim3((unsigned)n_rows), dim3(KV_ROW), 0, gb_stream(stream)>>>(
        reinterpret_cast<const unsigned short*>(k), reinterpret_cast<const unsigned short*>(v),
        reinterpret_cast<unsigned short*>(k_cache), reinterpret_cast<unsigned short*>(v_cache),
        reinterpret_cast<const int*>(block_tables), reinterpret_cast<const int*>(seq_ids),
        reinterpret_cast<const int*>(positions), max_blocks_per_seq);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT size_t gb_m5_attn_decode_ws_bytes(int max_rows, int max_ctx) {
    if (max_rows <= 0 || max_ctx <= 0) return 0;
    const int chunks = ceil_div_i(max_ctx, CHUNK_KEYS);
    const size_t pairs = (size_t)max_rows * (size_t)chunks * NQ;
    return align256(pairs * D * sizeof(float)) + align256(pairs * 2 * sizeof(float));
}

GB_EXPORT int gb_m5_attn_decode(const void* q, const void* k_cache, const void* v_cache,
                                const void* block_tables, const void* seq_ids, const void* positions,
                                void* out, void* ws, int n_rows, int max_blocks_per_seq,
                                int max_ctx_hint, void* stream) {
    const int chunks = max_ctx_hint > 0 ? ceil_div_i(max_ctx_hint, CHUNK_KEYS) : 0;
    const AttnPtrs p{reinterpret_cast<const unsigned short*>(q), reinterpret_cast<const unsigned short*>(k_cache),
                     reinterpret_cast<const unsigned short*>(v_cache), reinterpret_cast<const int*>(block_tables),
                     reinterpret_cast<const int*>(seq_ids), reinterpret_cast<const int*>(positions),
                     reinterpret_cast<unsigned short*>(out), reinterpret_cast<unsigned char*>(ws)};
    return launch_attention(p, n_rows, max_blocks_per_seq, chunks, stream);
}

GB_EXPORT int gb_m5_attn_prefill(const void* q, const void* k_cache, const void* v_cache,
                                 const void* block_tables, const void* seq_ids, const void* positions,
                                 void* out, void* ws, int n_rows, int max_blocks_per_seq,
                                 void* stream) {
    const long long capacity = (long long)max_blocks_per_seq * PAGE_TOKENS;
    const int chunks = capacity > 0 && capacity < INT32_MAX ? ceil_div_i((int)capacity, CHUNK_KEYS) : 0;
    const AttnPtrs p{reinterpret_cast<const unsigned short*>(q), reinterpret_cast<const unsigned short*>(k_cache),
                     reinterpret_cast<const unsigned short*>(v_cache), reinterpret_cast<const int*>(block_tables),
                     reinterpret_cast<const int*>(seq_ids), reinterpret_cast<const int*>(positions),
                     reinterpret_cast<unsigned short*>(out), reinterpret_cast<unsigned char*>(ws)};
    return launch_attention(p, n_rows, max_blocks_per_seq, chunks, stream);
}
