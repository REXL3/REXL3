// gb-nvcc: --fmad=false
// NemoChonk DSA sparse attention: the FP8 KV row write and multi-query attention (16 query heads, one KV head, head dim 256, no
// RoPE) over each row's selected positions. Geometry and the FP8 rule: nck_dsa.cuh. Host mirror: crates/cuda/src/nck_dsa.rs.
//
// KV write, per row: K and V (bf16, 256 each) in groups of 128 values, each through the FP8 rule, into the 528-byte row at the
// row's position: [K 0..127 | K 128..255 | V 0..127 | V 128..255 | f32 sK0 sK1 sV0 sV1].
//
// Attention, per row r with selected positions L (ascending; 0..pos in the dense regime) and query q (bf16 [16][256]):
//   the list is cut into chunks of 128 positions in list order; per chunk c and head h, over its keys j:
//     d0 = q[0]*k[0] + ... + q[127]*k[127] and d1 over 128..255, added left to right (each product of a bf16 and an e4m3 value
//          is exact in fp32, so fma and multiply-then-add agree)
//     s_j = ((d0 * sK0_j) + (d1 * sK1_j)) * fl32(256^-1/2 * log2(e))          (a base-2 logit)
//     m_c = max_j s_j;  p_j = exp2(s_j - m_c) (nck_exp2);  l_c = sum p_j (lane sums of 4 keys, then the warp butterfly)
//     acc_c[i] = sum_j bf16(p_j * sV_j(i)) * v_j[i], j ascending, fma from 0   (sV_j(i) = sV0 for i < 128, sV1 otherwise)
//   merge, chunks in order: M = max m_c; e_c = exp2(m_c - M); L = fma(l_c, e_c, L); A[i] = fma(acc_c[i], e_c, A[i]) from 0;
//   out[h][i] = bf16(A[i] / L).
// The chunking depends only on the row's own count, so a row's bits do not depend on the other rows of a call, and decode, a
// verify window and prefill share one arithmetic. How heads and chunks are spread over blocks is not part of the arithmetic.
//
// The arithmetic follows a reading of the model vendor's Apache-2.0 reference server (row format, scale rule, base-2 softmax with
// bf16(p * sV) before the V product, final division by the fp32 sum; a specification only, no code is taken). See
// THIRD_PARTY_NOTICES.md.

#include "nck_dsa.cuh"

namespace {

constexpr int CH = 128;                // positions a chunk
constexpr int NCH = NCK_TOPK / CH;     // 16 chunks at most
constexpr int HG = 4;                  // heads a block (not part of the arithmetic)
constexpr int NHG = NCK_NQ / HG;       // head groups
constexpr int AT = 256;                // threads a block


// fl32(256^-1/2 * log2 e)
__device__ __forceinline__ float scale_log2() { return __uint_as_float(0x3db8aa3bu); }

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

// ---- KV write: one warp a row; lanes 0..15 own K/V values of group 0 (8 each), lanes 16..31 of group 1
__global__ __launch_bounds__(128) void nck_kv_write_kernel(const __nv_bfloat16* __restrict__ k, int k_stride,
                                                           const __nv_bfloat16* __restrict__ v, int v_stride, uint8_t* __restrict__ pages,
                                                           const int* __restrict__ block_table, int max_blocks,
                                                           const int* __restrict__ row_slot, const int* __restrict__ row_pos, int rows) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= rows) return;
    const int pos = row_pos[r], slot = row_slot[r];
    uint8_t* row = pages + (size_t)block_table[(size_t)slot * max_blocks + pos / NCK_PAGE] * NCK_KV_PAGE_BYTES +
                   (size_t)(pos % NCK_PAGE) * NCK_KV_ROW;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const __nv_bfloat16* src = (part ? v + (size_t)r * v_stride : k + (size_t)r * k_stride) + 8 * l;
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float x[8], am = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u[i]);
            x[2 * i] = __low2float(a);
            x[2 * i + 1] = __high2float(a);
            am = fmaxf(am, fmaxf(fabsf(x[2 * i]), fabsf(x[2 * i + 1])));
        }
#pragma unroll
        for (int m = 8; m; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));  // within each half-warp
        const float s = nck_pow2_scale(am), inv = nck_inv_scale(s);
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo |= nck_e4m3(x[i], inv) << (8 * i);
            hi |= nck_e4m3(x[4 + i], inv) << (8 * i);
        }
        *reinterpret_cast<uint2*>(row + part * NCK_HD + 8 * l) = make_uint2(lo, hi);
        if ((l & 15) == 0) reinterpret_cast<float*>(row + 2 * NCK_HD)[part * 2 + (l >> 4)] = s;
    }
}

// ---- attention partials: block = (chunk, head group, row). The chunk's rows are read from the cache in place (K by the threads
// that score a key, V coalesced by value dim); the head groups of a chunk read the same rows, which L2 serves after the first.
__global__ __launch_bounds__(AT) void nck_attn_partial_kernel(const __nv_bfloat16* __restrict__ q, int q_stride,
                                                              const uint8_t* __restrict__ pages, const int* __restrict__ block_table,
                                                              int max_blocks, const int* __restrict__ row_slot,
                                                              const int* __restrict__ idx, const int* __restrict__ count,
                                                              float* __restrict__ ws) {
    __shared__ __align__(16) float qs[HG * NCK_HD];
    __shared__ float ss[HG * CH];       // logits
    __shared__ __align__(16) float pb[CH * 2 * HG];   // [key][value half][head]: bf16(p * sV)
    __shared__ __align__(16) uint8_t vs[CH * NCK_HD];  // the chunk's V codes, staged while the logits run
    __shared__ float stat[2 * HG];
    __shared__ const uint8_t* rowp[CH];
    const int c = blockIdx.x, hg = blockIdx.y, r = blockIdx.z, t = threadIdx.x;
    const int n = count[r];
    if (c * CH >= n) return;
    const int cnt = min(CH, n - c * CH);
    const int slot = row_slot[r];
    if (t < CH) {
        const uint8_t* p0 = nullptr;
        if (t < cnt) {
            const int p = idx[(size_t)r * NCK_TOPK + c * CH + t];
            p0 = pages + (size_t)block_table[(size_t)slot * max_blocks + p / NCK_PAGE] * NCK_KV_PAGE_BYTES + (size_t)(p % NCK_PAGE) * NCK_KV_ROW;
        }
        rowp[t] = p0;
    }
    for (int i = t; i < HG * NCK_HD; i += AT) qs[i] = __bfloat162float(q[(size_t)r * q_stride + (size_t)(hg * HG) * NCK_HD + i]);
    __syncthreads();
    for (int i = t; i < cnt * (NCK_HD / 16); i += AT) {
        const int j = i >> 4, part = i & 15;
        cp_async16(vs + j * NCK_HD + part * 16, rowp[j] + NCK_HD + part * 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    // logits: thread = (key t / 2, heads HG/2 * (t & 1) .. +HG/2 - 1)
    {
        constexpr int HT = HG / 2;
        const int j = t >> 1, h0 = (t & 1) * HT;
        if (j < cnt) {
            const uint8_t* krow = rowp[j];
            float d[2][HT];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int h = 0; h < HT; ++h) d[half][h] = 0.0f;
                const uint4* kp = reinterpret_cast<const uint4*>(krow + half * 128);
#pragma unroll
                for (int c16 = 0; c16 < 8; ++c16) {
                    const uint4 kw = __ldg(kp + c16);
                    const uint32_t wd[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float kf[4];
                        nck_fp8x4(wd[e], kf);
                        const int i4 = 4 * c16 + e;
#pragma unroll
                        for (int h = 0; h < HT; ++h) {
                            const float4 qv = reinterpret_cast<const float4*>(qs + (h0 + h) * NCK_HD + half * 128)[i4];
                            d[half][h] = __fmaf_rn(qv.x, kf[0], d[half][h]);
                            d[half][h] = __fmaf_rn(qv.y, kf[1], d[half][h]);
                            d[half][h] = __fmaf_rn(qv.z, kf[2], d[half][h]);
                            d[half][h] = __fmaf_rn(qv.w, kf[3], d[half][h]);
                        }
                    }
                }
            }
            const float4 sc = __ldg(reinterpret_cast<const float4*>(krow + 2 * NCK_HD));
#pragma unroll
            for (int h = 0; h < HT; ++h)
                ss[(h0 + h) * CH + j] = __fmul_rn(__fadd_rn(__fmul_rn(d[0][h], sc.x), __fmul_rn(d[1][h], sc.y)), scale_log2());
        } else {
#pragma unroll
            for (int h = 0; h < HT; ++h) ss[(h0 + h) * CH + j] = -INFINITY;
        }
    }
    __syncthreads();
    // softmax statistics: warp w < HG = head w; lane L owns keys 4L .. 4L + 3
    if ((t >> 5) < HG) {
        const int h = t >> 5, l = t & 31;
        float s4[4], m = -INFINITY;
#pragma unroll
        for (int e = 0; e < 4; ++e) m = fmaxf(m, s4[e] = ss[h * CH + 4 * l + e]);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float lsum = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int j = 4 * l + e;
            const float p = nck_exp2(__fsub_rn(s4[e], m));
            lsum = e ? __fadd_rn(lsum, p) : p;
            float sv0 = 0.0f, sv1 = 0.0f;
            if (j < cnt) {
                const float2 sv = __ldg(reinterpret_cast<const float2*>(rowp[j] + 2 * NCK_HD + 8));
                sv0 = sv.x;
                sv1 = sv.y;
            }
            pb[(j * 2) * HG + h] = bf16r(__fmul_rn(p, sv0));
            pb[(j * 2 + 1) * HG + h] = bf16r(__fmul_rn(p, sv1));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, o));
        if (l == 0) {
            stat[h] = m;
            stat[HG + h] = lsum;
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    // P V: thread = value dim t, the block's HG heads
    {
        const int half = t >> 7;
        float acc[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) acc[h] = 0.0f;
        static_assert(HG == 4, "one float4 of p a key");
#pragma unroll 4
        for (int j = 0; j < cnt; ++j) {
            const uint8_t code = vs[j * NCK_HD + t];
            const float vf = __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3).x));
            const float4 pv = reinterpret_cast<const float4*>(pb)[j * 2 + half];
            acc[0] = __fmaf_rn(pv.x, vf, acc[0]);
            acc[1] = __fmaf_rn(pv.y, vf, acc[1]);
            acc[2] = __fmaf_rn(pv.z, vf, acc[2]);
            acc[3] = __fmaf_rn(pv.w, vf, acc[3]);
        }
        // ws layout per row: [chunk][head 16][256 acc] then [chunk][head 16] m, then l
        float* wr = ws + (size_t)r * NCH * NCK_NQ * (NCK_HD + 2);
#pragma unroll
        for (int h = 0; h < HG; ++h) wr[((size_t)c * NCK_NQ + hg * HG + h) * NCK_HD + t] = acc[h];
        if (t < HG) {
            float* st = wr + (size_t)NCH * NCK_NQ * NCK_HD;
            st[c * NCK_NQ + hg * HG + t] = stat[t];
            st[NCH * NCK_NQ + c * NCK_NQ + hg * HG + t] = stat[HG + t];
        }
    }
}

// ---- merge: block = (head, row), thread = value dim
__global__ __launch_bounds__(AT) void nck_attn_merge_kernel(const float* __restrict__ ws, const int* __restrict__ count,
                                                            __nv_bfloat16* __restrict__ out, int out_stride) {
    const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const int nc = (count[r] + CH - 1) / CH;
    const float* wr = ws + (size_t)r * NCH * NCK_NQ * (NCK_HD + 2);
    const float* mst = wr + (size_t)NCH * NCK_NQ * NCK_HD;
    const float* lst = mst + NCH * NCK_NQ;
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, mst[c * NCK_NQ + h]);
    float L = 0.0f, A = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const float e = nck_exp2(__fsub_rn(mst[c * NCK_NQ + h], M));
        L = __fmaf_rn(lst[c * NCK_NQ + h], e, L);
        A = __fmaf_rn(wr[((size_t)c * NCK_NQ + h) * NCK_HD + t], e, A);
    }
    out[(size_t)r * out_stride + h * NCK_HD + t] = __float2bfloat16_rn(__fdiv_rn(A, L));
}

}  // namespace

GB_EXPORT int gb_nck_kv_write(const void* k, int k_stride, const void* v, int v_stride, void* pages, const int* block_table, int max_blocks,
                              const int* row_slot, const int* row_pos, int rows, void* stream) {
    if (rows <= 0) return 0;
    if (k_stride < NCK_HD || v_stride < NCK_HD || k_stride % 8 || v_stride % 8) return (int)cudaErrorInvalidValue;
    nck_kv_write_kernel<<<(rows + 3) / 4, 128, 0, gb_stream(stream)>>>((const __nv_bfloat16*)k, k_stride, (const __nv_bfloat16*)v, v_stride,
                                                                       (uint8_t*)pages, block_table, max_blocks, row_slot, row_pos, rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT size_t gb_nck_attn_ws_bytes(int rows) { return (size_t)rows * NCH * NCK_NQ * (NCK_HD + 2) * 4; }

// q bf16 [rows][q_stride] (16 heads x 256 first), idx i32 [rows][2048] + count [rows] from the indexer (or 0..pos), out bf16
// [rows][out_stride] (16 x 256 first).
GB_EXPORT int gb_nck_attn(const void* q, int q_stride, const void* pages, const int* block_table, int max_blocks, const int* row_slot,
                          const int* idx, const int* count, int rows, void* ws, void* out, int out_stride, void* stream) {
    if (rows <= 0) return 0;
    if (rows > NCK_MAX_ROWS || q_stride < NCK_NQ * NCK_HD || out_stride < NCK_NQ * NCK_HD) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    nck_attn_partial_kernel<<<dim3(NCH, NHG, rows), AT, 0, st>>>((const __nv_bfloat16*)q, q_stride, (const uint8_t*)pages, block_table,
                                                                        max_blocks, row_slot, idx, count, (float*)ws);
    nck_attn_merge_kernel<<<dim3(NCK_NQ, rows), AT, 0, st>>>((const float*)ws, count, (__nv_bfloat16*)out, out_stride);
    return GB_CHECK_LAUNCH();
}
