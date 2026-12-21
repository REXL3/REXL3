// Quantized KV write, dense attention (decode + prefill) and QSA sparse attention for Qwen4 / Flash-Next
// (`REXL3_QFN_KV=int8` and `REXL3_QFN_KV=q4`, NKV = 2, D = 256, NQ in {16, 24}).
//
// K and V live in separate page buffers so K scales and V scales can never alias. Every kernel is row-invariant
// (a row's output depends only on its own query, its slot's K/V up to its position, and absolute chunk/block order).
#include "common.cuh"
#include "qfn_kv.cuh"

namespace qfn_kv {

constexpr int CHUNK = 512;
constexpr int CR = 4;
constexpr int TOPK = 512;
constexpr int TB = 8;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float SC2 = 0.0625f * LOG2E;  // (1 / sqrt(256)) * log2(e)

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// ---------------------------------------------------------------- kv_write (Int8 & Q4)

// grid (rows, NKV), block 256 (one thread per dim d = 0..255)
__global__ void __launch_bounds__(256)
kv_write_i8_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                   const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                   const int* __restrict__ table, int max_blocks,
                   uint8_t* __restrict__ kc, uint8_t* __restrict__ vc) {
    const int r = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int pos = row_pos[r];
    if (pos < 0) return;
    const int blk = table[(int64_t)row_slot[r] * max_blocks + pos / PAGE];
    const int tok = pos % PAGE;
    const size_t src = ((size_t)r * NKV + kvh) * D + d;
    const float kv = __bfloat162float(k[src]);
    const float vv = __bfloat162float(v[src]);

    __shared__ float sk[8], sv[8];
    const int warp = d >> 5, lane = d & 31;
    const float mk = warp_max_f32(fabsf(kv));
    const float mv = warp_max_f32(fabsf(vv));
    if (lane == 0) {
        sk[warp] = mk;
        sv[warp] = mv;
    }
    __syncthreads();
    float amax_k = 0.0f, amax_v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        amax_k = fmaxf(amax_k, sk[w]);
        amax_v = fmaxf(amax_v, sv[w]);
    }
    const int ek = exponent_i8(amax_k);
    const int ev = exponent_i8(amax_v);

    uint8_t* kp = kc + (size_t)blk * I8_PAGE_BYTES;
    uint8_t* vp = vc + (size_t)blk * I8_PAGE_BYTES;
    const size_t off = ((size_t)tok * NKV + kvh) * D + d;
    reinterpret_cast<int8_t*>(kp)[off] = quant_i8(kv, ek);
    reinterpret_cast<int8_t*>(vp)[off] = quant_i8(vv, ev);
    if (d == 0) {
        reinterpret_cast<int8_t*>(kp + I8_EXP_OFF)[tok * NKV + kvh] = (int8_t)ek;
        reinterpret_cast<int8_t*>(vp + I8_EXP_OFF)[tok * NKV + kvh] = (int8_t)ev;
    }
}

// grid (rows, NKV), block 256 (8 warps, warp g = 0..7 is 32-element group g; zero cross-warp sync!)
__global__ void __launch_bounds__(256)
kv_write_q4_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                   const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                   const int* __restrict__ table, int max_blocks,
                   uint8_t* __restrict__ kc, uint8_t* __restrict__ vc) {
    const int r = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    const int pos = row_pos[r];
    if (pos < 0) return;
    const int blk = table[(int64_t)row_slot[r] * max_blocks + pos / PAGE];
    const int tok = pos % PAGE;
    const int g = d >> 5, lane = d & 31;
    const size_t src = ((size_t)r * NKV + kvh) * D + d;
    const float kv = __bfloat162float(k[src]);
    const float vv = __bfloat162float(v[src]);

    const float amax_k = warp_max_f32(fabsf(kv));
    const float amax_v = warp_max_f32(fabsf(vv));
    const float sk = (amax_k > 0.0f) ? (amax_k / 7.0f) : 0.0f;
    const float sv = (amax_v > 0.0f) ? (amax_v / 7.0f) : 0.0f;
    const float ik = (amax_k > 0.0f) ? (7.0f / amax_k) : 0.0f;
    const float iv = (amax_v > 0.0f) ? (7.0f / amax_v) : 0.0f;

    const unsigned uk = (unsigned)quant_q4_nibble(kv, ik);
    const unsigned uv = (unsigned)quant_q4_nibble(vv, iv);
    const unsigned uk_hi = __shfl_down_sync(0xffffffffu, uk, 1);
    const unsigned uv_hi = __shfl_down_sync(0xffffffffu, uv, 1);

    uint8_t* kp = kc + (size_t)blk * Q4_PAGE_BYTES;
    uint8_t* vp = vc + (size_t)blk * Q4_PAGE_BYTES;
    if ((lane & 1) == 0) {
        const size_t boff = ((size_t)tok * NKV + kvh) * Q4_ROW_BYTES + (size_t)(d >> 1);
        kp[boff] = (uint8_t)((uk & 0x0fu) | ((uk_hi & 0x0fu) << 4));
        vp[boff] = (uint8_t)((uv & 0x0fu) | ((uv_hi & 0x0fu) << 4));
    }
    if (lane == 0) {
        const size_t soff = ((size_t)tok * NKV + kvh) * Q4_NG + g;
        reinterpret_cast<float*>(kp + Q4_SCALE_OFF)[soff] = sk;
        reinterpret_cast<float*>(vp + Q4_SCALE_OFF)[soff] = sv;
    }
}

// ---------------------------------------------------------------- shared dequant loader

template <bool IS_Q4>
__device__ __forceinline__ void stage_kv_row(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                             int blk, int tok, int kvh, int lane,
                                             float* __restrict__ dst_k, float* __restrict__ dst_v) {
    float kf[8], vf[8];
    if constexpr (IS_Q4) {
        load8_q4(kc, blk, tok, kvh, lane, kf);
        load8_q4(vc, blk, tok, kvh, lane, vf);
    } else {
        load8_i8(kc, blk, tok, kvh, lane, kf);
        load8_i8(vc, blk, tok, kvh, lane, vf);
    }
    *reinterpret_cast<float4*>(dst_k + lane * 8) = make_float4(kf[0], kf[1], kf[2], kf[3]);
    *reinterpret_cast<float4*>(dst_k + lane * 8 + 4) = make_float4(kf[4], kf[5], kf[6], kf[7]);
    *reinterpret_cast<float4*>(dst_v + lane * 8) = make_float4(vf[0], vf[1], vf[2], vf[3]);
    *reinterpret_cast<float4*>(dst_v + lane * 8 + 4) = make_float4(vf[4], vf[5], vf[6], vf[7]);
}

// ---------------------------------------------------------------- dense decode (chunked partials + merge)

// grid (rows, NKV, nch), block 32 * GRP (GRP = 8 for NQ=16, 12 for NQ=24)
template <int GRP, bool IS_Q4>
__global__ void __launch_bounds__(32 * GRP)
attn_decode_partial_kernel(const __nv_bfloat16* __restrict__ qm, const uint8_t* __restrict__ kc,
                           const uint8_t* __restrict__ vc, const int* __restrict__ table, int max_blocks,
                           const int* __restrict__ row_slot, const int* __restrict__ row_pos, int nch,
                           float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
    static_assert(GRP >= TB, "loader warps 0..TB-1 stage TB token rows cooperatively");
    const int r = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * GRP + w;
    const int pos = row_pos[r];
    const int cstart = chunk * CHUNK;
    const int cend = min(pos + 1, cstart + CHUNK);
    const size_t pi = ((size_t)r * (NKV * GRP) + head) * nch + chunk;

    if (pos < 0 || cstart >= cend) {
        if (lane == 0) {
            part_m[pi] = -INFINITY;
            part_l[pi] = 0.0f;
        }
        float* po = part_o + pi * D + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) po[e] = 0.0f;
        return;
    }

    float qv[8];
    {
        const uint4 u = reinterpret_cast<const uint4*>(qm + ((size_t)r * (NKV * GRP) + head) * D)[lane];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            qv[2 * e] = f.x * SC2;
            qv[2 * e + 1] = f.y * SC2;
        }
    }

    const int* tb = table + (size_t)row_slot[r] * max_blocks;
    __shared__ float s_k[TB][D];
    __shared__ float s_v[TB][D];
    float m = -INFINITY, l = 0.0f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.0f;

    for (int t0 = cstart; t0 < cend; t0 += TB) {
        if (w < TB) {
            const int tok = (t0 + w < cend) ? (t0 + w) : cstart;
            stage_kv_row<IS_Q4>(kc, vc, tb[tok / PAGE], tok % PAGE, kvh, lane, s_k[w], s_v[w]);
        }
        __syncthreads();
        float sc[TB];
        float mx = m;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(s_k[k] + lane * 8);
            const float4 b = *reinterpret_cast<const float4*>(s_k[k] + lane * 8 + 4);
            float d = qv[0] * a.x + qv[1] * a.y + qv[2] * a.z + qv[3] * a.w
                    + qv[4] * b.x + qv[5] * b.y + qv[6] * b.z + qv[7] * b.w;
            sc[k] = warp_sum_f32(d);
            if (t0 + k < cend) mx = fmaxf(mx, sc[k]);
        }
        const float corr = (m == -INFINITY) ? 0.0f : exp2f(m - mx);
        l *= corr;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] *= corr;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            if (t0 + k >= cend) continue;
            const float pk = exp2f(sc[k] - mx);
            l += pk;
            const float4 a = *reinterpret_cast<const float4*>(s_v[k] + lane * 8);
            const float4 b = *reinterpret_cast<const float4*>(s_v[k] + lane * 8 + 4);
            o[0] += pk * a.x; o[1] += pk * a.y; o[2] += pk * a.z; o[3] += pk * a.w;
            o[4] += pk * b.x; o[5] += pk * b.y; o[6] += pk * b.z; o[7] += pk * b.w;
        }
        m = mx;
        __syncthreads();
    }

    float* po = part_o + pi * D + lane * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) po[e] = o[e];
    if (lane == 0) {
        part_m[pi] = m;
        part_l[pi] = l;
    }
}

// grid (rows, NQ), block 256: exact chunk-order merge into bf16 output
__global__ void __launch_bounds__(256)
attn_decode_merge_kernel(const float* __restrict__ part_o, const float* __restrict__ part_m,
                         const float* __restrict__ part_l, const int* __restrict__ row_pos,
                         int nq, int nch, __nv_bfloat16* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int pos = row_pos[r];
    const size_t base = ((size_t)r * nq + h) * nch;
    if (pos < 0) {
        out[((size_t)r * nq + h) * D + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    const int used = min(nch, pos / CHUNK + 1);
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < used; ++c) {
        const float mc = part_m[base + c];
        const float lc = part_l[base + c];
        if (lc == 0.0f) continue;
        const float oc = part_o[(base + c) * D + d];
        const float mn = fmaxf(m, mc);
        const float a = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
        const float b = exp2f(mc - mn);
        o = o * a + oc * b;
        l = l * a + lc * b;
        m = mn;
    }
    out[((size_t)r * nq + h) * D + d] = __float2bfloat16_rn((l > 0.0f) ? (o / l) : 0.0f);
}

// ---------------------------------------------------------------- dense prefill (causal, chunk-invariant)

// grid (rows, NKV), block 32 * GRP
template <int GRP, bool IS_Q4>
__global__ void __launch_bounds__(32 * GRP)
attn_prefill_kernel(const __nv_bfloat16* __restrict__ qm, const uint8_t* __restrict__ kc,
                    const uint8_t* __restrict__ vc, const int* __restrict__ table, int max_blocks,
                    int slot, int pos0, __nv_bfloat16* __restrict__ out) {
    static_assert(GRP >= TB, "loader warps 0..TB-1 stage TB token rows cooperatively");
    const int r = blockIdx.x, kvh = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * GRP + w;
    const int cend = pos0 + r + 1;

    float qv[8];
    {
        const uint4 u = reinterpret_cast<const uint4*>(qm + ((size_t)r * (NKV * GRP) + head) * D)[lane];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            qv[2 * e] = f.x * SC2;
            qv[2 * e + 1] = f.y * SC2;
        }
    }

    const int* tb = table + (size_t)slot * max_blocks;
    __shared__ float s_k[TB][D];
    __shared__ float s_v[TB][D];
    float m = -INFINITY, l = 0.0f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.0f;

    for (int t0 = 0; t0 < cend; t0 += TB) {
        if (w < TB) {
            const int tok = (t0 + w < cend) ? (t0 + w) : 0;
            stage_kv_row<IS_Q4>(kc, vc, tb[tok / PAGE], tok % PAGE, kvh, lane, s_k[w], s_v[w]);
        }
        __syncthreads();
        float sc[TB];
        float mx = m;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(s_k[k] + lane * 8);
            const float4 b = *reinterpret_cast<const float4*>(s_k[k] + lane * 8 + 4);
            float d = qv[0] * a.x + qv[1] * a.y + qv[2] * a.z + qv[3] * a.w
                    + qv[4] * b.x + qv[5] * b.y + qv[6] * b.z + qv[7] * b.w;
            sc[k] = warp_sum_f32(d);
            if (t0 + k < cend) mx = fmaxf(mx, sc[k]);
        }
        const float corr = (m == -INFINITY) ? 0.0f : exp2f(m - mx);
        l *= corr;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] *= corr;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            if (t0 + k >= cend) continue;
            const float pk = exp2f(sc[k] - mx);
            l += pk;
            const float4 a = *reinterpret_cast<const float4*>(s_v[k] + lane * 8);
            const float4 b = *reinterpret_cast<const float4*>(s_v[k] + lane * 8 + 4);
            o[0] += pk * a.x; o[1] += pk * a.y; o[2] += pk * a.z; o[3] += pk * a.w;
            o[4] += pk * b.x; o[5] += pk * b.y; o[6] += pk * b.z; o[7] += pk * b.w;
        }
        m = mx;
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint4 res;
    res.x = pack_bf16_pair(o[0] * inv_l, o[1] * inv_l);
    res.y = pack_bf16_pair(o[2] * inv_l, o[3] * inv_l);
    res.z = pack_bf16_pair(o[4] * inv_l, o[5] * inv_l);
    res.w = pack_bf16_pair(o[6] * inv_l, o[7] * inv_l);
    reinterpret_cast<uint4*>(out + ((size_t)r * (NKV * GRP) + head) * D)[lane] = res;
}

// ---------------------------------------------------------------- QSA sparse attention (exact qsa_merge layout)

// grid (rows, NKV, parts), block 32 * GRP
template <int GRP, bool IS_Q4>
__global__ void __launch_bounds__(32 * GRP)
qsa_attend_kernel(const __nv_bfloat16* __restrict__ qm, const uint8_t* __restrict__ kc,
                  const uint8_t* __restrict__ vc, const int* __restrict__ table, int max_blocks,
                  const int* __restrict__ row_slot, const int* __restrict__ positions,
                  const int* __restrict__ sel, const int* __restrict__ sel_n,
                  float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l, int parts) {
    static_assert(GRP >= TB, "loader warps 0..TB-1 stage TB token rows cooperatively");
    const int r = blockIdx.x, kvh = blockIdx.y, part = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * GRP + w;
    const int p = positions[r], nbq = (p + 1) / CR, n = sel_n[r];
    const int total = CR * n + (p - CR * nbq + 1);
    const int a = (int)((long long)total * part / parts);
    const int b = (int)((long long)total * (part + 1) / parts);
    const int slot = row_slot[r];
    const int* sl = sel + (size_t)r * TOPK;
    const int* tb = table + (size_t)slot * max_blocks;

    float qv[8];
    {
        const uint4 u = reinterpret_cast<const uint4*>(qm + ((size_t)r * (NKV * GRP) + head) * D)[lane];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            qv[2 * e] = f.x * SC2;
            qv[2 * e + 1] = f.y * SC2;
        }
    }

    __shared__ float s_k[TB][D];
    __shared__ float s_v[TB][D];
    float m = -INFINITY, l = 0.0f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.0f;

    for (int i0 = a; i0 < b; i0 += TB) {
        if (w < TB) {
            const int i = i0 + w;
            const int ii = (i < b) ? i : a;
            const int tok = (ii < CR * n) ? (CR * sl[ii / CR] + ii % CR) : (CR * nbq + (ii - CR * n));
            stage_kv_row<IS_Q4>(kc, vc, tb[tok / PAGE], tok % PAGE, kvh, lane, s_k[w], s_v[w]);
        }
        __syncthreads();
        float sc[TB];
        float mx = m;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const float4 fa = *reinterpret_cast<const float4*>(s_k[k] + lane * 8);
            const float4 fb = *reinterpret_cast<const float4*>(s_k[k] + lane * 8 + 4);
            float d = qv[0] * fa.x + qv[1] * fa.y + qv[2] * fa.z + qv[3] * fa.w
                    + qv[4] * fb.x + qv[5] * fb.y + qv[6] * fb.z + qv[7] * fb.w;
            sc[k] = warp_sum_f32(d);
            if (i0 + k < b) mx = fmaxf(mx, sc[k]);
        }
        const float corr = (m == -INFINITY) ? 0.0f : exp2f(m - mx);
        l *= corr;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] *= corr;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            if (i0 + k >= b) continue;
            const float pk = exp2f(sc[k] - mx);
            l += pk;
            const float4 fa = *reinterpret_cast<const float4*>(s_v[k] + lane * 8);
            const float4 fb = *reinterpret_cast<const float4*>(s_v[k] + lane * 8 + 4);
            o[0] += pk * fa.x; o[1] += pk * fa.y; o[2] += pk * fa.z; o[3] += pk * fa.w;
            o[4] += pk * fb.x; o[5] += pk * fb.y; o[6] += pk * fb.z; o[7] += pk * fb.w;
        }
        m = mx;
        __syncthreads();
    }

    const size_t pi = ((size_t)r * (NKV * GRP) + head) * parts + part;
    float* po = part_o + pi * D + lane * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) po[e] = o[e];
    if (lane == 0) {
        part_m[pi] = m;
        part_l[pi] = l;
    }
}

}  // namespace qfn_kv

// ---------------------------------------------------------------- exported C launchers

static inline int check_nq(int nq) {
    return (nq == 16 || nq == 24) ? 0 : (int)cudaErrorInvalidValue;
}

GB_EXPORT int gb_qfn_kv_write_i8(const void* k, const void* v, const int* row_slot, const int* row_pos,
                                 const int* table, int max_blocks, void* k_cache, void* v_cache, int rows,
                                 void* stream) {
    if (rows < 0 || max_blocks <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    qfn_kv::kv_write_i8_kernel<<<dim3(rows, qfn_kv::NKV), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, row_slot, row_pos, table, max_blocks,
        (uint8_t*)k_cache, (uint8_t*)v_cache);
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_qfn_kv_write_q4(const void* k, const void* v, const int* row_slot, const int* row_pos,
                                 const int* table, int max_blocks, void* k_cache, void* v_cache, int rows,
                                 void* stream) {
    if (rows < 0 || max_blocks <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    qfn_kv::kv_write_q4_kernel<<<dim3(rows, qfn_kv::NKV), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, row_slot, row_pos, table, max_blocks,
        (uint8_t*)k_cache, (uint8_t*)v_cache);
    return (int)cudaGetLastError();
}

template <bool IS_Q4>
static int launch_decode(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                         const int* row_slot, const int* row_pos, int rows, int nq, int nch,
                         void* part_o, void* part_m, void* part_l, void* out, void* stream) {
    if (rows < 0 || max_blocks <= 0 || nch <= 0 || check_nq(nq) != 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (nq == 16) {
        qfn_kv::attn_decode_partial_kernel<8, IS_Q4><<<dim3(rows, qfn_kv::NKV, nch), 256, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            row_slot, row_pos, nch, (float*)part_o, (float*)part_m, (float*)part_l);
    } else {
        qfn_kv::attn_decode_partial_kernel<12, IS_Q4><<<dim3(rows, qfn_kv::NKV, nch), 384, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            row_slot, row_pos, nch, (float*)part_o, (float*)part_m, (float*)part_l);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    qfn_kv::attn_decode_merge_kernel<<<dim3(rows, nq), 256, 0, st>>>(
        (const float*)part_o, (const float*)part_m, (const float*)part_l, row_pos, nq, nch, (__nv_bfloat16*)out);
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_qfn_attn_decode_i8(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                    const int* row_slot, const int* row_pos, int rows, int nq, int nch,
                                    void* part_o, void* part_m, void* part_l, void* out, void* stream) {
    return launch_decode<false>(q, kc, vc, table, max_blocks, row_slot, row_pos, rows, nq, nch,
                                part_o, part_m, part_l, out, stream);
}

GB_EXPORT int gb_qfn_attn_decode_q4(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                    const int* row_slot, const int* row_pos, int rows, int nq, int nch,
                                    void* part_o, void* part_m, void* part_l, void* out, void* stream) {
    return launch_decode<true>(q, kc, vc, table, max_blocks, row_slot, row_pos, rows, nq, nch,
                               part_o, part_m, part_l, out, stream);
}

template <bool IS_Q4>
static int launch_prefill(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                          int slot, int pos0, int rows, int nq, void* out, void* stream) {
    if (rows < 0 || max_blocks <= 0 || slot < 0 || pos0 < 0 || check_nq(nq) != 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (nq == 16) {
        qfn_kv::attn_prefill_kernel<8, IS_Q4><<<dim3(rows, qfn_kv::NKV), 256, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            slot, pos0, (__nv_bfloat16*)out);
    } else {
        qfn_kv::attn_prefill_kernel<12, IS_Q4><<<dim3(rows, qfn_kv::NKV), 384, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            slot, pos0, (__nv_bfloat16*)out);
    }
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_qfn_attn_prefill_i8(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                     int slot, int pos0, int rows, int nq, void* out, void* stream) {
    return launch_prefill<false>(q, kc, vc, table, max_blocks, slot, pos0, rows, nq, out, stream);
}

GB_EXPORT int gb_qfn_attn_prefill_q4(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                     int slot, int pos0, int rows, int nq, void* out, void* stream) {
    return launch_prefill<true>(q, kc, vc, table, max_blocks, slot, pos0, rows, nq, out, stream);
}

template <bool IS_Q4>
static int launch_qsa_attend(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                             const int* row_slot, const int* positions, const int* sel, const int* sel_n,
                             void* part_o, void* part_m, void* part_l, int rows, int nq, int parts, void* stream) {
    if (rows < 0 || max_blocks <= 0 || parts <= 0 || check_nq(nq) != 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    if (nq == 16) {
        qfn_kv::qsa_attend_kernel<8, IS_Q4><<<dim3(rows, qfn_kv::NKV, parts), 256, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            row_slot, positions, sel, sel_n, (float*)part_o, (float*)part_m, (float*)part_l, parts);
    } else {
        qfn_kv::qsa_attend_kernel<12, IS_Q4><<<dim3(rows, qfn_kv::NKV, parts), 384, 0, st>>>(
            (const __nv_bfloat16*)q, (const uint8_t*)kc, (const uint8_t*)vc, table, max_blocks,
            row_slot, positions, sel, sel_n, (float*)part_o, (float*)part_m, (float*)part_l, parts);
    }
    return (int)cudaGetLastError();
}

GB_EXPORT int gb_qfn_qsa_attend_i8(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                   const int* row_slot, const int* positions, const int* sel, const int* sel_n,
                                   void* part_o, void* part_m, void* part_l, int rows, int nq, int parts,
                                   void* stream) {
    return launch_qsa_attend<false>(q, kc, vc, table, max_blocks, row_slot, positions, sel, sel_n,
                                    part_o, part_m, part_l, rows, nq, parts, stream);
}

GB_EXPORT int gb_qfn_qsa_attend_q4(const void* q, const void* kc, const void* vc, const int* table, int max_blocks,
                                   const int* row_slot, const int* positions, const int* sel, const int* sel_n,
                                   void* part_o, void* part_m, void* part_l, int rows, int nq, int parts,
                                   void* stream) {
    return launch_qsa_attend<true>(q, kc, vc, table, max_blocks, row_slot, positions, sel, sel_n,
                                   part_o, part_m, part_l, rows, nq, parts, stream);
}
