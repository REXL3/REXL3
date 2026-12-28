// NemoChonk DSA (sparse attention + lightning indexer): geometry, the FP8 cache rules and the helpers every nck_* kernel shares.
// Included by nck_index.cu and nck_attn.cu. Host mirror: crates/cuda/src/nck_dsa.rs (`reference`), bit for bit.
//
// Pages. Every cache is paged by 256 tokens through one block table ([slot][max_blocks] i32, a physical page id per 256 positions).
//   KV page       256 rows of 528 bytes: [K e4m3 0..127 | K e4m3 128..255 | V e4m3 0..127 | V e4m3 128..255 | f32 sK0 sK1 sV0 sV1]
//                 (a cache kept in BF16: 256 rows of 1,024 bytes, [K bf16 0..255 | V bf16 0..255])
//   indexer page  [256][128] e4m3 keys, then [256] f32 scales (33,792 bytes), so key loads stay 16-byte aligned
//
// FP8 scale rule (KV rows per 128 values, indexer keys per token, indexer queries per head):
//   s = fl32(amax / 448) (a true division), rounded UP to a power of two by bits: (bits(s) + 0x7FFFFF) & 0x7F800000;
//   s == 0 writes zeros; else code = e4m3(clamp(x * (1 / s), +-448)), round to nearest even (the hardware cvt.satfinite).
//   The amax floors are 0 for this checkpoint (params.json has no fp8_*_amax_floor / fp8_kv_cache_scale_floor key).
//
// Every file that includes this is compiled with --fmad=false: the fma written below are the only fused operations.

#pragma once
#include "common.cuh"
#include <cuda_fp8.h>

// Query heads (one KV head) are a template parameter: 16 (NemoChonk Nano; one of two ranks of Flash) or 32 (Flash). So are the
// indexer heads: 4 (Nano) or 8 (Flash).
#define NCK_PAGE 256                                  // tokens per page
#define NCK_HD 256                                    // attention head dim (q, k, v)
#define NCK_KV_ROW 528                                // bytes per KV row
#define NCK_KV_PAGE_BYTES (NCK_PAGE * NCK_KV_ROW)     // 135,168
#define NCK_KV_ROW_BF16 1024                          // bytes per KV row of a cache kept in BF16: K 256, V 256, no scales
#define NCK_ID 128                                    // indexer head dim
#define NCK_IK_PAGE_BYTES (NCK_PAGE * (NCK_ID + 4))   // 33,792
#define NCK_TOPK 2048                                 // selected keys per sparse row
#define NCK_MAX_ROWS 128                              // rows per call

// A row at absolute position `pos` sees the pos + 1 keys 0..pos (itself included). With at most 2048 of them it attends to all,
// in position order, and the indexer is not run; otherwise it attends to the indexer's top 2048. Decided by the row's OWN position.
__host__ __device__ __forceinline__ bool nck_row_sparse(int pos) { return pos + 1 > NCK_TOPK; }

__device__ __forceinline__ float nck_pow2_scale(float amax) {
    const float s = __fdiv_rn(amax, 448.0f);
    return __uint_as_float((__float_as_uint(s) + 0x7FFFFFu) & 0x7F800000u);
}
__device__ __forceinline__ float nck_inv_scale(float s) { return s == 0.0f ? 0.0f : __fdiv_rn(1.0f, s); }

__device__ __forceinline__ uint32_t nck_e4m3(float x, float inv) {
    const float c = fminf(fmaxf(__fmul_rn(x, inv), -448.0f), 448.0f);
    return (uint32_t)__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
}

// Four e4m3 codes (byte 0 = element 0) to floats, exactly.
__device__ __forceinline__ void nck_fp8x4(uint32_t w, float (&f)[4]) {
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

// ---- the indexer score, in the reference kernel's form (DeepGEMM SM120 MQA logits: four chained FP8 mma.sync m16n8k32 k-steps
// from 0 over dims 0..31, 32..63, 64..95, 96..127). The kernels run that instruction sequence themselves, so the head dots are
// the reference's bits by construction. The instruction's rule, measured on a GB10 (0 mismatches of 3,072,000 outputs) and
// mirrored on the host in integers (`reference::mma_step`, held to the instruction by `mma_step_matches_the_instruction`):
//   E = the largest of each nonzero product's exponent sum e_q + e_k (the leading bit of 1.m x 1.m; a subnormal e4m3 counts as
//   exponent 1) and the accumulator's exponent; every product and the accumulator truncated toward zero to a multiple of
//   2^(E - 25); the exact sum rounded to fp32 toward zero.
// Then p01 = fma(relu(d_0), w'_0, relu(d_1) * w'_1), p23 likewise; S = (p01 * ks) + (p23 * ks), round to nearest; with eight
// heads p45 * ks and p67 * ks are added after them, left to right.

// One FP8 mma.sync m16n8k32 (e4m3 x e4m3, f32 accumulate in place): the reference's instruction, the only place the score kernels
// issue it. It needs sm_89 or later; the launchers refuse a build below that (nck_have_fp8_mma), and the device code traps rather
// than return zero dots should one run anyway. The rule above is measured on sm_121; on any other architecture
// `mma_step_matches_the_instruction` is the check.
__device__ __forceinline__ void nck_mma_e4m3(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                             uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// The build is single-architecture (crates/cuda/build.rs), so __CUDA_ARCH_LIST__ is one number in the host pass too.
inline bool nck_have_fp8_mma() {
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 890
    return true;
#else
    return false;
#endif
}

// S from the head dots, the folded head weights and the key scale.
template <int IH>
__device__ __forceinline__ float nck_score(const float (&d)[IH], const float (&w)[IH], float ks) {
    static_assert(IH % 2 == 0, "heads are taken in pairs");
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < IH; h += 2) {
        const float r0 = d[h] > 0.0f ? d[h] : 0.0f, r1 = d[h + 1] > 0.0f ? d[h + 1] : 0.0f;
        const float p = __fmul_rn(__fmaf_rn(r0, w[h], __fmul_rn(r1, w[h + 1])), ks);
        s = h ? __fadd_rn(s, p) : p;
    }
    return s;
}

// 2^x for x <= 0, from correctly rounded fp32 operations only (so the host computes the same bits):
//   n = rint(x) (ties to even), f = x - n (exact, |f| <= 1/2), p = Horner over ln2^k / k!, k = 7..0, with fma;
//   result p * 2^n (two steps below 2^-126). x < -150 (and -inf) gives 0.
__device__ __forceinline__ float nck_exp2(float x) {
    if (!(x >= -150.0f)) return 0.0f;
    const float n = rintf(x);
    const float f = __fsub_rn(x, n);
    float p = __uint_as_float(0x377fe5feu);
    p = __fmaf_rn(p, f, __uint_as_float(0x39218489u));
    p = __fmaf_rn(p, f, __uint_as_float(0x3aaec3ffu));
    p = __fmaf_rn(p, f, __uint_as_float(0x3c1d955bu));
    p = __fmaf_rn(p, f, __uint_as_float(0x3d635847u));
    p = __fmaf_rn(p, f, __uint_as_float(0x3e75fdf0u));
    p = __fmaf_rn(p, f, __uint_as_float(0x3f317218u));
    p = __fmaf_rn(p, f, 1.0f);
    const int ni = (int)n;
    if (ni >= -126) return __fmul_rn(p, __int_as_float((ni + 127) << 23));
    return __fmul_rn(__fmul_rn(p, __int_as_float((ni + 127 + 64) << 23)), __int_as_float((127 - 64) << 23));
}

// IEEE order key of an fp32 score: larger key = larger score; -0 and +0 share one key.
__device__ __forceinline__ uint32_t nck_order_key(float s) {
    uint32_t u = __float_as_uint(__fadd_rn(s, 0.0f));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
