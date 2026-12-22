// Quantized paged KV helpers for Qwen4 / Flash-Next (the experimental `REXL3_QFN_KV=int8` and `REXL3_QFN_KV=q4`; the
// `--kv-dtype` flag names bf16 only for these families).
//
// Separate K and V page buffers per attention layer (`NKV = 2, D = 256, PAGE = 256`).
//   Int8 page (131,584 B/plane): int8[256][2][256] at offset 0, int8_exp[256][2] at offset 131,072.
//     Per-(token, kv_head) power-of-two exponent e in [-24, 8], val = q * 2^e, q in [-127, 127].
//   Q4 page   ( 81,920 B/plane): uint8[256][2][128] at offset 0 (low nibble even, high nibble odd,
//     u = q + 8 for q in [-7, 7]), float32[256][2][8] scales at offset 65,536 (8 groups of 32 elems).
//     val = (float(u) - 8.0f) * scale, scale = amax_group / 7.0f.
//
// Non-finite and out-of-range values (documented, not corrected): bf16 carries NaN and inf through visibly, these pages
// absorb them, so a NaN or a very large value reaches the attention output as a plausible-looking number instead of a
// NaN. Read this before trusting a divergence that shows up only under int8 or q4.
//   * NaN: the group/row maximum is `fmaxf(|x|, ...)`, which ignores a NaN operand, so a NaN below the maximum does not
//     raise `amax`; the element itself is quantised from NaN (`fmaxf(NaN, lo)` is `lo`, `fminf` keeps it) and stores full
//     negative scale: -127 for int8, u = 1 (q = -7) for q4. A NaN alone in a group leaves `amax` 0, so the group is all
//     zeros. Either way the row's NaN is not visible downstream.
//   * int8 inf: `exponent_i8(inf)` reads E = 128 and clamps to I8_EMAX = 8, so the row stays finite; a magnitude above
//     I8_EMAX's range (127 * 2^8 = 32,512) saturates to +-127 * 2^e rather than overflowing. The exponent is clamped
//     silently: there is no flag, counter or boot line for a clamped row.
//   * q4 inf: `scale = amax / 7` is inf and `inv = 7 / amax` is 0, so every code is 0 (u = 8) and the whole group
//     dequantises to `(8 - 8) * inf` = NaN. One infinite element poisons its 32-element group; the row's other groups are
//     finite. q4 has no exponent clamp to fall back on, which is why its out-of-range behaviour differs from int8's.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace qfn_kv {

constexpr int PAGE = 256;
constexpr int NKV = 2;
constexpr int D = 256;

// Int8 page constants
constexpr int I8_DATA_BYTES = PAGE * NKV * D;                  // 131,072
constexpr int I8_EXP_OFF = I8_DATA_BYTES;                      // 131,072
constexpr int I8_PAGE_BYTES = I8_DATA_BYTES + PAGE * NKV;      // 131,584
constexpr int I8_EMIN = -24;
constexpr int I8_EMAX = 8;
static_assert(I8_PAGE_BYTES == 131584 && (I8_PAGE_BYTES % 16) == 0, "int8 page 16-byte aligned");

// Q4 page constants
constexpr int Q4_G = 32;
constexpr int Q4_NG = D / Q4_G;                                // 8 groups per (token, kv_head)
constexpr int Q4_ROW_BYTES = D / 2;                            // 128 packed nibble bytes
constexpr int Q4_DATA_BYTES = PAGE * NKV * Q4_ROW_BYTES;       // 65,536
constexpr int Q4_SCALE_OFF = Q4_DATA_BYTES;                    // 65,536
constexpr int Q4_SCALE_BYTES = PAGE * NKV * Q4_NG * 4;         // 16,384
constexpr int Q4_PAGE_BYTES = Q4_DATA_BYTES + Q4_SCALE_BYTES;  // 81,920
static_assert(Q4_PAGE_BYTES == 81920 && (Q4_PAGE_BYTES % 16) == 0, "q4 page 16-byte aligned");

__device__ __forceinline__ float pow2_f32(int e) {
    return __int_as_float((127 + e) << 23);
}

__device__ __forceinline__ int exponent_i8(float amax) {
    if (!(amax > 0.0f)) return I8_EMIN;
    const uint32_t b = __float_as_uint(amax);
    const int E = (int)((b >> 23) & 0xffu) - 127;
    const int e = ((b & 0x7fffffu) <= 0x7e0000u) ? (E - 6) : (E - 5);
    return min(max(e, I8_EMIN), I8_EMAX);
}

__device__ __forceinline__ int8_t quant_i8(float x, int e) {
    const float q = fminf(fmaxf(rintf(x * pow2_f32(-e)), -127.0f), 127.0f);
    return (int8_t)(int)q;
}

__device__ __forceinline__ uint8_t quant_q4_nibble(float x, float inv_scale) {
    const float q = fminf(fmaxf(rintf(x * inv_scale), -7.0f), 7.0f);
    return (uint8_t)((int)q + 8);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Dequantise 8 contiguous elements (d0 = lane * 8 .. lane * 8 + 7) of one (blk, tok, kvh) row from an int8 page.
__device__ __forceinline__ void load8_i8(const uint8_t* __restrict__ cache, int blk, int tok, int kvh, int lane,
                                         float (&out)[8]) {
    const uint8_t* page = cache + (size_t)blk * I8_PAGE_BYTES;
    const int e = (int)(reinterpret_cast<const int8_t*>(page + I8_EXP_OFF)[tok * NKV + kvh]);
    const float s = pow2_f32(e);
    const int8_t* row = reinterpret_cast<const int8_t*>(page) + ((size_t)tok * NKV + kvh) * D + lane * 8;
    const uint2 raw = *reinterpret_cast<const uint2*>(row);
    const uint32_t w0 = raw.x, w1 = raw.y;
    out[0] = (float)(int8_t)(w0 & 0xffu) * s;
    out[1] = (float)(int8_t)((w0 >> 8) & 0xffu) * s;
    out[2] = (float)(int8_t)((w0 >> 16) & 0xffu) * s;
    out[3] = (float)(int8_t)((w0 >> 24) & 0xffu) * s;
    out[4] = (float)(int8_t)(w1 & 0xffu) * s;
    out[5] = (float)(int8_t)((w1 >> 8) & 0xffu) * s;
    out[6] = (float)(int8_t)((w1 >> 16) & 0xffu) * s;
    out[7] = (float)(int8_t)((w1 >> 24) & 0xffu) * s;
}

// Dequantise 8 contiguous elements (d0 = lane * 8 .. lane * 8 + 7) of one (blk, tok, kvh) row from a q4 page.
// All 8 elements lie inside one 32-element group g = lane >> 2.
__device__ __forceinline__ void load8_q4(const uint8_t* __restrict__ cache, int blk, int tok, int kvh, int lane,
                                         float (&out)[8]) {
    const uint8_t* page = cache + (size_t)blk * Q4_PAGE_BYTES;
    const int g = lane >> 2;
    const float s = reinterpret_cast<const float*>(page + Q4_SCALE_OFF)[(tok * NKV + kvh) * Q4_NG + g];
    const uint8_t* row = page + ((size_t)tok * NKV + kvh) * Q4_ROW_BYTES + lane * 4;
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(row);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (packed >> (8 * i)) & 0xffu;
        out[2 * i] = (float)((int)(b & 0x0fu) - 8) * s;
        out[2 * i + 1] = (float)((int)((b >> 4) & 0x0fu) - 8) * s;
    }
}

}  // namespace qfn_kv
