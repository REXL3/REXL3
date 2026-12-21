// The NemoChonk activation and its FP8 rounding, shared by every kernel that applies them (nmc_ffn.cu on stored values,
// moe_prefill.cu's up_act_kernel in the output stage of an expert's first linear). One definition, so the standalone and the
// fused forms give the same bits; every file that includes this is compiled with --fmad=false.
//
//   relu2c(x)  = max(c * tanh(x / c), 0)^2
//   FP8 block  = 32 consecutive values share one power-of-two scale: byte = the biased exponent of fl32(amax * fl32(1/448)),
//                plus one when its mantissa is not zero; a = e4m3(a * 2^(127 - byte)) * 2^(byte - 127)

#pragma once

#include "common.cuh"

namespace nmc {

__device__ __forceinline__ float relu2c(float x, float c, float inv_c) {
    const float r = fmaxf(c * tanhf(x * inv_c), 0.0f);
    return r * r;
}

// x clamped to +-448 and rounded to the E4M3 grid, ties to even.
__device__ __forceinline__ float e4m3(float x) {
    const float a = fminf(fabsf(x), 448.0f);
    const int e = max((int)(__float_as_uint(a) >> 23) - 127, -6);
    const float step = __uint_as_float((unsigned)(e - 3 + 127) << 23);
    return copysignf(rintf(a / step) * step, x);
}

// The scale of a block whose largest magnitude is amax: false for an all-zero block (its values become 0).
__device__ __forceinline__ bool fp8_scale(float amax, float& inv, float& scale) {
    const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
    const unsigned ex = (bits >> 23) & 0xffu, man = bits & 0x7fffffu;
    const unsigned byte = min(ex + ((man != 0u && (ex != 0u || man > 0x400000u)) ? 1u : 0u), 254u);
    inv = __uint_as_float((254u - byte) << 23);
    scale = __uint_as_float(byte << 23);
    return byte != 0u;
}

// The FP8 rounding of the NV values of a thread, where 32 / NV neighbouring lanes of a warp own one 32-value block
// (NV = 8: lanes 4g..4g+3; NV = 4: lanes 8g..8g+7). Every lane of the warp must call it.
template <int NV>
__device__ __forceinline__ void fp8_block(float (&y)[NV]) {
    static_assert(NV == 4 || NV == 8, "a thread holds 4 or 8 values of a 32-value block");
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NV; ++i) amax = fmaxf(amax, fabsf(y[i]));
#pragma unroll
    for (int off = 1; off < 32 / NV; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float inv, scale;
    const bool live = fp8_scale(amax, inv, scale);
#pragma unroll
    for (int i = 0; i < NV; ++i) y[i] = live ? e4m3(y[i] * inv) * scale : 0.0f;
}

}  // namespace nmc
