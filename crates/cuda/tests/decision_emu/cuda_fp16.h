// Host stand-in for <cuda_fp16.h>: the binary16 store the decision kernels use.
#pragma once
#include <cstdint>
#include <cstring>

struct __half {
    uint16_t bits;
};

// float -> binary16, round to nearest even, overflow to infinity, NaN stays NaN (as the device's conversion).
inline __half __float2half_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return __half{(uint16_t)(sign | 0x7e00u)};   // NaN
    if (mag >= 0x47800000u) return __half{(uint16_t)(sign | 0x7c00u)};  // >= 65536 (and infinity)
    const int e = (int)(mag >> 23) - 127;
    uint32_t man = (mag & 0x7fffffu) | 0x800000u;  // 24 bits with the hidden one
    int shift;                                      // bits dropped from `man`
    uint32_t base;                                  // the result before the kept mantissa is added
    if (mag < 0x00800000u) return __half{sign};     // fp32 subnormals are far below half the smallest binary16
    if (e < -14) {
        // binary16 subnormal: value = man * 2^(e - 23), units of 2^-24
        shift = -e - 1;  // 13 + (-14 - e)
        if (shift > 24) return __half{sign};
        base = 0;
    } else {
        shift = 13;
        base = (uint32_t)(e + 15) << 10;
        man &= 0x7fffffu;
    }
    uint32_t kept = man >> shift;
    const uint32_t rest = man & ((1u << shift) - 1);
    const uint32_t half = 1u << (shift - 1);
    if (rest > half || (rest == half && (kept & 1u))) ++kept;
    // a carry out of the mantissa moves into the exponent, which is the right bit pattern (up to infinity)
    return __half{(uint16_t)(sign | (base + kept))};
}
