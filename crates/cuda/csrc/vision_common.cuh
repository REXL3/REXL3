// Device helpers shared by the vision towers' CUDA sources, glm_vision.cu (GLM-5.3-Flash) and dsv4_vision.cu
// (DeepSeek-V4.1-Flash). Both files include this header, so a body they share exists once.
//
// Device functions only, never __global__ kernels: each .cu keeps its own kernel entry points under the names they
// always had, so the launchers and the kernel set do not move. A __global__ name in a new file would count as a new
// kernel for the onboarding rules (CONTRIBUTING §13); a shared device body does not.
//
// Same-named kernels of glm_vision.cu and dsv4_vision.cu, audited line by line (arithmetic, not spelling):
//   bias_add_f16_k  identical arithmetic (fp16 add, rounded once)   shared here as bias_add_f16
//   bias_add_f32_k  identical arithmetic                            shared here as bias_add_f32
//   bf16_to_f16_k   DIFFERENT overflow rule: glm keeps an out-of-range value as inf and counts the non-finite result;
//                   dsv4 writes 0 and counts it, and counts non-finite bf16 inputs too.  NOT shared (each file says so).
//   splice_k        DIFFERENT kernel: glm copies one fp32 feature row into the four mHC streams; dsv4 writes the fp16
//                   [START] ([IMAGE] * w [NEW_LINE]) * h [END] span.  NOT shared (each file says so).
// Do not unify a NOT-shared pair without a numerics decision: the two bf16_to_f16 rules are both observable.

#pragma once

#include <cuda_fp16.h>
#include <stddef.h>

namespace gb_vision_common {

// fp16 -> fp32, exact
__device__ __forceinline__ float h2f(const __half h) { return __half2float(h); }

// fp16 `a + b` as torch does it on half tensors: both operands are exact in fp32, one rounding to fp16
__device__ __forceinline__ __half hadd(const __half a, const __half b) {
    return __float2half_rn(__half2float(a) + __half2float(b));
}

// x [rows, n] fp16 += bias [n] (fp16 add); `total` = rows * n. Grid-stride over the whole grid.
__device__ __forceinline__ void bias_add_f16(__half* __restrict__ x, const __half* __restrict__ bias, int n, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
        x[i] = hadd(x[i], bias[i % (size_t)n]);
}

// fp32 [rows, n] += fp16 bias [n] (the patch embedding's `y += self.bias` on an fp32 tensor); grid-stride
__device__ __forceinline__ void bias_add_f32(float* __restrict__ x, const __half* __restrict__ bias, int n, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
        x[i] += h2f(bias[i % (size_t)n]);
}

}  // namespace gb_vision_common
