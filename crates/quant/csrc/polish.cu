// gb-nvcc: --fmad=false
// fp64 helpers of the output correction (crates/quant/src/polish.rs). C ABI, raw device pointers, asynchronous on the
// given stream, 0 or a cudaError_t on return. Element-wise only: every result is independent of the launch shape.

#include <cuda_runtime.h>

#define RQ_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr int PT_THREADS = 256;

inline unsigned blocks_for(long long n) {
    long long b = (n + PT_THREADS - 1) / PT_THREADS;
    return (unsigned)(b < 1 ? 1 : (b > 65535LL * 32 ? 65535LL * 32 : b));
}

// out[i][j] = src[i][j] + (i == j ? shift : 0), n x n
__global__ void shifted_kernel(double* out, const double* src, long long n, double shift) {
    const long long total = n * n;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / n, c = i - r * n;
        out[i] = r == c ? src[i] + shift : src[i];
    }
}

__global__ void to_f32_kernel(float* out, const double* x, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        out[i] = (float)x[i];
}

__global__ void add_to_f64_kernel(double* acc, const float* x, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        acc[i] += (double)x[i];
}

}  // namespace

RQ_EXPORT int rq_pt_shifted_f64(double* out, const double* src, long long n, double shift, void* stream) {
    if (n <= 0) return 0;
    shifted_kernel<<<blocks_for(n * n), PT_THREADS, 0, (cudaStream_t)stream>>>(out, src, n, shift);
    return (int)cudaGetLastError();
}

RQ_EXPORT int rq_pt_f64_to_f32(float* out, const double* x, long long n, void* stream) {
    if (n <= 0) return 0;
    to_f32_kernel<<<blocks_for(n), PT_THREADS, 0, (cudaStream_t)stream>>>(out, x, n);
    return (int)cudaGetLastError();
}

RQ_EXPORT int rq_pt_add_f32_to_f64(double* acc, const float* x, long long n, void* stream) {
    if (n <= 0) return 0;
    add_to_f64_kernel<<<blocks_for(n), PT_THREADS, 0, (cudaStream_t)stream>>>(acc, x, n);
    return (int)cudaGetLastError();
}
