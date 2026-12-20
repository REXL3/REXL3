// A host stand-in for <cuda_runtime.h>: enough of the CUDA execution model to RUN this directory's kernel sources on a
// CPU, one block at a time, with one host thread per CUDA thread.
//
// It exists to execute `csrc/decision_*.cu` on a machine without nvcc or a GPU (see README.md here): the kernels' own
// source text is compiled as C++ against this header, `__syncthreads()` is a barrier over the block's threads,
// `__shared__` storage is shared by them, and a warp shuffle exchanges values between the 32 lanes of a warp. It is not a
// CUDA implementation: no device memory, no streams, one block at a time, and only what those kernels use.
#pragma once
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

struct uint3 {
    unsigned x = 0, y = 0, z = 0;
};
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
typedef void* cudaStream_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

namespace gb_emu {

// `count` threads meet here: none goes on before all have arrived. Written with a mutex and a condition variable, not
// C++20's std::barrier, so that the kernel sources are compiled as C++17, the standard nvcc builds them with.
class Barrier {
  public:
    explicit Barrier(unsigned count) : count_(count) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned long round = round_;
        if (++arrived_ == count_) {
            arrived_ = 0;
            ++round_;
            released_.notify_all();
            return;
        }
        released_.wait(lock, [&] { return round_ != round; });
    }

  private:
    std::mutex mutex_;
    std::condition_variable released_;
    const unsigned count_;
    unsigned arrived_ = 0;
    unsigned long round_ = 0;
};

struct Warp {
    float lanes[32];
    Barrier wrote{32};
    Barrier read{32};
};

struct Block {
    explicit Block(unsigned threads) : all(threads), warps((threads + 31) / 32) {}
    Barrier all;
    std::vector<Warp> warps;
};

inline thread_local Block* block = nullptr;

}  // namespace gb_emu

inline thread_local uint3 threadIdx;
inline thread_local uint3 blockIdx;
inline thread_local dim3 blockDim;
inline thread_local dim3 gridDim;

// Every thread of the block reaches the barrier before any goes on.
inline void __syncthreads() { gb_emu::block->all.arrive_and_wait(); }

// All 32 lanes of the calling warp exchange: each publishes its value, then reads lane ^ mask.
inline float __shfl_xor_sync(unsigned, float v, int mask) {
    gb_emu::Warp& w = gb_emu::block->warps[threadIdx.x >> 5];
    const unsigned lane = threadIdx.x & 31;
    w.lanes[lane] = v;
    w.wrote.arrive_and_wait();
    const float r = w.lanes[lane ^ (unsigned)mask];
    w.read.arrive_and_wait();
    return r;
}

inline uint32_t __float_as_uint(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float __uint_as_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

namespace gb_emu {

// kernel<<<grid, threads, shared_bytes, stream>>>(args...): run every block, each with `threads` host threads.
template <class F>
void launch(dim3 grid, unsigned threads, size_t, cudaStream_t, F&& body) {
    for (unsigned bz = 0; bz < grid.z; ++bz) {
        for (unsigned by = 0; by < grid.y; ++by) {
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                Block ctx(threads);
                std::vector<std::thread> pool;
                pool.reserve(threads);
                for (unsigned t = 0; t < threads; ++t) {
                    pool.emplace_back([&, t] {
                        block = &ctx;
                        threadIdx.x = t;
                        blockIdx.x = bx;
                        blockIdx.y = by;
                        blockIdx.z = bz;
                        blockDim = dim3(threads);
                        gridDim = grid;
                        body();
                    });
                }
                for (auto& th : pool) th.join();
            }
        }
    }
}

}  // namespace gb_emu
