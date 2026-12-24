// gb-nvcc: --fmad=false
// Nemotron 3.5 Decision 8B bidirectional prefill attention: 32 query heads over 8 KV heads of 128, no KV cache, no
// causal mask.
//
// A decision read is one complete prefill. Query row r attends two contiguous key ranges:
//
//     0 .. shared      and      tail_start[r] .. tail_end[r]
//
// which is both attention layouts of the checkpoint without a dense rows x rows mask:
//   * state_sees_own_question (one question, fully bidirectional): shared = rows, every tail empty;
//   * state_sees_no_questions (packed): shared = the state's length; a state row's tail is empty, so the state reads the
//     state only; a question row's tail is its own question, so it reads the state and itself and never another
//     question. One exclusive end per row cannot express that: the second question's keys are not contiguous with the
//     state, and a row that read 0 .. tail_end would read the first question too.
//
// One block owns one (query row, query head); query head h reads KV head h / 4. The keys are visited in ascending
// order, the shared range first, four at a time: warp w scores key t + w (each lane sums its four products in dimension
// order, the lanes are added by the xor butterfly 16, 8, 4, 2, 1), thread 0 folds the four scores into the running
// (max, normaliser) of an online softmax in key order, and every thread then applies the same four updates to the
// output dimension it owns. The order of every operation is fixed by the key positions alone: there is no split over
// keys, no atomic, and nothing depends on the other rows of the launch. Inputs, accumulation and output are fp32.
//
// This is the correctness-first kernel: scalar products, one block per (row, head), O(keys) per block. It is not the
// throughput kernel. `gb_cuda::decision_attn::attention_host` is its host twin (the same operations in the same order;
// only `expf` differs between the two math libraries), which `crates/cuda/tests/decision_kernels.rs` compares it with on
// a device. A contributor GB10 run of that file passes; no maintainer gate has run, so the component stays ungated.
#include "common.cuh"
#include <math.h>

namespace {

typedef uint32_t u32;

constexpr int ERR_INVALID = 1;  // cudaErrorInvalidValue
constexpr int HEAD_DIM = 128;
constexpr int Q_HEADS = 32;
constexpr int KV_HEADS = 8;
constexpr int GROUP = Q_HEADS / KV_HEADS;
constexpr int THREADS = 128;
constexpr int TILE = 4;  // keys scored at once, one per warp

__global__ void __launch_bounds__(THREADS) decision_attn_k(const float* __restrict__ q,
                                                           const float* __restrict__ k,
                                                           const float* __restrict__ v,
                                                           const u32* __restrict__ tail_start,
                                                           const u32* __restrict__ tail_end,
                                                           float* __restrict__ out,
                                                           u32 shared) {
    const int row = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / GROUP;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const u32 t0 = tail_start[row];
    const u32 keys = shared + (tail_end[row] - t0);

    __shared__ float sq[HEAD_DIM];
    __shared__ float score[TILE];
    __shared__ float rescale[TILE];
    __shared__ float weight[TILE];
    __shared__ float state[2];  // running max, running normaliser

    const size_t qbase = ((size_t)row * Q_HEADS + qh) * HEAD_DIM;
    sq[tid] = q[qbase + tid];
    if (tid == 0) {
        state[0] = -INFINITY;
        state[1] = 0.0f;
    }
    __syncthreads();

    const float softmax_scale = 1.0f / sqrtf((float)HEAD_DIM);
    float acc = 0.0f;
    for (u32 base = 0; base < keys; base += TILE) {
        // key index in visiting order -> key row: the shared keys, then this row's own tail
        const u32 t = base + (u32)warp;
        if (t < keys) {
            const u32 key = t < shared ? t : t0 + (t - shared);
            const float* kr = k + ((size_t)key * KV_HEADS + kvh) * HEAD_DIM;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < HEAD_DIM / 32; ++c) {
                const int d = lane + c * 32;
                dot += sq[d] * kr[d];
            }
#pragma unroll
            for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
            if (lane == 0) score[warp] = dot * softmax_scale;
        }
        __syncthreads();

        if (tid == 0) {
            float m = state[0];
            float l = state[1];
#pragma unroll
            for (int j = 0; j < TILE; ++j) {
                if (base + (u32)j < keys) {
                    const float s = score[j];
                    const float nm = s > m ? s : m;
                    // exp(-inf - nm) is 0: the first key starts the sum
                    const float a = expf(m - nm);
                    const float p = expf(s - nm);
                    l = l * a + p;
                    m = nm;
                    rescale[j] = a;
                    weight[j] = p;
                }
            }
            state[0] = m;
            state[1] = l;
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < TILE; ++j) {
            const u32 tj = base + (u32)j;
            if (tj < keys) {
                const u32 key = tj < shared ? tj : t0 + (tj - shared);
                const float vv = v[((size_t)key * KV_HEADS + kvh) * HEAD_DIM + tid];
                acc = acc * rescale[j];
                acc = acc + weight[j] * vv;
            }
        }
        // the next tile's scores are written only after every thread has passed this point
        __syncthreads();
    }
    out[qbase + tid] = acc / state[1];
}

}  // namespace

// q fp32 [rows][32][128], k and v fp32 [rows][8][128], out fp32 [rows][32][128] (distinct from q, k and v);
// tail_start and tail_end u32 [rows] with shared <= tail_start[r] <= tail_end[r] <= rows; 1 <= shared <= rows.
GB_EXPORT int gb_decision_attn_q32kv8_h128(const void* q,
                                           const void* k,
                                           const void* v,
                                           const void* tail_start,
                                           const void* tail_end,
                                           void* out,
                                           int rows,
                                           int shared,
                                           void* stream) {
    if (!q || !k || !v || !tail_start || !tail_end || !out || rows < 1 || shared < 1 || shared > rows) return ERR_INVALID;
    if (out == q || out == k || out == v) return ERR_INVALID;
    const dim3 grid((unsigned)rows, Q_HEADS, 1);
    decision_attn_k<<<grid, THREADS, 0, gb_stream(stream)>>>(static_cast<const float*>(q),
                                                              static_cast<const float*>(k),
                                                              static_cast<const float*>(v),
                                                              static_cast<const u32*>(tail_start),
                                                              static_cast<const u32*>(tail_end),
                                                              static_cast<float*>(out),
                                                              (u32)shared);
    return GB_CHECK_LAUNCH();
}
