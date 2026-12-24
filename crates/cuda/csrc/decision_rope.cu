// gb-nvcc: --fmad=false
// Nemotron 3.5 Decision 8B: YaRN rotate-half RoPE on Q and K, and Ministral 3's Llama-4 query gain.
//
// The host builds the tables (`gb_model::families::nemotron_decision::yarn`): `cost[p][j]` and `sint[p][j]`, j < 64, the
// angle of pair j at position p with YaRN's attention factor already in them, and one gain per row,
// `1 + beta * ln(1 + floor(position / original_max_position_embeddings))`, which is 1 below the original context. The
// kernel is the standard rotate-half pairing (j, j + 64), NOT adjacent pairs:
//
//     out[j]      = x[j] * cos - x[j + 64] * sin
//     out[j + 64] = x[j + 64] * cos + x[j] * sin
//
// Q is multiplied by its row's gain after the rotation; K is not. `positions` is the read's own position of every row:
// 0, 1, 2, ... in the accurate layout; in the packed layout every question's rows restart right after the state, as in
// that question's own prompt.
//
// fp32 in place, --fmad=false (each product and each sum rounds once), no reduction: `gb_cuda::decision_rope::rope_host`
// is bit-exact. A contributor GB10 run of `crates/cuda/tests/decision_kernels.rs` passes; no maintainer gate has run.
#include "common.cuh"

namespace {

constexpr int ERR_INVALID = 1;  // cudaErrorInvalidValue
constexpr int HEAD_DIM = 128;
constexpr int HALF = 64;
constexpr int Q_HEADS = 32;
constexpr int KV_HEADS = 8;

// Grid (rows, 40): y < 32 is query head y, the rest KV head y - 32. Thread j owns the pair (j, j + 64) of its head.
__global__ void __launch_bounds__(HALF) decision_rope_k(float* __restrict__ q,
                                                        float* __restrict__ k,
                                                        const int* __restrict__ positions,
                                                        const float* __restrict__ gains,
                                                        const float* __restrict__ cost,
                                                        const float* __restrict__ sint) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x;
    const bool is_q = h < Q_HEADS;
    float* x = is_q ? q + ((size_t)row * Q_HEADS + h) * HEAD_DIM : k + ((size_t)row * KV_HEADS + (h - Q_HEADS)) * HEAD_DIM;
    const size_t angle = (size_t)positions[row] * HALF + j;
    const float c = cost[angle];
    const float s = sint[angle];
    const float a = x[j];
    const float b = x[j + HALF];
    float o0 = a * c - b * s;
    float o1 = b * c + a * s;
    if (is_q) {
        const float g = gains[row];
        o0 = o0 * g;
        o1 = o1 * g;
    }
    x[j] = o0;
    x[j + HALF] = o1;
}

}  // namespace

// q fp32 [rows][32][128] and k fp32 [rows][8][128], rotated in place; positions i32 [rows], each below the tables' row
// count (the caller checks); gains fp32 [rows]; cost and sint fp32 [table rows][64].
GB_EXPORT int gb_decision_rope_yarn_h128(void* q,
                                         void* k,
                                         const void* positions,
                                         const void* gains,
                                         const void* cost,
                                         const void* sint,
                                         int rows,
                                         void* stream) {
    if (!q || !k || !positions || !gains || !cost || !sint || rows < 1 || q == k) return ERR_INVALID;
    const dim3 grid((unsigned)rows, Q_HEADS + KV_HEADS, 1);
    decision_rope_k<<<grid, HALF, 0, gb_stream(stream)>>>(static_cast<float*>(q),
                                                          static_cast<float*>(k),
                                                          static_cast<const int*>(positions),
                                                          static_cast<const float*>(gains),
                                                          static_cast<const float*>(cost),
                                                          static_cast<const float*>(sint));
    return GB_CHECK_LAUNCH();
}
