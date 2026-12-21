// Device-resident per-round parameters for the DSV4.1-Flash speculative round graphs.
//
// Unit A (the DFlash/MTP draft round) bakes no per-round host scalars into its graphs: every
// value that varies round-to-round — the anchor token, the advancing `start_pos`, the derived
// `reach` / `n_kv` and the keyed-walk sampling parameters — lives in one of these structs on the
// device, rewritten before each capture/replay by one async H2D copy from pinned staging. A tuned
// graph then replays the same kernel sequence for any round with the same (slot, seeded, walk)
// shape, reading the fresh values from this block.
//
// Layout must match `crate::dsv4_mtp_gpu::Dsv4MtpRoundParams` (Rust `#[repr(C)]`) exactly.
#pragma once
#include <stdint.h>

typedef struct {
    int anchor;        // the trunk token the draft block anchors at (ids[0])
    int start_pos;     // absolute position this round advances from
    int reach;         // min(window, start_pos + 1)
    int n_kv;          // reach + block_size
    int window;        // the per-stage KV ring width
    int block_size;    // draft width (5 on the shipped pack)
    int cand_k;        // keyed-walk candidate count
    int _pad;
    unsigned long long seed;     // keyed-walk SplitMix64 seed
    unsigned long long base_pos; // absolute position the walk's first draft predicts
    double temperature;
    double top_p;
    double min_p;
} Dsv4MtpRoundParams;

__device__ __forceinline__ int mtp_params_slot0(const Dsv4MtpRoundParams* p) {
    const int w = p->window > 0 ? p->window : 1;
    return p->start_pos % w;
}

// The trunk decode step's position block. Same idea as the round params above, for the *trunk*: the decode walk's
// kernels take `pos` by value, so a captured CUDA graph would bake one position in. Every position-taking kernel
// therefore also accepts a pointer to this 16-byte block and, when the pointer is non-null, reads the step's position
// from it instead of the scalar. The launchers that hand it over are the `*_step` entry points; the eager path uses
// the same ones, so a graphed and an eager step run the identical kernel body with the identical inputs.
//
// `rows` is here because the indexer's compressed-length and the compressed plane's group row are `(pos + rows) /
// ratio` and `pos / ratio`, i.e. functions of the pair, not of `pos` alone. `slot` is the sequence slot the compressor
// writes its carry-over state at. Every other position-derived scalar the decode walk hands a launcher (the window
// ring's `split`, the candidate counts, the pooling group counts) is closed by the (rows, pos % lcm(ratios)) key the
// graph cache uses, so it is baked and stays a scalar.
//
// Layout must match `crate::dsv4_attn::Dsv4StepPos` (Rust `#[repr(C)]`) exactly.
typedef struct {
    int pos;   // absolute position of the step's first row
    int rows;  // rows in the step (1 = serial decode, 2..6 = MTP verify)
    int slot;  // sequence slot (the compressor's carry-over state slot)
    int _pad;
} Dsv4StepPos;

/// The step's position: the block's when one was handed over, else the launcher's scalar.
__device__ __forceinline__ int dsv4_step_pos(const Dsv4StepPos* p, int fallback) {
    return p ? p->pos : fallback;
}

/// `(pos + rows) / ratio`, the compressed-plane length a step reaches; the block's when one was handed over.
__device__ __forceinline__ int dsv4_step_npos(const Dsv4StepPos* p, int fallback, int ratio) {
    return p ? (p->pos + p->rows) / (ratio > 0 ? ratio : 1) : fallback;
}

/// `pos - (pos % ratio)`, the compressor's group-aligned RoPE origin; the block's when one was handed over.
__device__ __forceinline__ int dsv4_step_pos_aligned(const Dsv4StepPos* p, int fallback, int ratio) {
    if (!p) {
        return fallback;
    }
    const int r = ratio > 0 ? ratio : 1;
    return p->pos - (p->pos % r);
}
