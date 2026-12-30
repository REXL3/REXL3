// gb-nvcc: --expt-relaxed-constexpr --fmad=false
// The routed-expert MoE block: grouping, gather, and the weighted scatter-add. DeepSeek-V4.1-Flash, top-6 over 384 routed
// experts, hidden 5120, expert width 2304, fp16 activations.
//
// ---------------------------------------------------------------------------------------------------------------
// WHAT THIS REPLACES
//
// The routed experts used to run as a host-driven loop: the picks came down, the host scanned 384 experts per row,
// gathered each expert's rows with a `cudaMemcpy`-shaped gather, ran three GEMMs, downloaded the result and
// accumulated in f32 on the CPU. That is a sync and a round trip per expert per layer. Here every step that touches
// a row is a kernel on the device; the only host-visible number is the 385-entry `offsets` array (one 1,540-byte
// copy per layer, section 4).
//
// ---------------------------------------------------------------------------------------------------------------
// THE THREE KERNELS
//
//   group    picks [slots] i32, wts [slots] f16  ->  counts [E], offsets [E+1], perm [slots], pinv [slots], wpack [slots]
//            slots = rows * topk. `perm[p]` is the slot at packed position `p` and `pinv[s]` its inverse, so the
//            packed order is by ascending expert id and, inside an expert, by ascending slot. Decode: one block, the
//            histogram is a shared-memory array of E ints (E = 384 here, 1,536 B). Prefill: the same order produced by
//            per-chunk histograms, one prefix block and a chunk-parallel scatter (section 3b), so the sort is not
//            serialised on one CTA for a whole 16K prompt.
//   gather   x [rows, H] f16, perm  ->  xp [slots, H] f16,  xp[p] = x[perm[p] / topk]
//            (a slot is `r * topk + k`, so its row is `perm[p] / topk` — no division table, one shift.)
//   scatter  shared [rows, H] f16, yp [slots, H] f16, pinv, wpack  ->  out [rows, H] f32 and [rows, H] f16
//            out[r][d] = shared[r][d] + sum_k wpack[pinv[r*topk + k]] * yp[pinv[r*topk + k]][d]
//
// The per-expert GEMMs between `gather` and `scatter` are launched from the host, one segment
// `[offsets[e], offsets[e+1])` at a time, because each expert carries its own trellis width and codebook (the pack is
// mixed-K: w1/w3 of one expert can differ from each other and from w2). Their count and width are the only thing the
// host loop needs, and both come from the single `offsets` copy.
//
// ---------------------------------------------------------------------------------------------------------------
// NUMERICS
//
// Activations are fp16 (the EXL3 gemv's native operand), the accumulation is fp32, and the scatter adds the fp16
// product with an explicit `fmaf`. `--fmad=false` keeps the swiglu's `a * b` and the silu's division as two
// roundings, so the host mirror in `src/dsv4_moe.rs` (`moe_scatter_host`) is exact and the test can compare bits.
// `out[r][d]` is read once and written once by the same thread: the in-place f16 output is not a hazard.
#include <cstdlib>
#include <cuda_fp8.h>
#include <type_traits>

#include "common.cuh"
#include "exl3_linear_decode.cuh"
#include "exl3_mma.cuh"
#include "pdl.cuh"

namespace {

typedef uint16_t u16;
typedef uint32_t u32;

constexpr int ERR_INVALID = 1;  // cudaErrorInvalidValue
constexpr int MAX_EXPERTS = 1024;
// The DSV4 fast MoE chain is launched with PDL's programmatic-stream-serialization attribute when
// this family is selected: `kDsv4` for this chain alone, or the `kMoe` bit that `REXL3_GLM_PDL=7`
// already sets, so one mask overlaps the whole decode. `pdl_wait` / `pdl_trigger` in the kernels
// below are no-ops under a launch without the attribute, so PDL off is exactly the previous order.
inline bool pdl_dsv4() { return gbp_pdl::on(gbp_pdl::kDsv4) || gbp_pdl::on(gbp_pdl::kMoe); }

// counts/offsets/perm/pinv/wpack from the router's picks. blockDim.x covers `slots` in one pass for every shape this
// pack runs (8 x 6 = 48 decode, 128 x 6 = 768 prefill); the grid is one block, so the shared histogram needs no
// atomics beyond the block's own.
__global__ void group_k(const int* picks, const u16* wts, int* counts, int* offsets, int* perm, int* pinv, u16* wpack,
                        int slots, int n_exp) {
    extern __shared__ int sh[];
    const int t = threadIdx.x, nt = blockDim.x;
    for (int e = t; e < n_exp; e += nt) sh[e] = 0;
    __syncthreads();
    for (int i = t; i < slots; i += nt) {
        const int e = picks[i];
        if (e >= 0 && e < n_exp) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    __shared__ int sh_total_packed;
    if (t < 32) {
        int acc = 0;
        for (int base = 0; base < n_exp; base += 32) {
            const int e = base + t;
            const int c = (e < n_exp) ? sh[e] : 0;
            int scan_c = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan_c, d);
                if (t >= d) scan_c += n;
            }
            const int off = acc + scan_c - c;
            if (e < n_exp) {
                counts[e] = c;
                offsets[e] = off;
                sh[e] = off;
            }
            acc += __shfl_sync(0xffffffffu, scan_c, 31);
        }
        if (t == 0) {
            offsets[n_exp] = acc;
            sh_total_packed = acc;
        }
    }
    __syncthreads();
    const int total_packed = sh_total_packed;
    for (int p = total_packed + t; p < slots; p += nt) {
        perm[p] = -1;
        wpack[p] = 0;
    }
    if (t == 0) {
        for (int i = 0; i < slots; ++i) {
            const int e = picks[i];
            if (e < 0 || e >= n_exp) {
                pinv[i] = -1;
                continue;
            }
            const int p = sh[e]++;
            perm[p] = i;
            pinv[i] = p;
            wpack[p] = wts[i];
        }
    }
}

// xp[p][:] = x[perm[p] / topk][:], one block per packed slot, 8 halves a thread.
constexpr int GVT = 128;  // threads a block
__global__ void gather_k(const __half* __restrict__ x, const int* __restrict__ perm, __half* __restrict__ xp, int topk,
                         int h) {
    const int p = blockIdx.x;
    const int s = perm[p];
    if (s < 0) return;
    const int row = s / topk;
    const __half* src = x + (size_t)row * h;
    __half* dst = xp + (size_t)p * h;
    const int n8 = h / 8;
    for (int i = blockIdx.y * GVT + threadIdx.x; i < n8; i += GVT * gridDim.y) {
        *(uint4*)(dst + (size_t)i * 8) = *(const uint4*)(src + (size_t)i * 8);
    }
}

// out[r][d] = shared[r][d] + sum_k w[pinv[r*topk+k]] * yp[pinv[r*topk+k]][d], fp32 accumulate, both outputs written.
__global__ void scatter_k(const __half* __restrict__ shared, const __half* __restrict__ yp,
                          const int* __restrict__ pinv, const __half* __restrict__ wpack, float* __restrict__ out_f32,
                          __half* __restrict__ out_f16, int topk, int h) {
    gbp_pdl::pdl_wait();     // the expert outputs, pinv and wpack are the predecessors' outputs
    gbp_pdl::pdl_trigger();
    const int r = blockIdx.x;
    const int* pv = pinv + (size_t)r * topk;
    if (topk == 6 && (h & 3) == 0) {
        int p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3], p4 = pv[4], p5 = pv[5];
        float w0 = (p0 >= 0) ? __half2float(wpack[p0]) : 0.0f;
        float w1 = (p1 >= 0) ? __half2float(wpack[p1]) : 0.0f;
        float w2 = (p2 >= 0) ? __half2float(wpack[p2]) : 0.0f;
        float w3 = (p3 >= 0) ? __half2float(wpack[p3]) : 0.0f;
        float w4 = (p4 >= 0) ? __half2float(wpack[p4]) : 0.0f;
        float w5 = (p5 >= 0) ? __half2float(wpack[p5]) : 0.0f;
        for (int d0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4; d0 < h; d0 += gridDim.y * blockDim.x * 4) {
            const uint2 us = *reinterpret_cast<const uint2*>(shared + (size_t)r * h + d0);
            const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&us.x));
            const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&us.y));
            float acc[4] = {sa.x, sa.y, sb.x, sb.y};
            const int ps[6] = {p0, p1, p2, p3, p4, p5};
            const float ws[6] = {w0, w1, w2, w3, w4, w5};
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (ps[k] < 0) continue;
                const uint2 uy = __ldg(reinterpret_cast<const uint2*>(yp + (size_t)ps[k] * h + d0));
                const float2 ya = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                const float2 yb = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                acc[0] = fmaf(ws[k], ya.x, acc[0]);
                acc[1] = fmaf(ws[k], ya.y, acc[1]);
                acc[2] = fmaf(ws[k], yb.x, acc[2]);
                acc[3] = fmaf(ws[k], yb.y, acc[3]);
            }
            *reinterpret_cast<float4*>(out_f32 + (size_t)r * h + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            const __half2 ha = __floats2half2_rn(acc[0], acc[1]);
            const __half2 hb = __floats2half2_rn(acc[2], acc[3]);
            *reinterpret_cast<uint2*>(out_f16 + (size_t)r * h + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
        }
        return;
    }
    for (int d = blockIdx.y * blockDim.x + threadIdx.x; d < h; d += gridDim.y * blockDim.x) {
        float acc = __half2float(shared[(size_t)r * h + d]);
        for (int k = 0; k < topk; ++k) {
            const int p = pv[k];
            if (p < 0) continue;
            acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
        }
        out_f32[(size_t)r * h + d] = acc;
        out_f16[(size_t)r * h + d] = __float2half(acc);
    }
}

static inline bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

}  // namespace

// counts [E] i32, offsets [E+1] i32, perm [slots] i32, pinv [slots] i32, wpack [slots] f16 from picks [slots] i32 and
// wts [slots] f16. One block of min(1024, max(32, slots rounded up)) threads.
GB_EXPORT int gb_dsv4_moe_group(const int* picks, const u16* wts, int* counts, int* offsets, int* perm, int* pinv,
                                u16* wpack, int slots, int n_exp, void* stream) {
    if (slots < 0 || n_exp <= 0 || n_exp > MAX_EXPERTS) return ERR_INVALID;
    if (!al16(picks) || !al16(wts) || !al16(counts) || !al16(offsets) || !al16(perm) || !al16(pinv) || !al16(wpack))
        return ERR_INVALID;
    if (slots == 0) return 0;
    int threads = 32;
    while (threads < slots && threads < 1024) threads <<= 1;
    const size_t shbytes = (size_t)n_exp * sizeof(int);
    group_k<<<1, threads, shbytes, gb_stream(stream)>>>(picks, wts, counts, offsets, perm, pinv, wpack, slots, n_exp);
    return GB_CHECK_LAUNCH();
}

// xp [slots, h] f16 = x [rows, h] gathered by `perm` (slot -> packed position). grid (slots, g).
GB_EXPORT int gb_dsv4_moe_gather(const void* x, const int* perm, void* xp, int slots, int topk, int h, void* stream) {
    if (slots < 0 || topk <= 0 || h <= 0 || (h % 8) != 0) return ERR_INVALID;
    if (!al16(x) || !al16(perm) || !al16(xp)) return ERR_INVALID;
    if (slots == 0) return 0;
    const int n8 = h / 8;
    int g = (n8 + GVT - 1) / GVT;
    if (g > 8) g = 8;
    gather_k<<<dim3((unsigned)slots, (unsigned)g), GVT, 0, gb_stream(stream)>>>((const __half*)x, perm, (__half*)xp, topk,
                                                                              h);
    return GB_CHECK_LAUNCH();
}

// out [rows, h] f32 and f16 = shared [rows, h] f16 + sum_k w[pinv[r*topk+k]] yp[pinv[r*topk+k]][:] f16.
GB_EXPORT int gb_dsv4_moe_scatter(const void* shared, const void* yp, const int* pinv, const void* wpack, void* out_f32,
                                  void* out_f16, int rows, int topk, int h, void* stream) {
    if (rows < 0 || topk <= 0 || h <= 0) return ERR_INVALID;
    if (!al16(shared) || !al16(yp) || !al16(pinv) || !al16(wpack) || !al16(out_f32) || !al16(out_f16)) return ERR_INVALID;
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(pdl_dsv4(), scatter_k, dim3((unsigned)rows), dim3(256), 0, gb_stream(stream),
                        (const __half*)shared, (const __half*)yp, pinv,
                        (const __half*)wpack, (float*)out_f32, (__half*)out_f16, topk, h);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------------------------------------------
// Fast resident grouped EXL3 MoE pipeline (zero host sync, 6 launches per layer for all active experts)
// ---------------------------------------------------------------------------------------------------------------

using namespace gbx;

// The K2 widths the grouped kernels have a template for: the pack writes 1.0, 1.5, 2.0, 2.5, 3.0, 3.5 and 4.0 bpw
// (`K2` = 2, 3, 4, 5, 6, 7, 8) for routed experts, half-integer widths included, and always the Mul1 codebook. A
// descriptor outside the set is one the host should never have built, so every dispatch below fails closed rather
// than decoding at a stride the trellis does not have.
template <int K2>
__host__ __device__ constexpr bool valid_k2() {
    return K2 >= 2 && K2 <= 8;
}

struct Dsv4ExpertDesc {
    uint64_t w1_trellis;
    uint64_t w1_suh;
    uint64_t w1_svh;
    int32_t  w1_k2;
    int32_t  w3_k2;
    uint64_t w3_trellis;
    uint64_t w3_suh;
    uint64_t w3_svh;
    int32_t  w2_k2;
    int32_t  pad;
    uint64_t w2_trellis;
    uint64_t w2_suh;
    uint64_t w2_svh;
};

namespace {

__device__ __forceinline__ void load4h(const __half* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void load4h_smem(const __half* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void store4h(__half* p, const float (&v)[4]) {
    __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

// Whether this width has the pre-shuffled "step" load (a warp's 8 j-tiles read as 32-lane rows, one or more registers a
// lane). The power-of-two widths, 6 bits, and the half-integer 1.5 / 2.5 / 3.5 bpw widths (K2 = 3, 5, 7) do: for those
// three a lane's two words of tile j are pulled out of the step's 8 * TW words by two shuffles, exactly as
// `ldg_lane_words<3>` reads them inline (index j * TW + word, wrapping inside the tile), so the words a lane decodes are
// the same words bit for bit. Only 7 bits takes the per-tile `ldg_lane_words` path.
template <int K2>
__host__ __device__ constexpr bool fast_step_shuffled() {
    return K2 == 2 || K2 == 4 || K2 == 6 || K2 == 8 || K2 == 3 || K2 == 5 || K2 == 7;
}

// The routed experts' trellis is a cold stream (one read per token), so `__ldcs` (L2::evict_first) may look right — but on
// GB10's sm_121 it measured *slower*: -2.6% on w13 (which reads 53 MB a launch) but +13.7% on w2 (13 MB), so it is off by
// default and kept as a knob. A measured default, not an assumed one.
#ifndef GB_TRELLIS_STREAM
#define GB_TRELLIS_STREAM 0
#endif
constexpr bool kTrellisStream = GB_TRELLIS_STREAM != 0;

__device__ __forceinline__ uint32_t trellis_ld(const uint32_t* p) {
    return kTrellisStream ? __ldcs(p) : __ldg(p);
}

template <int K2>
__host__ __device__ constexpr int fast_step_regs() {
    return fast_step_shuffled<K2>() ? tile_words<K2>() / 4 : 8 * lane_words<K2>();
}

template <int K2>
__device__ __forceinline__ void fast_load_step(const uint32_t* step, int lane, uint32_t (&raw)[fast_step_regs<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    if constexpr (fast_step_shuffled<K2>()) {
#pragma unroll
        for (int c = 0; c < fast_step_regs<K2>(); ++c) raw[c] = trellis_ld(step + c * 32 + lane);
    } else {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < LW; ++q) raw[j * LW + q] = trellis_ld(step + j * TW + (word + q) % TW);
    }
}

// One j of a half-integer step (K2 = 3, 5, 7): the lane's words of tile j out of the step's 8 * TW words, two shuffles
// a word. `word` is `lane_start<K2>`'s first word for this lane (loop invariant), so the requested word is
// j * TW + (word + q) % TW — the same words `ldg_lane_words<K2>` loads inline. TW < 32, so a tile starts in one of the
// step's 32-lane rows (compile time from j) and spans at most the next one: the source lane is the runtime index.
template <int K2, int J, int SR, int LW>
__device__ __forceinline__ void step_lane_words_fast(const uint32_t (&raw)[SR], int word, uint32_t (&w)[LW]) {
    constexpr int TW = tile_words<K2>();
    constexpr int W0 = (J * TW) / 32;                 // the step row tile j starts in
#pragma unroll
    for (int q = 0; q < LW; ++q) {
        const int idx = J * TW + (word + q) % TW;
        const uint32_t a = __shfl_sync(0xffffffffu, raw[W0], idx & 31);
        if constexpr (W0 + 1 < SR) {
            const uint32_t b = __shfl_sync(0xffffffffu, raw[W0 + 1], idx & 31);
            w[q] = (idx < (W0 + 1) * 32) ? a : b;
        } else {
            w[q] = a;
        }
    }
}

template <int K2>
__device__ __forceinline__ void fast_step_lane_words(const uint32_t (&raw)[fast_step_regs<K2>()], int j, int lane, int word,
                                                     bool prev, uint32_t (&w)[lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), SR = fast_step_regs<K2>();
    if constexpr (K2 == 2 || K2 == 4 || K2 == 8) {
        constexpr int LPW = 8 / K2;
        const uint32_t r = raw[j * TW / 32];
        const int base = (j * TW) % 32;
        const uint32_t own = __shfl_sync(0xffffffffu, r, base + lane / LPW);
        const uint32_t before = __shfl_sync(0xffffffffu, r, base + (lane / LPW + TW - 1) % TW);
        w[0] = prev ? before : own;
        w[1] = prev ? own : 0u;
    } else if constexpr (K2 == 3 || K2 == 5 || K2 == 7) {
        (void)prev;
        switch (j) {
            case 0: step_lane_words_fast<K2, 0, SR, LW>(raw, word, w); break;
            case 1: step_lane_words_fast<K2, 1, SR, LW>(raw, word, w); break;
            case 2: step_lane_words_fast<K2, 2, SR, LW>(raw, word, w); break;
            case 3: step_lane_words_fast<K2, 3, SR, LW>(raw, word, w); break;
            case 4: step_lane_words_fast<K2, 4, SR, LW>(raw, word, w); break;
            case 5: step_lane_words_fast<K2, 5, SR, LW>(raw, word, w); break;
            case 6: step_lane_words_fast<K2, 6, SR, LW>(raw, word, w); break;
            default: step_lane_words_fast<K2, 7, SR, LW>(raw, word, w); break;
        }
    } else if constexpr (K2 == 6) {
        int offset;
        lane_start<6>(lane, word, offset);
        const int idx0 = j * 24 + word;
        const int idx1 = j * 24 + (word + 1 == 24 ? 0 : word + 1);
        switch (j) {
            case 0:
                w[0] = __shfl_sync(0xffffffffu, raw[0], idx0 & 31);
                w[1] = __shfl_sync(0xffffffffu, raw[0], idx1 & 31);
                break;
            case 1: {
                const uint32_t a0 = __shfl_sync(0xffffffffu, raw[0], idx0 & 31);
                const uint32_t b0 = __shfl_sync(0xffffffffu, raw[1], idx0 & 31);
                w[0] = (idx0 < 32) ? a0 : b0;
                const uint32_t a1 = __shfl_sync(0xffffffffu, raw[0], idx1 & 31);
                const uint32_t b1 = __shfl_sync(0xffffffffu, raw[1], idx1 & 31);
                w[1] = (idx1 < 32) ? a1 : b1;
                break;
            }
            case 2: {
                const uint32_t a0 = __shfl_sync(0xffffffffu, raw[1], idx0 & 31);
                const uint32_t b0 = __shfl_sync(0xffffffffu, raw[2], idx0 & 31);
                w[0] = (idx0 < 64) ? a0 : b0;
                const uint32_t a1 = __shfl_sync(0xffffffffu, raw[1], idx1 & 31);
                const uint32_t b1 = __shfl_sync(0xffffffffu, raw[2], idx1 & 31);
                w[1] = (idx1 < 64) ? a1 : b1;
                break;
            }
            case 3:
                w[0] = __shfl_sync(0xffffffffu, raw[2], idx0 & 31);
                w[1] = __shfl_sync(0xffffffffu, raw[2], idx1 & 31);
                break;
            case 4:
                w[0] = __shfl_sync(0xffffffffu, raw[3], idx0 & 31);
                w[1] = __shfl_sync(0xffffffffu, raw[3], idx1 & 31);
                break;
            case 5: {
                const uint32_t a0 = __shfl_sync(0xffffffffu, raw[3], idx0 & 31);
                const uint32_t b0 = __shfl_sync(0xffffffffu, raw[4], idx0 & 31);
                w[0] = (idx0 < 128) ? a0 : b0;
                const uint32_t a1 = __shfl_sync(0xffffffffu, raw[3], idx1 & 31);
                const uint32_t b1 = __shfl_sync(0xffffffffu, raw[4], idx1 & 31);
                w[1] = (idx1 < 128) ? a1 : b1;
                break;
            }
            case 6: {
                const uint32_t a0 = __shfl_sync(0xffffffffu, raw[4], idx0 & 31);
                const uint32_t b0 = __shfl_sync(0xffffffffu, raw[5], idx0 & 31);
                w[0] = (idx0 < 160) ? a0 : b0;
                const uint32_t a1 = __shfl_sync(0xffffffffu, raw[4], idx1 & 31);
                const uint32_t b1 = __shfl_sync(0xffffffffu, raw[5], idx1 & 31);
                w[1] = (idx1 < 160) ? a1 : b1;
                break;
            }
            default:
                w[0] = __shfl_sync(0xffffffffu, raw[5], idx0 & 31);
                w[1] = __shfl_sync(0xffffffffu, raw[5], idx1 & 31);
                break;
        }
    } else {
#pragma unroll
        for (int q = 0; q < LW; ++q) w[q] = raw[j * LW + q];
    }
}

struct GbOwnMask {
    uint64_t w[6];
    int use_mask;
};

static inline GbOwnMask make_own_mask(const uint64_t* p) {
    GbOwnMask m = {{0, 0, 0, 0, 0, 0}, 0};
    if (p != nullptr) {
        for (int i = 0; i < 6; ++i) m.w[i] = p[i];
        m.use_mask = 1;
    }
    return m;
}

__device__ __forceinline__ bool expert_owned(int e, int e_lo, int e_hi, int e_stride) {
    return (e_stride <= 1) ? (e >= e_lo && e < e_hi) : (e >= 0 && e < e_hi && (e % e_stride) == e_lo);
}

__device__ __forceinline__ bool expert_owned_m(int e, int e_lo, int e_hi, int e_stride, GbOwnMask m) {
    if (m.use_mask) {
        return (e >= 0 && e < 384) && (((m.w[e >> 6] >> (e & 63)) & 1ull) != 0);
    }
    return expert_owned(e, e_lo, e_hi, e_stride);
}

__global__ void group_fast_k(const int* __restrict__ picks, const u16* __restrict__ wts,
                             int* __restrict__ counts, int* __restrict__ offsets,
                             int* __restrict__ perm, int* __restrict__ pinv, u16* __restrict__ wpack,
                             int* __restrict__ active_e, int* __restrict__ n_active, int* __restrict__ slot_e,
                             int slots, int n_exp, int step_r, int e_lo = 0, int e_hi = -1, int e_stride = 1,
                             GbOwnMask own_mask = {{0, 0, 0, 0, 0, 0}, 0}) {
    gbp_pdl::pdl_wait();     // picks is the router's output
    gbp_pdl::pdl_trigger();
    extern __shared__ int sh[];
    const int t = threadIdx.x, nt = blockDim.x;
    if (e_hi < 0) e_hi = n_exp;
    for (int e = t; e < n_exp; e += nt) sh[e] = 0;
    __syncthreads();
    for (int i = t; i < slots; i += nt) {
        const int e = picks[i];
        if (e >= 0 && e < n_exp) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    __shared__ int sh_total_packed;
    if (step_r < 32) {
        if (t < 32) {
            int acc = 0, na = 0;
            for (int base = 0; base < n_exp; base += 32) {
                const int e = base + t;
                const int c = (e < n_exp) ? sh[e] : 0;
                int scan_c = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, scan_c, d);
                    if (t >= d) scan_c += n;
                }
                const int off = acc + scan_c - c;
                if (e < n_exp) {
                    counts[e] = c;
                    offsets[e] = off;
                    sh[e] = off;
                }
                acc += __shfl_sync(0xffffffffu, scan_c, 31);
                const bool owned = (e < n_exp) && expert_owned_m(e, e_lo, e_hi, e_stride, own_mask);
                const uint32_t act_mask = __ballot_sync(0xffffffffu, c > 0 && owned);
                if (act_mask) {
                    if (__all_sync(0xffffffffu, !owned || c <= step_r)) {
                        if (c > 0 && owned) {
                            active_e[na + __popc(act_mask & ((1u << t) - 1u))] = e;
                        }
                        na += __popc(act_mask);
                    } else {
                        int nt_e = 0;
                        if (owned) {
                            for (int m0 = 0; m0 < c; m0 += step_r) ++nt_e;
                        }
                        int scan_t = nt_e;
#pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const int n = __shfl_up_sync(0xffffffffu, scan_t, d);
                            if (t >= d) scan_t += n;
                        }
                        int pos = na + scan_t - nt_e;
                        if (owned) {
                            for (int m0 = 0; m0 < c; m0 += step_r) {
                                active_e[pos++] = e | (m0 << 12);
                            }
                        }
                        na += __shfl_sync(0xffffffffu, scan_t, 31);
                    }
                }
            }
            if (t == 0) {
                offsets[n_exp] = acc;
                n_active[0] = na;
                sh_total_packed = acc;
            }
        }
    } else if (t == 0) {
        int acc = 0, na = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = sh[e];
            counts[e] = c;
            offsets[e] = acc;
            sh[e] = acc;
            acc += c;
        }
        offsets[n_exp] = acc;
        sh_total_packed = acc;
        for (int target_mt = (step_r >> 4); target_mt >= 1; --target_mt) {
            const int lo_r = (target_mt == 1) ? 9 : ((target_mt - 1) * 16 + 1);
            const int hi_r = target_mt * 16;
            for (int e = 0; e < n_exp; ++e) {
                if (!expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) continue;
                const int c = counts[e];
                if (c <= 8) continue;
                for (int m0 = 0; m0 < c; m0 += step_r) {
                    const int rem = min(c - m0, step_r);
                    if (rem >= lo_r && rem <= hi_r) {
                        active_e[na++] = e | (m0 << 12);
                    }
                }
            }
        }
        for (int e = 0; e < n_exp; ++e) {
            if (!expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) continue;
            const int c = counts[e];
            for (int m0 = 0; m0 < c; m0 += step_r) {
                const int rem = min(c - m0, step_r);
                if (rem >= 1 && rem <= 8) {
                    active_e[na++] = e | (m0 << 12);
                }
            }
        }
        n_active[0] = na;
    }
    __syncthreads();
    const int total_packed = sh_total_packed;
    for (int p = total_packed + t; p < slots; p += nt) {
        perm[p] = -1;
        wpack[p] = 0;
        slot_e[p] = -1;
    }
    if (t == 0) {
        for (int i = 0; i < slots; ++i) {
            const int e = picks[i];
            if (e < 0 || e >= n_exp) {
                pinv[i] = -1;
                continue;
            }
            const int p = sh[e]++;
            perm[p] = i;
            pinv[i] = p;
            wpack[p] = wts[i];
            slot_e[p] = e;
        }
    }
}

// ------------------------------------------------------------------------------------------------ 3b. multi-CTA grouping
//
// Prefill grouping: bit for bit the output of the single-block path (same per-expert ascending-slot order, the same
// counts/offsets/perm/pinv/wpack/slot_e/active_e/n_active), but off ONE block. A stable counting sort split into
// per-chunk histograms (parallel), one small block that turns them into `offsets`, the per-chunk start of every
// expert and `active_e`, and a parallel scatter. Only the assignment of work to threads changes, never an order.
// Decode (step_r < 32) and small slot counts keep group_fast_k untouched.
constexpr int GROUP_MAX_CHUNKS = 128;  // scratch rows: 128 x MAX_EXPERTS x 4 B = 512 KiB, module-wide
constexpr int GROUP_CHUNK = 256;       // slots per scatter block
constexpr int GROUP_MIN_SLOTS = 1024;  // below this the single block is already the cheaper shape

__device__ int g_group_chunk[GROUP_MAX_CHUNKS * MAX_EXPERTS];

// One block per chunk: histogram of picks[c0, c1) over the experts, written as a full n_exp row of the scratch.
__global__ void __launch_bounds__(1024) group_chunk_hist_k(const int* __restrict__ picks, int* __restrict__ scratch,
                                                          int slots, int n_exp, int chunk) {
    gbp_pdl::pdl_wait();  // picks is the router's output
    extern __shared__ int sh[];
    const int t = threadIdx.x, nt = blockDim.x;
    const int c0 = blockIdx.x * chunk;
    const int c1 = min(slots, c0 + chunk);
    for (int e = t; e < n_exp; e += nt) sh[e] = 0;
    __syncthreads();
    for (int i = c0 + t; i < c1; i += nt) {
        const int e = picks[i];
        if (e >= 0 && e < n_exp) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    int* dst = scratch + (size_t)blockIdx.x * n_exp;
    for (int e = t; e < n_exp; e += nt) dst[e] = sh[e];
    gbp_pdl::pdl_trigger();
}

// One block: counts/offsets from the per-chunk histograms (leaving each scratch row as the exclusive chunk prefix,
// i.e. the first packed position of that expert in that chunk), then the same `active_e` tile list the single block
// builds. The band decomposition of that list is parallel here, but it is the same tiling predicate in the same order:
// band b = 0..NB-2 is the target_mt = NB-1-b band of the serial loop, band NB-1 is its trailing rem 1..8 pass.
__global__ void __launch_bounds__(1024) group_prefix_k(int* __restrict__ scratch, int* __restrict__ counts,
                                                      int* __restrict__ offsets, int* __restrict__ active_e,
                                                      int* __restrict__ n_active, int n_exp, int step_r, int e_lo,
                                                      int e_hi, int e_stride, int nchunks, GbOwnMask own_mask) {
    extern __shared__ int sh[];
    int* cnt = sh;               // n_exp: per-expert counts
    int* band = sh + n_exp;      // NB * n_exp: per-band entry counts
    int* tot = band + (size_t)((step_r >> 4) + 1) * n_exp;  // n_exp: entries per expert, then the exclusive
                                                            // prefix over experts
    const int t = threadIdx.x, nt = blockDim.x, lane = t & 31;
    const int NB = (step_r >> 4) + 1;
    for (int e = t; e < n_exp; e += nt) {
        int acc = 0;
        for (int b = 0; b < nchunks; ++b) {
            int* p = scratch + (size_t)b * n_exp + e;
            const int c = *p;
            *p = acc;  // exclusive prefix over the chunks, ascending: this chunk's first position for expert e
            acc += c;
        }
        cnt[e] = acc;
    }
    __syncthreads();
    if (t < 32) {  // offsets: the same integers as the sequential scan in group_fast_k
        int acc = 0;
        for (int base = 0; base < n_exp; base += 32) {
            const int e = base + t;
            const int c = (e < n_exp) ? cnt[e] : 0;
            int scan_c = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan_c, d);
                if (t >= d) scan_c += n;
            }
            if (e < n_exp) {
                counts[e] = c;
                offsets[e] = acc + scan_c - c;
            }
            acc += __shfl_sync(0xffffffffu, scan_c, 31);
        }
        if (t == 0) offsets[n_exp] = acc;
    }
    __syncthreads();
    for (int e = t; e < n_exp; e += nt) {  // entries per band: exactly the predicate of the serial enumeration
        const int c = cnt[e];
        const bool owned = expert_owned_m(e, e_lo, e_hi, e_stride, own_mask);
        int n_e = 0;
        for (int b = 0; b < NB; ++b) {
            int n = 0;
            const int tm = NB - 1 - b;
            const int lo_r = (b == NB - 1) ? 1 : ((tm == 1) ? 9 : ((tm - 1) * 16 + 1));
            const int hi_r = (b == NB - 1) ? 8 : (tm * 16);
            if (owned && !(b != NB - 1 && c <= 8)) {
                for (int m0 = 0; m0 < c; m0 += step_r) {
                    const int rem = min(c - m0, step_r);
                    if (rem >= lo_r && rem <= hi_r) ++n;
                }
            }
            band[(size_t)b * n_exp + e] = n;
            n_e += n;
        }
        tot[e] = n_e;
    }
    __syncthreads();
    // One exclusive scan over the experts, not one per band. An expert's row blocks then sit next to each other in
    // `active_e`, so the block a chunk whose counts run past `step_r` has to split off is taken by a CTA that runs at
    // the same time as its sibling and reads the same trellis out of L2 instead of streaming it from DRAM a second
    // time. Same entries, same count, expert-major order.
    if (t < 32) {
        int acc = 0;
        for (int base = 0; base < n_exp; base += 32) {
            const int e = base + lane;
            const int c = (e < n_exp) ? tot[e] : 0;
            int scan_c = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, scan_c, d);
                if (lane >= d) scan_c += n;
            }
            if (e < n_exp) tot[e] = acc + scan_c - c;
            acc += __shfl_sync(0xffffffffu, scan_c, 31);
        }
        if (lane == 0) n_active[0] = acc;
    }
    __syncthreads();
    for (int e = t; e < n_exp; e += nt) {
        if (!expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) continue;
        const int c = cnt[e];
        int pos = tot[e];
        for (int b = 0; b < NB; ++b) {
            const int tm = NB - 1 - b;
            const int lo_r = (b == NB - 1) ? 1 : ((tm == 1) ? 9 : ((tm - 1) * 16 + 1));
            const int hi_r = (b == NB - 1) ? 8 : (tm * 16);
            if (b != NB - 1 && c <= 8) continue;
            for (int m0 = 0; m0 < c; m0 += step_r) {
                const int rem = min(c - m0, step_r);
                if (rem >= lo_r && rem <= hi_r) active_e[pos++] = e | (m0 << 12);
            }
        }
    }
}

// One block per chunk: the stable scatter. Expert e's slots of this chunk go to
// offsets[e] + (how many of e's slots sit in the earlier chunks), in ascending slot order.
__global__ void __launch_bounds__(1024) group_place_k(const int* __restrict__ picks, const u16* __restrict__ wts,
                                                       const int* __restrict__ scratch,
                                                       const int* __restrict__ offsets, int* __restrict__ perm,
                                                       int* __restrict__ pinv, u16* __restrict__ wpack,
                                                       int* __restrict__ slot_e, int slots, int n_exp, int chunk,
                                                       int nchunks) {
    extern __shared__ int sh[];
    int* cur = sh;                 // n_exp: this chunk's first packed position per expert
    int* sp = sh + n_exp;          // chunk: staged picks
    u16* sw = (u16*)(sp + chunk);  // chunk: staged weights
    const int t = threadIdx.x, nt = blockDim.x, b = blockIdx.x;
    const int c0 = b * chunk;
    const int c1 = min(slots, c0 + chunk);
    const int n = c1 - c0;
    const int* base = scratch + (size_t)b * n_exp;
    for (int e = t; e < n_exp; e += nt) cur[e] = offsets[e] + base[e];
    for (int j = t; j < n; j += nt) {
        sp[j] = picks[c0 + j];
        sw[j] = wts[c0 + j];
    }
    const int total = offsets[n_exp];
    for (int p = total + b * nt + t; p < slots; p += nchunks * nt) {
        perm[p] = -1;
        wpack[p] = 0;
        slot_e[p] = -1;
    }
    __syncthreads();
    for (int e = t; e < n_exp; e += nt) {
        int p = cur[e];
        for (int j = 0; j < n; ++j) {
            if (sp[j] == e) {
                perm[p] = c0 + j;
                pinv[c0 + j] = p;
                wpack[p] = sw[j];
                slot_e[p] = e;
                ++p;
            }
        }
    }
    for (int j = t; j < n; j += nt) {
        const int e = sp[j];
        if (e < 0 || e >= n_exp) pinv[c0 + j] = -1;
    }
}

// Launcher: the single block for decode, the three-step parallel shape for prefill.
static void group_fast_launch(const int* picks, const u16* wts, int* counts, int* offsets, int* perm, int* pinv,
                              u16* wpack, int* active_e, int* n_active, int* slot_e, int slots, int n_exp,
                              int step_r, int e_lo, int e_hi, int e_stride, GbOwnMask own_mask, cudaStream_t st) {
    int threads = 32;
    while (threads < slots && threads < 1024) threads <<= 1;
    if (e_hi < 0) e_hi = n_exp;  // group_fast_k's default, resolved once for both paths
    const int NB = (step_r >> 4) + 1;
    int nchunks = (slots + GROUP_CHUNK - 1) / GROUP_CHUNK;
    if (nchunks > GROUP_MAX_CHUNKS) nchunks = GROUP_MAX_CHUNKS;
    int chunk = (slots + nchunks - 1) / nchunks;
    chunk = (chunk + 31) & ~31;
    nchunks = (slots + chunk - 1) / chunk;
    const size_t sh1 = (size_t)n_exp * sizeof(int);
    const size_t sh2 = (size_t)(2 + NB) * n_exp * sizeof(int);
    const size_t sh3 = (size_t)(n_exp + chunk) * sizeof(int) + (size_t)chunk * sizeof(u16);
    const bool par = step_r >= 32 && slots >= GROUP_MIN_SLOTS && n_exp <= MAX_EXPERTS && NB <= 12 && nchunks > 1 &&
                     nchunks <= GROUP_MAX_CHUNKS && sh2 <= 48u * 1024u;
    if (par) {
        gbp_pdl::launch_pdl(pdl_dsv4(), group_chunk_hist_k, dim3((unsigned)nchunks), dim3(threads), sh1, st, picks,
                            g_group_chunk, slots, n_exp, chunk);
        group_prefix_k<<<1, dim3(threads), sh2, st>>>(g_group_chunk, counts, offsets, active_e, n_active, n_exp, step_r,
                                                     e_lo, e_hi, e_stride, nchunks, own_mask);
        group_place_k<<<dim3((unsigned)nchunks), dim3(threads), sh3, st>>>(picks, wts, g_group_chunk, offsets, perm,
                                                                            pinv, wpack, slot_e, slots, n_exp, chunk,
                                                                            nchunks);
        return;
    }
    const size_t shbytes = (size_t)n_exp * sizeof(int);
    gbp_pdl::launch_pdl(pdl_dsv4(), group_fast_k, dim3(1), dim3(threads), shbytes, st, picks, wts, counts, offsets,
                        perm, pinv, wpack, active_e, n_active, slot_e, slots, n_exp, step_r, e_lo, e_hi, e_stride, own_mask);
}

__global__ void __launch_bounds__(128) gather_rot_in_w13_k(const __half* __restrict__ hidden_in,
                                                           const int* __restrict__ perm,
                                                           const int* __restrict__ slot_e,
                                                           const Dsv4ExpertDesc* __restrict__ desc,
                                                           __half* __restrict__ xh_w13,
                                                           int slots,
                                                           int topk,
                                                           int H,
                                                           int e_lo = 0,
                                                           int e_hi = 0x7fffffff,
                                                           int e_stride = 1,
                                                           GbOwnMask own_mask = {{0, 0, 0, 0, 0, 0}, 0}) {
    gbp_pdl::pdl_wait();     // perm, slot_e and the descriptors are the predecessors' outputs
    gbp_pdl::pdl_trigger();
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= H) return;
    const int s = perm[p];
    const int e = slot_e[p];
    if (s < 0 || !expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) return;
    const int row = s / topk;
    const int k = blk * 128 + 4 * lane;
    const Dsv4ExpertDesc d = desc[e];
    float vx[4], v1[4], v3[4], s1[4], s3[4];
    load4h(hidden_in + (size_t)row * H + k, vx);
    load4h(reinterpret_cast<const __half*>(d.w1_suh) + k, s1);
    load4h(reinterpret_cast<const __half*>(d.w3_suh) + k, s3);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v1[j] = vx[j] * s1[j];
        v3[j] = vx[j] * s3[j];
    }
    fwht128(v1, lane);
    fwht128(v3, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v1[j] *= HAD_SCALE;
        v3[j] *= HAD_SCALE;
    }
    store4h(xh_w13 + (size_t)p * H + k, v1);
    store4h(xh_w13 + ((size_t)slots + p) * H + k, v3);
}

template <int K2, int CB, int WK, int OUT_MODE, int MAX_R = 8>
__device__ __forceinline__ void gemv_packed_cta(const __half* __restrict__ X,
                                                const uint32_t* __restrict__ T,
                                                float* __restrict__ red,
                                                float* __restrict__ Z_base,
                                                __half* __restrict__ Y_base,
                                                const __half* __restrict__ svh_nb,
                                                const __half* __restrict__ suh2_nb,
                                                const __half* __restrict__ G_base,
                                                float limit,
                                                int cnt,
                                                int K,
                                                int N,
                                                int nb,
                                                int split,
                                                int SK) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    static_assert(valid_k2<K2>(), "the grouped gemv has no template for this K2 width");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tiles = T + (size_t)nb * 8 * TW;
    bool prev = false;
    int lane_word = 0;
    if constexpr (fast_step_shuffled<K2>()) {
        int offset;
        lane_start<K2>(lane, lane_word, offset);
        if constexpr (K2 == 2 || K2 == 4 || K2 == 8) prev = lane_word != lane / (8 / K2);
    }

    if constexpr (MAX_R <= 8) {
        const int ra = (g < cnt) ? g : 0;
        const __half* x0 = X + (size_t)ra * K;

        float acc[8][2][2];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[i][h][0] = 0.f;
                acc[i][h][1] = 0.f;
            }

        const uint32_t* tile = tiles + (size_t)kt0 * stride_k;
        constexpr bool DOUBLE_BUF = fast_step_shuffled<K2>();
        constexpr int SR = DOUBLE_BUF ? fast_step_regs<K2>() : 1;
        uint32_t cur[SR], nxt[SR];
        if constexpr (DOUBLE_BUF) fast_load_step<K2>(tile, lane, cur);
#pragma unroll 1
        for (int i = 0; i < per_warp; ++i) {
            const int kt = kt0 + i;
            const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
            const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
            if constexpr (DOUBLE_BUF) {
                if (i + 1 < per_warp) fast_load_step<K2>(tile + (size_t)(i + 1) * stride_k, lane, nxt);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t w[LW];
                if constexpr (DOUBLE_BUF) {
                    fast_step_lane_words<K2>(cur, j, lane, lane_word, prev, w);
                } else {
                    ldg_lane_words<K2>(tile + (size_t)i * stride_k + j * TW, lane, w);
                }
                uint32_t b0[2], b1[2];
                decode_lane<K2, CB>(w, lane, b0, b1);
                {
                    float d2 = 0.f, d3 = 0.f;
                    const uint32_t z = 0u;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                 "{%0,%1,%2,%3};\n"
                                 : "+f"(acc[j][0][0]), "+f"(acc[j][0][1]), "+f"(d2), "+f"(d3)
                                 : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0[0]), "r"(b0[1]));
                }
                {
                    float d2 = 0.f, d3 = 0.f;
                    const uint32_t z = 0u;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                 "{%0,%1,%2,%3};\n"
                                 : "+f"(acc[j][1][0]), "+f"(acc[j][1][1]), "+f"(d2), "+f"(d3)
                                 : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b1[0]), "r"(b1[1]));
                }
            }
            if constexpr (DOUBLE_BUF) {
#pragma unroll
                for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
            }
        }

        const int rn = min(cnt, MAX_R);
        if (g < rn) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(red + (warp * MAX_R + g) * 128 + col) =
                        make_float2(acc[i][h][0], acc[i][h][1]);
                }
        }
        __syncthreads();
        if constexpr (OUT_MODE == 0) {
            for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                const int r = idx >> 5, c = 4 * (idx & 31);
                float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * MAX_R + r) * 128 + c);
                    s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                }
                *reinterpret_cast<float4*>(Z_base + (size_t)r * N + c) = s;
            }
        } else if constexpr (OUT_MODE == 1 || OUT_MODE == 3) {
            const int c = 4 * lane;
            const int out_stride = (OUT_MODE == 3) ? 128 : N;
            float sv[4];
            load4h(svh_nb + c, sv);
            for (int r = warp; r < rn; r += WK) {
                float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * MAX_R + r) * 128 + c);
                    s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                }
                float v[4] = {s.x, s.y, s.z, s.w};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                store4h(Y_base + (size_t)r * out_stride + c, v);
            }
        } else {
            const int c = 4 * lane;
            float sv[4], sd4[4];
            load4h(svh_nb + c, sv);
            load4h(suh2_nb + c, sd4);
            for (int r = warp; r < rn; r += WK) {
                float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * MAX_R + r) * 128 + c);
                    s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                }
                float uv[4] = {s.x, s.y, s.z, s.w};
                fwht128(uv, lane);
                float gv[4], v[4];
                load4h_smem(G_base + (size_t)r * 128 + c, gv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float g_val = gv[j];
                    float u_val = __half2float(__float2half(uv[j] * HAD_SCALE * sv[j]));
                    if (limit > 0.f) {
                        u_val = fminf(fmaxf(u_val, -limit), limit);
                        g_val = fminf(g_val, limit);
                    }
                    const float act_val = __half2float(__float2half((g_val / (1.0f + expf(-g_val))) * u_val));
                    v[j] = act_val * sd4[j];
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                store4h(Y_base + (size_t)r * N + c, v);
            }
        }
    } else {
        for (int m0 = 0; m0 < cnt; m0 += 8) {
            const int ra = (m0 + g < cnt) ? (m0 + g) : m0;
            const __half* x0 = X + (size_t)ra * K;

            float acc[8][2][2];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    acc[i][h][0] = 0.f;
                    acc[i][h][1] = 0.f;
                }

            const uint32_t* tile = tiles + (size_t)kt0 * stride_k;
            constexpr bool DOUBLE_BUF = fast_step_shuffled<K2>();
            constexpr int SR = DOUBLE_BUF ? fast_step_regs<K2>() : 1;
            uint32_t cur[SR], nxt[SR];
            if constexpr (DOUBLE_BUF) fast_load_step<K2>(tile, lane, cur);
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i) {
                const int kt = kt0 + i;
                const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
                const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
                if constexpr (DOUBLE_BUF) {
                    if (i + 1 < per_warp) fast_load_step<K2>(tile + (size_t)(i + 1) * stride_k, lane, nxt);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t w[LW];
                    if constexpr (DOUBLE_BUF) {
                        fast_step_lane_words<K2>(cur, j, lane, lane_word, prev, w);
                    } else {
                        ldg_lane_words<K2>(tile + (size_t)i * stride_k + j * TW, lane, w);
                    }
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB>(w, lane, b0, b1);
                    {
                        float d2 = 0.f, d3 = 0.f;
                        const uint32_t z = 0u;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                     "{%0,%1,%2,%3};\n"
                                     : "+f"(acc[j][0][0]), "+f"(acc[j][0][1]), "+f"(d2), "+f"(d3)
                                     : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0[0]), "r"(b0[1]));
                    }
                    {
                        float d2 = 0.f, d3 = 0.f;
                        const uint32_t z = 0u;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                     "{%0,%1,%2,%3};\n"
                                     : "+f"(acc[j][1][0]), "+f"(acc[j][1][1]), "+f"(d2), "+f"(d3)
                                     : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b1[0]), "r"(b1[1]));
                    }
                }
                if constexpr (DOUBLE_BUF) {
#pragma unroll
                    for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                }
            }

            const int rn = min(cnt - m0, 8);
            if (m0 > 0) __syncthreads();
            if (g < rn) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * 8 + g) * 128 + col) =
                            make_float2(acc[i][h][0], acc[i][h][1]);
                    }
            }
            __syncthreads();
            if constexpr (OUT_MODE == 0) {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * 8 + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    *reinterpret_cast<float4*>(Z_base + (size_t)(m0 + r) * N + c) = s;
                }
            } else if constexpr (OUT_MODE == 1 || OUT_MODE == 3) {
                const int c = 4 * lane;
                const int out_stride = (OUT_MODE == 3) ? 128 : N;
                float sv[4];
                load4h(svh_nb + c, sv);
                for (int r = warp; r < rn; r += WK) {
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * 8 + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    float v[4] = {s.x, s.y, s.z, s.w};
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
                    store4h(Y_base + (size_t)(m0 + r) * out_stride + c, v);
                }
            } else {
                const int c = 4 * lane;
                float sv[4], sd4[4];
                load4h(svh_nb + c, sv);
                load4h(suh2_nb + c, sd4);
                for (int r = warp; r < rn; r += WK) {
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * 8 + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    float uv[4] = {s.x, s.y, s.z, s.w};
                    fwht128(uv, lane);
                    float gv[4], v[4];
                    load4h_smem(G_base + (size_t)(m0 + r) * 128 + c, gv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float g_val = gv[j];
                        float u_val = __half2float(__float2half(uv[j] * HAD_SCALE * sv[j]));
                        if (limit > 0.f) {
                            u_val = fminf(fmaxf(u_val, -limit), limit);
                            g_val = fminf(g_val, limit);
                        }
                        const float act_val = __half2float(__float2half((g_val / (1.0f + expf(-g_val))) * u_val));
                        v[j] = act_val * sd4[j];
                    }
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
                    store4h(Y_base + (size_t)(m0 + r) * N + c, v);
                }
            }
        }
    }
}

// Five 128-thread blocks an SM: the decode gemv asks for it and ptxas fits both kernels in 102 registers with no spill
// (four left them at 110 and 126), which is what turns the 432-CTA w13 launch into two full GB10 waves.
template <int MAX_R, bool FUSE_W13 = false>
__global__ void __launch_bounds__(128, 5) grouped_gemv_w13_k(const __half* __restrict__ xh_w13,
                                                          const Dsv4ExpertDesc* __restrict__ desc,
                                                          const int* __restrict__ active_e,
                                                          const int* __restrict__ n_active,
                                                          const int* __restrict__ offsets,
                                                          const int* __restrict__ counts,
                                                          float* __restrict__ z_w13,
                                                          __half* __restrict__ xh_w2,
                                                          float limit,
                                                          int slots,
                                                          int H,
                                                          int I,
                                                          int SK) {
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int RED_R = (MAX_R <= 8) ? MAX_R : 8;
    __shared__ __align__(16) float red[4 * RED_R * 128];
    __shared__ __align__(16) __half sh_gate[FUSE_W13 ? (MAX_R * 128) : 8];
    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    const int nb = blockIdx.x;
    const Dsv4ExpertDesc d = desc[e];
    if constexpr (FUSE_W13) {
        const uint32_t* T1 = reinterpret_cast<const uint32_t*>(d.w1_trellis);
        const __half* X1 = xh_w13 + (size_t)a * H;
        const __half* svh1 = reinterpret_cast<const __half*>(d.w1_svh) + (size_t)nb * 128;
        switch (d.w1_k2) {
            case 2: gemv_packed_cta<2, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 3: gemv_packed_cta<3, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 4: gemv_packed_cta<4, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 5: gemv_packed_cta<5, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 6: gemv_packed_cta<6, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 7: gemv_packed_cta<7, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            case 8: gemv_packed_cta<8, 2, 4, 3, MAX_R>(X1, T1, red, nullptr, sh_gate, svh1, nullptr, nullptr, 0.f, cnt, H, I, nb, 0, 1); break;
            default: __trap(); break;
        }
        __syncthreads();
        const uint32_t* T3 = reinterpret_cast<const uint32_t*>(d.w3_trellis);
        const __half* X3 = xh_w13 + ((size_t)slots + a) * H;
        const __half* svh3 = reinterpret_cast<const __half*>(d.w3_svh) + (size_t)nb * 128;
        const __half* suh2 = reinterpret_cast<const __half*>(d.w2_suh) + (size_t)nb * 128;
        __half* Y2_base = xh_w2 + (size_t)a * I + (size_t)nb * 128;
        switch (d.w3_k2) {
            case 2: gemv_packed_cta<2, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 3: gemv_packed_cta<3, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 4: gemv_packed_cta<4, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 5: gemv_packed_cta<5, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 6: gemv_packed_cta<6, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 7: gemv_packed_cta<7, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            case 8: gemv_packed_cta<8, 2, 4, 2, MAX_R>(X3, T3, red, nullptr, Y2_base, svh3, suh2, sh_gate, limit, cnt, H, I, nb, 0, 1); break;
            default: __trap(); break;
        }
        return;
    }
    const int split = blockIdx.y % SK, mat = blockIdx.y / SK;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? d.w3_trellis : d.w1_trellis);
    const int k2 = mat ? d.w3_k2 : d.w1_k2;
    const __half* X = xh_w13 + ((size_t)mat * slots + a) * H;
    float* Z_base = z_w13 + ((size_t)(mat * SK + split) * slots + a) * I + (size_t)nb * 128;
    switch (k2) {
        case 2: gemv_packed_cta<2, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 3: gemv_packed_cta<3, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 4: gemv_packed_cta<4, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 5: gemv_packed_cta<5, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 6: gemv_packed_cta<6, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 7: gemv_packed_cta<7, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        case 8: gemv_packed_cta<8, 2, 4, 0, MAX_R>(X, T, red, Z_base, nullptr, nullptr, nullptr, nullptr, 0.f, cnt, H, I, nb, split, SK); break;
        default: __trap(); break;
    }
}

__global__ void __launch_bounds__(128) rot_out_swiglu_rot_in_w2_k(const float* __restrict__ z_w13,
                                                                  const int* __restrict__ slot_e,
                                                                  const Dsv4ExpertDesc* __restrict__ desc,
                                                                  __half* __restrict__ xh_w2,
                                                                  int slots,
                                                                  int I,
                                                                  int SK,
                                                                  float limit,
                                                                  int e_lo = 0,
                                                                  int e_hi = 0x7fffffff,
                                                                  int e_stride = 1,
                                                                  GbOwnMask own_mask = {{0, 0, 0, 0, 0, 0}, 0}) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= I) return;
    const int e = slot_e[p];
    if (!expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) return;
    const Dsv4ExpertDesc d = desc[e];
    const int col = blk * 128 + 4 * lane;

    const float* zg = z_w13 + (size_t)p * I + col;
    const float* zu = z_w13 + ((size_t)SK * slots + p) * I + col;
    float4 sg = *reinterpret_cast<const float4*>(zg);
    float4 su = *reinterpret_cast<const float4*>(zu);
    for (int s = 1; s < SK; ++s) {
        const float4 a = *reinterpret_cast<const float4*>(zg + (size_t)s * slots * I);
        const float4 b = *reinterpret_cast<const float4*>(zu + (size_t)s * slots * I);
        sg.x += a.x; sg.y += a.y; sg.z += a.z; sg.w += a.w;
        su.x += b.x; su.y += b.y; su.z += b.z; su.w += b.w;
    }
    float gv[4] = {sg.x, sg.y, sg.z, sg.w};
    float uv[4] = {su.x, su.y, su.z, su.w};
    fwht128(gv, lane);
    fwht128(uv, lane);

    float sg4[4], su4[4], sd4[4], v[4];
    load4h(reinterpret_cast<const __half*>(d.w1_svh) + col, sg4);
    load4h(reinterpret_cast<const __half*>(d.w3_svh) + col, su4);
    load4h(reinterpret_cast<const __half*>(d.w2_suh) + col, sd4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g_val = __half2float(__float2half(gv[j] * HAD_SCALE * sg4[j]));
        float u_val = __half2float(__float2half(uv[j] * HAD_SCALE * su4[j]));
        if (limit > 0.f) {
            u_val = fminf(fmaxf(u_val, -limit), limit);
            g_val = fminf(g_val, limit);
        }
        const float act_val = __half2float(__float2half((g_val / (1.0f + expf(-g_val))) * u_val));
        v[j] = act_val * sd4[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4h(xh_w2 + (size_t)p * I + col, v);
}

__global__ void __launch_bounds__(128) swiglu_rot_in_w2_half_k(const __half* __restrict__ gu_w13,
                                                               const int* __restrict__ slot_e,
                                                               const Dsv4ExpertDesc* __restrict__ desc,
                                                               __half* __restrict__ xh_w2,
                                                               int slots,
                                                               int I,
                                                               float limit,
                                                               int e_lo = 0,
                                                               int e_hi = 0x7fffffff,
                                                               int e_stride = 1,
                                                               GbOwnMask own_mask = {{0, 0, 0, 0, 0, 0}, 0}) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= I) return;
    const int e = slot_e[p];
    if (!expert_owned_m(e, e_lo, e_hi, e_stride, own_mask)) return;
    const Dsv4ExpertDesc d = desc[e];
    const int col = blk * 128 + 4 * lane;

    float gv[4], uv[4], sd4[4], v[4];
    load4h(gu_w13 + (size_t)p * I + col, gv);
    load4h(gu_w13 + ((size_t)slots + p) * I + col, uv);
    load4h(reinterpret_cast<const __half*>(d.w2_suh) + col, sd4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g_val = gv[j];
        float u_val = uv[j];
        if (limit > 0.f) {
            u_val = fminf(fmaxf(u_val, -limit), limit);
            g_val = fminf(g_val, limit);
        }
        const float act_val = __half2float(__float2half((g_val / (1.0f + expf(-g_val))) * u_val));
        v[j] = act_val * sd4[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4h(xh_w2 + (size_t)p * I + col, v);
}

template <int K2, int CB>
__device__ __noinline__ void gemv_packed_cta_wk8(const __half* __restrict__ X,
                                                 const uint32_t* __restrict__ T,
                                                 float* __restrict__ red,
                                                 __half* __restrict__ Y_base,
                                                 const __half* __restrict__ svh_nb,
                                                 int cnt,
                                                 int K,
                                                 int N,
                                                 int nb) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr int WK = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / WK;
    const int kt0 = warp * per_warp;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tiles = T + (size_t)nb * 8 * TW;
    bool prev = false;
    int lane_word = 0;
    if constexpr (fast_step_shuffled<K2>()) {
        int offset;
        lane_start<K2>(lane, lane_word, offset);
        if constexpr (K2 == 2 || K2 == 4 || K2 == 8) prev = lane_word != lane / (8 / K2);
    }

    const int ra = (g < cnt) ? g : 0;
    const __half* x0 = X + (size_t)ra * K;

    float acc[8][2][2];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            acc[i][h][0] = 0.f;
            acc[i][h][1] = 0.f;
        }

    const uint32_t* tile = tiles + (size_t)kt0 * stride_k;
    constexpr bool DOUBLE_BUF = fast_step_shuffled<K2>();
    constexpr int SR = DOUBLE_BUF ? fast_step_regs<K2>() : 1;
    uint32_t cur[SR], nxt[SR];
    if constexpr (DOUBLE_BUF) fast_load_step<K2>(tile, lane, cur);
#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        const int kt = kt0 + i;
        const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
        const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
        if constexpr (DOUBLE_BUF) {
            if (i + 1 < per_warp) fast_load_step<K2>(tile + (size_t)(i + 1) * stride_k, lane, nxt);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[LW];
            if constexpr (DOUBLE_BUF) {
                fast_step_lane_words<K2>(cur, j, lane, lane_word, prev, w);
            } else {
                ldg_lane_words<K2>(tile + (size_t)i * stride_k + j * TW, lane, w);
            }
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w, lane, b0, b1);
            const uint32_t z = 0u;
            float d2 = 0.f, d3 = 0.f;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][0][0]), "+f"(acc[j][0][1]), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0[0]), "r"(b0[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(acc[j][1][0]), "+f"(acc[j][1][1]), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b1[0]), "r"(b1[1]));
        }
        if constexpr (DOUBLE_BUF) {
#pragma unroll
            for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
        }
    }

    if (g < cnt) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(red + (warp * 8 + g) * 128 + col) =
                    make_float2(acc[i][h][0], acc[i][h][1]);
            }
    }
    __syncthreads();
    if (warp < cnt) {
        const int r = warp;
        const int c = 4 * lane;
        float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red + (w * 8 + r) * 128 + c);
            s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
        }
        float sv[4];
        load4h(svh_nb + c, sv);
        float v[4] = {s.x, s.y, s.z, s.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * sv[j];
        store4h(Y_base + (size_t)r * N + c, v);
    }
}

template <int K2, int CB, int MT, int WST = 0, int RINGCAP = 32768>
__device__ __noinline__ void mma_packed_cta(const __half* __restrict__ X,
                                            const uint32_t* __restrict__ T,
                                            unsigned char* __restrict__ ring_smem,
                                            __half* __restrict__ Y_base,
                                            const __half* __restrict__ svh_nb,
                                            int cnt,
                                            int K,
                                            int N,
                                            int nb) {
    using gbm::a_chunk;
    using gbm::a_frag_addr;
    using gbm::cp_async16;
    using gbm::cp_async16_z;
    using gbm::cp_commit;
    using gbm::cp_wait;
    using gbm::ldmatrix_x4;

    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    constexpr int kAStages = 2;
    constexpr int kWStages = WST ? WST : ((K2 <= 4) ? 5 : (K2 == 6 ? 4 : 3));
    constexpr int kAStageBytes = 16 * MT * 64 * 2;
    constexpr int kWStageBytes = 4 * 8 * TW * 4;
    constexpr int kEStride = 136;
    static_assert(valid_k2<K2>(), "the grouped prefill GEMM has no template for this K2 width");
    // The ring this kernel stages through is `ring_smem[32768]` in both launches below: two A stages of `16 * MT` rows
    // and `kWStages` W stages of the 32 tiles a K step reads (4 tiles a kt x 8 kt). Checked here, at compile time and
    // for every K2 the switch enumerates, so a wider stage (a larger MT, or K2 = 7/8's 28/32 words a tile) cannot
    // silently overflow the declaration.
    static_assert(kAStages * kAStageBytes + kWStages * kWStageBytes <= RINGCAP,
                  "the prefill ring exceeds the ring buffer the caller declares");

    unsigned char* aring = ring_smem;
    unsigned char* wring = ring_smem + kAStages * kAStageBytes;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tq = lane & 3;
    const int mt = (cnt + 15) >> 4;
    const int NS = K / 64;
    const size_t stride_k = (size_t)(N >> 4) * TW;
    const uint32_t* tiles = T + (size_t)nb * 8 * TW;

    int word0 = 0, offset0 = 0;
    lane_start<K2>(lane, word0, offset0);
    (void)offset0;  // only the word index is hoisted here; `decode_lane` recomputes the bit offset from `lane`
    const int w0_idx = word0;
    const int w1_idx = (word0 + 1) % TW;
    const int w2_idx = (LW > 2) ? ((word0 + 2) % TW) : 0;

    // Every 16-byte chunk of a W stage has a thread: 4 kt x 8 tiles x TW words, four words a `cp_async16`.
    constexpr int kWChunksPerKt = 8 * K2;
    constexpr int kWTotalChunks = 4 * kWChunksPerKt;
    static_assert(kWTotalChunks <= 256, "a W stage needs more copying threads than the block has");

    const bool w_active = tid < kWTotalChunks;
    const int w_kt = tid / kWChunksPerKt;
    const int w_off = (tid % kWChunksPerKt) * 4;
    const uint32_t* w_src = tiles + (size_t)w_kt * stride_k + w_off;
    const int w_dst = w_kt * (8 * TW) + w_off;

    auto load_w = [&](int s) {
        if (w_active) {
            uint32_t* ts = reinterpret_cast<uint32_t*>(wring + (s % kWStages) * kWStageBytes);
            cp_async16(ts + w_dst, w_src + (size_t)s * 4 * stride_k);
        }
    };

    float acc[MT][2][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][h][c] = 0.f;

    auto kloop = [&](auto ma_c) {
        constexpr int MA = decltype(ma_c)::value;
        constexpr int kACh = (16 * MA * 8 + 255) / 256;
        const __half* a_src[kACh];
        int a_dst[kACh];
        bool a_issue[kACh], a_valid[kACh];
#pragma unroll
        for (int j = 0; j < kACh; ++j) {
            const int i = tid + 256 * j;
            const int r = i >> 3, c = i & 7;
            a_issue[j] = (i < 16 * MA * 8);
            a_valid[j] = (r < cnt);
            a_src[j] = X + (a_issue[j] && a_valid[j] ? (size_t)r * K + c * 8 : 0);
            a_dst[j] = a_chunk(r, c);
        }
        auto load_a = [&](int s) {
            uint16_t* as = reinterpret_cast<uint16_t*>(aring + (s % kAStages) * kAStageBytes);
#pragma unroll
            for (int j = 0; j < kACh; ++j) {
                if (a_issue[j]) {
                    cp_async16_z(as + a_dst[j], a_src[j] + (a_valid[j] ? s * 64 : 0), a_valid[j]);
                }
            }
        };

        load_w(0);
        load_a(0);
        cp_commit();
#pragma unroll
        for (int ws = 1; ws < kWStages - 1; ++ws) {
            if (ws < NS) load_w(ws);
        }
        cp_commit();

#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            cp_wait<1>();
            __syncthreads();
            if (s + 1 < NS) load_a(s + 1);
            cp_commit();
            if (s + kWStages - 1 < NS) load_w(s + kWStages - 1);
            cp_commit();

            const uint16_t* as = reinterpret_cast<const uint16_t*>(aring + (s % kAStages) * kAStageBytes);
            const uint32_t* ts = reinterpret_cast<const uint32_t*>(wring + (s % kWStages) * kWStageBytes);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint32_t* tile_s = ts + (kk * 8 + warp) * TW;
                uint32_t w[LW];
                w[0] = tile_s[w0_idx];
                w[1] = tile_s[w1_idx];
                if constexpr (LW > 2) w[2] = tile_s[w2_idx];
                uint32_t b0[2], b1[2];
                decode_lane<K2, CB>(w, lane, b0, b1);
#pragma unroll
                for (int m = 0; m < MA; ++m) {
                    uint32_t af[4];
                    ldmatrix_x4(af, a_frag_addr(as, m, kk, lane));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(acc[m][0][0]), "+f"(acc[m][0][1]), "+f"(acc[m][0][2]), "+f"(acc[m][0][3])
                                 : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b0[0]), "r"(b0[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(acc[m][1][0]), "+f"(acc[m][1][1]), "+f"(acc[m][1][2]), "+f"(acc[m][1][3])
                                 : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b1[0]), "r"(b1[1]));
                }
            }
        }
    };

    // `mt` is the row-blocks this expert tile actually fills; every value gets its own instantiation so a tile that
    // fills 5 blocks does not pay for MT. (At MT = 4 the old 1/2/3/default switch was already exact; at MT = 8 it
    // ran 8 blocks for every count above 48.)
    switch (mt) {
        case 1: kloop(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (MT >= 2) kloop(std::integral_constant<int, 2>{}); else kloop(std::integral_constant<int, 1>{}); break;
        case 3: if constexpr (MT >= 3) kloop(std::integral_constant<int, 3>{}); else kloop(std::integral_constant<int, MT>{}); break;
        case 4: if constexpr (MT >= 4) kloop(std::integral_constant<int, 4>{}); else kloop(std::integral_constant<int, MT>{}); break;
        case 5: if constexpr (MT >= 5) kloop(std::integral_constant<int, 5>{}); else kloop(std::integral_constant<int, MT>{}); break;
        case 6: if constexpr (MT >= 6) kloop(std::integral_constant<int, 6>{}); else kloop(std::integral_constant<int, MT>{}); break;
        case 7: if constexpr (MT >= 7) kloop(std::integral_constant<int, 7>{}); else kloop(std::integral_constant<int, MT>{}); break;
        default: kloop(std::integral_constant<int, MT>{}); break;
    }
    cp_wait<0>();
    __syncthreads();

    float* E = reinterpret_cast<float*>(aring);
    const int c = 4 * lane;
    float sv[4];
    load4h(svh_nb + c, sv);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m >= mt) break;
        if (m > 0) __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = 16 * warp + 8 * h + 2 * tq;
            *reinterpret_cast<float2*>(E + gq * kEStride + col) = make_float2(acc[m][h][0], acc[m][h][1]);
            *reinterpret_cast<float2*>(E + (gq + 8) * kEStride + col) = make_float2(acc[m][h][2], acc[m][h][3]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rl = warp + 8 * j;
            const int r = 16 * m + rl;
            if (r < cnt) {
                const float4 s = *reinterpret_cast<const float4*>(E + rl * kEStride + c);
                float v[4] = {s.x, s.y, s.z, s.w};
                fwht128(v, lane);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] = v[q] * HAD_SCALE * sv[q];
                store4h(Y_base + (size_t)r * N + c, v);
            }
        }
    }
}

template <int K2, int CB, int MT, int WST = 0, int RINGCAP = 32768>
__device__ __forceinline__ void proj_packed_cta(const __half* __restrict__ X,
                                                const uint32_t* __restrict__ T,
                                                unsigned char* __restrict__ ring_smem,
                                                __half* __restrict__ Y_base,
                                                const __half* __restrict__ svh_nb,
                                                int cnt,
                                                int K,
                                                int N,
                                                int nb) {
    mma_packed_cta<K2, CB, MT, WST, RINGCAP>(X, T, ring_smem, Y_base, svh_nb, cnt, K, N, nb);
}

template <int MT>
__global__ void __launch_bounds__(256, 2) grouped_gemm_w13_k(const __half* __restrict__ xh_w13,
                                                             const Dsv4ExpertDesc* __restrict__ desc,
                                                             const int* __restrict__ active_e,
                                                             const int* __restrict__ n_active,
                                                             const int* __restrict__ offsets,
                                                             const int* __restrict__ counts,
                                                             __half* __restrict__ gu_w13,
                                                             int slots,
                                                             int H,
                                                             int I) {
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int MAX_R = 16 * MT;
    __shared__ __align__(16) unsigned char ring_smem[32768];

    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    if (cnt <= 0) return;
    const int nb = blockIdx.x;
    const int mat = blockIdx.y;
    const Dsv4ExpertDesc d = desc[e];

    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? d.w3_trellis : d.w1_trellis);
    const int k2 = mat ? d.w3_k2 : d.w1_k2;
    const __half* svh_nb = reinterpret_cast<const __half*>(mat ? d.w3_svh : d.w1_svh) + (size_t)nb * 128;
    const __half* X = xh_w13 + ((size_t)mat * slots + a) * H;
    __half* Y_base = gu_w13 + ((size_t)mat * slots + a) * I + (size_t)nb * 128;
    switch (k2) {
        case 2: proj_packed_cta<2, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 3: proj_packed_cta<3, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 4: proj_packed_cta<4, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 5: proj_packed_cta<5, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 6: proj_packed_cta<6, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 7: proj_packed_cta<7, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        case 8: proj_packed_cta<8, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, H, I, nb); break;
        default: __trap(); break;
    }
}

template <int MT>
__global__ void __launch_bounds__(256, 2) grouped_gemm_w2_k(const __half* __restrict__ xh_w2,
                                                            const Dsv4ExpertDesc* __restrict__ desc,
                                                            const int* __restrict__ active_e,
                                                            const int* __restrict__ n_active,
                                                            const int* __restrict__ offsets,
                                                            const int* __restrict__ counts,
                                                            __half* __restrict__ y,
                                                            int I,
                                                            int H) {
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int MAX_R = 16 * MT;
    __shared__ __align__(16) unsigned char ring_smem[32768];

    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    if (cnt <= 0) return;
    const int nb = blockIdx.x;
    const Dsv4ExpertDesc d = desc[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(d.w2_trellis);
    const __half* svh_nb = reinterpret_cast<const __half*>(d.w2_svh) + (size_t)nb * 128;
    const __half* X = xh_w2 + (size_t)a * I;
    __half* Y_base = y + (size_t)a * H + (size_t)nb * 128;
    switch (d.w2_k2) {
        case 2: proj_packed_cta<2, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 3: proj_packed_cta<3, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 4: proj_packed_cta<4, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 5: proj_packed_cta<5, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 6: proj_packed_cta<6, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 7: proj_packed_cta<7, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        case 8: proj_packed_cta<8, 2, MT>(X, T, ring_smem, Y_base, svh_nb, cnt, I, H, nb); break;
        default: __trap(); break;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Wave-4B: wider row-block prefill GEMM (dynamic ring, W-stage depth fitted to the ring)
//
// `grouped_gemm_*_k<MT>` statically declares a 32 KiB ring, so 16 * MT rows of A stage cap MT at 4 (64 rows). At
// 4096-8192 prompt rows a routed expert carries 64-128 tokens, and at 64 rows an expert above 64 tokens is split into
// 2-3 CTAs that each stream the SAME trellis. MT = 8 (128 rows) turns that back into one CTA per expert per tile,
// which is exactly one weight read per expert. The A ring doubles to 32 KiB, so the ring has to be dynamic smem; the
// W-stage depth is then the largest that still fits the 48 KiB budget (two 256-thread CTAs an SM).
// ---------------------------------------------------------------------------------------------------------------
constexpr int kGemmRingCap = 48 * 1024;

// Deepest W pipeline (<= 5, the static kernel's depth) whose ring fits `CAP` at this MT.
template <int K2, int MT, int CAP = kGemmRingCap>
__host__ __device__ constexpr int ring_wstages() {
    constexpr int stage = 4 * 8 * tile_words<K2>() * 4;
    constexpr int a = 2 * 16 * MT * 64 * 2;
    int best = 1;
    for (int w = 2; w <= 5; ++w)
        if (a + w * stage <= CAP) best = w;
    return best;
}

template <int MT, int CAP = kGemmRingCap>
__global__ void __launch_bounds__(256, 2) grouped_gemm_w13_kd(const __half* __restrict__ xh_w13,
                                                              const Dsv4ExpertDesc* __restrict__ desc,
                                                              const int* __restrict__ active_e,
                                                              const int* __restrict__ n_active,
                                                              const int* __restrict__ offsets,
                                                              const int* __restrict__ counts,
                                                              __half* __restrict__ gu_w13,
                                                              int slots,
                                                              int H,
                                                              int I) {
    extern __shared__ __align__(16) unsigned char ring_dyn[];
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int MAX_R = 16 * MT;

    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    if (cnt <= 0) return;
    const int nb = blockIdx.x;
    const int mat = blockIdx.y;
    const Dsv4ExpertDesc d = desc[e];

    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? d.w3_trellis : d.w1_trellis);
    const int k2 = mat ? d.w3_k2 : d.w1_k2;
    const __half* svh_nb = reinterpret_cast<const __half*>(mat ? d.w3_svh : d.w1_svh) + (size_t)nb * 128;
    const __half* X = xh_w13 + ((size_t)mat * slots + a) * H;
    __half* Y_base = gu_w13 + ((size_t)mat * slots + a) * I + (size_t)nb * 128;
    switch (k2) {
        case 2: proj_packed_cta<2, 2, MT, ring_wstages<2, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 3: proj_packed_cta<3, 2, MT, ring_wstages<3, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 4: proj_packed_cta<4, 2, MT, ring_wstages<4, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 5: proj_packed_cta<5, 2, MT, ring_wstages<5, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 6: proj_packed_cta<6, 2, MT, ring_wstages<6, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 7: proj_packed_cta<7, 2, MT, ring_wstages<7, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        case 8: proj_packed_cta<8, 2, MT, ring_wstages<8, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, H, I, nb); break;
        default: __trap(); break;
    }
}

template <int MT, int CAP = kGemmRingCap>
__global__ void __launch_bounds__(256, 2) grouped_gemm_w2_kd(const __half* __restrict__ xh_w2,
                                                             const Dsv4ExpertDesc* __restrict__ desc,
                                                             const int* __restrict__ active_e,
                                                             const int* __restrict__ n_active,
                                                             const int* __restrict__ offsets,
                                                             const int* __restrict__ counts,
                                                             __half* __restrict__ y,
                                                             int I,
                                                             int H) {
    extern __shared__ __align__(16) unsigned char ring_dyn[];
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int MAX_R = 16 * MT;

    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    if (cnt <= 0) return;
    const int nb = blockIdx.x;
    const Dsv4ExpertDesc d = desc[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(d.w2_trellis);
    const __half* svh_nb = reinterpret_cast<const __half*>(d.w2_svh) + (size_t)nb * 128;
    const __half* X = xh_w2 + (size_t)a * I;
    __half* Y_base = y + (size_t)a * H + (size_t)nb * 128;
    switch (d.w2_k2) {
        case 2: proj_packed_cta<2, 2, MT, ring_wstages<2, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 3: proj_packed_cta<3, 2, MT, ring_wstages<3, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 4: proj_packed_cta<4, 2, MT, ring_wstages<4, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 5: proj_packed_cta<5, 2, MT, ring_wstages<5, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 6: proj_packed_cta<6, 2, MT, ring_wstages<6, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 7: proj_packed_cta<7, 2, MT, ring_wstages<7, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        case 8: proj_packed_cta<8, 2, MT, ring_wstages<8, MT, CAP>(), CAP>(X, T, ring_dyn, Y_base, svh_nb, cnt, I, H, nb); break;
        default: __trap(); break;
    }
}

// One-time opt-in for the 48 KiB dynamic ring of the wide prefill GEMM. 48 KiB keeps two CTAs resident an SM
// (102,400 B); the static 32 KiB ring the MT = 4 kernel declares is what capped the row block at 64.
inline void ensure_wide_gemm_smem() {
    static const bool once = [] {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(grouped_gemm_w13_kd<8>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmRingCap);
        cudaFuncSetAttribute(reinterpret_cast<const void*>(grouped_gemm_w2_kd<8>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmRingCap);
        return true;
    }();
    (void)once;
}

template <int MAX_R>
__global__ void __launch_bounds__(128, 5) grouped_gemv_w2_k(const __half* __restrict__ xh_w2,
                                                         const Dsv4ExpertDesc* __restrict__ desc,
                                                         const int* __restrict__ active_e,
                                                         const int* __restrict__ n_active,
                                                         const int* __restrict__ offsets,
                                                         const int* __restrict__ counts,
                                                         __half* __restrict__ y,
                                                         int I,
                                                         int H) {
    const int u = blockIdx.z;
    if (u >= n_active[0]) return;
    constexpr int RED_R = (MAX_R <= 8) ? MAX_R : 8;
    __shared__ __align__(16) float red[4 * RED_R * 128];
    const int packed = active_e[u];
    const int e = packed & 0xFFFu;
    const int m0_tile = packed >> 12;
    const int a = offsets[e] + m0_tile;
    const int cnt = min(counts[e] - m0_tile, MAX_R);
    const int nb = blockIdx.x;
    const Dsv4ExpertDesc d = desc[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(d.w2_trellis);
    const __half* svh_nb = reinterpret_cast<const __half*>(d.w2_svh) + (size_t)nb * 128;
    const __half* X = xh_w2 + (size_t)a * I;
    __half* Y_base = y + (size_t)a * H + (size_t)nb * 128;
    switch (d.w2_k2) {
        case 2: gemv_packed_cta<2, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 3: gemv_packed_cta<3, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 4: gemv_packed_cta<4, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 5: gemv_packed_cta<5, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 6: gemv_packed_cta<6, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 7: gemv_packed_cta<7, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        case 8: gemv_packed_cta<8, 2, 4, 1, MAX_R>(X, T, red, nullptr, Y_base, svh_nb, nullptr, nullptr, 0.f, cnt, I, H, nb, 0, 1); break;
        default: __trap(); break;
    }
}

static inline size_t align256_sz(size_t x) { return (x + 255) & ~size_t(255); }

__global__ void scatter_tp_k(const __half* __restrict__ shared,
                             const __half* __restrict__ yp,
                             const __half* __restrict__ yp_peer,
                             const int* __restrict__ offsets,
                             const int* __restrict__ pinv,
                             const __half* __restrict__ wpack,
                             float* __restrict__ out_f32,
                             __half* __restrict__ out_f16,
                             int topk,
                             int h,
                             int e_lo,
                             int e_hi) {
    const int r = blockIdx.x;
    const int own_lo = offsets[e_lo];
    const int own_hi = offsets[e_hi];
    const int* pv = pinv + (size_t)r * topk;
    if (topk == 6 && (h & 3) == 0) {
        int p0 = pv[0], p1 = pv[1], p2 = pv[2], p3 = pv[3], p4 = pv[4], p5 = pv[5];
        float w0 = (p0 >= 0) ? __half2float(wpack[p0]) : 0.0f;
        float w1 = (p1 >= 0) ? __half2float(wpack[p1]) : 0.0f;
        float w2 = (p2 >= 0) ? __half2float(wpack[p2]) : 0.0f;
        float w3 = (p3 >= 0) ? __half2float(wpack[p3]) : 0.0f;
        float w4 = (p4 >= 0) ? __half2float(wpack[p4]) : 0.0f;
        float w5 = (p5 >= 0) ? __half2float(wpack[p5]) : 0.0f;
        for (int d0 = threadIdx.x * 4; d0 < h; d0 += blockDim.x * 4) {
            const uint2 us = *reinterpret_cast<const uint2*>(shared + (size_t)r * h + d0);
            const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&us.x));
            const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&us.y));
            float acc[4] = {sa.x, sa.y, sb.x, sb.y};
            const int ps[6] = {p0, p1, p2, p3, p4, p5};
            const float ws[6] = {w0, w1, w2, w3, w4, w5};
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (ps[k] < 0) continue;
                const __half* src = (ps[k] >= own_lo && ps[k] < own_hi) ? yp : yp_peer;
                const uint2 uy = __ldg(reinterpret_cast<const uint2*>(src + (size_t)ps[k] * h + d0));
                const float2 ya = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                const float2 yb = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                acc[0] = fmaf(ws[k], ya.x, acc[0]);
                acc[1] = fmaf(ws[k], ya.y, acc[1]);
                acc[2] = fmaf(ws[k], yb.x, acc[2]);
                acc[3] = fmaf(ws[k], yb.y, acc[3]);
            }
            *reinterpret_cast<float4*>(out_f32 + (size_t)r * h + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            const __half2 ha = __floats2half2_rn(acc[0], acc[1]);
            const __half2 hb = __floats2half2_rn(acc[2], acc[3]);
            *reinterpret_cast<uint2*>(out_f16 + (size_t)r * h + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
        }
        return;
    }
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = __half2float(shared[(size_t)r * h + d]);
        for (int k = 0; k < topk; ++k) {
            const int p = pv[k];
            if (p < 0) continue;
            const __half* src = (p >= own_lo && p < own_hi) ? yp : yp_peer;
            acc = fmaf(__half2float(wpack[p]), __half2float(src[(size_t)p * h + d]), acc);
        }
        out_f32[(size_t)r * h + d] = acc;
        out_f16[(size_t)r * h + d] = __float2half(acc);
    }
}

// `left` / `right` may be halves of a RoCE site, which the NIC writes: no `__restrict__` on them, so that the loads stay
// ordinary ones and not the read-only cache's (docs/ROCE_GATHER.md, "Loads").
__global__ void interleave_o_halves_k(const uint4* left,
                                      const uint4* right,
                                      uint4* __restrict__ dst,
                                      int rows,
                                      int half_u4) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= half_u4) return;
    dst[(size_t)r * (2 * half_u4) + i] = left[(size_t)r * half_u4 + i];
    dst[(size_t)r * (2 * half_u4) + half_u4 + i] = right[(size_t)r * half_u4 + i];
}

// Sum `sk_local` consecutive `[count]` f32 split-K slabs into one `[count]` f32 vector in exact split order.
__global__ void reduce_sk_f32_k(const float* __restrict__ partials,
                                float* __restrict__ out,
                                int sk_local,
                                size_t count) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        float4 acc = *reinterpret_cast<const float4*>(partials + i);
        for (int s = 1; s < sk_local; ++s) {
            const float4 v = *reinterpret_cast<const float4*>(partials + (size_t)s * count + i);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        *reinterpret_cast<float4*>(out + i) = acc;
    } else {
        for (size_t j = i; j < count && j < i + 4; ++j) {
            float acc = partials[j];
            for (int s = 1; s < sk_local; ++s) acc += partials[(size_t)s * count + j];
            out[j] = acc;
        }
    }
}

// Per-rank local scatter over ONLY this rank's owned experts (contiguous `[e_lo, e_hi)` when `e_stride <= 1`,
// or interleaved `e % e_stride == e_lo` when `e_stride > 1`) into `[rows, h]` f32.
// If `shared_partial_f32` is non-null (sharded shared expert), initializes `acc` from it so one
// single `[rows, h]` f32 allreduce combines BOTH shared and routed experts with zero extra collectives.
__global__ void scatter_local_k(const float* __restrict__ shared_partial_f32,
                                const __half* __restrict__ yp,
                                const int* __restrict__ picks,
                                const int* __restrict__ pinv,
                                const __half* __restrict__ wpack,
                                float* __restrict__ part_out_f32,
                                int topk,
                                int h,
                                int e_lo,
                                int e_hi,
                                int e_stride,
                                GbOwnMask own_mask) {
    const int r = blockIdx.x;
    const int* pv = pinv + (size_t)r * topk;
    const int* pk = picks + (size_t)r * topk;
    if (topk == 6 && (h & 3) == 0) {
        int ps[6];
        float ws[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int e = pk[k];
            const bool mine = expert_owned_m(e, e_lo, e_hi, e_stride, own_mask);
            const int p = pv[k];
            ps[k] = mine ? p : -1;
            ws[k] = mine ? __half2float(wpack[p]) : 0.0f;
        }
        for (int d0 = threadIdx.x * 4; d0 < h; d0 += blockDim.x * 4) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (shared_partial_f32 != nullptr) {
                const float4 sp = *reinterpret_cast<const float4*>(shared_partial_f32 + (size_t)r * h + d0);
                acc[0] = sp.x;
                acc[1] = sp.y;
                acc[2] = sp.z;
                acc[3] = sp.w;
            }
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (ps[k] < 0) continue;
                const uint2 uy = __ldg(reinterpret_cast<const uint2*>(yp + (size_t)ps[k] * h + d0));
                const float2 ya = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                const float2 yb = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                acc[0] = fmaf(ws[k], ya.x, acc[0]);
                acc[1] = fmaf(ws[k], ya.y, acc[1]);
                acc[2] = fmaf(ws[k], yb.x, acc[2]);
                acc[3] = fmaf(ws[k], yb.y, acc[3]);
            }
            *reinterpret_cast<float4*>(part_out_f32 + (size_t)r * h + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
        return;
    }
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = (shared_partial_f32 != nullptr) ? shared_partial_f32[(size_t)r * h + d] : 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (expert_owned_m(pk[k], e_lo, e_hi, e_stride, own_mask)) {
                const int p = pv[k];
                acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
            }
        }
        part_out_f32[(size_t)r * h + d] = acc;
    }
}

// Prefill compact variant: accumulates this rank's owned experts in f32 and stores `[rows, h]` f16
// (40 MiB at 4096 rows vs 80 MiB f32 -> 2x fewer RoCE bytes in prefill, matching s.sub_out f16 precision).
// Compact f16 variant of `scatter_local_k` for both decode (`rows >= 2`, with optional `shared_partial_f32` folded in)
// and prefill (`shared_partial_f32 == nullptr`): halves wire bytes vs f32 while accumulating in f32 per row.
__global__ void scatter_local_f16_k(const float* __restrict__ shared_partial_f32,
                                    const __half* __restrict__ yp,
                                    const int* __restrict__ picks,
                                    const int* __restrict__ pinv,
                                    const __half* __restrict__ wpack,
                                    __half* __restrict__ part_out_f16,
                                    int topk,
                                    int h,
                                    int e_lo,
                                    int e_hi,
                                    int e_stride,
                                    GbOwnMask own_mask) {
    const int r = blockIdx.x;
    const int* pv = pinv + (size_t)r * topk;
    const int* pk = picks + (size_t)r * topk;
    if (topk == 6 && (h & 3) == 0) {
        int ps[6];
        float ws[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int e = pk[k];
            const bool mine = expert_owned_m(e, e_lo, e_hi, e_stride, own_mask);
            const int p = pv[k];
            ps[k] = mine ? p : -1;
            ws[k] = mine ? __half2float(wpack[p]) : 0.0f;
        }
        for (int d0 = threadIdx.x * 4; d0 < h; d0 += blockDim.x * 4) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (shared_partial_f32 != nullptr) {
                const float4 sh = *reinterpret_cast<const float4*>(shared_partial_f32 + (size_t)r * h + d0);
                acc[0] = sh.x;
                acc[1] = sh.y;
                acc[2] = sh.z;
                acc[3] = sh.w;
            }
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (ps[k] < 0) continue;
                const uint2 uy = __ldg(reinterpret_cast<const uint2*>(yp + (size_t)ps[k] * h + d0));
                const float2 ya = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                const float2 yb = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                acc[0] = fmaf(ws[k], ya.x, acc[0]);
                acc[1] = fmaf(ws[k], ya.y, acc[1]);
                acc[2] = fmaf(ws[k], yb.x, acc[2]);
                acc[3] = fmaf(ws[k], yb.y, acc[3]);
            }
            const __half2 ha = __floats2half2_rn(acc[0], acc[1]);
            const __half2 hb = __floats2half2_rn(acc[2], acc[3]);
            *reinterpret_cast<uint2*>(part_out_f16 + (size_t)r * h + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
        }
        return;
    }
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = shared_partial_f32 ? shared_partial_f32[(size_t)r * h + d] : 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (expert_owned_m(pk[k], e_lo, e_hi, e_stride, own_mask)) {
                const int p = pv[k];
                acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
            }
        }
        part_out_f16[(size_t)r * h + d] = __float2half(acc);
    }
}

__global__ void scatter_local_f16_sh16_k(const __half* __restrict__ shared_partial_f16,
                                         const __half* __restrict__ yp,
                                         const int* __restrict__ picks,
                                         const int* __restrict__ pinv,
                                         const __half* __restrict__ wpack,
                                         __half* __restrict__ part_out_f16,
                                         int topk,
                                         int h,
                                         int e_lo,
                                         int e_hi,
                                         int e_stride,
                                         GbOwnMask own_mask) {
    const int r = blockIdx.x;
    const int* pv = pinv + (size_t)r * topk;
    const int* pk = picks + (size_t)r * topk;
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = shared_partial_f16 ? __half2float(shared_partial_f16[(size_t)r * h + d]) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (expert_owned_m(pk[k], e_lo, e_hi, e_stride, own_mask)) {
                const int p = pv[k];
                acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
            }
        }
        part_out_f16[(size_t)r * h + d] = __float2half(acc);
    }
}

// Deterministic symmetric finalize for f16 partial swap: always computes `f32(r0) + f32(r1)` (+ optional `f32(shared)`)
// in fixed rank0 -> rank1 order on both ranks, storing both `moe_out_f32` and `shared_out_f16` (s.sub_out).
// `r0_f16` / `r1_f16` may be halves of a RoCE site: no `__restrict__`, as in `interleave_o_halves_k`.
__global__ void finalize_moe_part_f16_k(const __half* r0_f16,
                                        const __half* r1_f16,
                                        __half* __restrict__ shared_out_f16,
                                        float* __restrict__ moe_out_f32,
                                        size_t count,
                                        int add_shared_f16) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        const uint2 u0 = *reinterpret_cast<const uint2*>(r0_f16 + i);
        const uint2 u1 = *reinterpret_cast<const uint2*>(r1_f16 + i);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        float4 v = make_float4(a0.x + a1.x, a0.y + a1.y, b0.x + b1.x, b0.y + b1.y);
        if (add_shared_f16) {
            const uint2 us = *reinterpret_cast<const uint2*>(shared_out_f16 + i);
            const float2 as = __half22float2(*reinterpret_cast<const __half2*>(&us.x));
            const float2 bs = __half22float2(*reinterpret_cast<const __half2*>(&us.y));
            v.x += as.x;
            v.y += as.y;
            v.z += bs.x;
            v.w += bs.y;
        }
        *reinterpret_cast<float4*>(moe_out_f32 + i) = v;
        const __half2 ha = __floats2half2_rn(v.x, v.y);
        const __half2 hb = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(shared_out_f16 + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
    } else {
        for (size_t j = i; j < count && j < i + 4; ++j) {
            float v = __half2float(r0_f16[j]) + __half2float(r1_f16[j]);
            if (add_shared_f16) v += __half2float(shared_out_f16[j]);
            moe_out_f32[j] = v;
            shared_out_f16[j] = __float2half(v);
        }
    }
}

// Per-row block max reduction helper (256 threads).
__device__ __forceinline__ float block_max_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            out = fmaxf(out, __shfl_xor_sync(0xffffffffu, out, off));
        }
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

// Quantize `[rows, cols]` f16 into packed buffer `[rows * cols bytes E4M3 | rows * 4 bytes f32 per-row scale]`
// (2x smaller wire payload for prefill `olora_gather`, matching the FP8 E4M3 input precision of `wo_b` prefill GEMM).
__global__ void quant_f16_to_e4m3_row_k(const __half* __restrict__ src_f16,
                                        uint8_t* __restrict__ dst_packed,
                                        int rows,
                                        int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __half* row = src_f16 + (size_t)r * cols;
    float amax = 0.0f;
    for (int c = threadIdx.x * 4; c < cols; c += blockDim.x * 4) {
        if (c + 3 < cols) {
            const uint2 u = *reinterpret_cast<const uint2*>(row + c);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        } else {
            for (int j = c; j < cols; ++j) amax = fmaxf(amax, fabsf(__half2float(row[j])));
        }
    }
    const float row_max = block_max_256(amax);
    const float scale = (row_max > 0.0f) ? (row_max / 448.0f) : 1.0f;
    const float inv_s = (row_max > 0.0f) ? (448.0f / row_max) : 0.0f;
    if (threadIdx.x == 0) {
        reinterpret_cast<float*>(dst_packed + (size_t)rows * cols)[r] = scale;
    }
    uint8_t* out = dst_packed + (size_t)r * cols;
    for (int c = threadIdx.x * 4; c < cols; c += blockDim.x * 4) {
        if (c + 3 < cols) {
            const uint2 u = *reinterpret_cast<const uint2*>(row + c);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            const __nv_fp8_storage_t q0 = __nv_cvt_float_to_fp8(a.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q1 = __nv_cvt_float_to_fp8(a.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q2 = __nv_cvt_float_to_fp8(b.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q3 = __nv_cvt_float_to_fp8(b.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const uint32_t packed = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
            *reinterpret_cast<uint32_t*>(out + c) = packed;
        } else {
            for (int j = c; j < cols; ++j) {
                out[j] = (uint8_t)__nv_cvt_float_to_fp8(__half2float(row[j]) * inv_s, __NV_SATFINITE, __NV_E4M3);
            }
        }
    }
}

// Reinterpret an 8-bit E4M3 storage byte as f32 via `__nv_cvt_fp8_to_halfraw` (never `__nv_fp8_e4m3(uint8_t)`!).
__device__ __forceinline__ float fp8_e4m3_bits_to_f32(uint8_t bits) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
}

// Dequantize + interleave two packed E4M3+scale buffers (`left`, `right`) directly into `[rows, 2*half_cols]` f16.
__global__ void dequant_interleave_e4m3_to_f16_k(const uint8_t* __restrict__ left_packed,
                                                 const uint8_t* __restrict__ right_packed,
                                                 __half* __restrict__ dst_f16,
                                                 int rows,
                                                 int half_cols) {
    const int r = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (r >= rows || c >= half_cols) return;
    const float sl = reinterpret_cast<const float*>(left_packed + (size_t)rows * half_cols)[r];
    const float sr = reinterpret_cast<const float*>(right_packed + (size_t)rows * half_cols)[r];
    const uint8_t* ql = left_packed + (size_t)r * half_cols + c;
    const uint8_t* qr = right_packed + (size_t)r * half_cols + c;
    __half* dl = dst_f16 + (size_t)r * (2 * half_cols) + c;
    __half* dr = dl + half_cols;
    if (c + 3 < half_cols) {
        const uint32_t pl = *reinterpret_cast<const uint32_t*>(ql);
        const uint32_t pr = *reinterpret_cast<const uint32_t*>(qr);
        const float l0 = fp8_e4m3_bits_to_f32((uint8_t)(pl & 0xff)) * sl;
        const float l1 = fp8_e4m3_bits_to_f32((uint8_t)((pl >> 8) & 0xff)) * sl;
        const float l2 = fp8_e4m3_bits_to_f32((uint8_t)((pl >> 16) & 0xff)) * sl;
        const float l3 = fp8_e4m3_bits_to_f32((uint8_t)((pl >> 24) & 0xff)) * sl;
        const float r0 = fp8_e4m3_bits_to_f32((uint8_t)(pr & 0xff)) * sr;
        const float r1 = fp8_e4m3_bits_to_f32((uint8_t)((pr >> 8) & 0xff)) * sr;
        const float r2 = fp8_e4m3_bits_to_f32((uint8_t)((pr >> 16) & 0xff)) * sr;
        const float r3 = fp8_e4m3_bits_to_f32((uint8_t)((pr >> 24) & 0xff)) * sr;
        const __half2 la = __floats2half2_rn(l0, l1), lb = __floats2half2_rn(l2, l3);
        const __half2 ra = __floats2half2_rn(r0, r1), rb = __floats2half2_rn(r2, r3);
        *reinterpret_cast<uint2*>(dl) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&la), *reinterpret_cast<const uint32_t*>(&lb));
        *reinterpret_cast<uint2*>(dr) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ra), *reinterpret_cast<const uint32_t*>(&rb));
    } else {
        for (int j = 0; c + j < half_cols && j < 4; ++j) {
            dl[j] = __float2half(fp8_e4m3_bits_to_f32(ql[j]) * sl);
            dr[j] = __float2half(fp8_e4m3_bits_to_f32(qr[j]) * sr);
        }
    }
}

// Single-pass scatter + row-amax FP8 E4M3 packer for prefill `moe_part` (`20.016 MiB` vs `40 MiB` f16 / `80 MiB` f32!).
// Packs `[rows * h bytes E4M3 | rows * 4 bytes f32 per-row scale]` in one contiguous buffer (h = 5120 -> 5 float4/thread).
__global__ void scatter_local_e4m3_k(const float* __restrict__ shared_partial_f32,
                                     const __half* __restrict__ yp,
                                     const int* __restrict__ picks,
                                     const int* __restrict__ pinv,
                                     const __half* __restrict__ wpack,
                                     uint8_t* __restrict__ dst_packed,
                                     int rows,
                                     int topk,
                                     int h,
                                     int e_lo,
                                     int e_hi,
                                     int e_stride,
                                     GbOwnMask own_mask) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int* pv = pinv + (size_t)r * topk;
    const int* pk = picks + (size_t)r * topk;
    int ps[6];
    float ws[6];
    if (topk == 6 && h == 5120) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int e = pk[k];
            const bool mine = expert_owned_m(e, e_lo, e_hi, e_stride, own_mask);
            const int p = pv[k];
            ps[k] = mine ? p : -1;
            ws[k] = mine ? __half2float(wpack[p]) : 0.0f;
        }
        // 5120 / (256 * 4) = 5 chunks of 4 floats per thread -> hold all 20 floats in registers (single global pass!)
        float vals[5][4];
        float amax = 0.0f;
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int d0 = (t * 256 + threadIdx.x) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (shared_partial_f32 != nullptr) {
                const float4 sh = *reinterpret_cast<const float4*>(shared_partial_f32 + (size_t)r * h + d0);
                acc[0] = sh.x;
                acc[1] = sh.y;
                acc[2] = sh.z;
                acc[3] = sh.w;
            }
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (ps[k] < 0) continue;
                const uint2 uy = __ldg(reinterpret_cast<const uint2*>(yp + (size_t)ps[k] * h + d0));
                const float2 ya = __half22float2(*reinterpret_cast<const __half2*>(&uy.x));
                const float2 yb = __half22float2(*reinterpret_cast<const __half2*>(&uy.y));
                acc[0] = fmaf(ws[k], ya.x, acc[0]);
                acc[1] = fmaf(ws[k], ya.y, acc[1]);
                acc[2] = fmaf(ws[k], yb.x, acc[2]);
                acc[3] = fmaf(ws[k], yb.y, acc[3]);
            }
            vals[t][0] = acc[0];
            vals[t][1] = acc[1];
            vals[t][2] = acc[2];
            vals[t][3] = acc[3];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(acc[0]), fabsf(acc[1])), fmaxf(fabsf(acc[2]), fabsf(acc[3]))));
        }
        const float row_max = block_max_256(amax);
        const float scale = (row_max > 0.0f) ? (row_max / 448.0f) : 1.0f;
        const float inv_s = (row_max > 0.0f) ? (448.0f / row_max) : 0.0f;
        if (threadIdx.x == 0) {
            reinterpret_cast<float*>(dst_packed + (size_t)rows * h)[r] = scale;
        }
        uint8_t* out = dst_packed + (size_t)r * h;
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int d0 = (t * 256 + threadIdx.x) * 4;
            const __nv_fp8_storage_t q0 = __nv_cvt_float_to_fp8(vals[t][0] * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q1 = __nv_cvt_float_to_fp8(vals[t][1] * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q2 = __nv_cvt_float_to_fp8(vals[t][2] * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t q3 = __nv_cvt_float_to_fp8(vals[t][3] * inv_s, __NV_SATFINITE, __NV_E4M3);
            const uint32_t packed = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
            *reinterpret_cast<uint32_t*>(out + d0) = packed;
        }
        return;
    }
    // Generic fallback for any other (topk, h)
    float amax = 0.0f;
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = shared_partial_f32 ? shared_partial_f32[(size_t)r * h + d] : 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (expert_owned_m(pk[k], e_lo, e_hi, e_stride, own_mask)) {
                const int p = pv[k];
                acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
            }
        }
        amax = fmaxf(amax, fabsf(acc));
    }
    const float row_max = block_max_256(amax);
    const float scale = (row_max > 0.0f) ? (row_max / 448.0f) : 1.0f;
    const float inv_s = (row_max > 0.0f) ? (448.0f / row_max) : 0.0f;
    if (threadIdx.x == 0) {
        reinterpret_cast<float*>(dst_packed + (size_t)rows * h)[r] = scale;
    }
    uint8_t* out = dst_packed + (size_t)r * h;
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float acc = shared_partial_f32 ? shared_partial_f32[(size_t)r * h + d] : 0.0f;
        for (int k = 0; k < topk; ++k) {
            if (expert_owned_m(pk[k], e_lo, e_hi, e_stride, own_mask)) {
                const int p = pv[k];
                acc = fmaf(__half2float(wpack[p]), __half2float(yp[(size_t)p * h + d]), acc);
            }
        }
        out[d] = (uint8_t)__nv_cvt_float_to_fp8(acc * inv_s, __NV_SATFINITE, __NV_E4M3);
    }
}

// Symmetric finalize for prefill/decode E4M3 `moe_part` swap: unpacks `r0` + `r1` E4M3+scale (+ optional `shared_f16`).
__global__ void finalize_moe_part_e4m3_k(const uint8_t* __restrict__ r0_packed,
                                         const uint8_t* __restrict__ r1_packed,
                                         __half* __restrict__ shared_out_f16,
                                         float* __restrict__ moe_out_f32,
                                         int rows,
                                         int h,
                                         int add_shared_f16) {
    const int r = blockIdx.y;
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (r >= rows || d >= h) return;
    const float s0 = reinterpret_cast<const float*>(r0_packed + (size_t)rows * h)[r];
    const float s1 = reinterpret_cast<const float*>(r1_packed + (size_t)rows * h)[r];
    const size_t off = (size_t)r * h + d;
    if (d + 3 < h) {
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(r0_packed + off);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(r1_packed + off);
        float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
        if (add_shared_f16) {
            const uint2 us = *reinterpret_cast<const uint2*>(shared_out_f16 + off);
            const float2 as = __half22float2(*reinterpret_cast<const __half2*>(&us.x));
            const float2 bs = __half22float2(*reinterpret_cast<const __half2*>(&us.y));
            sh0 = as.x; sh1 = as.y; sh2 = bs.x; sh3 = bs.y;
        }
        const float v0 = (fp8_e4m3_bits_to_f32((uint8_t)(p0 & 0xff)) * s0 +
                          fp8_e4m3_bits_to_f32((uint8_t)(p1 & 0xff)) * s1) + sh0;
        const float v1 = (fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 8) & 0xff)) * s0 +
                          fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 8) & 0xff)) * s1) + sh1;
        const float v2 = (fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 16) & 0xff)) * s0 +
                          fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 16) & 0xff)) * s1) + sh2;
        const float v3 = (fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 24) & 0xff)) * s0 +
                          fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 24) & 0xff)) * s1) + sh3;
        *reinterpret_cast<float4*>(moe_out_f32 + off) = make_float4(v0, v1, v2, v3);
        const __half2 ha = __floats2half2_rn(v0, v1);
        const __half2 hb = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(shared_out_f16 + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
    } else {
        for (int j = 0; d + j < h && j < 4; ++j) {
            const float sh = add_shared_f16 ? __half2float(shared_out_f16[off + j]) : 0.0f;
            const float v = (fp8_e4m3_bits_to_f32(r0_packed[off + j]) * s0 +
                             fp8_e4m3_bits_to_f32(r1_packed[off + j]) * s1) + sh;
            moe_out_f32[off + j] = v;
            shared_out_f16[off + j] = __float2half(v);
        }
    }
}

// Elementwise symmetric sum of two packed row-scaled E4M3 buffers into f16 (`out = f16(r0*s0 + r1*s1)`) for wo_b E4M3 K-split.
__global__ void add_e4m3_pair_to_f16_k(const uint8_t* __restrict__ r0_packed,
                                       const uint8_t* __restrict__ r1_packed,
                                       __half* __restrict__ out_f16,
                                       int rows,
                                       int h) {
    const int r = blockIdx.y;
    const int d = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (r >= rows || d >= h) return;
    const float s0 = reinterpret_cast<const float*>(r0_packed + (size_t)rows * h)[r];
    const float s1 = reinterpret_cast<const float*>(r1_packed + (size_t)rows * h)[r];
    const size_t off = (size_t)r * h + d;
    if (d + 3 < h) {
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(r0_packed + off);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(r1_packed + off);
        const float v0 = fp8_e4m3_bits_to_f32((uint8_t)(p0 & 0xff)) * s0 + fp8_e4m3_bits_to_f32((uint8_t)(p1 & 0xff)) * s1;
        const float v1 = fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 8) & 0xff)) * s0 + fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 8) & 0xff)) * s1;
        const float v2 = fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 16) & 0xff)) * s0 + fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 16) & 0xff)) * s1;
        const float v3 = fp8_e4m3_bits_to_f32((uint8_t)((p0 >> 24) & 0xff)) * s0 + fp8_e4m3_bits_to_f32((uint8_t)((p1 >> 24) & 0xff)) * s1;
        const __half2 ha = __floats2half2_rn(v0, v1);
        const __half2 hb = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(out_f16 + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
    } else {
        for (int j = 0; d + j < h && j < 4; ++j) {
            out_f16[off + j] = __float2half(fp8_e4m3_bits_to_f32(r0_packed[off + j]) * s0 +
                                            fp8_e4m3_bits_to_f32(r1_packed[off + j]) * s1);
        }
    }
}

// Elementwise symmetric sum of two f16 vectors into f16 (`out = f16(f32(r0) + f32(r1))`) for wo_b f16 K-split.
__global__ void add_f16_pair_k(const __half* __restrict__ r0_f16,
                               const __half* __restrict__ r1_f16,
                               __half* __restrict__ out_f16,
                               size_t count) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        const uint2 u0 = *reinterpret_cast<const uint2*>(r0_f16 + i);
        const uint2 u1 = *reinterpret_cast<const uint2*>(r1_f16 + i);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        const __half2 ha = __floats2half2_rn(a0.x + a1.x, a0.y + a1.y);
        const __half2 hb = __floats2half2_rn(b0.x + b1.x, b0.y + b1.y);
        *reinterpret_cast<uint2*>(out_f16 + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
    } else {
        for (size_t j = i; j < count && j < i + 4; ++j) {
            out_f16[j] = __float2half(__half2float(r0_f16[j]) + __half2float(r1_f16[j]));
        }
    }
}

// Interleave `[rows, half_cols]` f16 left + right halves directly into `[rows, 2 * half_cols]` f32 logits
// (used by TP2 vocab-sharded DSpark `lm_head_exl3` so Markov walk / top-K read exact full f32 logits).
__global__ void interleave_f16_to_f32_k(const __half* __restrict__ left,
                                        const __half* __restrict__ right,
                                        float* __restrict__ dst,
                                        int rows,
                                        int half_cols) {
    const int r = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (r >= rows || c >= half_cols) return;
    const size_t src_off = (size_t)r * half_cols + c;
    const size_t dst_l = (size_t)r * (2 * half_cols) + c;
    const size_t dst_r = dst_l + half_cols;
    if (c + 3 < half_cols) {
        const uint2 ul = *reinterpret_cast<const uint2*>(left + src_off);
        const uint2 ur = *reinterpret_cast<const uint2*>(right + src_off);
        const float2 la = __half22float2(*reinterpret_cast<const __half2*>(&ul.x));
        const float2 lb = __half22float2(*reinterpret_cast<const __half2*>(&ul.y));
        const float2 ra = __half22float2(*reinterpret_cast<const __half2*>(&ur.x));
        const float2 rb = __half22float2(*reinterpret_cast<const __half2*>(&ur.y));
        *reinterpret_cast<float4*>(dst + dst_l) = make_float4(la.x, la.y, lb.x, lb.y);
        *reinterpret_cast<float4*>(dst + dst_r) = make_float4(ra.x, ra.y, rb.x, rb.y);
    } else {
        for (int j = 0; c + j < half_cols && j < 4; ++j) {
            dst[dst_l + j] = __half2float(left[src_off + j]);
            dst[dst_r + j] = __half2float(right[src_off + j]);
        }
    }
}

// Finalize post-allreduce `[count]` f32 MoE sum: optionally add replicated `shared_f16` into `moe_out_f32`,
// and mirror the final f32 values as f16 into `out_f16` (s.sub_out) for Op::HcPost.
__global__ void finalize_moe_part_k(float* __restrict__ moe_out_f32,
                                    __half* __restrict__ shared_out_f16,
                                    int add_shared_f16,
                                    size_t count) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        float4 v = *reinterpret_cast<const float4*>(moe_out_f32 + i);
        if (add_shared_f16) {
            const uint2 us = *reinterpret_cast<const uint2*>(shared_out_f16 + i);
            const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&us.x));
            const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&us.y));
            v.x += sa.x;
            v.y += sa.y;
            v.z += sb.x;
            v.w += sb.y;
            *reinterpret_cast<float4*>(moe_out_f32 + i) = v;
        }
        const __half2 ha = __floats2half2_rn(v.x, v.y);
        const __half2 hb = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(shared_out_f16 + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb));
    } else {
        for (size_t j = i; j < count && j < i + 4; ++j) {
            float v = moe_out_f32[j];
            if (add_shared_f16) {
                v += __half2float(shared_out_f16[j]);
                moe_out_f32[j] = v;
            }
            shared_out_f16[j] = __float2half(v);
        }
    }
}

}  // namespace

GB_EXPORT size_t gb_dsv4_moe_fast_ws_bytes(int slots, int h, int inter) {
    const size_t z_slots = (slots <= 96) ? (size_t)slots : 96;
    return align256_sz((size_t)slots * 4) + 256 + align256_sz((size_t)slots * 4)
         + align256_sz((size_t)2 * slots * h * 2)
         + align256_sz((size_t)4 * z_slots * inter * 4);
}

GB_EXPORT int gb_dsv4_moe_fast_experts(const void* hidden_in,
                                       void* shared_f16,
                                       const int* picks,
                                       const void* wts,
                                       void* moe_out_f32,
                                       const void* descs,
                                       int* counts,
                                       int* offsets,
                                       int* perm,
                                       int* pinv,
                                       void* wpack,
                                       void* xh_w2,
                                       void* y,
                                       void* ws,
                                       size_t ws_bytes,
                                       int rows,
                                       int topk,
                                       int h,
                                       int inter,
                                       int n_exp,
                                       int gemm_only,
                                       float limit,
                                       void* stream) {
    const int slots = rows * topk;
    if (rows <= 0 || topk <= 0 || h <= 0 || inter <= 0 || (h % 128) != 0 || (inter % 128) != 0) return ERR_INVALID;
    if (((h / 16) % 8) != 0 || ((inter / 16) % 4) != 0) return ERR_INVALID;
    const bool use_gemv = (rows <= 16) && !gemm_only;
    const size_t z_slots = use_gemv ? (size_t)slots : 0;
    const size_t min_ws = align256_sz((size_t)slots * 4) + 256 + align256_sz((size_t)slots * 4)
                        + align256_sz((size_t)2 * slots * h * 2)
                        + align256_sz(4 * z_slots * (size_t)inter * 4);
    if (ws_bytes < min_ws) return ERR_INVALID;

    cudaStream_t st = gb_stream(stream);
    char* wptr = static_cast<char*>(ws);
    int* active_e = reinterpret_cast<int*>(wptr);
    wptr += align256_sz((size_t)slots * 4);
    int* n_active = reinterpret_cast<int*>(wptr);
    wptr += 256;
    int* slot_e = reinterpret_cast<int*>(wptr);
    wptr += align256_sz((size_t)slots * 4);
    __half* xh_w13 = reinterpret_cast<__half*>(wptr);
    wptr += align256_sz((size_t)2 * slots * h * 2);
    float* z_w13 = reinterpret_cast<float*>(wptr);

    // Prefill tiles a routed expert into 128-row blocks (MT = 8): at 4096-8192 prompt rows an expert carries ~64-128
    // tokens, and a 64-row block split it into 2 CTAs that each streamed and decoded the same trellis. For decode
    // (`rows = 2..16`), keep `step_r = 4` (`MAX_R = 4`, 8 KiB smem -> full 5-CTA/SM occupancy on sm_121; 99.9% of
    // active experts at 384 experts have cnt <= 4, eliminating the +6 ms MAX_R=8 cliff at rows >= 5!).
    const int step_r = use_gemv ? ((rows == 1) ? 1 : 4) : 128;
    const GbOwnMask no_mask = make_own_mask(nullptr);
    group_fast_launch(picks, (const u16*)wts, counts, offsets, perm, pinv, (u16*)wpack, active_e, n_active, slot_e,
                      slots, n_exp, step_r, 0, -1, 1, no_mask, st);

    const Dsv4ExpertDesc* d_ptr = reinterpret_cast<const Dsv4ExpertDesc*>(descs);
    const dim3 g_rot13((unsigned)slots, (unsigned)((h / 128 + 3) / 4));
    gbp_pdl::launch_pdl(pdl_dsv4(), gather_rot_in_w13_k, g_rot13, dim3(128), 0, st,
                        (const __half*)hidden_in, perm, slot_e, d_ptr, xh_w13, slots, topk, h, 0, 0x7fffffff, 1, no_mask);

    const bool fuse_w13 = false;
    const int sk_13 = use_gemv ? 2 : 1;
    const unsigned max_act_e = (unsigned)min(slots, n_exp + slots / step_r);
    const dim3 g_gemv13((unsigned)(inter / 128), (unsigned)(2 * sk_13), max_act_e);
    const dim3 g_gemv13_fused((unsigned)(inter / 128), 1u, max_act_e);
    const dim3 g_gemm13((unsigned)(inter / 128), 2u, max_act_e);
    const dim3 g_act((unsigned)slots, (unsigned)((inter / 128 + 3) / 4));
    const dim3 g_gemv2((unsigned)(h / 128), 1, max_act_e);
    if (use_gemv && rows == 1) {
        grouped_gemv_w13_k<1><<<g_gemv13, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, z_w13, nullptr, limit, slots, h, inter, sk_13);
        rot_out_swiglu_rot_in_w2_k<<<g_act, 128, 0, st>>>(z_w13, slot_e, d_ptr, (__half*)xh_w2, slots, inter, sk_13, limit);
        grouped_gemv_w2_k<1><<<g_gemv2, 128, 0, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    } else if (use_gemv && rows <= 16) {
        if (fuse_w13) {
            grouped_gemv_w13_k<4, true><<<g_gemv13_fused, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, nullptr, (__half*)xh_w2, limit, slots, h, inter, 1);
        } else {
            grouped_gemv_w13_k<4><<<g_gemv13, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, z_w13, nullptr, limit, slots, h, inter, sk_13);
            rot_out_swiglu_rot_in_w2_k<<<g_act, 128, 0, st>>>(z_w13, slot_e, d_ptr, (__half*)xh_w2, slots, inter, sk_13, limit);
        }
        grouped_gemv_w2_k<4><<<g_gemv2, 128, 0, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    } else {
        ensure_wide_gemm_smem();
        grouped_gemm_w13_kd<8><<<g_gemm13, 256, kGemmRingCap, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, (__half*)y, slots, h, inter);
        swiglu_rot_in_w2_half_k<<<g_act, 128, 0, st>>>((const __half*)y, slot_e, d_ptr, (__half*)xh_w2, slots, inter, limit);
        grouped_gemm_w2_kd<8><<<g_gemv2, 256, kGemmRingCap, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    }

    const dim3 g_scat((unsigned)rows, use_gemv ? (unsigned)((h + 1023) / 1024) : 1u);
    gbp_pdl::launch_pdl(pdl_dsv4(), scatter_k, g_scat, dim3(256), 0, st,
                        (const __half*)shared_f16, (const __half*)y, pinv, (const __half*)wpack,
                        (float*)moe_out_f32, (__half*)shared_f16, topk, h);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_fast_experts_tp_pre(const void* hidden_in,
                                              const int* picks,
                                              const void* wts,
                                              const void* descs,
                                              int* counts,
                                              int* offsets,
                                              int* perm,
                                              int* pinv,
                                              void* wpack,
                                              void* xh_w2,
                                              void* y,
                                              void* ws,
                                              size_t ws_bytes,
                                              int rows,
                                              int topk,
                                              int h,
                                              int inter,
                                              int n_exp,
                                              int e_lo,
                                              int e_hi,
                                              int e_stride,
                                              const uint64_t* own_mask_ptr,
                                              int gemm_only,
                                              float limit,
                                              void* stream) {
    const int slots = rows * topk;
    if (rows <= 0 || topk <= 0 || h <= 0 || inter <= 0 || (h % 128) != 0 || (inter % 128) != 0) return ERR_INVALID;
    if (((h / 16) % 8) != 0 || ((inter / 16) % 4) != 0) return ERR_INVALID;
    if (e_stride <= 0 || e_lo < 0 || e_hi < e_lo || e_hi > n_exp) return ERR_INVALID;
    const bool use_gemv = (rows <= 16) && !gemm_only;
    const size_t z_slots = use_gemv ? (size_t)slots : 0;
    const size_t min_ws = align256_sz((size_t)slots * 4) + 256 + align256_sz((size_t)slots * 4)
                        + align256_sz((size_t)2 * slots * h * 2)
                        + align256_sz(4 * z_slots * (size_t)inter * 4);
    if (ws_bytes < min_ws) return ERR_INVALID;

    cudaStream_t st = gb_stream(stream);
    char* wptr = static_cast<char*>(ws);
    int* active_e = reinterpret_cast<int*>(wptr);
    wptr += align256_sz((size_t)slots * 4);
    int* n_active = reinterpret_cast<int*>(wptr);
    wptr += 256;
    int* slot_e = reinterpret_cast<int*>(wptr);
    wptr += align256_sz((size_t)slots * 4);
    __half* xh_w13 = reinterpret_cast<__half*>(wptr);
    wptr += align256_sz((size_t)2 * slots * h * 2);
    float* z_w13 = reinterpret_cast<float*>(wptr);

    // Prefill tiles a routed expert into 128-row blocks (MT = 8); decode (`rows = 2..16`) stays on `MAX_R = 4`
    // (8 KiB smem -> full 5-CTA/SM occupancy on sm_121) and fuses w1+w3+SwiGLU+rot_in_w2 for `rows >= 3`!
    const int step_r = use_gemv ? ((rows == 1) ? 1 : 4) : 128;
    const GbOwnMask own_mask = make_own_mask(own_mask_ptr);
    group_fast_launch(picks, (const u16*)wts, counts, offsets, perm, pinv, (u16*)wpack, active_e, n_active, slot_e,
                      slots, n_exp, step_r, e_lo, e_hi, e_stride, own_mask, st);

    const Dsv4ExpertDesc* d_ptr = reinterpret_cast<const Dsv4ExpertDesc*>(descs);
    const dim3 g_rot13((unsigned)slots, (unsigned)((h / 128 + 3) / 4));
    gbp_pdl::launch_pdl(pdl_dsv4(), gather_rot_in_w13_k, g_rot13, dim3(128), 0, st,
                        (const __half*)hidden_in, perm, slot_e, d_ptr, xh_w13, slots, topk, h, e_lo, e_hi, e_stride, own_mask);

    const bool fuse_w13 = false;
    const int sk_13 = use_gemv ? 2 : 1;
    int own_exp = max(1, (e_stride <= 1) ? (e_hi - e_lo) : ((e_hi - e_lo + e_stride - 1) / e_stride));
    if (own_mask.use_mask) {
        int pop = 0;
        for (int i = 0; i < 6; ++i) pop += __builtin_popcountll(own_mask.w[i]);
        own_exp = max(1, pop);
    }
    const unsigned max_act_e = (unsigned)min(slots, own_exp + slots / step_r);
    const dim3 g_gemv13((unsigned)(inter / 128), (unsigned)(2 * sk_13), max_act_e);
    const dim3 g_gemv13_fused((unsigned)(inter / 128), 1u, max_act_e);
    const dim3 g_gemm13((unsigned)(inter / 128), 2u, max_act_e);
    const dim3 g_act((unsigned)slots, (unsigned)((inter / 128 + 3) / 4));
    const dim3 g_gemv2((unsigned)(h / 128), 1, max_act_e);
    if (use_gemv && rows == 1) {
        grouped_gemv_w13_k<1><<<g_gemv13, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, z_w13, nullptr, limit, slots, h, inter, sk_13);
        rot_out_swiglu_rot_in_w2_k<<<g_act, 128, 0, st>>>(z_w13, slot_e, d_ptr, (__half*)xh_w2, slots, inter, sk_13, limit, e_lo, e_hi, e_stride, own_mask);
        grouped_gemv_w2_k<1><<<g_gemv2, 128, 0, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    } else if (use_gemv && rows <= 16) {
        if (fuse_w13) {
            grouped_gemv_w13_k<4, true><<<g_gemv13_fused, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, nullptr, (__half*)xh_w2, limit, slots, h, inter, 1);
        } else {
            grouped_gemv_w13_k<4><<<g_gemv13, 128, 0, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, z_w13, nullptr, limit, slots, h, inter, sk_13);
            rot_out_swiglu_rot_in_w2_k<<<g_act, 128, 0, st>>>(z_w13, slot_e, d_ptr, (__half*)xh_w2, slots, inter, sk_13, limit, e_lo, e_hi, e_stride, own_mask);
        }
        grouped_gemv_w2_k<4><<<g_gemv2, 128, 0, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    } else {
        ensure_wide_gemm_smem();
        grouped_gemm_w13_kd<8><<<g_gemm13, 256, kGemmRingCap, st>>>(xh_w13, d_ptr, active_e, n_active, offsets, counts, (__half*)y, slots, h, inter);
        swiglu_rot_in_w2_half_k<<<g_act, 128, 0, st>>>((const __half*)y, slot_e, d_ptr, (__half*)xh_w2, slots, inter, limit, e_lo, e_hi, e_stride, own_mask);
        grouped_gemm_w2_kd<8><<<g_gemv2, 256, kGemmRingCap, st>>>((const __half*)xh_w2, d_ptr, active_e, n_active, offsets, counts, (__half*)y, inter, h);
    }
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_fast_experts_tp_post(void* shared_f16,
                                               const void* y,
                                               const void* y_peer,
                                               const int* offsets,
                                               const int* pinv,
                                               const void* wpack,
                                               void* moe_out_f32,
                                               int rows,
                                               int topk,
                                               int h,
                                               int e_lo,
                                               int e_hi,
                                               void* stream) {
    if (rows <= 0 || topk <= 0 || h <= 0) return ERR_INVALID;
    cudaStream_t st = gb_stream(stream);
    scatter_tp_k<<<(unsigned)rows, 256, 0, st>>>((const __half*)shared_f16, (const __half*)y, (const __half*)y_peer,
                                                 offsets, pinv, (const __half*)wpack, (float*)moe_out_f32,
                                                 (__half*)shared_f16, topk, h, e_lo, e_hi);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_interleave_o_halves(const void* left,
                                          const void* right,
                                          void* dst,
                                          int rows,
                                          int half_f16,
                                          void* stream) {
    if (rows <= 0 || half_f16 <= 0 || (half_f16 & 7) != 0) return ERR_INVALID;
    if (!al16(left) || !al16(right) || !al16(dst)) return ERR_INVALID;
    const int half_u4 = half_f16 / 8;
    const dim3 grid((unsigned)((half_u4 + 255) / 256), (unsigned)rows);
    interleave_o_halves_k<<<grid, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const uint4*>(left),
        reinterpret_cast<const uint4*>(right),
        reinterpret_cast<uint4*>(dst),
        rows,
        half_u4);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_reduce_sk_f32(const void* partials,
                                    void* out_f32,
                                    int sk_local,
                                    size_t count,
                                    void* stream) {
    if (sk_local <= 0 || count == 0 || !partials || !out_f32) return ERR_INVALID;
    const size_t n4 = (count + 3) / 4;
    const unsigned blocks = (unsigned)((n4 + 255) / 256);
    reduce_sk_f32_k<<<blocks, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const float*>(partials),
        reinterpret_cast<float*>(out_f32),
        sk_local,
        count);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_scatter_local(const void* shared_partial_f32,
                                        const void* y,
                                        const int* picks,
                                        const int* pinv,
                                        const void* wpack,
                                        void* part_out_f32,
                                        int rows,
                                        int topk,
                                        int h,
                                        int e_lo,
                                        int e_hi,
                                        int e_stride,
                                        const uint64_t* own_mask_ptr,
                                        void* stream) {
    if (rows <= 0 || topk <= 0 || h <= 0 || e_stride <= 0 || !y || !picks || !pinv || !wpack || !part_out_f32) {
        return ERR_INVALID;
    }
    const GbOwnMask own_mask = make_own_mask(own_mask_ptr);
    scatter_local_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const float*>(shared_partial_f32),
        reinterpret_cast<const __half*>(y),
        picks,
        pinv,
        reinterpret_cast<const __half*>(wpack),
        reinterpret_cast<float*>(part_out_f32),
        topk,
        h,
        e_lo,
        e_hi,
        e_stride,
        own_mask);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_scatter_local_f16(const void* shared_partial_f32,
                                            const void* y,
                                            const int* picks,
                                            const int* pinv,
                                            const void* wpack,
                                            void* part_out_f16,
                                            int rows,
                                            int topk,
                                            int h,
                                            int e_lo,
                                            int e_hi,
                                            int e_stride,
                                            const uint64_t* own_mask_ptr,
                                            void* stream) {
    if (rows <= 0 || topk <= 0 || h <= 0 || e_stride <= 0 || !y || !picks || !pinv || !wpack || !part_out_f16) {
        return ERR_INVALID;
    }
    const GbOwnMask own_mask = make_own_mask(own_mask_ptr);
    scatter_local_f16_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const float*>(shared_partial_f32),
        reinterpret_cast<const __half*>(y),
        picks,
        pinv,
        reinterpret_cast<const __half*>(wpack),
        reinterpret_cast<__half*>(part_out_f16),
        topk,
        h,
        e_lo,
        e_hi,
        e_stride,
        own_mask);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_finalize_part_f16(const void* r0_f16,
                                            const void* r1_f16,
                                            void* shared_out_f16,
                                            void* moe_out_f32,
                                            size_t count,
                                            int add_shared_f16,
                                            void* stream) {
    if (count == 0 || !r0_f16 || !r1_f16 || !shared_out_f16 || !moe_out_f32) return ERR_INVALID;
    const size_t n4 = (count + 3) / 4;
    const unsigned blocks = (unsigned)((n4 + 255) / 256);
    finalize_moe_part_f16_k<<<blocks, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const __half*>(r0_f16),
        reinterpret_cast<const __half*>(r1_f16),
        reinterpret_cast<__half*>(shared_out_f16),
        reinterpret_cast<float*>(moe_out_f32),
        count,
        add_shared_f16);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_quant_f16_to_e4m3_row(const void* src_f16,
                                            void* dst_packed,
                                            int rows,
                                            int cols,
                                            void* stream) {
    if (rows <= 0 || cols <= 0 || !src_f16 || !dst_packed) return ERR_INVALID;
    quant_f16_to_e4m3_row_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const __half*>(src_f16),
        reinterpret_cast<uint8_t*>(dst_packed),
        rows,
        cols);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_dequant_interleave_e4m3_to_f16(const void* left_packed,
                                                     const void* right_packed,
                                                     void* dst_f16,
                                                     int rows,
                                                     int half_cols,
                                                     void* stream) {
    if (rows <= 0 || half_cols <= 0 || !left_packed || !right_packed || !dst_f16) return ERR_INVALID;
    const int n4 = (half_cols + 3) / 4;
    const dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)rows);
    dequant_interleave_e4m3_to_f16_k<<<grid, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const uint8_t*>(left_packed),
        reinterpret_cast<const uint8_t*>(right_packed),
        reinterpret_cast<__half*>(dst_f16),
        rows,
        half_cols);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_scatter_local_f16_sh16(const void* shared_partial_f16,
                                                 const void* y,
                                                 const int* picks,
                                                 const int* pinv,
                                                 const void* wpack,
                                                 void* part_out_f16,
                                                 int rows,
                                                 int topk,
                                                 int h,
                                                 int e_lo,
                                                 int e_hi,
                                                 int e_stride,
                                                 const uint64_t* own_mask_ptr,
                                                 void* stream) {
    if (rows <= 0 || topk <= 0 || h <= 0 || e_stride <= 0 || !y || !picks || !pinv || !wpack || !part_out_f16) {
        return ERR_INVALID;
    }
    const GbOwnMask own_mask = make_own_mask(own_mask_ptr);
    scatter_local_f16_sh16_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const __half*>(shared_partial_f16),
        reinterpret_cast<const __half*>(y),
        picks,
        pinv,
        reinterpret_cast<const __half*>(wpack),
        reinterpret_cast<__half*>(part_out_f16),
        topk,
        h,
        e_lo,
        e_hi,
        e_stride,
        own_mask);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_scatter_local_e4m3(const void* shared_partial_f32,
                                             const void* y,
                                             const int* picks,
                                             const int* pinv,
                                             const void* wpack,
                                             void* dst_packed,
                                             int rows,
                                             int topk,
                                             int h,
                                             int e_lo,
                                             int e_hi,
                                             int e_stride,
                                             const uint64_t* own_mask_ptr,
                                             void* stream) {
    if (rows <= 0 || topk <= 0 || h <= 0 || e_stride <= 0 || !y || !picks || !pinv || !wpack || !dst_packed) {
        return ERR_INVALID;
    }
    const GbOwnMask own_mask = make_own_mask(own_mask_ptr);
    scatter_local_e4m3_k<<<(unsigned)rows, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const float*>(shared_partial_f32),
        reinterpret_cast<const __half*>(y),
        picks,
        pinv,
        reinterpret_cast<const __half*>(wpack),
        reinterpret_cast<uint8_t*>(dst_packed),
        rows,
        topk,
        h,
        e_lo,
        e_hi,
        e_stride,
        own_mask);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_finalize_part_e4m3(const void* r0_packed,
                                             const void* r1_packed,
                                             void* shared_out_f16,
                                             void* moe_out_f32,
                                             int rows,
                                             int h,
                                             int add_shared_f16,
                                             void* stream) {
    if (rows <= 0 || h <= 0 || !r0_packed || !r1_packed || !shared_out_f16 || !moe_out_f32) return ERR_INVALID;
    const int n4 = (h + 3) / 4;
    const dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)rows);
    finalize_moe_part_e4m3_k<<<grid, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const uint8_t*>(r0_packed),
        reinterpret_cast<const uint8_t*>(r1_packed),
        reinterpret_cast<__half*>(shared_out_f16),
        reinterpret_cast<float*>(moe_out_f32),
        rows,
        h,
        add_shared_f16);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_add_e4m3_pair_to_f16(const void* r0_packed,
                                           const void* r1_packed,
                                           void* out_f16,
                                           int rows,
                                           int h,
                                           void* stream) {
    if (rows <= 0 || h <= 0 || !r0_packed || !r1_packed || !out_f16) return ERR_INVALID;
    const int n4 = (h + 3) / 4;
    const dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)rows);
    add_e4m3_pair_to_f16_k<<<grid, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const uint8_t*>(r0_packed),
        reinterpret_cast<const uint8_t*>(r1_packed),
        reinterpret_cast<__half*>(out_f16),
        rows,
        h);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_add_f16_pair(const void* r0_f16,
                                   const void* r1_f16,
                                   void* out_f16,
                                   size_t count,
                                   void* stream) {
    if (count == 0 || !r0_f16 || !r1_f16 || !out_f16) return ERR_INVALID;
    const size_t n4 = (count + 3) / 4;
    const unsigned blocks = (unsigned)((n4 + 255) / 256);
    add_f16_pair_k<<<blocks, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const __half*>(r0_f16),
        reinterpret_cast<const __half*>(r1_f16),
        reinterpret_cast<__half*>(out_f16),
        count);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_interleave_f16_to_f32(const void* left_f16,
                                            const void* right_f16,
                                            void* dst_f32,
                                            int rows,
                                            int half_cols,
                                            void* stream) {
    if (rows <= 0 || half_cols <= 0 || !left_f16 || !right_f16 || !dst_f32) return ERR_INVALID;
    const int n4 = (half_cols + 3) / 4;
    const dim3 grid((unsigned)((n4 + 255) / 256), (unsigned)rows);
    interleave_f16_to_f32_k<<<grid, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<const __half*>(left_f16),
        reinterpret_cast<const __half*>(right_f16),
        reinterpret_cast<float*>(dst_f32),
        rows,
        half_cols);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_dsv4_moe_finalize_part(void* moe_out_f32,
                                        void* shared_out_f16,
                                        int add_shared_f16,
                                        size_t count,
                                        void* stream) {
    if (count == 0 || !moe_out_f32 || !shared_out_f16) return ERR_INVALID;
    const size_t n4 = (count + 3) / 4;
    const unsigned blocks = (unsigned)((n4 + 255) / 256);
    finalize_moe_part_k<<<blocks, 256, 0, gb_stream(stream)>>>(
        reinterpret_cast<float*>(moe_out_f32),
        reinterpret_cast<__half*>(shared_out_f16),
        add_shared_f16,
        count);
    return GB_CHECK_LAUNCH();
}
