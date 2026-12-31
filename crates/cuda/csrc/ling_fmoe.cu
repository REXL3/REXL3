// ling_fmoe.cu — Ling-owned FrostMoE decode (bailing_moe_v3 / Ling-3.1), bit-identical to fmoe.cu.
//
// This file is the decode machinery of `fmoe.cu` (route, gate/up, down) with two Ling-owned changes, and is
// registered as a Ling-owned file (bailing_moe_v3 scope), so `fmoe.cu` stays untouched for the other 7 families:
//
//  * ling_route_group_kernel: the group-limited noaux_tc router with each lane's 16 experts' sigmoid score su[i]
//    and biased score sb[i] cached ONCE per token in read-only registers (the same math as fmoe::p_route_group_kernel
//    lines 1289..1345, fed through fmoe::route_group_kernel's single-CTA structure): 1x expf per expert instead of
//    the legacy 9x reload, STACK 0 / LOCAL 0, and 0 bit diffs.
//
//  * ling_router_and_route_group_kernel: the decode router GEMV (logits [T][512] fp32) and the group-limited route
//    kernel fused into ONE launch (grid 64 x 256, one output column a warp by default, or the 32-CTA x two-column
//    form with REXL3_LING_ROUTER_64=0; the last CTA to finish, via a self-resetting atomic counter in the workspace,
//    runs the routing body). The GEMV per column is bit-identical to ling_bf16_linear_f32_kernel, so the route
//    buffer keeps its bits.
//  * ling_gate_up_kernel (the 4-CTA/SM global-partial kernel) and ling_down_kernel self-reset their atomic counters
//    when the last warp finishes, so no zero_i32 launches are needed (workspace contract: zeroed once at allocation).
//    Their trellis reads go through ld_trellis_u32 (L2::evict_first streaming hint, opt-in via REXL3_LING_FMOE_EVICT=1,
//    sm_80+) and, for K2 = 2, 3, 4 (95.7% of Ling-3.3-Flash's routed experts), the coalesced warp-shuffle row loader
//    (run_tiles SHUF). For decode with T >= 2 the T-specialized ling_gate_up_fused_kernel (CTA-fused gate/up, shared
//    sum, no global part[]) and ling_down_nosplit_kernel (one warp owns all KCD chunks, no global partd[]) replace
//    the split-K kernels, keeping the legacy ascending-kc fp32 sum order bit for bit (see REXL3_LING_FMOE_OPT below).
//
// Everything else (route_kernel, gate_up_kernel, down_kernel, the workspace layout) is a verbatim copy of the
// fmoe.cu kernels, renamed ling_* so the translation unit links beside fmoe.cu.

#include "common.cuh"
#include "exl3_linear_decode.cuh"
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lingfmoe {

constexpr int GT = 8;             // tokens a group (mma n8)
constexpr int WARPS = 4;          // warps a block
constexpr float RS128 = 0.088388347648318440f;   // 1 / sqrt(128)
constexpr float MUL1_SCALE = 1774.0f / 262144.0f; // fp16 0x1EEE
constexpr float MUL1_BIAS = -10.3828125f;         // fp16 0xC931
constexpr uint32_t MUL1_MUL = 0x83DCD12Du;
// Route buffer: int32 words. hdr[0] = groups U, hdr[1] = entries E, hdr[2] = tokens T, hdr[3] = entries a token.
// ---------------------------------------------------------------------------------------------------------------
struct Route {
    int* hdr;
    int* g_exp;   // [emax] expert of group
    int* g_ntok;  // [emax] tokens of group (1..8)
    int* g_off;   // [emax] first entry slot of group
    int* s_tok;   // [emax] token of entry slot
    float* s_w;   // [emax] routing weight of entry slot
    int* e_slot;  // [emax] (token * per_tok + k) -> entry slot
};

__host__ __device__ inline Route route_view(void* base, int emax) {
    int* p = static_cast<int*>(base);
    Route r;
    r.hdr = p;
    r.g_exp = p + 4;
    r.g_ntok = r.g_exp + emax;
    r.g_off = r.g_ntok + emax;
    r.s_tok = r.g_off + emax;
    r.s_w = reinterpret_cast<float*>(r.s_tok + emax);
    r.e_slot = reinterpret_cast<int*>(r.s_w + emax);
    return r;
}

inline size_t route_bytes(int emax) { return (size_t)(4 + 6 * emax) * 4; }
// Device helpers
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// D = A (16x16 f16, row) * B (16x8 f16, col) + D, fp32 accumulate.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unnormalized Sylvester Hadamard of 128 values spread 4 a lane (element 4 * lane + i).
__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
}

__device__ __forceinline__ void ld_bf16x4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void ld_bf16x4_g(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void ld_f16x4(const half* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void st_f16x4(half* p, const float (&v)[4]) {
    uint2 u;
    u.x = h2u(v[0], v[1]);
    u.y = h2u(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = u;
}

// The rmsnorm bit helpers of ling_kda_proj_fused.cu (the exact `ling_norm_rot_in_{triple,pair,single}_kernel`
// math runs explicit RN intrinsics; every expression is a lone multiply/add, so no FMA can form under this TU's
// default fmad=true either).
__device__ __forceinline__ float lpf_bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t lpf_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void lpf_unpack8(const uint4& u, float (&f)[8]) {
    f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t lpf_pack2(float a, float b) {
    return (uint32_t)lpf_f2bf(a) | ((uint32_t)lpf_f2bf(b) << 16);
}
__device__ __forceinline__ uint4 lpf_pack8(const float (&f)[8]) {
    uint4 u;
    u.x = lpf_pack2(f[0], f[1]); u.y = lpf_pack2(f[2], f[3]);
    u.z = lpf_pack2(f[4], f[5]); u.w = lpf_pack2(f[6], f[7]);
    return u;
}
__device__ __forceinline__ float lpf_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ void st_bf16x4(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }
template <int K2>
struct GeoK {
    static constexpr int NW = 4 * K2;                 // 32-bit words a tile
    static constexpr int NL = gbx::lane_words<K2>();  // words a lane's 8 windows span
};

// First word and bit offset (from that word's MSB) of lane's first window.
template <int K2>
__device__ __forceinline__ void lane_origin(int lane, int& i0, int& off0) {
    constexpr int RING = 32 * GeoK<K2>::NW;
    const int s0 = (gbx::stream_end<K2>(8 * lane) - 16 + RING) % RING;
    i0 = s0 >> 5;
    off0 = s0 & 31;
}

// L2 evict-first streaming load of one 32-bit trellis word. The same ld.global.nc read as __ldg; the cache policy
// is a hint and cannot change the loaded bits. Precondition: `p` points into immutable global weight memory (never
// written during the kernel), so no "memory" clobber is needed. createpolicy + ld.global.nc.L2::cache_hint needs
// sm_80+; the bare `ld.global.nc.L2::evict_first` spelling is not valid PTX below sm_100. Older archs take __ldg.
// Same form as fmoe.cu's ldg_evict_first (verified there on sm_89 / sm_121).
template <bool EF>
__device__ __forceinline__ uint32_t ld_trellis_u32(const uint32_t* p) {
    if constexpr (EF) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t v;
        asm("{\n\t"
            ".reg .b64 pol, addr;\n\t"
            "cvta.to.global.u64 addr, %1;\n\t"
            "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
            "ld.global.nc.L2::cache_hint.b32 %0, [addr], pol;\n\t"
            "}"
            : "=r"(v)
            : "l"(p));
        return v;
#else
        return __ldg(p);
#endif
    } else {
        return __ldg(p);
    }
}

template <int K2, bool EF = false>
__device__ __forceinline__ void tile_load(const uint32_t* __restrict__ tile, int i0, uint32_t (&w)[GeoK<K2>::NL]) {
#pragma unroll
    for (int q = 0; q < GeoK<K2>::NL; ++q) {
        int idx = i0 + q;
        if (idx >= GeoK<K2>::NW) idx -= GeoK<K2>::NW;
        w[q] = ld_trellis_u32<EF>(tile + idx);
    }
}

// Bits [SH, SH + 16) of a 32-bit word: one BFE.u32. SH is a compile-time constant (the loop below is unrolled).
#if defined(__CUDA_ARCH__)
template <int SH>
__device__ __forceinline__ uint32_t bfe16c(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(x), "n"(SH));
    return r;
}
#else
template <int SH>
__device__ __forceinline__ uint32_t bfe16c(uint32_t x) {
    return (x >> SH) & 0xffffu;
}
#endif

// The 16-bit state of value J of a lane, from the lane's once-shifted 96-bit stream (hi:mid:lo).
// K2 = 2, 3, 4 (95.7% of Ling-3.3-Flash's routed experts) have d = stream_end(J) - stream_end(0) <= 16
// (max 7, 11, 14), so ALL 8 windows sit inside `hi` and each state is a single BFE.u32; larger K2 use
// gbx::window16 over all three funnel-shifted words. Bit-identical to gbx::window16 for every K2.
template <int K2, int J>
__device__ __forceinline__ uint32_t lane_state_at(uint32_t hi, uint32_t mid, uint32_t lo) {
    constexpr int D = gbx::stream_end<K2>(J) - gbx::stream_end<K2>(0);
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        static_assert(D <= 16, "K2 <= 4 windows lie inside hi");
        return bfe16c<16 - D>(hi);
    } else {
        return gbx::window16(hi, mid, lo, D);
    }
}

template <int K2, int J>
__device__ __forceinline__ void lane_states8_rec(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t (&s)[8]) {
    if constexpr (J < 8) {
        s[J] = lane_state_at<K2, J>(hi, mid, lo);
        lane_states8_rec<K2, J + 1>(hi, mid, lo, s);
    }
}

// This lane's 8 16-bit states: hi/mid/lo are funnel-shifted ONCE per tile (not 8x), then each window is a
// compile-time BFE (K2 = 2, 3, 4) or gbx::window16. Same states as the per-window lane_window.
template <int K2>
__device__ __forceinline__ void lane_states8(const uint32_t* w, int off0, uint32_t (&s)[8]) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        lane_states8_rec<K2, 0>(hi, 0u, 0u, s);
    } else {
        const uint32_t c = NL > 2 ? w[2] : 0u;
        const uint32_t mid = __funnelshift_l(c, w[1], off0);
        const uint32_t lo = c << off0;
        lane_states8_rec<K2, 0>(hi, mid, lo, s);
    }
}

// The canonical gbx::decode2<CB_MUL1> path: 0x6400 (fp16 bits of 1024) + PRMT + HFMA2 (0x1EEE / 0xC931),
// ZERO I2FP / FFMA / F2FP. Decode order (0,1), (4,5), (2,3), (6,7) matches the old FP32 mul1 + h2u fragments.
//
// Pair-at-a-time (Wave 13): each output register is decoded straight from the two lane states it needs (the BFE /
// window16 of lane_state_at, compile-time indexed), so the uint32_t s[8] array is never materialized. The old
// lane_states8 form kept all 8 states live ahead of the decode2 chain and pushed the T = 1 down kernel
// (ling_down_t1_kernel<SHUF=1>) from 95 to 128 registers; the states and the decoded registers are identical
// (pure functions of hi:mid:lo), so the fragments stay bit-identical.
template <int K2, int JA, int JB>
__device__ __forceinline__ uint32_t tile_decode_pair(uint32_t hi, uint32_t mid, uint32_t lo) {
    return gbx::decode2<gbx::CB_MUL1>(lane_state_at<K2, JA>(hi, mid, lo), lane_state_at<K2, JB>(hi, mid, lo));
}

template <int K2>
__device__ __forceinline__ void tile_decode(const uint32_t* w, int off0, uint32_t (&a)[4]) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        a[0] = tile_decode_pair<K2, 0, 1>(hi, 0u, 0u);
        a[1] = tile_decode_pair<K2, 4, 5>(hi, 0u, 0u);
        a[2] = tile_decode_pair<K2, 2, 3>(hi, 0u, 0u);
        a[3] = tile_decode_pair<K2, 6, 7>(hi, 0u, 0u);
    } else {
        const uint32_t c = NL > 2 ? w[2] : 0u;
        const uint32_t mid = __funnelshift_l(c, w[1], off0);
        const uint32_t lo = c << off0;
        a[0] = tile_decode_pair<K2, 0, 1>(hi, mid, lo);
        a[1] = tile_decode_pair<K2, 4, 5>(hi, mid, lo);
        a[2] = tile_decode_pair<K2, 2, 3>(hi, mid, lo);
        a[3] = tile_decode_pair<K2, 6, 7>(hi, mid, lo);
    }
}

// One tile j (compile-time) of a coalesced step: pull each lane's NL words of tile j out of the warp's K2 raw
// row registers with __shfl_sync, decode, and mma into acc[J]. A lane's word q of tile j is row[J * NW + idx]
// with idx = (i0 + q) % NW: its source register is W0 = (J * NW) / 32 (the 32-word row tile J starts in) and its
// source lane is (J * NW + idx) & 31. Tiles that end in the same row (W0 == W1) take one shuffle; a straddling
// tile (K2 = 3, J = 2 and 5) takes the next row's shuffle too and selects by the word index.
template <int K2, int J, int SR>
__device__ __forceinline__ void step_tile(const uint32_t (&cur)[SR], int i0, int off0, uint32_t b0, uint32_t b1,
                                          float (&acc)[8][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    constexpr int W0 = (J * NW) / 32;             // 32-word row tile J starts in
    constexpr int W1 = (J * NW + NW - 1) / 32;    // 32-word row tile J ends in (W0 or W0 + 1)
    uint32_t w[NL];
#pragma unroll
    for (int q = 0; q < NL; ++q) {
        int idx = i0 + q;
        if (idx >= NW) idx -= NW;
        const int wpos = J * NW + idx;
        const uint32_t v0 = __shfl_sync(0xffffffffu, cur[W0], wpos & 31);
        if constexpr (W0 == W1) {
            w[q] = v0;
        } else {
            const uint32_t v1 = __shfl_sync(0xffffffffu, cur[W1], wpos & 31);
            w[q] = (wpos < (W0 + 1) * 32) ? v0 : v1;
        }
    }
    uint32_t a[4];
    tile_decode<K2>(w, off0, a);
    mma16816(acc[J], a, b0, b1);
}

template <int K2, int J, int SR>
__device__ __forceinline__ void step_tiles(const uint32_t (&cur)[SR], int i0, int off0, uint32_t b0, uint32_t b1,
                                           float (&acc)[8][4]) {
    if constexpr (J < 8) {
        step_tile<K2, J>(cur, i0, off0, b0, b1, acc);
        step_tiles<K2, J + 1>(cur, i0, off0, b0, b1, acc);
    }
}

// acc[j] += W^T tile (kt, nb * 8 + j) * B(kt) for kt in [0, nkt), tiles of row kt at base + kt * stride_k + j * NW.
// getb(kt, b0, b1) supplies the B fragment (the group's tokens) of k tile kt.
//
// SHUF (K2 = 2, 3, 4 only; 95.7% of Ling-3.3-Flash's routed experts): the 8 tiles of a row are contiguous
// (8 * NW words), so the row is loaded ONCE across the warp as 8 * NW / 32 = K2 coalesced 32-bit loads a lane
// (raw[c] = row[c * 32 + lane]), double buffered in cur[K2] / nxt[K2] instead of the per-lane cur[8][NL] /
// nxt[8][NL] (2 * 8 * NL = 32 registers -> 2 * K2 = 4..8 registers), and each lane's words of tile j are pulled out
// of those registers with __shfl_sync (step_tile). The words a lane decodes are bit-for-bit the words tile_load<K2>
// loads inline; decode order, mul1 and mma16816 order are unchanged -> bit-identical to the per-tile path.
template <int K2, bool EF, bool SHUF, class GetB>
__device__ __forceinline__ void run_tiles(const uint32_t* __restrict__ base, size_t stride_k, int nkt, int lane,
                                          float (&acc)[8][4], GetB getb) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    if constexpr (SHUF && (K2 == 2 || K2 == 3 || K2 == 4)) {
        constexpr int SR = 8 * NW / 32;  // words a lane holds of the 8-tile row (= K2)
        uint32_t cur[SR], nxt[SR];
#pragma unroll
        for (int c = 0; c < SR; ++c) cur[c] = ld_trellis_u32<EF>(base + c * 32 + lane);
#pragma unroll 1
        for (int kt = 0; kt < nkt; ++kt) {
            if (kt + 1 < nkt) {
                const uint32_t* row = base + (size_t)(kt + 1) * stride_k;
#pragma unroll
                for (int c = 0; c < SR; ++c) nxt[c] = ld_trellis_u32<EF>(row + c * 32 + lane);
            }
            uint32_t b0, b1;
            getb(kt, b0, b1);
            step_tiles<K2, 0>(cur, i0, off0, b0, b1, acc);
#pragma unroll
            for (int c = 0; c < SR; ++c) cur[c] = nxt[c];
        }
    } else {
        uint32_t cur[8][NL], nxt[8][NL];
#pragma unroll
        for (int j = 0; j < 8; ++j) tile_load<K2, EF>(base + j * NW, i0, cur[j]);
#pragma unroll 1
        for (int kt = 0; kt < nkt; ++kt) {
            if (kt + 1 < nkt) {
                const uint32_t* row = base + (size_t)(kt + 1) * stride_k;
#pragma unroll
                for (int j = 0; j < 8; ++j) tile_load<K2, EF>(row + j * NW, i0, nxt[j]);
            }
            uint32_t b0, b1;
            getb(kt, b0, b1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t a[4];
                tile_decode<K2>(cur[j], off0, a);
                mma16816(acc[j], a, b0, b1);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int q = 0; q < NL; ++q) cur[j][q] = nxt[j][q];
        }
    }
}

template <bool EF, bool SHUF, class GetB>
__device__ __forceinline__ bool run_tiles_bits(int k2, const uint32_t* base, size_t stride_k, int nkt, int lane,
                                               float (&acc)[8][4], GetB getb) {
    switch (k2) {
        case 2: run_tiles<2, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 3: run_tiles<3, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 4: run_tiles<4, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 5: run_tiles<5, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 6: run_tiles<6, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 7: run_tiles<7, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 8: run_tiles<8, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 10: run_tiles<10, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 12: run_tiles<12, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 14: run_tiles<14, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 16: run_tiles<16, EF, SHUF>(base, stride_k, nkt, lane, acc, getb); return true;
        default: return false;
    }
}

// Register-lean tile runners for the no-split / CTA-fused decode kernels. The shared 11-case run_tiles_bits
// inlines cur[8][NL] + nxt[8][NL] (up to 48 registers for K2 = 16) in EVERY instantiation; inside a kc/kb loop
// that, together with acc[8][4], exceeded the 128-register __launch_bounds__(WARPS * 32, 4) cap and spilled
// 560..736 B to local memory. Here only K2 in {2, 3, 4} (95.7% of Ling-3.3-Flash's routed experts) use the
// coalesced SHUF row loader, whose raw registers are just cur[SR] + nxt[SR] = 2 * K2 (4..8 registers); every
// rarer K2 >= 5 runs a single-tile loader w[NL] (at most 3 registers) with no cur/nxt arrays at all. The load
// order (ascending kt, then tiles j = 0..7), tile_decode / mul1 and mma16816 order are unchanged, so the fp32
// accumulator bits are identical to run_tiles_bits for every K2.
template <int K2, bool EF, class GetB>
__device__ __forceinline__ void run_tiles_slow_fused(const uint32_t* __restrict__ base, size_t stride_k, int nkt,
                                                     int lane, float (&acc)[8][4], GetB getb) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        uint32_t b0, b1;
        getb(kt, b0, b1);
        const uint32_t* row = base + (size_t)kt * stride_k;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[NL];
            tile_load<K2, EF>(row + j * NW, i0, w);
            uint32_t a[4];
            tile_decode<K2>(w, off0, a);
            mma16816(acc[j], a, b0, b1);
        }
    }
}

template <int K2, bool EF, bool SHUF, bool LEAN, bool PREF2, class GetB>
__device__ __forceinline__ void run_tiles_shuf_fused(const uint32_t* __restrict__ base, size_t stride_k, int nkt,
                                                     int lane, float (&acc)[8][4], GetB getb) {
    if constexpr (SHUF) {
        constexpr int NW = GeoK<K2>::NW;
        constexpr int SR = 8 * NW / 32;  // words a lane holds of the 8-tile row (= K2)
        int i0, off0;
        lane_origin<K2>(lane, i0, off0);
        if constexpr (PREF2) {
            // REXL3_LING_FMOE_V2_PREF2 2-tile lookahead (LOW8 SHUF K2 = 2, 3, 4): three row buffers (cur = kt,
            // nxt = kt+1, nxt2 = kt+2 in flight) over a 3x-unrolled ping-pong loop, so every buffer index is a
            // static register array (no local-memory indexing) and a row is consumed two loop bodies after its
            // load issue. Same coalesced row mapping (raw[c] = row[c * 32 + lane]), decode order (step_tiles
            // ascending j) and ascending kt order as the 1-tile pipeline below -> bit-identical word stream.
            // A row is only SR = K2 registers, so the third buffer adds K2 (2..4) registers; the LOW8 5-CTA
            // (96-register) budget therefore dispatches this path at MINCTA = 4 (128-register cap, STACK 0).
            uint32_t cur[SR], nxt[SR], nxt2[SR];
#pragma unroll
            for (int c = 0; c < SR; ++c) cur[c] = ld_trellis_u32<EF>(base + c * 32 + lane);
            if (nkt > 1) {
#pragma unroll
                for (int c = 0; c < SR; ++c) nxt[c] = ld_trellis_u32<EF>(base + stride_k + c * 32 + lane);
            }
            auto body = [&](int kt, uint32_t (&buf)[SR], uint32_t (&dst)[SR], bool do_pf, int pf_dist) {
                if (do_pf && kt + pf_dist < nkt) {
                    const uint32_t* row = base + (size_t)(kt + pf_dist) * stride_k;
#pragma unroll
                    for (int c = 0; c < SR; ++c) dst[c] = ld_trellis_u32<EF>(row + c * 32 + lane);
                }
                uint32_t b0, b1;
                getb(kt, b0, b1);
                step_tiles<K2, 0>(buf, i0, off0, b0, b1, acc);
            };
            int kt = 0;
#pragma unroll 1
            for (; kt + 2 < nkt; kt += 3) {
                body(kt, cur, nxt2, true, 2);
                body(kt + 1, nxt, cur, true, 2);
                body(kt + 2, nxt2, nxt, true, 2);
            }
            if (kt < nkt) body(kt, cur, cur, false, 0);
            if (kt + 1 < nkt) body(kt + 1, nxt, nxt, false, 0);
        } else if constexpr (LEAN && K2 == 4) {
            // LOW8 (5-CTA launch, 96-register cap): K2 = 4's cur[4]+nxt[4] double buffer costs 4 registers
            // the LOW8 gate/up kernel cannot spare; a single cur[4] buffer keeps STACK 0. The load order and
            // decode/MMA order are unchanged (bit-identical), and 20 warps/SM (5 CTAs) hide the load latency.
            uint32_t cur[SR];
#pragma unroll
            for (int c = 0; c < SR; ++c) cur[c] = ld_trellis_u32<EF>(base + c * 32 + lane);
#pragma unroll 1
            for (int kt = 0; kt < nkt; ++kt) {
                uint32_t b0, b1;
                getb(kt, b0, b1);
                step_tiles<K2, 0>(cur, i0, off0, b0, b1, acc);
                if (kt + 1 < nkt) {
                    const uint32_t* row = base + (size_t)(kt + 1) * stride_k;
#pragma unroll
                    for (int c = 0; c < SR; ++c) cur[c] = ld_trellis_u32<EF>(row + c * 32 + lane);
                }
            }
        } else {
            uint32_t cur[SR], nxt[SR];
#pragma unroll
            for (int c = 0; c < SR; ++c) cur[c] = ld_trellis_u32<EF>(base + c * 32 + lane);
#pragma unroll 1
            for (int kt = 0; kt < nkt; ++kt) {
                if (kt + 1 < nkt) {
                    const uint32_t* row = base + (size_t)(kt + 1) * stride_k;
#pragma unroll
                    for (int c = 0; c < SR; ++c) nxt[c] = ld_trellis_u32<EF>(row + c * 32 + lane);
                }
                uint32_t b0, b1;
                getb(kt, b0, b1);
                step_tiles<K2, 0>(cur, i0, off0, b0, b1, acc);
#pragma unroll
                for (int c = 0; c < SR; ++c) cur[c] = nxt[c];
            }
        }
    } else {
        run_tiles_slow_fused<K2, EF>(base, stride_k, nkt, lane, acc, getb);
    }
}

template <bool EF, bool SHUF, bool LEAN = false, bool PREF2 = false, class GetB>
__device__ __forceinline__ bool run_tiles_fused_bits(int k2, const uint32_t* base, size_t stride_k, int nkt, int lane,
                                                     float (&acc)[8][4], GetB getb) {
    switch (k2) {
        case 2: run_tiles_shuf_fused<2, EF, SHUF, LEAN, PREF2>(base, stride_k, nkt, lane, acc, getb); return true;
        case 3: run_tiles_shuf_fused<3, EF, SHUF, LEAN, PREF2>(base, stride_k, nkt, lane, acc, getb); return true;
        case 4: run_tiles_shuf_fused<4, EF, SHUF, LEAN, PREF2>(base, stride_k, nkt, lane, acc, getb); return true;
        case 5: run_tiles_slow_fused<5, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 6: run_tiles_slow_fused<6, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 7: run_tiles_slow_fused<7, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 8: run_tiles_slow_fused<8, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 10: run_tiles_slow_fused<10, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 12: run_tiles_slow_fused<12, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 14: run_tiles_slow_fused<14, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 16: run_tiles_slow_fused<16, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        default: return false;
    }
}

// Fire-and-forget L2 float add (no return value, no __threadfence): used by the lock-free L2-resident y_acc
// accumulation in the down kernels (REXL3_LING_DOWN_ATOMIC=1). `red.relaxed.gpu.global.add.f32` is a non-fetching
// reduction, so it does not stall the warp on a return value like atomicAdd does.
__device__ __forceinline__ void ling_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

// Partial tile outputs of the warp: acc[j][c] belongs to column nb * 128 + j * 16 + g (+8 for c = 2, 3) and token
// column 2t (c = 0, 2) or 2t + 1 (c = 1, 3) of the group. dst(col_token) -> float* row of 128 columns.
template <class Dst>
__device__ __forceinline__ void store_partials(const float (&acc)[8][4], int lane, int ntok, Dst dst) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = 2 * t + h;
        if (c < ntok) {
            float* row = dst(c);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                row[j * 16 + g] = acc[j][h];
                row[j * 16 + g + 8] = acc[j][2 + h];
            }
        }
    }
}
// Same lane-to-(token, column) mapping as store_partials, accumulated into an fp32 buffer instead of assigned.
// Summing a per-kc acc into the buffer in ascending kc order reproduces the legacy partial-sum order bit for bit.
template <class Dst>
__device__ __forceinline__ void add_partials(const float (&acc)[8][4], int lane, int ntok, Dst dst) {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = 2 * t + h;
        if (c < ntok) {
            float* row = dst(c);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                row[j * 16 + g] += acc[j][h];
                row[j * 16 + g + 8] += acc[j][2 + h];
            }
        }
    }
}
constexpr int ROUTE_THREADS = 512;
constexpr int ROUTE_EMAX = 64 * 11 + 64;   // smem capacity (64 tokens, top-k <= 11 with the shared expert)
// Route helpers. A token's logits come in as bf16 (every other family's MoE) or as fp32 (Ling-3.1's
// router_dtype = "fp32"): the launchers take the dtype code (0 bf16, 1 fp32) and the kernels load through
// these, so the routing arithmetic below is byte-for-byte the same in both cases apart from the load itself.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float route_logit(const void* logits, int f32, size_t i) {
    return f32 ? __ldg(static_cast<const float*>(logits) + i)
               : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(logits) + i));
}
// The Ling-3.1 MoE router GEMV helpers: a VERBATIM copy of ling_kda_proj_fused.cu's ling_fma8_bf16 and
// ling_warp_reduce_sum5 (same FMA chain, same lane order, same warp reduction), so the fused router kernel below
// reproduces gb_ling_bf16_linear_f32's per-(row, column) bits exactly in the same translation unit.
__device__ __forceinline__ float ling_fma8_bf16(float acc, const uint4 xu, const uint4 wu) {
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
    const float2 xc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
    const float2 xd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
    const float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    const float2 wc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    const float2 wd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    acc = __fmaf_rn(xa.x, wa.x, acc);
    acc = __fmaf_rn(xa.y, wa.y, acc);
    acc = __fmaf_rn(xb.x, wb.x, acc);
    acc = __fmaf_rn(xb.y, wb.y, acc);
    acc = __fmaf_rn(xc.x, wc.x, acc);
    acc = __fmaf_rn(xc.y, wc.y, acc);
    acc = __fmaf_rn(xd.x, wd.x, acc);
    acc = __fmaf_rn(xd.y, wd.y, acc);
    return acc;
}

__device__ __forceinline__ float ling_warp_reduce_sum5(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void __launch_bounds__(ROUTE_THREADS) ling_route_kernel(const void* __restrict__ logits, int logits_f32,
                                                              const __nv_bfloat16* __restrict__ shared_gate,
                                                              void* route_base, int emax, int T, int NE, int K) {
    __shared__ int s_exp[ROUTE_EMAX];
    __shared__ float s_wt[ROUTE_EMAX];
    __shared__ int s_rank[ROUTE_EMAX];
    __shared__ int s_gid[ROUTE_EMAX];
    __shared__ int s_ntok[ROUTE_EMAX];
    __shared__ int s_goff[ROUTE_EMAX];
    // per-warp top-k scratch (the winners every lane of the warp agree on): in shared memory so the dynamic `k`
    // indexing of the winners never touches the local/stack memory (STACK: 0)
    __shared__ float s_vk[ROUTE_THREADS / 32][16];
    __shared__ int s_ik[ROUTE_THREADS / 32][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    const int KT = K + (shared_gate ? 1 : 0);
    const int E = T * KT;
    Route r = route_view(route_base, emax);

    // 1. top-k a token, one warp a token. NE <= 512: lane holds experts lane + 32 i.
    for (int tok = warp; tok < T; tok += nwarp) {
        float l[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            l[i] = e < NE ? route_logit(logits, logits_f32, (size_t)tok * NE + e) : -INFINITY;
        }
        float* vk = s_vk[warp];
        int* ik = s_ik[warp];
        float top_v = 0.f;
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (l[i] > bv) { bv = l[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (lane + 32 * i == bi) l[i] = -INFINITY;
            if (k == 0) top_v = bv;
            if (lane == 0) { vk[k] = bv; ik[k] = bi; }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (int k = 0; k < K; ++k) sum += expf(vk[k] - top_v);
            const float inv = 1.f / sum;
            for (int k = 0; k < K; ++k) {
                s_exp[tok * KT + k] = ik[k];
                s_wt[tok * KT + k] = expf(vk[k] - top_v) * inv;
            }
            if (shared_gate) {
                s_exp[tok * KT + K] = NE;
                s_wt[tok * KT + K] = 1.f / (1.f + expf(-__bfloat162float(shared_gate[tok])));
            }
        }
    }
    __syncthreads();

    // 2. rank of every entry among the entries of its expert (entries are token-major, so tokens ascend in a group)
    for (int i = tid; i < E; i += blockDim.x) {
        const int e = s_exp[i];
        int rank = 0;
        for (int j = 0; j < i; ++j) rank += s_exp[j] == e;
        s_rank[i] = rank;
    }
    __syncthreads();
    // 3. group leaders (rank % 8 == 0) get ids in entry order; their size; then offsets in group order
    for (int i = tid; i < E; i += blockDim.x) {
        if (s_rank[i] % GT == 0) {
            int gid = 0;
            for (int j = 0; j < i; ++j) gid += (s_rank[j] % GT) == 0;
            const int e = s_exp[i];
            int n = 0;
            for (int j = i; j < E; ++j) n += (s_exp[j] == e && s_rank[j] >= s_rank[i] && s_rank[j] < s_rank[i] + GT);
            s_gid[i] = gid;
            s_ntok[gid] = n;
        }
    }
    __syncthreads();
    for (int i = tid; i < E; i += blockDim.x) {
        if (s_rank[i] % GT == 0) {
            const int gid = s_gid[i];
            int off = 0;
            for (int q = 0; q < gid; ++q) off += s_ntok[q];
            s_goff[gid] = off;
        }
    }
    __syncthreads();
    // 4. every entry: its group (the leader with the same expert and chunk), slot = group offset + rank % 8
    for (int i = tid; i < E; i += blockDim.x) {
        const int e = s_exp[i], rk = s_rank[i];
        int lead = i;
        if (rk % GT) {
            const int want = rk - rk % GT;
            for (int j = 0; j < i; ++j)
                if (s_exp[j] == e && s_rank[j] == want) { lead = j; break; }
        }
        const int gid = s_gid[lead];
        const int slot = s_goff[gid] + rk % GT;
        r.s_tok[slot] = i / KT;
        r.s_w[slot] = s_wt[i];
        r.e_slot[i] = slot;
        if (lead == i) {
            r.g_exp[gid] = e;
            r.g_ntok[gid] = s_ntok[gid];
            r.g_off[gid] = s_goff[gid];
        }
    }
    if (tid == 0) {
        int U = 0;
        for (int i = 0; i < E; ++i) U += (s_rank[i] % GT) == 0;
        r.hdr[0] = U;
        r.hdr[1] = E;
        r.hdr[2] = T;
        r.hdr[3] = KT;
    }
}
// Kernel 1b: group-limited noaux_tc route (BailingMoeV3Gate): scores = sigmoid(logits) + expert_bias, the top-2
// scores of every group of n_group consecutive experts summed, the topk_group groups selected, the rest masked to -inf,
// top-K over the masked scores (tie: lowest index). The weights are the UNBIASED sigmoid scores of the selected experts,
// normalized by their sum (+ 1e-20) and scaled by `scale`; the shared expert is entry K with sigmoid(shared_gate).
// Group size must be 64 (NE % n_group == 0, NE / n_group == 64): each lane holds exactly two experts of every group.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void g2(float a, float b, float& m1, float& m2) {
    if (a >= b) {
        m1 = a;
        m2 = b;
    } else {
        m1 = b;
        m2 = a;
    }
}

__device__ __forceinline__ void g4(float a0, float a1, float a2, float a3, float& m1, float& m2) {
    float h1, l1, h2, l2;
    g2(a0, a1, h1, l1);
    g2(a2, a3, h2, l2);
    if (h1 >= h2) {
        m1 = h1;
        m2 = fmaxf(l1, h2);
    } else {
        m1 = h2;
        m2 = fmaxf(l2, h1);
    }
}

// The top-2 of the warp's union of each lane's (v1, v2) pair, XOR butterfly (every lane ends with the same pair).
__device__ __forceinline__ void g_butterfly(float& v1, float& v2) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        g4(v1, v2, o1, o2, v1, v2);
    }
}

// The group (0..7) of expert e under the 64-expert groups of the group-limited router.
__device__ __forceinline__ int group_of(int e) { return e >> 6; }
// Warp-wide integer sum (all lanes receive the total), used by the warp-per-entry routing tail.
__device__ __forceinline__ int wsum_i(int v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
// Kernel 1b: group-limited noaux_tc route (BailingMoeV3Gate): scores = sigmoid(logits) + expert_bias, the top-2
// scores of every group of n_group consecutive experts summed, the topk_group groups selected, the rest masked to -inf,
// top-K over the masked scores (tie: lowest index). The weights are the UNBIASED sigmoid scores of the selected experts,
// normalized by their sum (+ 1e-20) and scaled by `scale`; the shared expert is entry K with sigmoid(shared_gate).
// Group size must be 64 (NE % n_group == 0, NE / n_group == 64): each lane holds exactly two experts of every group.
// The sigmoid score of the group router. Wave 19's SFU __expf flipped a near-tie routed expert on CODE_200
// (AL 5.56 -> 4.88, EXACT_PARITY = false), so the route body always uses the exact IEEE expf now. `sfu` stays in
// the argument struct / kernel signature for ABI compatibility but is ignored (both paths are bit-identical to
// the pre-Wave-19 software route; the parallel stage-3/4 compaction below is unchanged).
__device__ __forceinline__ float ling_route_sigmoid(float x, int sfu) {
    (void)sfu;
    return 1.0f / (1.0f + expf(-x));
}

struct RouteGroupArgs {
    const void* logits;
    int logits_f32;
    const __nv_bfloat16* shared_gate;
    const float* expert_bias;
    float scale;
    void* route_base;
    int emax, T, NE, K, n_group, topk_group;
    int sfu;  // reserved (ignored: ling_route_sigmoid always uses exact IEEE expf; see its comment)
};

// The routing body shared by the standalone ling_route_group_kernel (ROUTE_THREADS = 512 threads) and the fused
// router's last CTA (256 threads). The warp-per-token stage runs `warp` to `T` step `nwarp`, and the later stages
// stride over blockDim.x, so for T <= 8 both call shapes assign warp w to token w and touch every entry exactly once:
// the route buffer is bit-identical from either.
__device__ void ling_route_group_body(const RouteGroupArgs& a,
                                      int* s_exp, float* s_wt, int* s_rank, int* s_gid,
                                      int* s_ntok, int* s_goff,
                                      float (*s_suk)[16], int (*s_ik)[16], float (*s_gs)[8],
                                      int* s_ecnt, int* s_egid, float* s_sb, float* s_su) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    const int KT = a.K + (a.shared_gate ? 1 : 0);
    const int E = a.T * KT;
    constexpr int GS = 64;  // experts a group (must equal a.NE / a.n_group)
    Route r = route_view(a.route_base, a.emax);

    // T == 1 fast path: 8 warps (one per 64-expert group, blockDim >= 256) score the 512 experts in parallel
    // (2 expf/lane instead of 16), and take the EXACT g2 + g_butterfly top-2 sum per group in the same pairing
    // as the general path (lane holds experts 64g + lane and 64g + lane + 32). Warp 0 then runs the unchanged
    // topk_group selection and top-K reduction (same comparisons, shuffle order, tie-breaks) and writes the
    // T == 1 route directly: every entry is its own rank-0 / ntok-1 group in entry order. Bit-identical.
    if (a.T == 1 && blockDim.x >= 256) {
        const int g = warp;
        if (g < 8) {
            const int ngrp = a.NE >> 6;
            if (g < ngrp) {
                const int e0 = 64 * g + lane, e1 = e0 + 32;
                const float lg0 = route_logit(a.logits, a.logits_f32, (size_t)e0);
                const float lg1 = route_logit(a.logits, a.logits_f32, (size_t)e1);
                const float su0 = ling_route_sigmoid(lg0, a.sfu);
                const float su1 = ling_route_sigmoid(lg1, a.sfu);
                const float sb0 = su0 + a.expert_bias[e0];
                const float sb1 = su1 + a.expert_bias[e1];
                s_sb[e0] = sb0;
                s_sb[e1] = sb1;
                s_su[e0] = su0;
                s_su[e1] = su1;
                float v1, v2;
                g2(sb0, sb1, v1, v2);
                g_butterfly(v1, v2);
                if (lane == 0) s_gs[0][g] = v1 + v2;
            } else if (lane == 0) {
                s_gs[0][g] = -INFINITY;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float* suk = s_suk[0];
            int* ik = s_ik[0];
            uint32_t sel = 0u;  // bit g: group g selected
            for (int q = 0; q < a.topk_group; ++q) {
                float bv = -INFINITY;
                int bg = 0x7fffffff;
#pragma unroll
                for (int gg = 0; gg < 8; ++gg)
                    if (!(sel & (1u << gg)) && (s_gs[0][gg] > bv || (s_gs[0][gg] == bv && gg < bg))) {
                        bv = s_gs[0][gg];
                        bg = gg;
                    }
                if (bg >= 8) bg = q;  // NaN-safe: never select a bogus group
                sel |= 1u << bg;
            }
            uint32_t excl = 0u;  // bit i: expert lane + 32i already picked
            for (int k = 0; k < a.K; ++k) {
                float bv = -INFINITY;
                float bsu = -INFINITY;
                int bi = 0x7fffffff;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (excl & (1u << i)) continue;
                    const int e = lane + 32 * i;
                    if (e >= a.NE || !(sel & (1u << group_of(e)))) continue;
                    const float sb = s_sb[e];
                    if (sb > bv) { bv = sb; bsu = s_su[e]; bi = e; }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const float osu = __shfl_xor_sync(0xffffffffu, bsu, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bsu = osu;
                        bi = oi;
                    }
                }
                if ((bi & 31) == lane && bi < a.NE) excl |= 1u << (bi >> 5);
                if (bi >= a.NE) bi = k;  // NaN-safe: keep a valid expert id
                if (lane == 0) { suk[k] = bsu; ik[k] = bi; }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.K; ++k) sum += suk[k];
                const float inv = 1.f / (sum + 1e-20f);
                for (int k = 0; k < a.K; ++k) {
                    r.g_exp[k] = ik[k];
                    r.g_ntok[k] = 1;
                    r.g_off[k] = k;
                    r.s_tok[k] = 0;
                    r.s_w[k] = suk[k] * inv * a.scale;
                    r.e_slot[k] = k;
                }
                if (a.shared_gate) {
                    const int k = a.K;
                    r.g_exp[k] = a.NE;
                    r.g_ntok[k] = 1;
                    r.g_off[k] = k;
                    r.s_tok[k] = 0;
                    r.s_w[k] = ling_route_sigmoid(__bfloat162float(a.shared_gate[0]), a.sfu);
                    r.e_slot[k] = k;
                }
                r.hdr[0] = E;
                r.hdr[1] = E;
                r.hdr[2] = 1;
                r.hdr[3] = KT;
            }
        }
        return;
    }

    // top-2 of every group across the warp: each lane holds experts lane + 32i, so of group g it holds exactly
    // experts 64g + lane and 64g + lane + 32 (the lane's sc[2g] and sc[2g+1])
    for (int tok = warp; tok < a.T; tok += nwarp) {
        float* suk = s_suk[warp];
        int* ik = s_ik[warp];
        // each lane's 16 experts: sigmoid score su[i] and biased score sb[i], loaded ONCE per token as read-only
        // registers (the k loop indexes them by compile-time constants only and never writes them, so ptxas
        // keeps them in registers: STACK 0, LOCAL 0, 1x expf instead of the legacy 9x reload)
        float sb[16], su[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            if (e < a.NE) {
                const float lg = route_logit(a.logits, a.logits_f32, (size_t)tok * a.NE + e);
                su[i] = ling_route_sigmoid(lg, a.sfu);
                sb[i] = su[i] + a.expert_bias[e];
            } else {
                su[i] = -INFINITY;
                sb[i] = -INFINITY;
            }
        }
        // top-2 of every group across the warp: each lane holds experts lane + 32i, so of group g it holds exactly
        // experts 64g + lane and 64g + lane + 32 (the lane's sb[2g] and sb[2g+1])
        float gs[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float a, b;
            g2(sb[2 * g], sb[2 * g + 1], a, b);
            g_butterfly(a, b);
            gs[g] = a + b;
        }
        // the topk_group groups by (score DESC, index ASC)
        uint32_t sel = 0u;  // bit g: group g selected (register state)
        for (int q = 0; q < a.topk_group; ++q) {
            float bv = -INFINITY;
            int bg = 0x7fffffff;
#pragma unroll
            for (int g = 0; g < 8; ++g)
                if (!(sel & (1u << g)) && (gs[g] > bv || (gs[g] == bv && g < bg))) {
                    bv = gs[g];
                    bg = g;
                }
            if (bg >= 8) bg = q;  // NaN-safe: never select a bogus group
            sel |= 1u << bg;
        }
        // top-k across the full expert set, only the selected groups' experts
        uint32_t excl = 0u;  // bit i: expert lane + 32i already picked (per-lane register state)
        for (int k = 0; k < a.K; ++k) {
            float bv = -INFINITY;
            float bsu = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (excl & (1u << i)) continue;
                const int e = lane + 32 * i;
                if (e >= a.NE || !(sel & (1u << group_of(e)))) continue;
                if (sb[i] > bv) { bv = sb[i]; bsu = su[i]; bi = e; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const float osu = __shfl_xor_sync(0xffffffffu, bsu, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bsu = osu;
                    bi = oi;
                }
            }
            // exclude the picked expert on the lane that owns it (bi is warp-uniform after the reduction)
            if ((bi & 31) == lane && bi < a.NE) excl |= 1u << (bi >> 5);
            if (bi >= a.NE) bi = k;  // NaN-safe: keep a valid expert id
            if (lane == 0) { suk[k] = bsu; ik[k] = bi; }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (int k = 0; k < a.K; ++k) sum += suk[k];  // the selected entries' unbiased sigmoid scores
            const float inv = 1.f / (sum + 1e-20f);
            for (int k = 0; k < a.K; ++k) {
                s_exp[tok * KT + k] = ik[k];
                s_wt[tok * KT + k] = suk[k] * inv * a.scale;
            }
            if (a.shared_gate) {
                s_exp[tok * KT + a.K] = a.NE;
                s_wt[tok * KT + a.K] = ling_route_sigmoid(__bfloat162float(a.shared_gate[tok]), a.sfu);
            }
        }
    }
    // T == 1 fallback (blockDim < 256): every token's entries are distinct experts (top-k excludes picked experts
    // and the shared expert is a distinct id), so each entry is its own rank-0 / ntok-1 group in entry order:
    // O(1) per entry, no rank scan, no leader pass.
    if (a.T == 1) {
        __syncthreads();
        for (int i = tid; i < E; i += blockDim.x) {
            r.s_tok[i] = 0;
            r.s_w[i] = s_wt[i];
            r.e_slot[i] = i;
            r.g_exp[i] = s_exp[i];
            r.g_ntok[i] = 1;
            r.g_off[i] = i;
        }
        if (tid == 0) {
            r.hdr[0] = E;
            r.hdr[1] = E;
            r.hdr[2] = 1;
            r.hdr[3] = KT;
        }
        return;
    }
    // Zero the per-expert entry counters before the step-1 barrier; the rank pass below fills them with atomicAdd.
    for (int e = tid; e <= a.NE; e += blockDim.x) s_ecnt[e] = 0;
    __syncthreads();

    // 2. rank of every entry among the earlier entries of its expert (entries are token-major, so tokens ascend
    // in a group). One thread per entry scans only j < i (<= 54 shared reads at T = 6): no warp reductions.
    // The atomicAdd gives the per-expert total count used for each leader's group size below.
    for (int i = tid; i < E; i += blockDim.x) {
        const int e = s_exp[i];
        int rank = 0;
        for (int j = 0; j < i; ++j) rank += (s_exp[j] == e);
        s_rank[i] = rank;
        atomicAdd(s_ecnt + e, 1);
    }
    __syncthreads();
    // 3. Parallel group-leader compaction and prefix scan (replaces the single-thread O(E) entry walk). Every
    // thread owns a contiguous segment of entries and computes its two segment totals (leaders, token slots); the
    // packed totals ((leaders << 16) | slots, both compile-time bounded by ROUTE_EMAX < 65536) are warp-scanned
    // with shfl_up and the 16 warp totals are summed into a block prefix, then every thread walks its segment
    // again writing the same gid / ntok / goff values in the same entry order: bit-identical to the serial walk.
    const int blk = blockDim.x;
    const int seg = (E + blk - 1) / blk;
    const int lo = tid * seg;
    const int hi = (lo + seg) < E ? (lo + seg) : E;
    int gtot = 0, ntot = 0;
    for (int i = lo; i < hi; ++i) {
        const int rk = s_rank[i];
        if (rk % GT == 0) {
            const int e = s_exp[i];
            int n = s_ecnt[e] - rk;
            if (n > GT) n = GT;
            gtot += 1;
            ntot += n;
        }
    }
    int packed = (gtot << 16) | ntot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, packed, o);
        if (lane >= o) packed += up;
    }
    __shared__ int s_wtots[ROUTE_THREADS / 32];
    if (lane == 31) s_wtots[warp] = packed;
    __syncthreads();
    int wpre = 0, block_tot = 0;
    for (int w = 0; w < nwarp; ++w) {
        const int t = s_wtots[w];
        if (w < warp) wpre += t;
        block_tot += t;
    }
    const int pre = packed - ((gtot << 16) | ntot) + wpre;  // exclusive packed prefix of this thread
    int gs = pre >> 16, ns = pre & 0xffff;
    for (int i = lo; i < hi; ++i) {
        const int rk = s_rank[i];
        s_gid[i] = gs;  // number of leaders before entry i (its own gid when it is a leader)
        if (rk % GT == 0) {
            const int e = s_exp[i];
            int n = s_ecnt[e] - rk;
            if (n > GT) n = GT;
            s_ntok[gs] = n;
            s_goff[gs] = ns;
            gs += 1;
            ns += n;
        }
    }
    if (tid == 0) {
        r.hdr[0] = block_tot >> 16;
        r.hdr[1] = E;
        r.hdr[2] = a.T;
        r.hdr[3] = KT;
    }
    __syncthreads();
    // 4. every entry: its group is the leader of its (expert, rank / GT) chunk. Entries are token-major, so an
    // expert's entries ascend in rank and that leader is the last entry for e at or before i with rank rk - rk%GT;
    // s_gid[leader] is its gid. slot = group offset + rank % GT; leaders write the group descriptors.
    for (int i = tid; i < E; i += blockDim.x) {
        const int rk = s_rank[i];
        int gid;
        if (rk % GT == 0) {
            gid = s_gid[i];
        } else {
            const int e = s_exp[i];
            const int want = rk - rk % GT;
            int j = i - 1;
            while (j >= 0 && !(s_exp[j] == e && s_rank[j] == want)) --j;
            gid = s_gid[j];
        }
        const int slot = s_goff[gid] + (rk % GT);
        r.s_tok[slot] = i / KT;
        r.s_w[slot] = s_wt[i];
        r.e_slot[i] = slot;
        if (rk % GT == 0) {
            r.g_exp[gid] = s_exp[i];
            r.g_ntok[gid] = s_ntok[gid];
            r.g_off[gid] = s_goff[gid];
        }
    }
}

__global__ void __launch_bounds__(ROUTE_THREADS) ling_route_group_kernel(const void* __restrict__ logits, int logits_f32,
                                                                    const __nv_bfloat16* __restrict__ shared_gate,
                                                                    const float* __restrict__ expert_bias, float scale,
                                                                    void* route_base, int emax, int T, int NE, int K,
                                                                    int n_group, int topk_group,
                                                                    float* __restrict__ y_zero, int H_zero,
                                                                    int sfu) {
    __shared__ int s_exp[ROUTE_EMAX];
    __shared__ float s_wt[ROUTE_EMAX];
    __shared__ int s_rank[ROUTE_EMAX];
    __shared__ int s_gid[ROUTE_EMAX];
    __shared__ int s_ntok[ROUTE_EMAX];
    __shared__ int s_goff[ROUTE_EMAX];
    __shared__ float s_suk[ROUTE_THREADS / 32][16];
    __shared__ int s_ik[ROUTE_THREADS / 32][16];
    __shared__ float s_gs[ROUTE_THREADS / 32][8];
    __shared__ int s_ecnt[513];
    __shared__ int s_egid[513];
    __shared__ float s_sb[512];
    __shared__ float s_su[512];
    // Down-atomic mode: zero the L2-resident y_acc [T][H] fp32 accumulation buffer (reused from the start of the
    // workspace y region) here so no extra zero kernel is launched. Safe for any blockDim: the loop strides over
    // blockDim.x; kernel completion orders the zeroes before the down kernel's red.relaxed.gpu.global.add.f32.
    if (y_zero != nullptr) {
        const int nvec = T * (H_zero >> 2);
        float4* p = reinterpret_cast<float4*>(y_zero);
        for (int i = threadIdx.x; i < nvec; i += blockDim.x) p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    ling_route_group_body(RouteGroupArgs{logits, logits_f32, shared_gate, expert_bias, scale, route_base, emax,
                                         T, NE, K, n_group, topk_group, sfu},
                          s_exp, s_wt, s_rank, s_gid, s_ntok, s_goff, s_suk, s_ik, s_gs, s_ecnt, s_egid, s_sb, s_su);
}

// The Ling-3.1 MoE router GEMV fused with the group-limited route kernel: logits [T][512] fp32 = x [T][4096]
// bf16 @ router [512][4096]^T bf16, CPW output columns per warp per CTA (CPW = 2: grid 32 x 256, 2 * 8 * 32 = 512
// columns; CPW = 1: grid 64 x 256, 8 * 64 = 512 columns, filling all 48 GB10 SMs), then the LAST CTA to finish
// runs ling_route_group_body on the grid (a self-resetting atomic counter at `route_cnt`). The weight-once GEMV
// is instantiated with the token count as a compile-time constant RT = 1..8 so a0[RT]/a1[RT] stay in registers;
// the route tail overlaps one warp per entry for ranks/groups/slots. Per (row, column) the
// GEMV is bit-identical to ling_bf16_linear_f32_kernel<ROWS>: same ascending c8 order, same fma8 chain, same
// warp_reduce_sum5, same fp32 store (the xu load is shared by the two columns when CPW = 2). w.cntc[H / 128] holds
// the counter: one int past the down kernel's H/128 slots, inside the 256-aligned cntc part of the workspace (it
// it must start 0; the last CTA rewrites it to 0). Launched only when group routing, H == 4096, NE == 512:
// any other shape keeps the two-launch path. RT = 9 covers every T > 8 (the launcher guard allows T <= 32).
// RT is the token count T as a compile-time constant (1..8) for the weight-once SWAP loop: float a0[RT] / a1[RT]
// are then scalarized into registers (STACK 0; a runtime T forced a0[8] into local memory on every c8
// iteration). RT = 9 is the two-pass (up to 8 rows a pass) weight-once loop for T > 8 (used for T = 9..32 by
// gb_ling_fmoe_forward_with_router). RT = 0 is the legacy row-major GEMV (runtime T, no weight-once caching) used by
// REXL3_LING_ROUTER_SWAP=0 / REXL3_LING_FMOE_OPT=0.
template <int CPW, int RT>
__global__ void __launch_bounds__(256) ling_router_and_route_group_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits, const __nv_bfloat16* __restrict__ shared_gate,
    const float* __restrict__ expert_bias, float scale, void* route_base, int emax,
    int T, int NE, int H, int K, int n_group, int topk_group, int* __restrict__ route_cnt, int sfu) {
    __shared__ int s_exp[ROUTE_EMAX];
    __shared__ float s_wt[ROUTE_EMAX];
    __shared__ int s_rank[ROUTE_EMAX];
    __shared__ int s_gid[ROUTE_EMAX];
    __shared__ int s_ntok[ROUTE_EMAX];
    __shared__ int s_goff[ROUTE_EMAX];
    __shared__ float s_suk[ROUTE_THREADS / 32][16];
    __shared__ int s_ik[ROUTE_THREADS / 32][16];
    __shared__ float s_gs[ROUTE_THREADS / 32][8];
    __shared__ int s_ecnt[513];
    __shared__ int s_egid[513];
    __shared__ float s_sb[512];
    __shared__ float s_su[512];
    __shared__ int s_last;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int j0 = blockIdx.x * (8 * CPW) + CPW * warp;
    const int k8 = H >> 3;
    if constexpr (RT == 0) {
        for (int r = 0; r < T; ++r) {
            const __nv_bfloat16* xr = x + (size_t)r * H;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll 4
            for (int c8 = lane; c8 < k8; c8 += 32) {
                const uint4 xu = *reinterpret_cast<const uint4*>(xr + c8 * 8);
                const uint4 wu0 = *reinterpret_cast<const uint4*>(w + (size_t)j0 * H + c8 * 8);
                a0 = ling_fma8_bf16(a0, xu, wu0);
                if constexpr (CPW == 2) {
                    const uint4 wu1 = *reinterpret_cast<const uint4*>(w + (size_t)(j0 + 1) * H + c8 * 8);
                    a1 = ling_fma8_bf16(a1, xu, wu1);
                }
            }
            const float v0 = ling_warp_reduce_sum5(a0);
            float v1 = 0.f;
            if constexpr (CPW == 2) v1 = ling_warp_reduce_sum5(a1);
            if (lane == 0) {
                logits[(size_t)r * NE + j0] = v0;
                if constexpr (CPW == 2) logits[(size_t)r * NE + j0 + 1] = v1;
            }
        }
    } else if constexpr (RT <= 8) {
        // T == RT <= 8 (the launcher's guard): load each router weight row ONCE and fold every token's x into
        // per-token accumulators. Same ascending c8 FMA order per (r, j0) -> bit-identical to the row-major loop,
        // with T-times less DRAM traffic on the 4.2 MiB router matrix.
        constexpr int R = RT;
        float a0[R] = {};
        float a1[R] = {};
        (void)a1;
#pragma unroll 4
        for (int c8 = lane; c8 < k8; c8 += 32) {
            const uint4 wu0 = *reinterpret_cast<const uint4*>(w + (size_t)j0 * H + c8 * 8);
            uint4 wu1;
            if constexpr (CPW == 2)
                wu1 = *reinterpret_cast<const uint4*>(w + (size_t)(j0 + 1) * H + c8 * 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)r * H + c8 * 8);
                a0[r] = ling_fma8_bf16(a0[r], xu, wu0);
                if constexpr (CPW == 2) a1[r] = ling_fma8_bf16(a1[r], xu, wu1);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v0 = ling_warp_reduce_sum5(a0[r]);
            if (lane == 0) logits[(size_t)r * NE + j0] = v0;
            if constexpr (CPW == 2) {
                const float v1 = ling_warp_reduce_sum5(a1[r]);
                if (lane == 0) logits[(size_t)r * NE + j0 + 1] = v1;
            }
        }
    } else {
        // T = 9..16 (the launcher's guard, RT = 9): two weight-once passes of up to 8 rows each. The accumulator
        // arrays keep the RT = 8 compile-time-8 shape, so every index is a constant and a0/a1 stay in registers
        // (STACK 0); each pass runs the same ascending c8 FMA order per (r, j0), so the logits are bit-identical
        // to the row-major loop and the router matrix is read only twice.
        (void)RT;
#pragma unroll 1
        for (int r0 = 0; r0 < T; r0 += 8) {
            const int rn = T - r0 < 8 ? T - r0 : 8;
            float a0[8] = {};
            float a1[8] = {};
            (void)a1;
#pragma unroll 4
            for (int c8 = lane; c8 < k8; c8 += 32) {
                const uint4 wu0 = *reinterpret_cast<const uint4*>(w + (size_t)j0 * H + c8 * 8);
                uint4 wu1;
                if constexpr (CPW == 2)
                    wu1 = *reinterpret_cast<const uint4*>(w + (size_t)(j0 + 1) * H + c8 * 8);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rn) {
                        const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * H + c8 * 8);
                        a0[r] = ling_fma8_bf16(a0[r], xu, wu0);
                        if constexpr (CPW == 2) a1[r] = ling_fma8_bf16(a1[r], xu, wu1);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < rn) {
                    const float v0 = ling_warp_reduce_sum5(a0[r]);
                    if (lane == 0) logits[(size_t)(r0 + r) * NE + j0] = v0;
                    if constexpr (CPW == 2) {
                        const float v1 = ling_warp_reduce_sum5(a1[r]);
                        if (lane == 0) logits[(size_t)(r0 + r) * NE + j0 + 1] = v1;
                    }
                }
            }
        }
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) s_last = (atomicAdd(route_cnt, 1) == (int)gridDim.x - 1);
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x == 0) *route_cnt = 0;

    RouteGroupArgs args{logits, 1, shared_gate, expert_bias, scale, route_base, emax,
                        T, NE, K, n_group, topk_group, sfu};
    ling_route_group_body(args, s_exp, s_wt, s_rank, s_gid, s_ntok, s_goff, s_suk, s_ik, s_gs, s_ecnt, s_egid, s_sb, s_su);
}

// V2 zero-smem router GEMV (REXL3_LING_FMOE_V2): one warp owns one output column j = blockIdx.x * 4 + warp, so the
// 512-column Ling-3.3-Flash router is grid = 128 CTAs x 128 threads with ZERO static shared memory. Per (row, column)
// the FMA chain, ascending c8 order and warp reduction are the exact ling_fma8_bf16 / ling_warp_reduce_sum5 of the
// legacy fused router, so the written logits keep their bits. It launches beside the standalone ling_route_group_kernel
// (no __threadfence, no atomicAdd arrival counter, no 20 KiB static smem on 64 CTAs).
// RT = T as a compile-time constant (1..8, weight-once loop with scalarized accumulators), RT = 9 the two-pass
// (up to 8 rows a pass) weight-once loop for any T > 8 (T = 9..32 under the fused-router launcher guard).
template <int RT>
__global__ void __launch_bounds__(128, 4) ling_router_gemv_v2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits, int T, int NE, int H) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int j = blockIdx.x * WARPS + warp;
    if (j >= NE) return;
    const int k8 = H >> 3;
    if constexpr (RT >= 1 && RT <= 8) {
        constexpr int R = RT;
        float a[R] = {};
#pragma unroll 4
        for (int c8 = lane; c8 < k8; c8 += 32) {
            const uint4 wu = *reinterpret_cast<const uint4*>(w + (size_t)j * H + c8 * 8);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)r * H + c8 * 8);
                a[r] = ling_fma8_bf16(a[r], xu, wu);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = ling_warp_reduce_sum5(a[r]);
            if (lane == 0) logits[(size_t)r * NE + j] = v;
        }
    } else {
        // T = 9..16 (the launcher's guard): two weight-once passes of up to 8 rows each, a[8] scalarized in registers
        (void)RT;
#pragma unroll 1
        for (int r0 = 0; r0 < T; r0 += 8) {
            const int rn = T - r0 < 8 ? T - r0 : 8;
            float a[8] = {};
#pragma unroll 4
            for (int c8 = lane; c8 < k8; c8 += 32) {
                const uint4 wu = *reinterpret_cast<const uint4*>(w + (size_t)j * H + c8 * 8);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rn) {
                        const uint4 xu = *reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * H + c8 * 8);
                        a[r] = ling_fma8_bf16(a[r], xu, wu);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < rn) {
                    const float v = ling_warp_reduce_sum5(a[r]);
                    if (lane == 0) logits[(size_t)(r0 + r) * NE + j] = v;
                }
            }
        }
    }
}

struct GateUpArgs {
    const __nv_bfloat16* x;  // [T][H]
    const void* route;
    int emax;
    const uint64_t *gT, *gSu, *gSv, *uT, *uSu, *uSv, *dSu;
    const int* ktab;  // [experts + 1][3]
    float* part;
    int* cnt;
    half* xd;
    int H, I, KC;     // KC: k chunks (H / 128 must be a multiple)
    int ne;           // routed expert count (the shared expert is entry ne)
    int nex;          // NE + has_shared: the rows the [nex] pointer tables / ktab can be indexed by
    float routed_limit, shared_limit;  // SwiGLU clamps (<= 0: no clamp)
    const half* xr_pre;  // REXL3_LING_FMOE_DECODE_PREROT: pre-rotated [slot][2][H] rows (reused w.y); nullptr = inline
};
// Wave-13 decode contract: the route buffer only ever holds experts < nex (a shared-expert entry e == NE is emitted
// only while shared_gate != nullptr, i.e. has_shared == true -> nex = NE + 1). Clamping here keeps every
// ktab / pointer-table / shared_limit dereference in the decode kernels provably in range when the shared expert is
// disabled (shared_gate == nullptr -> nex = NE), at one predicated select per group.
template <class A>
__device__ __forceinline__ int decode_expert(const A& a, int e) {
    return (unsigned)e < (unsigned)a.nex ? e : 0;
}
template <bool POST_SILU, bool SHUF, bool EF>
__global__ void __launch_bounds__(WARPS * 32, 4) ling_gate_up_kernel(GateUpArgs a) {
    extern __shared__ __align__(16) half smem_x[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Route r = route_view(const_cast<void*>(a.route), a.emax);
    const int NB = a.I >> 7;
    const int jobs = 2 * NB * a.KC;
    const int job = blockIdx.x * WARPS + warp;
    const int grp = job / jobs;
    if (grp >= r.hdr[0]) return;
    int q = job - grp * jobs;
    const int kc = q % a.KC;
    q /= a.KC;
    const int nb = q % NB;
    const int mat = q / NB;  // 0 gate, 1 up

    const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const half* su = reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]);

    const int kblocks = (a.H >> 7) / a.KC;  // 128-wide k blocks this warp covers
    const int kb0 = kc * kblocks;
    const int xstride = kblocks * 128 + 8;  // +8 halves: conflict-free B fragment reads
    half* xs = smem_x + warp * GT * xstride;

    // stage the group's tokens rotated by this matrix's suh: xs[c][k] = (H (x * suh) / sqrt(128))[kb0 * 128 + k]
    for (int c = 0; c < GT; ++c) {
        for (int b = 0; b < kblocks; ++b) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (c < ntok) {
                const int tok = r.s_tok[off + c];
                const int k = (kb0 + b) * 128 + 4 * lane;
                float s[4];
                ld_bf16x4(a.x + (size_t)tok * a.H + k, v);
                ld_f16x4(su + k, s);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= s[i];
                had128(v, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= RS128;
            }
            st_f16x4(xs + c * xstride + b * 128 + 4 * lane, v);
        }
    }
    __syncwarp();

    const int g = lane >> 2, t = lane & 3;
    const size_t tw = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.I >> 4) * tw;
    const uint32_t* base = T + (size_t)(kb0 * 8) * stride_k + (size_t)nb * 8 * tw;
    const half* xrow = xs + g * xstride + 2 * t;
    auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
        b0 = *reinterpret_cast<const uint32_t*>(xrow + kt * 16);
        b1 = *reinterpret_cast<const uint32_t*>(xrow + kt * 16 + 8);
    };
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
    run_tiles_bits<EF, SHUF>(bits, base, stride_k, kblocks * 8, lane, acc, getb);

    const size_t pstride_mat = (size_t)a.KC * a.I;
    store_partials(acc, lane, ntok, [&](int c) {
        return a.part + ((size_t)(off + c) * 2 + mat) * pstride_mat + (size_t)kc * a.I + nb * 128;
    });
    __threadfence();
    int last = 0;
    if (lane == 0) last = atomicAdd(a.cnt + grp * NB + nb, 1) == 2 * a.KC - 1;
    last = __shfl_sync(0xffffffffu, last, 0);
    if (!last) return;
    __threadfence();

    // finish column block nb of every token of the group
    const half* gsv = reinterpret_cast<const half*>(a.gSv[e]);
    const half* usv = reinterpret_cast<const half*>(a.uSv[e]);
    const half* dsu = reinterpret_cast<const half*>(a.dSu[e]);
    const int col = nb * 128 + 4 * lane;
    float sg[4], sv[4], sd[4];
    ld_f16x4(gsv + col, sg);
    ld_f16x4(usv + col, sv);
    ld_f16x4(dsu + col, sd);
    for (int c = 0; c < ntok; ++c) {
        const int slot = off + c;
        const float* pg = a.part + ((size_t)slot * 2 + 0) * pstride_mat + col;
        const float* pu = a.part + ((size_t)slot * 2 + 1) * pstride_mat + col;
        float vg[4] = {0.f, 0.f, 0.f, 0.f}, vu[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < a.KC; ++k) {
            const float4 x0 = ldcg4(pg + (size_t)k * a.I);
            const float4 x1 = ldcg4(pu + (size_t)k * a.I);
            vg[0] += x0.x; vg[1] += x0.y; vg[2] += x0.z; vg[3] += x0.w;
            vu[0] += x1.x; vu[1] += x1.y; vu[2] += x1.z; vu[3] += x1.w;
        }
        had128(vg, lane);
        had128(vu, lane);
        float act[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float gv = vg[i] * RS128 * sg[i];
            float uv = vu[i] * RS128 * sv[i];
            if constexpr (!POST_SILU) {
                if (limit > 0.0f) {
                    gv = fminf(gv, limit);
                    uv = fmaxf(-limit, fminf(uv, limit));
                }
                act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
            } else {
                // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                float sl = gv / (1.f + __expf(-gv));
                if (limit > 0.0f) {
                    sl = fminf(sl, limit);
                    uv = fmaxf(-limit, fminf(uv, limit));
                }
                act[i] = sl * uv * sd[i];
            }
        }
        had128(act, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) act[i] *= RS128;
        st_f16x4(a.xd + (size_t)slot * a.I + col, act);
    }
    if (lane == 0) a.cnt[grp * NB + nb] = 0;
}
struct DownArgs {
    const half* xd;  // [emax][I] rotated activations
    const void* route;
    int emax;
    const uint64_t *dT, *dSv;
    const int* ktab;
    float* partd;
    float* y;
    int* cntd;
    int* cntc;
    __nv_bfloat16* out;  // [T][H]
    int H, I;
    int nex;             // NE + has_shared (see GateUpArgs::nex / decode_expert)
    const __nv_bfloat16* hidden;  // [T][H] residual stream (post previous layer)
    const float* norm_w;          // next layer input norm (or final norm)
    __nv_bfloat16* norm_out;      // next_dst (norm / final_normed)
    float eps;
    const half* suh_p0; half* xh_p0;
    const half* suh_p1; half* xh_p1;
    const half* suh_p2; half* xh_p2;
    int* cnt_epi;                 // cntc + NBD + 1 (self-resetting all-column-blocks counter)
    int atomic_y;                 // 1: lock-free L2 y_acc accumulation (REXL3_LING_DOWN_ATOMIC=1, norm_w == nullptr)
};

// Convert the fp32 L2-resident accumulation buffer y_acc [T][H] (reusing the start of the workspace y region) to
// bf16 output. Reads float4 from L2-hot y_acc, writes 4 bf16 with the same __floats2bfloat162_rn rounding as the
// legacy per-token combine (ling_down_t1_kernel / ling_down_v2_kernel route tail).
__global__ void ling_yacc_to_bf16_kernel(const float* __restrict__ y_acc, __nv_bfloat16* __restrict__ out, int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int nvec = n >> 2;  // n is a multiple of 4 (H % 128 == 0, 4 floats a thread)
    if (g >= nvec) return;
    const float4 q = *reinterpret_cast<const float4*>(y_acc + (size_t)g * 4);
    const float v[4] = {q.x, q.y, q.z, q.w};
    st_bf16x4(out + (size_t)g * 4, v);
}

__device__ __forceinline__ void ling_down_fused_epilogue_row_cta(const DownArgs& a, int row, float* sm) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = (size_t)row * a.H;
    const int nvec = a.H / 8;
    const int NBD = a.H >> 7;

    #pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
        const int vt = tid + 128 * hb;
        float ss = 0.f;
        #pragma unroll 1
        for (int v = vt; v < nvec; v += 256) {
            const uint2* xp = reinterpret_cast<const uint2*>(a.hidden + base + (size_t)v * 8);
            const uint2* rp = reinterpret_cast<const uint2*>(a.out + base + (size_t)v * 8);
            uint2* hp = (uint2*)const_cast<__nv_bfloat16*>(a.hidden + base + (size_t)v * 8);
            #pragma unroll 1
            for (int u = 0; u < 2; ++u) {
                const uint2 xu = xp[u], ru = rp[u];
                const uint16_t b0 = lpf_f2bf(__fadd_rn(lpf_bf2f(xu.x & 0xFFFFu), lpf_bf2f(ru.x & 0xFFFFu)));
                const uint16_t b1 = lpf_f2bf(__fadd_rn(lpf_bf2f(xu.x >> 16), lpf_bf2f(ru.x >> 16)));
                const uint16_t b2 = lpf_f2bf(__fadd_rn(lpf_bf2f(xu.y & 0xFFFFu), lpf_bf2f(ru.y & 0xFFFFu)));
                const uint16_t b3 = lpf_f2bf(__fadd_rn(lpf_bf2f(xu.y >> 16), lpf_bf2f(ru.y >> 16)));
                const float f0 = lpf_bf2f(b0), f1 = lpf_bf2f(b1), f2 = lpf_bf2f(b2), f3 = lpf_bf2f(b3);
                ss = __fadd_rn(ss, __fmul_rn(f0, f0));
                ss = __fadd_rn(ss, __fmul_rn(f1, f1));
                ss = __fadd_rn(ss, __fmul_rn(f2, f2));
                ss = __fadd_rn(ss, __fmul_rn(f3, f3));
                hp[u] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16));
            }
        }
        ss = lpf_warp_sum(ss);
        if (lane == 0) sm[warp + 4 * hb] = ss;
    }
    __syncthreads();
    float s = sm[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    const float inv = 1.0f / sqrtf(s / (float)a.H + a.eps);
    __syncthreads();

    #pragma unroll 1
    for (int v = tid; v < nvec; v += 128) {
        const uint2* xp = reinterpret_cast<const uint2*>(a.hidden + base + (size_t)v * 8);
        const float4* wp = reinterpret_cast<const float4*>(a.norm_w + (size_t)v * 8);
        uint2* yp = reinterpret_cast<uint2*>(a.norm_out + base + (size_t)v * 8);
        #pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            const uint2 xu = xp[u];
            const float4 wv = wp[u];
            const uint16_t o0 = lpf_f2bf(__fmul_rn(__fmul_rn(lpf_bf2f(xu.x & 0xFFFFu), inv), wv.x));
            const uint16_t o1 = lpf_f2bf(__fmul_rn(__fmul_rn(lpf_bf2f(xu.x >> 16), inv), wv.y));
            const uint16_t o2 = lpf_f2bf(__fmul_rn(__fmul_rn(lpf_bf2f(xu.y & 0xFFFFu), inv), wv.z));
            const uint16_t o3 = lpf_f2bf(__fmul_rn(__fmul_rn(lpf_bf2f(xu.y >> 16), inv), wv.w));
            yp[u] = make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16), (uint32_t)o2 | ((uint32_t)o3 << 16));
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int blk = warp; blk < NBD; blk += WARPS) {
        const int col = blk * 128 + 4 * lane;
        const uint2 nu = *(const uint2*)(a.norm_out + base + col);
        const float n0 = lpf_bf2f(nu.x & 0xFFFFu), n1 = lpf_bf2f(nu.x >> 16);
        const float n2 = lpf_bf2f(nu.y & 0xFFFFu), n3 = lpf_bf2f(nu.y >> 16);
        #pragma unroll 1
        for (int p = 0; p < 3; ++p) {
            const half* suh = (p == 0) ? a.suh_p0 : (p == 1) ? a.suh_p1 : a.suh_p2;
            half* xh = (p == 0) ? a.xh_p0 : (p == 1) ? a.xh_p1 : a.xh_p2;
            if (!suh || !xh) continue;
            float v[4], su[4];
            ld_f16x4(suh + col, su);
            v[0] = n0 * su[0]; v[1] = n1 * su[1]; v[2] = n2 * su[2]; v[3] = n3 * su[3];
            gbx::fwht128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
            st_f16x4(xh + base + col, v);
        }
    }
}

template <bool SHUF, bool EF>
__global__ void __launch_bounds__(WARPS * 32, 4) ling_down_kernel(DownArgs a) {
    do {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const Route r = route_view(const_cast<void*>(a.route), a.emax);
        const int NBD = a.H >> 7, KCD = a.I >> 7;
        const int jobs = NBD * KCD;
        const int job = blockIdx.x * WARPS + warp;
        const int grp = job / jobs;
        const int U = r.hdr[0];
        if (grp >= U) break;
        const int q = job - grp * jobs;
        const int kc = q % KCD, nb = q / KCD;

        const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
        const int bits = a.ktab[e * 3 + 2];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(a.dT[e]);
        const int g = lane >> 2, t = lane & 3;

        uint32_t bx[8][2];
        {
            const int c = g < ntok ? g : 0;
            const half* src = a.xd + (size_t)(off + c) * a.I + kc * 128 + 2 * t;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                bx[kt][0] = g < ntok ? __ldcg(reinterpret_cast<const unsigned int*>(src + kt * 16)) : 0u;
                bx[kt][1] = g < ntok ? __ldcg(reinterpret_cast<const unsigned int*>(src + kt * 16 + 8)) : 0u;
            }
        }
        const size_t tw = 4 * (size_t)bits;
        const size_t stride_k = (size_t)(a.H >> 4) * tw;
        const uint32_t* base = T + (size_t)(kc * 8) * stride_k + (size_t)nb * 8 * tw;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            uint32_t x0 = bx[0][0], x1 = bx[0][1];
#pragma unroll
            for (int i = 1; i < 8; ++i)
                if (kt == i) { x0 = bx[i][0]; x1 = bx[i][1]; }
            b0 = x0;
            b1 = x1;
        };
        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
        run_tiles_bits<EF, SHUF>(bits, base, stride_k, 8, lane, acc, getb);

        store_partials(acc, lane, ntok, [&](int c) {
            return a.partd + ((size_t)(off + c) * KCD + kc) * a.H + nb * 128;
        });
        __threadfence();
        int last = 0;
        if (lane == 0) last = atomicAdd(a.cntd + grp * NBD + nb, 1) == KCD - 1;
        last = __shfl_sync(0xffffffffu, last, 0);
        if (!last) break;
        __threadfence();

        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
        const int col = nb * 128 + 4 * lane;
        float sv[4];
        ld_f16x4(dsv + col, sv);
        for (int c = 0; c < ntok; ++c) {
            const int slot = off + c;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < KCD; ++k) {
                const float4 x = ldcg4(a.partd + ((size_t)slot * KCD + k) * a.H + col);
                v[0] += x.x; v[1] += x.y; v[2] += x.z; v[3] += x.w;
            }
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i];
            *reinterpret_cast<float4*>(a.y + (size_t)slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (lane == 0) a.cntd[grp * NBD + nb] = 0;
        __threadfence();
        int lastc = 0;
        if (lane == 0) lastc = atomicAdd(a.cntc + nb, 1) == U - 1;
        lastc = __shfl_sync(0xffffffffu, lastc, 0);
        if (!lastc) break;
        __threadfence();

        const int Tn = r.hdr[2], KT = r.hdr[3];
        for (int tok = 0; tok < Tn; ++tok) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < KT; ++k) {
                const int slot = r.e_slot[tok * KT + k];
                const float w = r.s_w[slot];
                const float4 x = ldcg4(a.y + (size_t)slot * a.H + col);
                v[0] += w * x.x; v[1] += w * x.y; v[2] += w * x.z; v[3] += w * x.w;
            }
            st_bf16x4(a.out + (size_t)tok * a.H + col, v);
        }
        if (lane == 0) a.cntc[nb] = 0;
    } while (0);

    if (a.norm_w && a.norm_out && a.hidden && a.cnt_epi) {
        __syncthreads();
        __threadfence();
        __shared__ int s_last_cta;
        __shared__ float sm[8];
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(a.cnt_epi, 1);
            if (prev == (int)gridDim.x - 1) {
                *a.cnt_epi = 0;
                s_last_cta = 1;
            } else {
                s_last_cta = 0;
            }
        }
        __syncthreads();
        if (!s_last_cta) return;
        __threadfence();
        const int Tn = route_view(const_cast<void*>(a.route), a.emax).hdr[2];
        #pragma unroll 1
        for (int row = 0; row < Tn; ++row) {
            ling_down_fused_epilogue_row_cta(a, row, sm);
            __syncthreads();
        }
    }
}

// CTA-fused no-split-K gate/up kernel (T >= 2 fast path). A 4-warp CTA runs 2 (group, column-block) pairs:
// even warp = gate, odd warp = up. Each warp streams the whole H (128-wide k blocks) into its own 2,176 B
// staging buffer, accumulating one kc chunk (kblocks blocks) at a time and adding that kc's fp32 partial into a
// shared transpose buffer in ascending kc order (bit-identical to the legacy part[] sum). ZERO global partial
// traffic, ZERO __threadfence, ZERO atomicAdd(a.cnt). Static shared: 8,704 B staging + 16,384 B fp32 sums.
template <bool POST_SILU, bool SHUF, bool EF>
__global__ void __launch_bounds__(WARPS * 32, 4) ling_gate_up_fused_kernel(GateUpArgs a) {
    constexpr int XSTRIDE = 128 + 8;  // +8 halves: conflict-free B fragment reads
    __shared__ __align__(16) half sxs[WARPS * GT * XSTRIDE];
    __shared__ __align__(16) float ssum[2 * 2 * GT * 128];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Route r = route_view(const_cast<void*>(a.route), a.emax);
    const int NB = a.I >> 7;
    const int pair = warp >> 1, mat = warp & 1;  // pair in CTA, 0 gate / 1 up
    const int p = blockIdx.x * 2 + pair;
    const int grp = p / NB, nb = p % NB;
    const int U = r.hdr[0];
    const bool active = grp < U;

    for (int i = threadIdx.x; i < 2 * 2 * GT * 128; i += blockDim.x) ssum[i] = 0.f;
    __syncthreads();

    const int pair_base = pair * (2 * GT * 128);
    if (active) {
        const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
        const int bits = a.ktab[e * 3 + mat];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
        const half* su = reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]);
        const int kblocks = (a.H >> 7) / a.KC;  // 128-wide k blocks a kc chunk
        const int g = lane >> 2, t = lane & 3;
        const size_t tw = 4 * (size_t)bits;
        const size_t stride_k = (size_t)(a.I >> 4) * tw;
        half* xs = sxs + warp * (GT * XSTRIDE);
        float* srow_base = ssum + pair_base + mat * (GT * 128);
        const half* xrow = xs + g * XSTRIDE + 2 * t;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            b0 = *reinterpret_cast<const uint32_t*>(xrow + kt * 16);
            b1 = *reinterpret_cast<const uint32_t*>(xrow + kt * 16 + 8);
        };
        for (int kc = 0; kc < a.KC; ++kc) {
            const int kb0 = kc * kblocks;
            float acc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
            for (int b = 0; b < kblocks; ++b) {
                const int kb = kb0 + b;
                for (int c = 0; c < GT; ++c) {
                    float v[4] = {0.f, 0.f, 0.f, 0.f};
                    if (c < ntok) {
                        const int tok = r.s_tok[off + c];
                        const int k = kb * 128 + 4 * lane;
                        float s[4];
                        ld_bf16x4(a.x + (size_t)tok * a.H + k, v);
                        ld_f16x4(su + k, s);
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] *= s[i];
                        had128(v, lane);
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] *= RS128;
                    }
                    st_f16x4(xs + c * XSTRIDE + 4 * lane, v);
                }
                __syncwarp();
                const uint32_t* base = T + (size_t)(kb * 8) * stride_k + (size_t)nb * 8 * tw;
                run_tiles_fused_bits<EF, SHUF>(bits, base, stride_k, 8, lane, acc, getb);
                __syncwarp();
            }
            add_partials(acc, lane, ntok, [&](int c) { return srow_base + c * 128; });
        }
    }
    __syncthreads();
    if (active && mat == 0) {
        const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
        const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
        const half* gsv = reinterpret_cast<const half*>(a.gSv[e]);
        const half* usv = reinterpret_cast<const half*>(a.uSv[e]);
        const half* dsu = reinterpret_cast<const half*>(a.dSu[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sg[4], sv[4], sd[4];
        ld_f16x4(gsv + col, sg);
        ld_f16x4(usv + col, sv);
        ld_f16x4(dsu + col, sd);
        const float* sbg = ssum + pair_base;
        const float* sbu = ssum + pair_base + GT * 128;
        for (int c = 0; c < ntok; ++c) {
            const int slot = off + c;
            float vg[4], vu[4];
            vg[0] = sbg[c * 128 + lcol + 0]; vg[1] = sbg[c * 128 + lcol + 1];
            vg[2] = sbg[c * 128 + lcol + 2]; vg[3] = sbg[c * 128 + lcol + 3];
            vu[0] = sbu[c * 128 + lcol + 0]; vu[1] = sbu[c * 128 + lcol + 1];
            vu[2] = sbu[c * 128 + lcol + 2]; vu[3] = sbu[c * 128 + lcol + 3];
            had128(vg, lane);
            had128(vu, lane);
            float act[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = vg[i] * RS128 * sg[i];
                float uv = vu[i] * RS128 * sv[i];
                if constexpr (!POST_SILU) {
                    if (limit > 0.0f) {
                        gv = fminf(gv, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                } else {
                    // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                    float sl = gv / (1.f + __expf(-gv));
                    if (limit > 0.0f) {
                        sl = fminf(sl, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = sl * uv * sd[i];
                }
            }
            had128(act, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) act[i] *= RS128;
            st_f16x4(a.xd + (size_t)slot * a.I + col, act);
        }
    }
}

// V2 CTA-local gate/up kernel (REXL3_LING_FMOE_V2, T >= 1): one 4-warp CTA owns one (group, column block nb). The
// warps split the work as (gate, k-half 0/1) and (up, k-half 0/1): warp w runs mat = w >> 1, kh = w & 1 over the
// KB / 2 128-wide k blocks of its H half. Each warp stages ONE k block at a time into its own s_xs[GT][136] tile
// (only the group's ntok token rows are written; getb returns 0 for g >= ntok), and accumulates continuously into
// acc[8][4] across all its k blocks: NO per-kc reset, NO global part[], NO __threadfence, NO atomicAdd(a.cnt).
// After the loop all 4 warps write their acc into the shared fp32 transpose buffer s_red[4][GT][128] (the same
// 16,384 B static smem as the staging tile, via a union) and the 4 warps parallelize the epilogue over the group's
// tokens (c = warp, warp + 4): vg = s_red[0] + s_red[1], vu = s_red[2] + s_red[3], then the same had128 / SwiGLU
// clamp / had128 epilogue as the legacy kernel. The 2-way k-half fp32 sum changes the association of the legacy
// split-K sum (cos >= 0.999999 vs it, not bit-identical).
// REXL3_LING_FMOE_DECODE_PREROT (a.xr_pre != nullptr): the gate/up rotated rows were computed ONCE per active slot
// by ling_decode_prerot_kernel, so every CTA skips the su loads and had128 completely and getb reads the L2-hot
// pre-rotated row directly (bit-identical fp16 fragments); dynamic smem then needs only the 4,096 B epilogue
// transpose instead of the 8,704 B inline staging. The epilogue reduces the 4 warps' partials two at a time through
// that single [GT][128] buffer (gate halves, keep the gate factor in registers, up halves), arithmetically
// identical to summing rg0 + rg1 / ru0 + ru1.
template <bool POST_SILU, bool SHUF, bool EF, bool LOW8 = false, bool PREF2 = false, int MINCTA = (LOW8 ? 5 : 4)>
__global__ void __launch_bounds__(WARPS * 32, MINCTA) ling_gate_up_v2_kernel(GateUpArgs a) {
    constexpr int XSTRIDE = 128 + 8;  // +8 halves: conflict-free B fragment reads
    extern __shared__ __align__(16) unsigned char s_mem[];  // prerot: 4,096 B; inline: 8,704 B staging
    half* sxs = reinterpret_cast<half*>(s_mem);
    float* s_red = reinterpret_cast<float*>(s_mem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Route r = route_view(const_cast<void*>(a.route), a.emax);
    const int NB = a.I >> 7;
    const int grp = blockIdx.x / NB, nb = blockIdx.x % NB;
    if (grp >= r.hdr[0]) return;  // uniform per CTA: all 4 warps share grp, safe before any __syncthreads

    const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
    const int mat = warp >> 1, kh = warp & 1;
    const int bits = a.ktab[e * 3 + mat];
    // LOW8 never runs with prerot (the launcher falls back to the full kernel when a.xr_pre != nullptr), so the
    // prerot pointers are compile-time null and T / su are reloaded per chunk from the kernel's argument tables;
    // together with the 4-bit packed token ids (T <= 8) this frees the ~8 registers the 96-register 5-CTA cap
    // needs. Identical arithmetic and staging for both instantiations.
    const uint32_t* T = nullptr;
    const half* su = nullptr;
    if constexpr (!LOW8) {
        T = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
        su = reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]);
    }
    const half* xr_pre = LOW8 ? nullptr : a.xr_pre;
    const int half_kb = (a.H >> 7) >> 1;  // 128-wide k blocks of this warp's H half (H / 256)
    const int kb0 = kh * half_kb;
    const int g = lane >> 2, t = lane & 3;
    const size_t tw = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.I >> 4) * tw;
    half* xs = sxs + warp * (GT * XSTRIDE);
    const bool ok = g < ntok;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
    uint32_t tpk = 0u;  // LOW8: token ids (0..7) packed 4 bits each, one register instead of a route pointer
    if constexpr (LOW8) {
#pragma unroll
        for (int c = 0; c < GT; ++c)
            if (c < ntok) tpk |= ((uint32_t)r.s_tok[off + c] & 15u) << (4 * c);
    }
    if (ntok <= 2 && (half_kb & 3) == 0) {
        // Wave 11: stage 4 consecutive 128-wide k blocks (2 token rows x 4 k blocks x XSTRIDE = 1,088 halves, the
        // exact size of the old 8-row x 1-block per-warp tile) into the same union, then run ONE continuous
        // run_tiles_fused_bits pass over the 32 k tiles of the batch: 4x fewer cold re-primes at T = 2..6 where
        // 95%+ of groups have ntok <= 2. Row index inside the batch is kb_local * 2 + token.
        const int nb_batch = half_kb >> 2;
        const half* xbase = xs + g * XSTRIDE + 2 * t;
        const half* xr_row = xr_pre ? xr_pre + ((size_t)(off + (ok ? g : 0)) * 2 + mat) * a.H + 2 * t : nullptr;
        const half* xr_batch = nullptr;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            if (ok) {
                const int kb_local = kt >> 3, lk = kt & 7;
                const half* p = xr_pre ? xr_batch + (size_t)kb_local * 128 + lk * 16
                                       : xbase + (size_t)(kb_local * 2) * XSTRIDE + lk * 16;
                b0 = *reinterpret_cast<const uint32_t*>(p);
                b1 = *reinterpret_cast<const uint32_t*>(p + 8);
            } else {
                b0 = 0u;
                b1 = 0u;
            }
        };
        auto do_bq = [&](int bq) {
            const int kbb = kb0 + bq * 4;
            if (xr_pre == nullptr) {
                const half* su_l = LOW8 ? reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]) : su;
                for (int c = 0; c < ntok; ++c) {
                    const int tok = LOW8 ? (int)((tpk >> (4 * c)) & 15u) : r.s_tok[off + c];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int k = (kbb + b) * 128 + 4 * lane;
                        float v[4], s[4];
                        ld_bf16x4(a.x + (size_t)tok * a.H + k, v);
                        ld_f16x4(su_l + k, s);
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] *= s[i];
                        had128(v, lane);
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] *= RS128;
                        st_f16x4(xs + (b * 2 + c) * XSTRIDE + 4 * lane, v);
                    }
                }
                __syncwarp();
            }
            xr_batch = xr_row + (size_t)kbb * 128;
            const uint32_t* T_l = LOW8 ? reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]) : T;
            const uint32_t* base = T_l + (size_t)(kbb * 8) * stride_k + (size_t)nb * 8 * tw;
            run_tiles_fused_bits<EF, SHUF, LOW8, PREF2>(bits, base, stride_k, 32, lane, acc, getb);
            if (xr_pre == nullptr) __syncwarp();
        };
        if constexpr (LOW8) {
            // LOW8: keep the outer k-chunk counter in 16 B of static shared memory so ptxas's 96-register cap
            // does not spill it to a stack frame inside run_tiles.
            __shared__ int s_bq[4];
#pragma unroll 1
            for (s_bq[warp] = 0; s_bq[warp] < nb_batch; ++s_bq[warp]) do_bq(s_bq[warp]);
        } else {
#pragma unroll 1
            for (int bq = 0; bq < nb_batch; ++bq) do_bq(bq);
        }
    } else {
        const half* xrow = xs + g * XSTRIDE + 2 * t;
        const half* xr_row = xr_pre ? xr_pre + ((size_t)(off + (ok ? g : 0)) * 2 + mat) * a.H + 2 * t : nullptr;
        const half* xr_kb = nullptr;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            if (ok) {
                const half* p = xr_pre ? xr_kb + kt * 16 : xrow + kt * 16;
                b0 = *reinterpret_cast<const uint32_t*>(p);
                b1 = *reinterpret_cast<const uint32_t*>(p + 8);
            } else {
                b0 = 0u;
                b1 = 0u;
            }
        };
        auto do_b = [&](int b) {
            const int kb = kb0 + b;
            if (xr_pre == nullptr) {
                const half* su_l = LOW8 ? reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]) : su;
                for (int c = 0; c < ntok; ++c) {
                    const int tok = LOW8 ? (int)((tpk >> (4 * c)) & 15u) : r.s_tok[off + c];
                    const int k = kb * 128 + 4 * lane;
                    float v[4], s[4];
                    ld_bf16x4(a.x + (size_t)tok * a.H + k, v);
                    ld_f16x4(su_l + k, s);
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] *= s[i];
                    had128(v, lane);
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] *= RS128;
                    st_f16x4(xs + c * XSTRIDE + 4 * lane, v);
                }
                __syncwarp();
            }
            xr_kb = xr_row + (size_t)kb * 128;
            const uint32_t* T_l = LOW8 ? reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]) : T;
            const uint32_t* base = T_l + (size_t)(kb * 8) * stride_k + (size_t)nb * 8 * tw;
            run_tiles_fused_bits<EF, SHUF, LOW8, PREF2>(bits, base, stride_k, 8, lane, acc, getb);
            if (xr_pre == nullptr) __syncwarp();
        };
        if constexpr (LOW8) {
            __shared__ int s_kb[4];
#pragma unroll 1
            for (s_kb[warp] = 0; s_kb[warp] < half_kb; ++s_kb[warp]) do_b(s_kb[warp]);
        } else {
#pragma unroll 1
            for (int b = 0; b < half_kb; ++b) do_b(b);
        }
    }
    __syncthreads();
    if constexpr (!LOW8) {
        if (warp == 0) store_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();
        if (warp == 1) add_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();

        const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
        const half* gsv = reinterpret_cast<const half*>(a.gSv[e]);
        const half* usv = reinterpret_cast<const half*>(a.uSv[e]);
        const half* dsu = reinterpret_cast<const half*>(a.dSu[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sg[4], sv[4], sd[4];
        ld_f16x4(gsv + col, sg);
        ld_f16x4(usv + col, sv);
        ld_f16x4(dsu + col, sd);
        float gf[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = warp + WARPS * h;
            if (c < ntok) {
                float vg[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) vg[i] = s_red[c * 128 + lcol + i];
                had128(vg, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float gv = vg[i] * RS128 * sg[i];
                    if constexpr (!POST_SILU) {
                        if (limit > 0.0f) gv = fminf(gv, limit);
                        gf[h][i] = gv / (1.f + __expf(-gv));
                    } else {
                        // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                        float sl = gv / (1.f + __expf(-gv));
                        if (limit > 0.0f) sl = fminf(sl, limit);
                        gf[h][i] = sl;
                    }
                }
            }
        }
        __syncthreads();
        if (warp == 2) store_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();
        if (warp == 3) add_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = warp + WARPS * h;
            if (c < ntok) {
                const int slot = off + c;
                float vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) vu[i] = s_red[c * 128 + lcol + i];
                had128(vu, lane);
                float act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float uv = vu[i] * RS128 * sv[i];
                    if (limit > 0.0f) uv = fmaxf(-limit, fminf(uv, limit));
                    act[i] = gf[h][i] * uv * sd[i];
                }
                had128(act, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) act[i] *= RS128;
                st_f16x4(a.xd + (size_t)slot * a.I + col, act);
            }
        }
    } else {
        // LOW8 epilogue: park the gate factors in s_red and route the up partials through the second half of the
        // union (2 x 4,096 B <= 8,704 B staging). Removes the 8-float gf[2][4] live range across the up barrier
        // so the 5-CTA launch_bounds(128, 5) instantiation stays at 0 spill; the arithmetic is identical.
        float* s_up = s_red + GT * 128;
        if (warp == 0) store_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();
        if (warp == 1) add_partials(acc, lane, ntok, [&](int c) { return s_red + c * 128; });
        __syncthreads();

        const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
        const half* gsv = reinterpret_cast<const half*>(a.gSv[e]);
        const half* usv = reinterpret_cast<const half*>(a.uSv[e]);
        const half* dsu = reinterpret_cast<const half*>(a.dSu[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sg[4], sv[4], sd[4];
        ld_f16x4(gsv + col, sg);
        ld_f16x4(usv + col, sv);
        ld_f16x4(dsu + col, sd);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = warp + WARPS * h;
            if (c < ntok) {
                float vg[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) vg[i] = s_red[c * 128 + lcol + i];
                had128(vg, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float gv = vg[i] * RS128 * sg[i];
                    float sl;
                    if constexpr (!POST_SILU) {
                        if (limit > 0.0f) gv = fminf(gv, limit);
                        sl = gv / (1.f + __expf(-gv));
                    } else {
                        sl = gv / (1.f + __expf(-gv));
                        if (limit > 0.0f) sl = fminf(sl, limit);
                    }
                    s_red[c * 128 + lcol + i] = sl;
                }
            }
        }
        __syncthreads();
        if (warp == 2) store_partials(acc, lane, ntok, [&](int c) { return s_up + c * 128; });
        __syncthreads();
        if (warp == 3) add_partials(acc, lane, ntok, [&](int c) { return s_up + c * 128; });
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = warp + WARPS * h;
            if (c < ntok) {
                const int slot = off + c;
                float vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) vu[i] = s_up[c * 128 + lcol + i];
                had128(vu, lane);
                float act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float uv = vu[i] * RS128 * sv[i];
                    if (limit > 0.0f) uv = fmaxf(-limit, fminf(uv, limit));
                    act[i] = s_red[c * 128 + lcol + i] * uv * sd[i];
                }
                had128(act, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) act[i] *= RS128;
                st_f16x4(a.xd + (size_t)slot * a.I + col, act);
            }
        }
    }
}

// Wave-11 T == 1 gate/up kernel (REXL3_LING_FMOE_V2, T == 1): one 8-warp CTA per (group, column block nb).
// Warps split as mat = warp >> 2 (gate / up) and q = warp & 3 (quarter of H). Each warp stages the single token's
// ENTIRE H / 4 half row of its matrix ONCE into its own smem slice (H / 4 halves => 4 * H bytes per CTA = 16,384 B
// at H = 4096) and runs ONE continuous run_tiles_fused_bits(..., nkt = H / 64, ...) pass over its quarter
// (nkt = 64 at H = 4096): ONE cold prime per warp (the v2 kernel re-primed cur/nxt 16 times per warp at T = 1),
// 8 warps * E * NB = 720 warps = 15 warps/SM at the Ling-3.3 shape, ZERO global part[] / counters / fences,
// STACK 0. The 8 warps then store their fp32 partials (one token row, 128 floats each) into the union s_red[8][128]
// (4,096 B) and warp 0 sums the 4 quarters of gate and up (ascending q), applies had128 / SwiGLU clamp / had128
// and writes xd. ntok == 1 for every group at T == 1 (top-k excludes picked experts, the shared expert is distinct).
// REXL3_LING_FMOE_DECODE_PREROT (a.xr_pre != nullptr): the rotated row was computed ONCE per active slot by
// ling_decode_prerot_kernel, so getb reads the L2-hot pre-rotated row directly (identical fp16 fragments), the su
// loads and had128 staging vanish from all NB CTAs, and the launch needs only the 4,096 B s_red.
// Not bit-identical to ling_gate_up_v2_kernel (quarter-sum association, like v2's half-sum); cos >= 0.999999.
template <bool POST_SILU, bool SHUF, bool EF>
__global__ void __launch_bounds__(8 * 32, 2) ling_gate_up_t1_kernel(GateUpArgs a) {
    extern __shared__ __align__(16) unsigned char s_mem[];   // prerot: 4,096 B s_red; inline: max(4 * H, 4096) B
    half* sxs = reinterpret_cast<half*>(s_mem);
    float* s_red = reinterpret_cast<float*>(s_mem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Route r = route_view(const_cast<void*>(a.route), a.emax);
    const int NB = a.I >> 7;
    const int grp = blockIdx.x / NB, nb = blockIdx.x % NB;
    if (grp >= r.hdr[0]) return;  // uniform per CTA, safe before any __syncthreads

    const int e = decode_expert(a, r.g_exp[grp]), off = r.g_off[grp];
    const int mat = warp >> 2, q = warp & 3;
    const int qkb = (a.H >> 7) >> 2;         // 128-wide k blocks of one quarter (H / 512)
    const int kb0 = q * qkb;
    const int qhalf = a.H >> 2;              // halves staged by this warp (H / 4 = qkb * 128)
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const half* su = reinterpret_cast<const half*>(mat ? a.uSu[e] : a.gSu[e]);
    const size_t tw = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.I >> 4) * tw;
    const int tok = r.s_tok[off];
    const half* xr_pre = a.xr_pre;
    half* xs = sxs + (size_t)warp * qhalf;
    if (xr_pre == nullptr) {
        for (int b = 0; b < qkb; ++b) {
            const int k = (kb0 + b) * 128 + 4 * lane;
            float v[4], s[4];
            ld_bf16x4(a.x + (size_t)tok * a.H + k, v);
            ld_f16x4(su + k, s);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= s[i];
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128;
            st_f16x4(xs + b * 128 + 4 * lane, v);
        }
        __syncwarp();
    }
    const int g = lane >> 2, t = lane & 3;
    const bool ok = (g == 0);   // ntok == 1 at T == 1: only token slot 0 is staged/read
    const half* xbase = xs + 2 * t;
    const half* xr_base = xr_pre ? xr_pre + ((size_t)off * 2 + mat) * a.H + kb0 * 128 + 2 * t : nullptr;
    auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
        if (ok) {
            const half* p = xr_pre ? xr_base + kt * 16 : xbase + kt * 16;
            b0 = *reinterpret_cast<const uint32_t*>(p);
            b1 = *reinterpret_cast<const uint32_t*>(p + 8);
        } else {
            b0 = 0u;
            b1 = 0u;
        }
    };
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
    const uint32_t* base = T + (size_t)(kb0 * 8) * stride_k + (size_t)nb * 8 * tw;
    run_tiles_fused_bits<EF, SHUF>(bits, base, stride_k, qkb * 8, lane, acc, getb);
    __syncthreads();
    float* sr = s_red + warp * 128;
    store_partials(acc, lane, 1, [&](int c) { return sr + c * 128; });
    __syncthreads();

    if (warp == 0) {
        const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
        const half* gsv = reinterpret_cast<const half*>(a.gSv[e]);
        const half* usv = reinterpret_cast<const half*>(a.uSv[e]);
        const half* dsu = reinterpret_cast<const half*>(a.dSu[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sg[4], sv[4], sd[4];
        ld_f16x4(gsv + col, sg);
        ld_f16x4(usv + col, sv);
        ld_f16x4(dsu + col, sd);
        float vg[4], vu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = s_red[0 * 128 + lcol + i] + s_red[1 * 128 + lcol + i] +
                    s_red[2 * 128 + lcol + i] + s_red[3 * 128 + lcol + i];
            vu[i] = s_red[4 * 128 + lcol + i] + s_red[5 * 128 + lcol + i] +
                    s_red[6 * 128 + lcol + i] + s_red[7 * 128 + lcol + i];
        }
        had128(vg, lane);
        had128(vu, lane);
        float act[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float gv = vg[i] * RS128 * sg[i];
            float uv = vu[i] * RS128 * sv[i];
            if constexpr (!POST_SILU) {
                if (limit > 0.0f) {
                    gv = fminf(gv, limit);
                    uv = fmaxf(-limit, fminf(uv, limit));
                }
                act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
            } else {
                // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                float sl = gv / (1.f + __expf(-gv));
                if (limit > 0.0f) {
                    sl = fminf(sl, limit);
                    uv = fmaxf(-limit, fminf(uv, limit));
                }
                act[i] = sl * uv * sd[i];
            }
        }
        had128(act, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) act[i] *= RS128;
        st_f16x4(a.xd + (size_t)off * a.I + col, act);
    }
}

// No-split-K down kernel (T >= 2 fast path): one warp owns (group, column block nb) and runs all KCD = I / 128
// k chunks of I in order, adding each chunk's fp32 partial into a per-warp shared transpose buffer in ascending
// kc order (bit-identical to the legacy partd sum). ZERO partd global traffic, ZERO cntd atomics/fences, and
// E * (H / 128) warps instead of E * (H / 128) * KCD (~10x fewer CTAs and cnt_epi atomicAdds).
template <bool SHUF, bool EF>
__global__ void __launch_bounds__(WARPS * 32, 4) ling_down_nosplit_kernel(DownArgs a) {
    __shared__ __align__(16) float sbuf[WARPS * GT * 128];  // 16,384 B: per-warp [GT][128] fp32 sums
    do {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const Route r = route_view(const_cast<void*>(a.route), a.emax);
        const int NBD = a.H >> 7, KCD = a.I >> 7;
        const int job = blockIdx.x * WARPS + warp;
        const int grp = job / NBD;
        const int nb = job % NBD;
        const int U = r.hdr[0];
        if (grp >= U) break;

        const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];
        const int bits = a.ktab[e * 3 + 2];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(a.dT[e]);
        const int g = lane >> 2, t = lane & 3;
        const size_t tw = 4 * (size_t)bits;
        const size_t stride_k = (size_t)(a.H >> 4) * tw;
        float* sb = sbuf + warp * (GT * 128);
        for (int i = lane; i < GT * 128; i += 32) sb[i] = 0.f;
        __syncwarp();

        // Per-kc acc reset + ascending add_partials keeps the legacy partd fp32 sum order bit for bit.
        // getb reads the token's xd row directly (all active slots are ~110 KB, resident in L1/L2): no
        // uint32_t bx[8][2] (16 registers) and no second 11-case switch live across the kc loop.
        const int c_row = g < ntok ? g : 0;
        const half* xd_row = a.xd + (size_t)(off + c_row) * a.I + 2 * t;
        for (int kc = 0; kc < KCD; ++kc) {
            auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
                if (g < ntok) {
                    const half* p = xd_row + (size_t)(kc * 8 + kt) * 16;
                    b0 = __ldg(reinterpret_cast<const unsigned int*>(p));
                    b1 = __ldg(reinterpret_cast<const unsigned int*>(p + 8));
                } else {
                    b0 = 0u;
                    b1 = 0u;
                }
            };
            const uint32_t* base = T + (size_t)(kc * 8) * stride_k + (size_t)nb * 8 * tw;
            float acc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
            run_tiles_fused_bits<EF, SHUF>(bits, base, stride_k, 8, lane, acc, getb);
            add_partials(acc, lane, ntok, [&](int c) { return sb + c * 128; });
        }
        __syncwarp();

        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sv[4];
        ld_f16x4(dsv + col, sv);
        for (int c = 0; c < ntok; ++c) {
            const int slot = off + c;
            float v[4];
            v[0] = sb[c * 128 + lcol + 0]; v[1] = sb[c * 128 + lcol + 1];
            v[2] = sb[c * 128 + lcol + 2]; v[3] = sb[c * 128 + lcol + 3];
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i];
            *reinterpret_cast<float4*>(a.y + (size_t)slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __threadfence();
        int lastc = 0;
        if (lane == 0) lastc = atomicAdd(a.cntc + nb, 1) == U - 1;
        lastc = __shfl_sync(0xffffffffu, lastc, 0);
        if (!lastc) break;
        __threadfence();

        const int Tn = r.hdr[2], KT = r.hdr[3];
        for (int tok = 0; tok < Tn; ++tok) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < KT; ++k) {
                const int slot = r.e_slot[tok * KT + k];
                const float w = r.s_w[slot];
                const float4 x = ldcg4(a.y + (size_t)slot * a.H + col);
                v[0] += w * x.x; v[1] += w * x.y; v[2] += w * x.z; v[3] += w * x.w;
            }
            st_bf16x4(a.out + (size_t)tok * a.H + col, v);
        }
        if (lane == 0) a.cntc[nb] = 0;
    } while (0);

    if (a.norm_w && a.norm_out && a.hidden && a.cnt_epi) {
        __syncthreads();
        __threadfence();
        __shared__ int s_last_cta;
        __shared__ float sm[8];
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(a.cnt_epi, 1);
            if (prev == (int)gridDim.x - 1) {
                *a.cnt_epi = 0;
                s_last_cta = 1;
            } else {
                s_last_cta = 0;
            }
        }
        __syncthreads();
        if (!s_last_cta) return;
        __threadfence();
        const int Tn = route_view(const_cast<void*>(a.route), a.emax).hdr[2];
        #pragma unroll 1
        for (int row = 0; row < Tn; ++row) {
            ling_down_fused_epilogue_row_cta(a, row, sm);
            __syncthreads();
        }
    }
}

// V2 down kernel (REXL3_LING_FMOE_V2, T >= 1): one 4-warp CTA owns 4 column blocks of ONE group (launcher requires
// NBD = H / 128 divisible by WARPS = 4, so grp = blockIdx.x / (NBD / 4) and nb = (blockIdx.x % cpg) * 4 + warp:
// all 4 warps share the same grp / expert / ntok / off). Each warp runs ONE continuous ascending trellis pass over
// all I / 16 k tiles through run_tiles_fused_bits (nkt = I >> 4, e.g. 80 at I = 1280): NO split-K kc loop, NO global
// partd[], NO cntd atomic, NO sbuf re-priming between chunks. getb reads a CTA-shared, bank-conflict-free smem copy
// of the group's xd rows: s_w[kt][sel][lane] (I * 16 B, e.g. 20,480 B at I = 1280), filled cooperatively by the 4
// warps (warp w stages rows w and w + 4; rows g >= ntok are zeroed so getb is an unconditional LDS, two 32-bit
// reads per k tile). After the pass all 4 warps have finished reading s_w, so the same shared buffer is reused as
// the per-warp fp32 transpose buffer s_out[WARPS][GT][128] (16,384 B <= I * 16 B for I >= 1024; the launcher sizes the
// dynamic smem to max(I * 16, 16,384)): store_partials -> had128 * RS128 * dSv -> y. Then one atomicAdd(cntc[nb])
// and the route tail as in the legacy kernel (plus the optional fused post-MoE epilogue, whose cnt_epi arrival
// counter still counts every CTA of the grid). The continuous fp32 accumulation is MORE accurate than the legacy
// split-K partd sum (cos >= 0.999999 vs it, not bit-identical).
template <bool SHUF, bool EF, bool LOW8 = false, bool PREF2 = false, int MINCTA = (LOW8 ? 5 : 4)>
__global__ void __launch_bounds__(WARPS * 32, MINCTA) ling_down_v2_kernel(DownArgs a) {
    extern __shared__ __align__(16) unsigned char d_mem[];
    uint32_t* s_w = reinterpret_cast<uint32_t*>(d_mem);  // [I/16][2][32] dwords
    float* s_out = reinterpret_cast<float*>(d_mem);      // reused after the pass: [WARPS][GT][128]
    do {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const Route r = route_view(const_cast<void*>(a.route), a.emax);
        const int cpg = (a.H >> 7) / WARPS;  // CTAs a group (launcher requires NBD % WARPS == 0)
        const int grp = blockIdx.x / cpg;
        const int nb = (blockIdx.x - grp * cpg) * WARPS + warp;
        if (grp >= r.hdr[0]) break;  // reload hdr[0] at the atomic tail instead of a long-lived U register (LOW8 spill)
        const int e = decode_expert(a, r.g_exp[grp]), ntok = r.g_ntok[grp], off = r.g_off[grp];

        // Stage the group's xd rows into the conflict-free layout: s_w[kt*64 + sel*32 + (g*4 + t)] holds the uint32
        // half2 of token row g at columns kt*16 + 2t + 8*sel. In getb lane = g*4 + t reads s_w[kt*64 + lane] and
        // s_w[kt*64 + 32 + lane]: consecutive lanes hit consecutive banks (0..31) for both loads.
        // Stage k-tile range [kt0, kt0 + clen) locally at s_w[ktl]: LOW8 stages 32 k tiles (8,192 B) at a time so the
        // whole dynamic smem is 8,192 B (5 CTAs/SM inside the 48 KiB default carveout, keeping the L1 cache); the
        // non-LOW8 path stages all nk tiles in one pass exactly as before.
        const int nk = a.I >> 4;  // 16-k tiles of the down matrix (I / 16)
        auto stage = [&](int kt0, int clen) {
            const int j0 = kt0 * 8, j1 = (kt0 + clen) * 8;  // 8 dwords (16 halves) a k tile, per token row
            for (int c = warp; c < GT; c += WARPS) {
                if (c < ntok) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(a.xd + (size_t)(off + c) * a.I);
                    for (int j = j0 + lane; j < j1; j += 32) {
                        const uint32_t v = __ldg(src + j);
                        const int ktl = (j >> 3) - kt0, t = j & 3, sel = (j >> 2) & 1;
                        s_w[ktl * 64 + sel * 32 + c * 4 + t] = v;
                    }
                } else {
                    for (int j = j0 + lane; j < j1; j += 32) {
                        const int ktl = (j >> 3) - kt0, t = j & 3, sel = (j >> 2) & 1;
                        s_w[ktl * 64 + sel * 32 + c * 4 + t] = 0u;
                    }
                }
            }
        };

        const int bits = a.ktab[e * 3 + 2];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(a.dT[e]);
        const size_t tw = 4 * (size_t)bits;
        const size_t stride_k = (size_t)(a.H >> 4) * tw;
        const uint32_t* base = T + (size_t)nb * 8 * tw;
        const uint32_t* sw_l = s_w + lane;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            const uint32_t* p = sw_l + kt * 64;
            b0 = p[0];
            b1 = p[32];
        };
        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
        if constexpr (LOW8) {
            // m <= 8, 5 CTAs/SM: 32-k-tile chunks keep the kt accumulation order ascending 0..nk-1, so the fp32 bits
            // are identical to the single-pass full kernel.
            auto do_chunk = [&](int kt0) {
                const int clen = nk - kt0 < 32 ? nk - kt0 : 32;
                stage(kt0, clen);
                __syncthreads();
                run_tiles_fused_bits<EF, SHUF, false, PREF2>(bits, base + (size_t)kt0 * stride_k, stride_k, clen, lane, acc, getb);
                __syncthreads();  // every warp done reading s_w before any warp reuses it as s_out / restages
            };
            if constexpr (SHUF) {
                // SHUF (K2 = 2, 3, 4) keeps the outer chunk counter in shared memory so the 96-register cap does not
                // spill it; the low-register slow path (SHUF = false) keeps the plain register loop at 0 spill.
                __shared__ int s_kt[4];
#pragma unroll 1
                for (s_kt[warp] = 0; s_kt[warp] < nk; s_kt[warp] += 32) do_chunk(s_kt[warp]);
            } else {
#pragma unroll 1
                for (int kt0 = 0; kt0 < nk; kt0 += 32) do_chunk(kt0);
            }
        } else {
            stage(0, nk);
            __syncthreads();
            run_tiles_fused_bits<EF, SHUF, false, PREF2>(bits, base, stride_k, nk, lane, acc, getb);
            __syncthreads();  // every warp done reading s_w before any warp reuses it as s_out
        }

        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
        const int col = nb * 128 + 4 * lane;
        const int lcol = 4 * lane;
        float sv[4];
        ld_f16x4(dsv + col, sv);
        const bool atomic_y = a.atomic_y != 0 && a.norm_w == nullptr;
        auto emit = [&](int c, const float* row) {
            const int slot = off + c;
            float v[4];
            v[0] = row[lcol + 0]; v[1] = row[lcol + 1];
            v[2] = row[lcol + 2]; v[3] = row[lcol + 3];
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i];
            if (atomic_y) {
                // Lock-free L2 accumulation into y_acc[tok][H] (reusing the start of a.y): zero fences, zero cntc
                // contention, zero y[slot] DRAM round-trip, zero last-CTA route tail. The weight is folded in here.
                const int tok = r.s_tok[slot];
                const float w = r.s_w[slot];
                float* dst = a.y + (size_t)tok * a.H + col;
#pragma unroll
                for (int i = 0; i < 4; ++i) ling_red_add_f32(dst + i, v[i] * w);
            } else {
                *reinterpret_cast<float4*>(a.y + (size_t)slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
            }
        };
        if constexpr (LOW8) {
            // 4-row epilogue tile [WARPS][4][128] (8,192 B = the same union as the staging buffer): process token
            // rows 0..3 then 4..7; each lane's acc rows 2t + h belong to half = t >> 1, so only the owning lanes
            // write each half and emit() sees the identical per-row fp32 values.
            float* so = s_out + warp * (4 * 128);
            const int g = lane >> 2, t = lane & 3;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c0 = half * 4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = 2 * t + h;
                    if (c >= c0 && c < c0 + 4 && c < ntok) {
                        float* row = so + (c - c0) * 128;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            row[j * 16 + g] = acc[j][h];
                            row[j * 16 + g + 8] = acc[j][2 + h];
                        }
                    }
                }
                __syncwarp();
#pragma unroll 1
                for (int c = c0; c < c0 + 4 && c < ntok; ++c) emit(c, so + (c - c0) * 128);
                __syncwarp();
            }
        } else {
            float* so = s_out + warp * (GT * 128);
            store_partials(acc, lane, ntok, [&](int c) { return so + c * 128; });
            __syncwarp();
            for (int c = 0; c < ntok; ++c) emit(c, so + c * 128);
        }
        __syncwarp();
        if (atomic_y) break;
        __threadfence();
        int lastc = 0;
        if (lane == 0) lastc = atomicAdd(a.cntc + nb, 1) == r.hdr[0] - 1;
        lastc = __shfl_sync(0xffffffffu, lastc, 0);
        if (!lastc) break;
        __threadfence();

        const int Tn = r.hdr[2], KT = r.hdr[3];
        for (int tok = 0; tok < Tn; ++tok) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < KT; ++k) {
                const int slot = r.e_slot[tok * KT + k];
                const float w = r.s_w[slot];
                const float4 x = ldcg4(a.y + (size_t)slot * a.H + col);
                v[0] += w * x.x; v[1] += w * x.y; v[2] += w * x.z; v[3] += w * x.w;
            }
            st_bf16x4(a.out + (size_t)tok * a.H + col, v);
        }
        if (lane == 0) a.cntc[nb] = 0;
    } while (0);

    if (a.norm_w && a.norm_out && a.hidden && a.cnt_epi) {
        __syncthreads();
        __threadfence();
        // Reuse d_mem for the arrival flag / row sums (>= 8 KiB in both paths): zero static __shared__ so the LOW8
        // launch fits 5 CTAs/SM inside the 48 KiB default carveout.
        int* s_last_cta = reinterpret_cast<int*>(d_mem);
        float* sm = reinterpret_cast<float*>(d_mem + 16);
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(a.cnt_epi, 1);
            if (prev == (int)gridDim.x - 1) {
                *a.cnt_epi = 0;
                *s_last_cta = 1;
            } else {
                *s_last_cta = 0;
            }
        }
        __syncthreads();
        if (!*s_last_cta) return;
        __threadfence();
        const int Tn = route_view(const_cast<void*>(a.route), a.emax).hdr[2];
        #pragma unroll 1
        for (int row = 0; row < Tn; ++row) {
            ling_down_fused_epilogue_row_cta(a, row, sm);
            __syncthreads();
        }
    }
}

// Wave-11 T == 1 down kernel (REXL3_LING_FMOE_V2, T == 1): one 4-warp CTA owns 2 column blocks (nb0, nb0 + 1)
// of one group. Warps split as nb_local = warp >> 1 (0/1) and kh = warp & 1 (I half 0/1): each warp runs ONE
// continuous ascending pass over the I / 32 k tiles of its I half through run_tiles_fused_bits (nkt = 40 at
// I = 1280), with B fragments read from a CTA-shared copy of the token's xd row in smem s_xd[I] (2,560 B at
// I = 1280; reused as the 4 x 128-fp32 partial buffer after the pass). Grid = U * (H / 256) = 9 * 16 = 144 CTAs
// = 3 CTAs/SM on 48 SMs, 2.6 KiB smem, ZERO partd[] / cntd, STACK 0. Not bit-identical to ling_down_v2_kernel
// (2-way I-split fp32 sum association, like v2's per-kc accumulation); cos >= 0.999999.
template <bool SHUF, bool EF>
__global__ void __launch_bounds__(WARPS * 32, 4) ling_down_t1_kernel(DownArgs a) {
    extern __shared__ __align__(16) unsigned char d_mem[];
    half* s_xd = reinterpret_cast<half*>(d_mem);
    float* s_out = reinterpret_cast<float*>(d_mem);
    do {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const Route r = route_view(const_cast<void*>(a.route), a.emax);
        const int cpg = a.H >> 8;  // CTAs a group: (H / 128) / 2 = H / 256
        const int grp = blockIdx.x / cpg;
        const int nb0 = (blockIdx.x - grp * cpg) * 2;
        const int U = r.hdr[0];
        if (grp >= U) break;
        const int e = decode_expert(a, r.g_exp[grp]), off = r.g_off[grp];
        const int nb_local = warp >> 1, kh = warp & 1;
        const int nb = nb0 + nb_local;
        // stage the single token's xd row into smem (contiguous halves; ntok == 1 at T == 1)
        {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(a.xd + (size_t)off * a.I);
            uint32_t* dst = reinterpret_cast<uint32_t*>(s_xd);
            const int nd = a.I >> 1;
            for (int j = threadIdx.x; j < nd; j += WARPS * 32) dst[j] = __ldg(src + j);
        }
        __syncthreads();
        const int bits = a.ktab[e * 3 + 2];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(a.dT[e]);
        const size_t tw = 4 * (size_t)bits;
        const size_t stride_k = (size_t)(a.H >> 4) * tw;
        const int nhalf = a.I >> 5;       // k tiles (16-k) of one I half = (I / 2) / 16 = I / 32
        const int kh_half = a.I >> 1;     // halves of one I half
        const int g = lane >> 2, t = lane & 3;
        const bool ok = (g == 0);         // ntok == 1: only token slot 0 is staged/read
        const half* xbase = s_xd + kh * kh_half + 2 * t;
        auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
            if (ok) {
                b0 = *reinterpret_cast<const uint32_t*>(xbase + kt * 16);
                b1 = *reinterpret_cast<const uint32_t*>(xbase + kt * 16 + 8);
            } else {
                b0 = 0u;
                b1 = 0u;
            }
        };
        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
        const uint32_t* base = T + (size_t)(kh * nhalf) * stride_k + (size_t)nb * 8 * tw;
        run_tiles_fused_bits<EF, SHUF>(bits, base, stride_k, nhalf, lane, acc, getb);
        __syncthreads();  // every warp done reading s_xd before it is reused as s_out
        float* so = s_out + (size_t)(nb_local * 2 + kh) * 128;
        store_partials(acc, lane, 1, [&](int c) { return so + c * 128; });
        __syncthreads();
        // kh == 0 warps (warp 0: nb0, warp 2: nb0 + 1) finish their column block independently
        if (kh == 0) {
            const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
            const int col = nb * 128 + 4 * lane;
            const int lcol = 4 * lane;
            float sv[4];
            ld_f16x4(dsv + col, sv);
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = s_out[(size_t)(nb_local * 2 + 0) * 128 + lcol + i] +
                       s_out[(size_t)(nb_local * 2 + 1) * 128 + lcol + i];
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i];
            if (a.atomic_y != 0 && a.norm_w == nullptr) {
                // Lock-free L2 y_acc accumulation: T == 1 so every slot belongs to token r.s_tok[off] (== 0); fold the
                // routing weight in and fire one red.relaxed.gpu.global.add.f32 per output: zero y[slot] write, zero
                // __threadfence, zero cntc atomic, zero last-CTA route tail.
                const int tok = r.s_tok[off];
                const float w = r.s_w[off];
                float* dst = a.y + (size_t)tok * a.H + col;
#pragma unroll
                for (int i = 0; i < 4; ++i) ling_red_add_f32(dst + i, v[i] * w);
            } else {
            *reinterpret_cast<float4*>(a.y + (size_t)off * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
            __threadfence();
            int lastc = 0;
            if (lane == 0) lastc = atomicAdd(a.cntc + nb, 1) == U - 1;
            lastc = __shfl_sync(0xffffffffu, lastc, 0);
            if (lastc) {
                __threadfence();
                const int Tn = r.hdr[2], KT = r.hdr[3];
                for (int tk = 0; tk < Tn; ++tk) {
                    float vv[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int k = 0; k < KT; ++k) {
                        const int slot = r.e_slot[tk * KT + k];
                        const float w = r.s_w[slot];
                        const float4 x = ldcg4(a.y + (size_t)slot * a.H + col);
                        vv[0] += w * x.x; vv[1] += w * x.y; vv[2] += w * x.z; vv[3] += w * x.w;
                    }
                    st_bf16x4(a.out + (size_t)tk * a.H + col, vv);
                }
                if (lane == 0) a.cntc[nb] = 0;
            }
            }
        }
    } while (0);

    if (a.norm_w && a.norm_out && a.hidden && a.cnt_epi) {
        __syncthreads();
        __threadfence();
        __shared__ int s_last_cta;
        __shared__ float sm[8];
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(a.cnt_epi, 1);
            if (prev == (int)gridDim.x - 1) {
                *a.cnt_epi = 0;
                s_last_cta = 1;
            } else {
                s_last_cta = 0;
            }
        }
        __syncthreads();
        if (!s_last_cta) return;
        __threadfence();
        const int Tn = route_view(const_cast<void*>(a.route), a.emax).hdr[2];
#pragma unroll 1
        for (int row = 0; row < Tn; ++row) {
            ling_down_fused_epilogue_row_cta(a, row, sm);
            __syncthreads();
        }
    }
}

// REXL3_LING_FMOE_DECODE_PREROT (default OFF; =1 opt-in, REXL3_LING_FMOE_OPT=0 forced off): pre-rotate the gate/up rows
// xr[slot][mat][k] = fp16(H(x[tok] * suh_mat[expert]) / sqrt(128)) ONCE per active sorted slot. Without it, every
// one of the NB = I / 128 column-block CTAs of a group recomputes the same had128(x * su) per token (10x redundant
// x / su loads + had128 + 16 KiB staging). Writes into the workspace y region (unused until the down kernel) as
// [T*KT][2][H] halfs = 4 B per (slot, H) element, exactly the emax * H * 4 B layout of w.y (E <= emax always), so
// zero extra workspace; at T = 6, KT = 8 it is 384 KiB (L2-resident). Bit-exact: same bf16 -> float multiply,
// had128, RS128 scale and fp16 rounding as the inline path.
__global__ void __launch_bounds__(256) ling_decode_prerot_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ route, int emax, int nex,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, half* __restrict__ xr, int H) {
    const int grp = blockIdx.x;
    const Route r = route_view(const_cast<void*>(route), emax);
    if (grp >= r.hdr[0]) return;
    const int eg = r.g_exp[grp];
    const int e = (unsigned)eg < (unsigned)nex ? eg : 0;
    const int ntok = r.g_ntok[grp], off = r.g_off[grp];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int KB = H >> 7;
#pragma unroll 1
    for (int c = 0; c < ntok; ++c) {
        const int slot = off + c;
        const __nv_bfloat16* xrow = x + (size_t)r.s_tok[slot] * H;
        half* dg = xr + ((size_t)slot * 2) * H;
        half* du = dg + H;
#pragma unroll 4
        for (int kb = w; kb < KB; kb += 8) {
            const int k = kb * 128 + 4 * lane;
            float v[4], a[4], b[4], g4[4], u4[4];
            ld_bf16x4_g(xrow + k, v);
            ld_f16x4(sg + k, g4);
            ld_f16x4(su + k, u4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = v[i] * g4[i];
                b[i] = v[i] * u4[i];
            }
            had128(a, lane);
            had128(b, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] *= RS128;
                b[i] *= RS128;
            }
            st_f16x4(dg + k, a);
            st_f16x4(du + k, b);
        }
    }
}
}  // namespace lingfmoe

using namespace lingfmoe;

// ---------------------------------------------------------------------------------------------------------------
// Decode MoE opt-out switches (read once per process; cached in statics). REXL3_LING_FMOE_OPT=0 reverts EVERY
// lever of this file's decode path to the pre-optimization behavior (legacy __ldg per-tile tile_load, 32-CTA
// x 2-column router, row-major router GEMV, split-K gate/up and split-K down), for an instant A/B on the same
// binary. Per lever:
//   REXL3_LING_FMOE_EVICT=1  : L2::evict_first streaming hint on the trellis loads (default 0: the GB10 A/B showed
//                              evict_first costs -10.8% on the Ling-3.3-Flash shape)
//   REXL3_LING_FMOE_SHUF=0   : per-tile tile_load instead of the coalesced warp-shuffle row loader (K2 = 2, 3, 4)
//   REXL3_LING_ROUTER_64=0   : 32-CTA x 2-column router instead of the 64-CTA x 1-column router
//                              (its row-major kernel is the legacy CPW = 2, RT = 0 instantiation)
//   REXL3_LING_ROUTER_SWAP=0 : row-major router GEMV loop (re-reads w T times) instead of the weight-once loop
//                              (the weight-once loop is instantiated for each compile-time token count T = 1..8 so
//                              the per-token accumulators stay in registers: STACK 0)
//   REXL3_LING_FMOE_DOWN_NOSPLIT=1 : opt-in no-split-K down kernel (default 0: GB10 A/B tied split-K within 0.6%)
//   REXL3_LING_FMOE_GU_FUSED=1     : opt-in CTA-fused gate/up kernel (default 0: GB10 A/B favored split-K MLP by +4.5%)
//   REXL3_LING_FMOE_V2=0     : revert the decode gate/up and down kernels to the legacy split-K kernels (and the fused
//                              router to the 64-CTA fused kernel) for an instant A/B on the same binary. Default 1:
//                              ling_gate_up_v2_kernel (CTA-local 4-warp 2-way k-half, zero global part[]/cnt) and
//                              ling_down_v2_kernel (one continuous ascending k pass, CTA-staged xd in bank-conflict-free
//                              smem, zero partd[]/cntd) for all T >= 1, plus ling_router_gemv_v2_kernel (128-CTA
//                              zero-smem GEMV) + ling_route_group_kernel. Changes fp32 reduction association: more
//                              accurate than the split-K sum (cos >= 0.999999) but NOT bit-identical to it.
//   REXL3_LING_FMOE_V2_5CTA=0 : rollback to the 4-CTA v2 gate/up and down kernels for m <= 8. Default 1: the LOW8
//                              (T <= 8) specializations run __launch_bounds__(128, 5) (96 regs, STACK 0, bit-identical
//                              to the full v2 kernels): gate_up 5 CTAs/SM (480 CTAs = 2 exact full waves) with an
//                              8,192 B epilogue split (s_red + s_up), down 5 CTAs/SM with a 32-k-tile / 4-row-epilogue
//                              8,192 B smem union (down was 20,528 B = 2 CTAs/SM). The high-smem full down kernel
//                              (m = 9..16) opts into cudaSharedmemCarveoutMaxShared (2 -> 4 CTAs/SM).
//                              Wave 11: at T == 1 the v2 dispatch selects ling_gate_up_t1_kernel (8 warps = 4 gate /
//                              4 up quarters, one continuous nkt = 64 pass per warp, 16,384 B smem) and
//                              ling_down_t1_kernel (4 warps, 2 column blocks, 2-way I-half split, nkt = 40, 2,560 B
//                              smem, 144 CTAs = 3/SM at the Ling-3.3 shape); T >= 2 keeps v2, with a 4-kb-batched
//                              (nkt = 32) staging path in ling_gate_up_v2_kernel for ntok <= 2.
//   REXL3_LING_DOWN_ATOMIC=1 : opt-in lock-free L2 y_acc down accumulation (default OFF: it loses bit-exact parity
//                              and Wave-15 measured 49.0 vs 55.3 tok/s on CODE_200). Never combined with DECODE_PREROT.
//   REXL3_LING_FMOE_DECODE_PREROT=1 : opt-in pre-rotation of the gate/up rotated rows (default OFF: Wave-16 live A/B
//                              on GB10 showed PREROT=0 beats PREROT=1 on every decode metric: 58.5 vs 57.9 CODE,
//                              32.1 vs 32.0 PROSE, 47.2 vs 46.7 THINK, 16.8 vs 16.7 T=1 tok/s). When enabled,
//                              ling_decode_prerot_kernel writes xr[slot][2][H] once per active slot into the unused
//                              w.y region; the v2 / t1 gate/up CTAs then skip 10x-redundant had128(x * su) and
//                              16 KiB staging -> 4 KiB smem, bit-exact.
//   REXL3_LING_FMOE_EPERSIST=1 : opt-in to the prefill FP8 expert-persistent multi-tile loop (MAX_TILES_PER_CTA = 4)
//                              of consecutive PT-token tiles per work item; default OFF (0): Wave-11 nsys showed it
//                              cost +29 ms on 4K prefill (719.9 -> 744.2 ms and 358.7 -> 363.7 ms).
//   REXL3_LING_FMOE_V2_PREF2=0 : rollback the LOW8 (T <= 8) v2 decode DOWN kernel's SHUF (K2 = 2, 3, 4) loader from
//                              the 2-tile trellis prefetch lookahead (cur / nxt / nxt2) to the 1-tile pipeline;
//                              default ON (only +K2 regs, STACK 0, bit-identical word stream). The LOW8 gate/up
//                              kernel always runs the 1-tile pipeline: its 2-tile lookahead instantiation spilled
//                              STACK 704 at the 96-register 5-CTA/SM cap, so it is not dispatched.
//   REXL3_LING_FMOE_COMB_MLP=0 : rollback ling_p_combine_add_rmsnorm_kernel from the 4-way batched scattered
//                              y[pos] loads (p_comb_y8_mlp: 4 DRAM bursts in flight per lane) to the serial k loop;
//                              default ON (bit-identical fp32 sum, REG <= 72, STACK 0).
//   REXL3_LING_FMOE_KC=<n>   : split-K override, n <= the caller's KC and n divides H/128 (see forward); it changes
//                              the fp32 partial-sum grouping, so it is NOT bit-identical: a perf experiment only
//   REXL3_LING_FMOE_ROT_EXPERT=1 : opt-in H == 4096 FP8 prefill rotate via the expert-tile-hoisted kernel
//                              (grid = (mt, 1, 1), suh hoisted once per tile); default OFF (0) runs the token-centric
//                              kernel (or per-slot when REXL3_LING_FMOE_ROT_TOKEN=0) (Wave 22 xray_w22.py proved
//                              ROT_EXPERT=1 regressed 142.4 -> 155.1 ms from expert tile tail imbalance). Bit-identical.
//   REXL3_LING_FMOE_ROT_TILE=0 : rollback the balanced expert-tile hoisted H == 4096 FP8 prefill rotate
//                              (ling_p_rotate_fp8_h4096_tile_kernel, grid = (mt, 1, 1), default ON) back to the
//                              per-sorted-slot kernel. Each 256-thread CTA owns one routing tile of <= PT tokens of
//                              the SAME expert (t_exp/t_p0/t_n, built before the rotate launch), hoists that lane's
//                              gSu[e] and uSu[e] slices ONCE into 16 uint32 registers, reads each token's bf16
//                              norm row ONCE (two uint4 loads) and uses the exact ling_p_rot16_h4096_reg math ->
//                              bit-identical xr8 / xr_scale, 0 ulp, ~50x fewer suh DRAM reads with balanced tiles.
//   REXL3_LING_FMOE_ROT_TOKEN=1 : opt in to the token-centric H == 4096 FP8 prefill rotate
//                              (ling_p_rotate_fp8_h4096_token_kernel, grid = (T, 1, 1)). Bit-identical, but the
//                              36,896-slot scatter of the per-token CTA writes costs ~70 ms at 4K / ~350 ms at 22K
//                              on GB10 (live ab27: ROT_TOKEN=0 hit 1,350.6 tok/s / 3.41 s vs 3.50 s), so the
//                              per-slot / ROT_EXPERT kernel is the default again.
//   REXL3_LING_FMOE_QXD_TILE=0 : rollback the balanced expert-tile hoisted FP8 xd quantize
//                              (ling_p_quant_xd_tile_kernel, grid = (mt, 1, 1), default ON) back to the per-slot
//                              ling_p_quant_xd_kernel (grid = (E, 1, 1)). Each CTA owns one routing tile of <= PT
//                              slots of the same expert (t_exp/t_p0/t_n), loops over its n contiguous xd rows with
//                              the exact per-row max-abs + E4M3 quantize math -> bit-identical xd8 / xd_scale.
//   REXL3_LING_FMOE_PF_DN_SLIM=0 : rollback the slim (20,800 B, 2 CTAs/SM, 52 KiB L1 intact) FP8 down epilogue.
//   REXL3_LING_FMOE_PF_GU_SLIM=0 : rollback the slim (25,600 B, PST = 2, carveout 65 -> 2 CTAs/SM, 36 KiB L1)
//                              FP8 gate/up ring + epilogue.
// ---------------------------------------------------------------------------------------------------------------
static inline bool ling_env_off(const char* name) {
    const char* v = getenv(name);
    return v != nullptr && v[0] == '0';
}
static inline bool ling_env_on(const char* name) {
    const char* v = getenv(name);
    return v != nullptr && v[0] == '1';
}
static inline bool ling_fmoe_opt_evict() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_EVICT")) ? 1 : 0;
    return v != 0;
}
static inline bool ling_fmoe_opt_shuf() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_SHUF")) ? 0 : 1;
    return v != 0;
}
static inline bool ling_router_opt_64() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_ROUTER_64")) ? 0 : 1;
    return v != 0;
}
static inline bool ling_router_opt_swap() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_ROUTER_SWAP")) ? 0 : 1;
    return v != 0;
}
static inline bool ling_fmoe_opt_down_nosplit() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_DOWN_NOSPLIT")) ? 1 : 0;
    return v != 0;
}
static inline bool ling_fmoe_opt_gu_fused() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_GU_FUSED")) ? 1 : 0;
    return v != 0;
}
static inline bool ling_fmoe_opt_v2() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_V2")) ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_V2_5CTA (default ON; =0 or REXL3_LING_FMOE_OPT=0 rolls back to the 4-CTA v2 kernels): for the
// m <= 8 decode window (T <= 8) dispatch the LOW8 specializations of ling_gate_up_v2_kernel and
// ling_down_v2_kernel. LOW8 uses __launch_bounds__(128, 5) (96 registers, 0 stack: gate_up parks its gate factors in
// the second half of the epilogue smem instead of 8 live registers; down stages 32 k tiles and a 4-row epilogue
// tile in an 8,192 B union), doubling SM occupancy: gate_up 4 -> 5 CTAs/SM (480 CTAs = 2 exact full waves, no 50%
// tail wave) and down 2 -> 5 CTAs/SM at I = 1280 (the old 20,528 B smem only fit 2 CTAs/SM in the 48 KiB carveout).
// Outputs are bit-identical to the full v2 kernels. m = 9..16 keeps the full v2 path (with MaxShared carveout on the
// 20,528 B down kernel, 2 -> 4 CTAs/SM).
static inline bool ling_fmoe_opt_v2_5cta() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_V2_5CTA")) ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_V2_PREF2 (default ON; =0 or REXL3_LING_FMOE_OPT=0 rolls back): the LOW8 (T <= 8) SPECIALIZATION
// of the v2 decode DOWN kernel runs the SHUF (K2 = 2, 3, 4) trellis loader with a 2-tile lookahead (three row buffers
// cur / nxt / nxt2, consumed two loop bodies after issue) instead of the 1-tile pipeline; cuobjdump: REG 96 STACK 0.
// Same row mapping, decode and ascending k order -> bit-identical output. Both the LOW8 (T <= 8) and the full
// (m = 9..16) down_v2 SHUF kernels use this 2-tile lookahead (LOW8: __launch_bounds__(128, 5), REG 96 STACK 0;
// full: MINCTA = 4, REG 96/113 STACK 0). Wave 24's down_v2 PREF2 cut -1.18 ms/rd and the full LOW8 = false PREF2
// kernel holds the all-code C = 2 record (74.6 agg tok/s).
// The LOW8 gate/up specialization's 2-tile lookahead SPILLED (Wave-25 cuobjdump: STACK 688 at MINCTA = 4, +28
// ms/rd) even at the 128-register 4-CTA budget, so that instantiation is REMOVED: LOW8 gate/up always dispatches
// the 1-tile pipeline at 5 CTAs/SM (96-register cap, STACK 0), and no kernel in this file spills. The retired
// REXL3_LING_FMOE_GU_PREF2 switch is now a no-op (kept out of the environment surface).
static inline bool ling_fmoe_opt_v2_pref2() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_V2_PREF2")) ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_GU_PREF2_3CTA (default OFF; =1 opts in): the LOW8 (m <= 8) gate/up decode kernel's 2-tile lookahead
// (PREF2) instantiated at MINCTA = 3 (__launch_bounds__(128, 3), 160-register cap, 3 CTAs/SM = 12 warps/SM) instead
// of the default 5-CTA 1-tile pipeline (96-register cap). The 2-tile PREF2 instantiation spilled (STACK 688) at the
// 128-register 4-CTA budget; at 3 CTAs the register cap is 160 so PREF2 holds STACK: 0 with the full lookahead.
// Bit-identical output (same coalesced row mapping, decode order and ascending kt order). Default OFF: zero risk to
// the 5-CTA baseline; the launcher picks the 3-CTA PREF2 variant only when the env switch is set.
static inline bool ling_fmoe_opt_gu_pref2_3cta() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_GU_PREF2_3CTA") ? 1 : 0;
    return v != 0;
}
// Set the sm_121a shared-memory carveout to MaxShared once per kernel instantiation (template<auto K> gives one
// static flag per distinct kernel pointer). Only used for the high-smem full v2 down kernel (20,528 B -> 4 CTAs/SM
// instead of 2); the LOW8 kernels fit 5 CTAs/SM inside the 48 KiB default carveout and keep the L1 cache.
template <auto K>
static inline void ling_prefer_max_shared_carveout() {
    static bool once = false;
    if (!once) {
        cudaFuncSetAttribute(K, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        once = true;
    }
}
// Same, with an explicit percentage (e.g. 65 = 64 KiB SMEM carveout, leaving 36 KiB L1): the slim FP8 prefill
// gate/up kernel (25,600 B) needs 2 CTAs/SM (51,200 B) which the 48 KiB default carveout refuses, yet it does not
// need the full MaxShared carveout (which would evict the L1 cache the ring reads benefit from).
template <auto K>
static inline void ling_prefer_shared_carveout(int pct) {
    static bool once = false;
    if (!once) {
        cudaFuncSetAttribute(K, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
        once = true;
    }
}
// REXL3_LING_DOWN_ATOMIC (default OFF; =1 opt-in): lock-free L2-resident down output accumulation. When a.norm_w
// == nullptr (routed-only dense-shared decode) the v2 / t1 down kernels accumulate weighted expert partials
// straight into a tiny L2-resident fp32 y_acc [T][H] reused from the start of the workspace y region with
// fire-and-forget red.relaxed.gpu.global.add.f32. The fp32 sum order differs from the per-token cntc reduction
// (associativity only), so it is NOT bit-identical (EXACT_PARITY fails) and Wave-15 measured it at 49.0 vs 55.3
// tok/s on CODE_200 -> default OFF. ling_route_group_kernel zeroes y_acc[0..T*H-1] in the same launch and a tiny
// ling_yacc_to_bf16_kernel (L2-hot float4 -> bf16) writes a.out after the down kernel.
static inline bool ling_fmoe_opt_down_atomic() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_DOWN_ATOMIC")) ? 1 : 0;
    return v != 0;
}
static inline void ling_launch_yacc_to_bf16(const float* y_acc, __nv_bfloat16* out, int n, cudaStream_t st) {
    const int nvec = n >> 2;  // one float4 (4 floats) a thread
    const int grid = (nvec + 127) / 128;
    ling_yacc_to_bf16_kernel<<<grid, 128, 0, st>>>(y_acc, out, n);
}
// REXL3_LING_FMOE_DECODE_PREROT (default OFF; =1 opt-in, REXL3_LING_FMOE_OPT=0 forced off): pre-rotate the gate/up rows
// once per active sorted slot (ling_decode_prerot_kernel, reusing w.y) so the v2 / t1 gate/up CTAs skip the
// 10x-redundant had128(x * su) and read the L2-hot rotated row. Bit-exact to the inline path. Never combined with
// REXL3_LING_DOWN_ATOMIC=1: that path zeroes and accumulates w.y as y_acc across the down kernel.
// Wave-16 live A/B on GB10: DECODE_PREROT=0 beat =1 on all four decode metrics (58.5 vs 57.9 CODE, 32.1 vs 32.0
// PROSE, 47.2 vs 46.7 THINK, 16.8 vs 16.7 T=1), so the default is now OFF and =1 stays as an opt-in.
static inline bool ling_fmoe_opt_decode_prerot() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_DECODE_PREROT")) ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_EPERSIST (default OFF, =1 opt-in): prefill FP8 gate/up and down kernels consume expert-persistent
// work items of up to MAX_TILES_PER_CTA = 4 consecutive PT-token tiles of the SAME expert, so a CTA streams one
// expert's weight slice from L2 across 2..4 tiles instead of re-reading it from DRAM for each tile. Off by default:
// Wave-11 nsys measured the persistent loop at +29 ms on 4K prefill (719.9 -> 744.2 ms gate/up, 358.7 -> 363.7 ms
// down), because the weight slice did not stay L2-resident across the tiles.
static inline bool ling_fmoe_opt_epersist() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_EPERSIST") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PREFILL_Y_BF16 (default ON; =0 rolls back to the fp32 w.y layout): the FP8 prefill down kernel
// writes its bf16 output through 16-byte uint4 stores (8 bf16 = 16 B, half the DRAM traffic of fp32 y: 268.4 MB a
// layer at H = 4096, emax = 36864 instead of 536.9 MB) and ling_p_combine_add_rmsnorm_kernel reads it back with
// 16-byte uint4 loads, accumulating all experts in fp32 identically (bit-exact to the scalar bf16 path). =0 needs
// the larger p_layout workspace (fp32 y) and reads/writes fp32 y instead.
static inline bool ling_fmoe_opt_prefill_y_bf16() {
    static int v = -1;
    if (v < 0) v = ling_env_off("REXL3_LING_FMOE_PREFILL_Y_BF16") ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_COMB_MLP (default ON; =0 or REXL3_LING_FMOE_OPT=0 rolls back): ling_p_combine_add_rmsnorm_kernel
// issues the scattered y[pos] loads of each 8-column chunk 4 at a time (p_comb_y8_mlp: 4 independent 16-byte DRAM
// bursts in flight per lane, then convert + accumulate) instead of one load per k with an immediate stall. Same
// ascending k order and `acc[i] += w * x[i]` fma -> bit-identical fp32 sum, REG <= 72, STACK 0. =0 runs the serial
// k loop (p_comb_y8_serial).
static inline bool ling_fmoe_opt_comb_mlp() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_COMB_MLP")) ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_PF_MAXSHM (default OFF; =1 opts in): sets cudaFuncAttributePreferredSharedMemoryCarveout =
// MaxShared on the FP8 prefill (PT = 80) gate/up (42,240 B) and down (41,600 B) <FAST = false> kernels, the FAST =
// false p_bytesum_bits / p_pair8 decode pair. Their dynamic shared memory fits 2 CTAs/SM (84,480 B / 83,200 B <=
// 100 KiB) ONLY in the MaxShared carveout; the 48 KiB default carveout throttles both to 1 CTA/SM (8 warps/SM) even
// though __launch_bounds__(256, 2) and <= 128 registers allow 2. This is independent of REXL3_LING_FMOE_PF_FAST's
// p_pair8_gbx decode (which regressed +55.1 ms in Wave 22): with PF_FAST = 0 the faster decode runs at 2 CTAs/SM.
static inline bool ling_fmoe_opt_pf_maxshm() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_PF_MAXSHM") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PF_DN_SLIM (default OFF; =1 opts in): Wave 28's slim FP8 prefill down epilogue (ONE 128-column
// block a pass, 20,800 B dynamic shared memory, 2 CTAs/SM in the 48 KiB carveout). Live ab28 measured it +240 ms
// SLOWER than the full 41,600 B epilogue at 4K prefill, so the full epilogue is the default again. Bit-identical.
static inline bool ling_fmoe_opt_pf_dn_slim() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_PF_DN_SLIM") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PF_GU_SLIM (default OFF; =1 opts in): Wave 28's slim 2-stage FP8 prefill gate/up ring (25,600 B,
// carveout 65) + 5-pass 16-row epilogue. Live ab28 measured it +290 ms SLOWER than the full 42,240 B epilogue at 4K
// prefill, so the full epilogue is the default again. Bit-identical (the Hadamard needs all 128 columns of a row, so
// the epilogue split is over rows in 8-row j-blocks, not columns).
static inline bool ling_fmoe_opt_pf_gu_slim() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_PF_GU_SLIM") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PF_INNER_OPT (default ON; =0 or REXL3_LING_FMOE_OPT=0 rolls back to the pre-optimization k32 loop):
// the PT = 80 FP8 prefill gate/up and down inner k32 loop (p_mm2_fp8_shuf). It removes the per-iteration 64-bit
// trellis row-address multiply by carrying a running `prow` pointer, drops the per-lane `lane < 2 * NW` select for
// K2 = 4 (its two 16-column tiles span all 32 lanes), and issues the ldmatrix B-fragment loads without the compiler
// "memory" clobber so ptxas can overlap them with the __ldg trellis prefetch and the e4m3 MMA chain. Same loaded
// words, same decode and ascending k order -> bit-identical fp32 accumulators.
static inline bool ling_fmoe_opt_pf_inner_opt() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_PF_INNER_OPT")) ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PF_FAST (default OFF; =1 opts in): the FP8 prefill (PT = 80) gate/up and down kernels'
// p_pair8_gbx decode path (gbx::decode2<CB_MUL1> + cvt.rn.satfinite.e4m3x2.f16x2, bit-identical to the
// p_bytesum_bits/p_pair8 path over all 65,536 16-bit states; see p_pair8_gbx) and MaxShared carveout for the <FAST =
// true> and PT = 128 instantiations. The MaxShared carveout for the default <FAST = false> kernels is now decoupled
// into REXL3_LING_FMOE_PF_MAXSHM (default OFF; =1 opts in: the MaxShared carveout evicted L1 and regressed 4K
// prefill from 1,331.6 to 1,289.4 tok/s).
// Default OFF: Wave 22 xray_w22.py measured PF_FAST=1 regressing gate/up 683.4 -> 720.7 ms and down 355.6 ->
// 373.4 ms (+55.1 ms slower, -68 ms at 4K / -340 ms at 22K when reverted). =1 stays as an opt-in A/B switch.
static inline bool ling_fmoe_opt_pf_fast() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_PF_FAST") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_PT128 (default OFF; =1 opts in to PT = 128 tiles + the one-tile-a-warp kernels, and REQUIRES
// REXL3_LING_FMOE_OPT!=0): the prefill FP8 E4M3 gate/up and down kernels consume 128-token tiles
// (`ling_p_*_fp8_pt128_kernel`, one 16-column weight tile a warp: acc[16][4] = 64 regs, one dequant a k32 step, 16
// QMMAs a weight tile), which eliminates ~90% of the second-tile weight re-reads at 4096 tokens / 512 experts (mean
// 64 tokens/expert, PT = 80 split ~35% of experts into 2 CTAs). The tile planner (`pt`) partitions experts by 128,
// and since ceil(c/128) <= ceil(c/80) the workspace layouts (t_exp/t_p0/t_n) are unchanged. Default is the exact
// Wave-17 PT = 80 / PKC8 = 64 behaviour: Wave-18 live A/B on GB10 measured PT80 beating PT128 by +250 ms at 4K and
// +1.0 s at 22K, so PT128 stays as an opt-in only.
// REXL3_LING_FMOE_ROT_EXPERT (default OFF; =1 opts in): the H == 4096 FP8 rotate runs
// ling_p_rotate_fp8_h4096_expert_kernel with ONE 256-thread CTA per expert work item (t_exp/t_p0/t_n, mt <= 922 at
// 4K rows) instead of one CTA per sorted slot (E = 32,768 CTAs at 4K). Each tile's gSu[e]/uSu[e] slice is hoisted
// once into registers and reused across all n tokens of the tile, cutting the suh DRAM traffic ~50x (536 MB -> ~10
// MB a layer at 4K) with bit-identical xr8 / xr_scale outputs. Default OFF because Wave 22 xray_w22.py measured
// ROT_EXPERT=1 regressing the rotate 142.4 -> 155.1 ms (+12.7 ms) from expert tile tail imbalance across 48 SMs.
static inline bool ling_fmoe_opt_rot_expert() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_ROT_EXPERT") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_ROT_TOKEN (default OFF; =1 opts in to the per-token rotate): the token-centric H == 4096 FP8
// prefill rotate runs ling_p_rotate_fp8_h4096_token_kernel with ONE 256-thread CTA per token (grid = (T, 1, 1)),
// which reads norm[tok] once into registers and rotates all KT sorted slots of that token (bit-identical). It was
// the default, but its per-token CTA writes scatter across the 36,896 sorted expert slots: live ab27 on GB10
// measured the per-slot kernel at 1,350.6 tok/s (3.41 s) vs 3.50 s with the token kernel (-70 ms at 4K, ~-350 ms
// at 22K), so the per-slot kernel (or ROT_EXPERT=1) is the default again.
static inline bool ling_fmoe_opt_rot_token() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_ROT_TOKEN") ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_ROT_TILE (default ON; =0 rolls back to the per-sorted-slot rotate): the H == 4096 FP8 prefill
// rotate runs ling_p_rotate_fp8_h4096_tile_kernel with ONE 256-thread CTA per routing tile (t_exp/t_p0/t_n, each
// tile <= PT tokens of the same expert, ~922 balanced tiles at 4K). Each lane hoists its 16 fp16 gSu[e] and 16 fp16
// uSu[e] values ONCE into registers for every token of the tile (deleting ~39 GB of redundant suh reads at 4K) and
// reads each token's bf16 norm row ONCE, with the exact ling_p_rotate_fp8_h4096_kernel math -> bit-identical xr8 /
// xr_scale, 0 ulp.
static inline bool ling_fmoe_opt_rot_tile() {
    static int v = -1;
    if (v < 0) v = ling_env_off("REXL3_LING_FMOE_ROT_TILE") ? 0 : 1;
    return v != 0;
}
// REXL3_LING_FMOE_QXD_TILE (default ON; =0 rolls back to the per-slot ling_p_quant_xd_kernel): the FP8 xd quantize
// runs ling_p_quant_xd_tile_kernel with ONE 256-thread CTA per balanced expert tile (t_exp/t_p0/t_n, each tile <= PT
// slots of the same expert, ~974 tiles at 4K instead of 36,896 per-slot CTAs). Each CTA walks the n contiguous xd
// rows p0 .. p0 + n - 1 of the tile with the exact ling_p_quant_xd_kernel row math -> bit-identical xd8 / xd_scale,
// 0 byte diffs, REG <= 64, STACK 0, and zero tail imbalance across the 48 SMs.
static inline bool ling_fmoe_opt_qxd_tile() {
    static int v = -1;
    if (v < 0) v = ling_env_off("REXL3_LING_FMOE_QXD_TILE") ? 0 : 1;
    return v != 0;
}
static inline bool ling_fmoe_opt_pt128() {
    static int v = -1;
    if (v < 0) v = (!ling_env_off("REXL3_LING_FMOE_OPT") && ling_env_on("REXL3_LING_FMOE_PT128")) ? 1 : 0;
    return v != 0;
}
// REXL3_LING_FMOE_ROUTE_SFU: kept only so the kernel argument list / env surface stays unchanged; the route body now
// always uses the exact IEEE expf. Wave 19's SFU __expf flipped a near-tie routed expert on CODE_200 (AL 5.56 ->
// 4.88, EXACT_PARITY = false), so the SFU path is permanently disabled in ling_route_sigmoid.
static inline bool ling_fmoe_opt_route_sfu() {
    static int v = -1;
    if (v < 0) v = (ling_env_off("REXL3_LING_FMOE_OPT") || ling_env_off("REXL3_LING_FMOE_ROUTE_SFU")) ? 0 : 1;
    return v != 0;
}
static inline int ling_fmoe_opt_kc() {
    static int v = -2;
    if (v < -1) {
        const char* e = getenv("REXL3_LING_FMOE_KC");
        v = (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }
    return v > 0 ? v : 0;
}
// Resolve the split-K factor: the caller's KC unless REXL3_LING_FMOE_KC overrides it to a smaller divisor of
// H / 128 (the workspace was sized for the caller's KC, so only a smaller KC stays in bounds). 0: invalid override.
static inline int ling_fmoe_kc_run(int KC, int H) {
    const int k = ling_fmoe_opt_kc();
    if (k <= 0 || k == KC) return KC;
    if (k > KC || (H / 128) % k != 0) return 0;
    return k;
}
// REXL3_LING_FMOE_UNIQUE_STATS=1: opt-in diagnostic (zero cost when unset: one cached env test) that logs the mean
// U = hdr[0] (unique routed + shared token groups) every 500 calls, so the real unique-group count U is measurable.
static inline bool ling_fmoe_opt_unique_stats() {
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_UNIQUE_STATS") ? 1 : 0;
    return v != 0;
}
static inline void ling_fmoe_unique_stats(const void* hdr_dev, cudaStream_t st) {
    if (!ling_fmoe_opt_unique_stats()) return;
    // CUDA-graph safety: a host readback (cudaMemcpyAsync + stream sync) on a capturing stream invalidates the
    // capture (cudaErrorStreamCaptureInvalidated). A capture cannot be sampled from the host, so skip it entirely
    // when the stream is capturing; eager calls are unaffected.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
    int u = 0;
    if (cudaMemcpyAsync(&u, hdr_dev, sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess) return;
    if (cudaStreamSynchronize(st) != cudaSuccess) return;
    static long long calls = 0, sum = 0, mx = 0;
    ++calls;
    sum += u;
    if (u > mx) mx = u;
    if (calls % 500 == 0)
        fprintf(stderr, "ling_fmoe unique_stats calls=%lld mean_U=%.3f max_U=%lld last_U=%d\n", calls,
                (double)sum / (double)calls, mx, u);
}

// Launch each decode kernel with the SHUF / EF choices compiled in: every template instantiation holds exactly
// one path, so the untaken path costs no registers (0/0 is the pre-optimization kernel bit for bit).
// REXL3_LING_FMOE_KC=2 / =4 make the staged-token buffer larger than the default 48 KiB dynamic shared memory
// cap (H = 4096: KC 8 -> 33,280 B, KC 4 -> 66,048 B, KC 2 -> 131,584 B), which made those overrides fail with
// cudaErrorInvalidValue. Raise the per-instantiation opt-in cap once when the request exceeds 48 KiB (GB10 allows
// up to 227 KiB a block; the launcher refuses anything above 160 KiB).
static inline void ling_gate_up_smem_attr(size_t smem_a) {
    if (smem_a <= 48 * 1024) return;
    static size_t raised = 0;
    if (smem_a <= raised) return;
    cudaFuncSetAttribute(ling_gate_up_kernel<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<true, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    cudaFuncSetAttribute(ling_gate_up_kernel<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_a);
    raised = smem_a;
}
static inline void ling_launch_gate_up(const GateUpArgs& ga, int jobs_a, size_t smem_a, int post_silu, bool shuf,
                                       bool ef, cudaStream_t st) {
    const int grid = (jobs_a + WARPS - 1) / WARPS;
    ling_gate_up_smem_attr(smem_a);
    if (post_silu) {
        if (shuf) {
            if (ef) ling_gate_up_kernel<true, true, true><<<grid, WARPS * 32, smem_a, st>>>(ga);
            else    ling_gate_up_kernel<true, true, false><<<grid, WARPS * 32, smem_a, st>>>(ga);
        } else {
            if (ef) ling_gate_up_kernel<true, false, true><<<grid, WARPS * 32, smem_a, st>>>(ga);
            else    ling_gate_up_kernel<true, false, false><<<grid, WARPS * 32, smem_a, st>>>(ga);
        }
    } else {
        if (shuf) {
            if (ef) ling_gate_up_kernel<false, true, true><<<grid, WARPS * 32, smem_a, st>>>(ga);
            else    ling_gate_up_kernel<false, true, false><<<grid, WARPS * 32, smem_a, st>>>(ga);
        } else {
            if (ef) ling_gate_up_kernel<false, false, true><<<grid, WARPS * 32, smem_a, st>>>(ga);
            else    ling_gate_up_kernel<false, false, false><<<grid, WARPS * 32, smem_a, st>>>(ga);
        }
    }
}
static inline void ling_launch_down(const DownArgs& da, int jobs_b, bool shuf, bool ef, cudaStream_t st) {
    const int grid = (jobs_b + WARPS - 1) / WARPS;
    if (shuf) {
        if (ef) ling_down_kernel<true, true><<<grid, WARPS * 32, 0, st>>>(da);
        else    ling_down_kernel<true, false><<<grid, WARPS * 32, 0, st>>>(da);
    } else {
        if (ef) ling_down_kernel<false, true><<<grid, WARPS * 32, 0, st>>>(da);
        else    ling_down_kernel<false, false><<<grid, WARPS * 32, 0, st>>>(da);
    }
}
// CTA-fused gate/up: 2 (group, column-block) pairs a CTA, 0 dynamic shared memory (static smem 25,088 B).
static inline void ling_launch_gate_up_fused(const GateUpArgs& ga, int pairs, int post_silu, bool shuf, bool ef,
                                             cudaStream_t st) {
    const int grid = (pairs + 1) / 2;
    if (post_silu) {
        if (shuf) {
            if (ef) ling_gate_up_fused_kernel<true, true, true><<<grid, WARPS * 32, 0, st>>>(ga);
            else    ling_gate_up_fused_kernel<true, true, false><<<grid, WARPS * 32, 0, st>>>(ga);
        } else {
            if (ef) ling_gate_up_fused_kernel<true, false, true><<<grid, WARPS * 32, 0, st>>>(ga);
            else    ling_gate_up_fused_kernel<true, false, false><<<grid, WARPS * 32, 0, st>>>(ga);
        }
    } else {
        if (shuf) {
            if (ef) ling_gate_up_fused_kernel<false, true, true><<<grid, WARPS * 32, 0, st>>>(ga);
            else    ling_gate_up_fused_kernel<false, true, false><<<grid, WARPS * 32, 0, st>>>(ga);
        } else {
            if (ef) ling_gate_up_fused_kernel<false, false, true><<<grid, WARPS * 32, 0, st>>>(ga);
            else    ling_gate_up_fused_kernel<false, false, false><<<grid, WARPS * 32, 0, st>>>(ga);
        }
    }
}
// No-split-K down: one warp per (group, column block), 0 dynamic shared memory (static smem 16,384 B).
static inline void ling_launch_down_nosplit(const DownArgs& da, int jobs_b, bool shuf, bool ef, cudaStream_t st) {
    const int grid = (jobs_b + WARPS - 1) / WARPS;
    if (shuf) {
        if (ef) ling_down_nosplit_kernel<true, true><<<grid, WARPS * 32, 0, st>>>(da);
        else    ling_down_nosplit_kernel<true, false><<<grid, WARPS * 32, 0, st>>>(da);
    } else {
        if (ef) ling_down_nosplit_kernel<false, true><<<grid, WARPS * 32, 0, st>>>(da);
        else    ling_down_nosplit_kernel<false, false><<<grid, WARPS * 32, 0, st>>>(da);
    }
}
// V2 decode kernels (REXL3_LING_FMOE_V2, default on): zero-global-partial gate/up and down for every T >= 1, plus the
// zero-smem router GEMV. The legacy split-K kernels stay reachable with REXL3_LING_FMOE_V2=0 (same binary).
static inline int ling_down_v2_smem(int I) {
    const size_t xd_bytes = (size_t)GT * I * 2;             // [I/16][2][32] dwords = 16 * I bytes
    const size_t out_bytes = (size_t)WARPS * GT * 128 * 4;  // 16,384 B per-warp fp32 transpose
    return (int)(xd_bytes > out_bytes ? xd_bytes : out_bytes);
}
// LOW8 (m <= 8): 32-k-tile staging chunk (32 * 64 dwords = 8,192 B) unioned with the 4-row epilogue tile
// [WARPS][4][128] fp32 (8,192 B): 8,192 B total, 5 CTAs/SM inside the 48 KiB default carveout.
static inline int ling_down_v2_smem_low8() { return 8192; }
static inline bool ling_down_v2_ok(int H, int I) {
    if (!ling_fmoe_opt_v2()) return false;
    if ((H / 128) % WARPS != 0) return false;  // every CTA's 4 warps must share one group
    return ling_down_v2_smem(I) <= 48 * 1024;   // default dynamic-smem cap (48 KiB), 4 CTAs/SM at I = 1280
}
static inline void ling_launch_down_v2(const DownArgs& da, int groups, bool shuf, bool ef, cudaStream_t st,
                                       bool low8 = false) {
    const int cpg = (da.H / 128) / WARPS;
    const int grid = groups * cpg;
    if (low8) {
        const int smem = ling_down_v2_smem_low8();
        if (shuf) {
            if (ling_fmoe_opt_v2_pref2()) {
                if (ef) ling_down_v2_kernel<true, true, true, true><<<grid, WARPS * 32, smem, st>>>(da);
                else    ling_down_v2_kernel<true, false, true, true><<<grid, WARPS * 32, smem, st>>>(da);
            } else {
                if (ef) ling_down_v2_kernel<true, true, true><<<grid, WARPS * 32, smem, st>>>(da);
                else    ling_down_v2_kernel<true, false, true><<<grid, WARPS * 32, smem, st>>>(da);
            }
        } else {
            if (ef) ling_down_v2_kernel<false, true, true><<<grid, WARPS * 32, smem, st>>>(da);
            else    ling_down_v2_kernel<false, false, true><<<grid, WARPS * 32, smem, st>>>(da);
        }
        return;
    }
    const int smem = ling_down_v2_smem(da.I);
    const bool pref2 = ling_fmoe_opt_v2_pref2();
    if (shuf) {
        if (ef) {
            if (pref2) {
                ling_prefer_max_shared_carveout<ling_down_v2_kernel<true, true, false, true>>();
                ling_down_v2_kernel<true, true, false, true, 4><<<grid, WARPS * 32, smem, st>>>(da);
            } else {
                ling_prefer_max_shared_carveout<ling_down_v2_kernel<true, true, false>>();
                ling_down_v2_kernel<true, true, false><<<grid, WARPS * 32, smem, st>>>(da);
            }
        } else {
            if (pref2) {
                ling_prefer_max_shared_carveout<ling_down_v2_kernel<true, false, false, true>>();
                ling_down_v2_kernel<true, false, false, true, 4><<<grid, WARPS * 32, smem, st>>>(da);
            } else {
                ling_prefer_max_shared_carveout<ling_down_v2_kernel<true, false, false>>();
                ling_down_v2_kernel<true, false, false><<<grid, WARPS * 32, smem, st>>>(da);
            }
        }
    } else {
        if (ef) {
            ling_prefer_max_shared_carveout<ling_down_v2_kernel<false, true, false>>();
            ling_down_v2_kernel<false, true, false><<<grid, WARPS * 32, smem, st>>>(da);
        } else {
            ling_prefer_max_shared_carveout<ling_down_v2_kernel<false, false, false>>();
            ling_down_v2_kernel<false, false, false><<<grid, WARPS * 32, smem, st>>>(da);
        }
    }
}
static inline bool ling_gate_up_v2_ok(int H, int I) {
    (void)I;  // I % 128 is validated by the caller
    if (!ling_fmoe_opt_v2()) return false;
    const int KB = H / 128;
    return KB >= 2 && (KB & 1) == 0;  // 2-way k-half split needs an even number of 128-wide k blocks
}
static inline void ling_launch_gate_up_v2(const GateUpArgs& ga, int groups, int post_silu, bool shuf, bool ef,
                                          cudaStream_t st, bool low8 = false) {
    const int grid = groups * (ga.I >> 7);
    // prerot: only the 4,096 B epilogue transpose s_red; inline: the 8,704 B per-warp xs[GT][136] staging.
    // LOW8 never uses prerot: the launcher falls back to the full 4-CTA kernel when xr_pre != nullptr.
    const bool use_low8 = low8 && ga.xr_pre == nullptr;
    const int smem = ga.xr_pre != nullptr ? (WARPS * GT * 128 * 4) : (int)(WARPS * GT * (128 + 8) * 2);
    if (use_low8) {
        // LOW8 (T <= 8) gate/up: 1-tile pipeline at 5 CTAs/SM (__launch_bounds__(128, 5), 96-register cap, STACK 0).
        // The 2-tile lookahead (PREF2) instantiation spilled (STACK 688) at the 128-register 4-CTA budget, so it is
        // opt-in only: REXL3_LING_FMOE_GU_PREF2_3CTA=1 dispatches MINCTA = 3 (160-register cap, 3 CTAs/SM, 12
        // warps/SM) with LOW8 + PREF2 so the full 2-tile prefetch runs with STACK 0. Default OFF.
        if (ling_fmoe_opt_gu_pref2_3cta()) {
            if (post_silu) {
                if (shuf) {
                    if (ef) ling_gate_up_v2_kernel<true, true, true, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                    else    ling_gate_up_v2_kernel<true, true, false, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                } else {
                    if (ef) ling_gate_up_v2_kernel<true, false, true, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                    else    ling_gate_up_v2_kernel<true, false, false, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                }
            } else {
                if (shuf) {
                    if (ef) ling_gate_up_v2_kernel<false, true, true, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                    else    ling_gate_up_v2_kernel<false, true, false, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                } else {
                    if (ef) ling_gate_up_v2_kernel<false, false, true, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                    else    ling_gate_up_v2_kernel<false, false, false, true, true, 3><<<grid, WARPS * 32, smem, st>>>(ga);
                }
            }
            return;
        }
        if (post_silu) {
            if (shuf) {
                if (ef) ling_gate_up_v2_kernel<true, true, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
                else    ling_gate_up_v2_kernel<true, true, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            } else {
                if (ef) ling_gate_up_v2_kernel<true, false, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
                else    ling_gate_up_v2_kernel<true, false, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            }
        } else {
            if (shuf) {
                if (ef) ling_gate_up_v2_kernel<false, true, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
                else    ling_gate_up_v2_kernel<false, true, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            } else {
                if (ef) ling_gate_up_v2_kernel<false, false, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
                else    ling_gate_up_v2_kernel<false, false, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            }
        }
        return;
    }
    if (post_silu) {
        if (shuf) {
            if (ef) ling_gate_up_v2_kernel<true, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
            else    ling_gate_up_v2_kernel<true, true, false><<<grid, WARPS * 32, smem, st>>>(ga);
        } else {
            if (ef) ling_gate_up_v2_kernel<true, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            else    ling_gate_up_v2_kernel<true, false, false><<<grid, WARPS * 32, smem, st>>>(ga);
        }
    } else {
        if (shuf) {
            if (ef) ling_gate_up_v2_kernel<false, true, true><<<grid, WARPS * 32, smem, st>>>(ga);
            else    ling_gate_up_v2_kernel<false, true, false><<<grid, WARPS * 32, smem, st>>>(ga);
        } else {
            if (ef) ling_gate_up_v2_kernel<false, false, true><<<grid, WARPS * 32, smem, st>>>(ga);
            else    ling_gate_up_v2_kernel<false, false, false><<<grid, WARPS * 32, smem, st>>>(ga);
        }
    }
}
static inline void ling_launch_decode_prerot(const GateUpArgs& ga, half* xr, int groups, cudaStream_t st) {
    ling_decode_prerot_kernel<<<groups, 256, 0, st>>>(ga.x, (const void*)ga.route, ga.emax, ga.nex, ga.gSu, ga.uSu,
                                                      xr, ga.H);
}
// Wave-11 T == 1 kernels (REXL3_LING_FMOE_V2, T == 1): 8-warp zero-reprime gate/up (grid = E * (I / 128), 4 * H B
// smem) and 144-CTA exact-3-wave down (grid = E * (H / 256), max(2 * I, 2,048) B smem). They replace the v2
// kernels only at T == 1, where every group has ntok == 1 (top-k selects distinct experts per token).
static inline int ling_gate_up_t1_smem(int H) {
    const size_t xs = (size_t)8 * (size_t)(H >> 2) * 2;  // 8 warps * (H / 4) halves
    const size_t red = (size_t)8 * 128 * 4;              // s_red[8][128] fp32
    return (int)(xs > red ? xs : red);
}
static inline bool ling_gate_up_t1_ok(int T, int H) {
    if (!ling_fmoe_opt_v2() || T != 1) return false;
    if (H % 512 != 0) return false;  // KB = H / 128 must split into 4 quarters of k blocks
    return ling_gate_up_t1_smem(H) <= 48 * 1024;
}
static inline void ling_launch_gate_up_t1(const GateUpArgs& ga, int groups, int post_silu, bool shuf, bool ef,
                                          cudaStream_t st) {
    const int grid = groups * (ga.I >> 7);
    // prerot: only the 4,096 B s_red quarter-sum buffer; inline: 8 * (H / 4) halves of xs staging
    const int smem = ga.xr_pre != nullptr ? (8 * 128 * 4) : ling_gate_up_t1_smem(ga.H);
    const int nt = 8 * 32;
    if (post_silu) {
        if (shuf) {
            if (ef) ling_gate_up_t1_kernel<true, true, true><<<grid, nt, smem, st>>>(ga);
            else    ling_gate_up_t1_kernel<true, true, false><<<grid, nt, smem, st>>>(ga);
        } else {
            if (ef) ling_gate_up_t1_kernel<true, false, true><<<grid, nt, smem, st>>>(ga);
            else    ling_gate_up_t1_kernel<true, false, false><<<grid, nt, smem, st>>>(ga);
        }
    } else {
        if (shuf) {
            if (ef) ling_gate_up_t1_kernel<false, true, true><<<grid, nt, smem, st>>>(ga);
            else    ling_gate_up_t1_kernel<false, true, false><<<grid, nt, smem, st>>>(ga);
        } else {
            if (ef) ling_gate_up_t1_kernel<false, false, true><<<grid, nt, smem, st>>>(ga);
            else    ling_gate_up_t1_kernel<false, false, false><<<grid, nt, smem, st>>>(ga);
        }
    }
}
static inline int ling_down_t1_smem(int I) {
    const size_t xd = (size_t)I * 2;
    const size_t out = (size_t)4 * 128 * 4;
    return (int)(xd > out ? xd : out);
}
static inline bool ling_down_t1_ok(int T, int H, int I) {
    if (!ling_fmoe_opt_v2() || T != 1) return false;
    if ((H / 128) % 2 != 0) return false;  // 2 column blocks a CTA
    if (I % 32 != 0) return false;         // I / 32 k tiles a half
    return ling_down_t1_smem(I) <= 48 * 1024;
}
static inline void ling_launch_down_t1(const DownArgs& da, int groups, bool shuf, bool ef, cudaStream_t st) {
    const int grid = groups * ((da.H / 128) / 2);
    const int smem = ling_down_t1_smem(da.I);
    if (shuf) {
        if (ef) ling_down_t1_kernel<true, true><<<grid, WARPS * 32, smem, st>>>(da);
        else    ling_down_t1_kernel<true, false><<<grid, WARPS * 32, smem, st>>>(da);
    } else {
        if (ef) ling_down_t1_kernel<false, true><<<grid, WARPS * 32, smem, st>>>(da);
        else    ling_down_t1_kernel<false, false><<<grid, WARPS * 32, smem, st>>>(da);
    }
}
// Threads for the standalone ling_route_group_kernel CTA: T == 1 needs 8 warps for the T == 1 fast path
// (one warp per 64-expert group); T = 2..16 launches exactly T warps (one warp a token, no idle warps); T > 16
// uses all 16 warps. The body's later stages stride over blockDim.x, so every count is bit-identical.
static inline int ling_route_threads(int T) {
    if (T == 1) return 256;
    if (T >= 1 && T <= 16) return 32 * T;
    return ROUTE_THREADS;
}
template <int RT>
static inline void ling_launch_router_v2_rt(const __nv_bfloat16* x, const __nv_bfloat16* w, float* logits, int T,
                                            int NE, int H, cudaStream_t st) {
    const int grid = (NE + WARPS - 1) / WARPS;
    ling_router_gemv_v2_kernel<RT><<<grid, WARPS * 32, 0, st>>>(x, w, logits, T, NE, H);
}
static inline void ling_launch_router_v2(const __nv_bfloat16* x, const __nv_bfloat16* w, float* logits,
                                         const __nv_bfloat16* sg, const float* bias, float scale, void* route,
                                         int emax, int T, int NE, int H, int K, int n_group, int topk_group,
                                         float* y_zero, int H_zero, cudaStream_t st) {
    switch (T) {
        case 1: ling_launch_router_v2_rt<1>(x, w, logits, T, NE, H, st); break;
        case 2: ling_launch_router_v2_rt<2>(x, w, logits, T, NE, H, st); break;
        case 3: ling_launch_router_v2_rt<3>(x, w, logits, T, NE, H, st); break;
        case 4: ling_launch_router_v2_rt<4>(x, w, logits, T, NE, H, st); break;
        case 5: ling_launch_router_v2_rt<5>(x, w, logits, T, NE, H, st); break;
        case 6: ling_launch_router_v2_rt<6>(x, w, logits, T, NE, H, st); break;
        case 7: ling_launch_router_v2_rt<7>(x, w, logits, T, NE, H, st); break;
        case 8: ling_launch_router_v2_rt<8>(x, w, logits, T, NE, H, st); break;
        default: ling_launch_router_v2_rt<9>(x, w, logits, T, NE, H, st); break;  // T >= 9 (two-pass loop, any T)
    }
    // the standalone group route (1 CTA, ling_route_threads(T) threads): same ling_route_group_body as the legacy
    // fused router's last CTA
    ling_route_group_kernel<<<1, ling_route_threads(T), 0, st>>>(logits, 1, sg, bias, scale, route, emax, T, NE, K, n_group,
                                                                 topk_group, y_zero, H_zero, ling_fmoe_opt_route_sfu());
}
// Fused router + group route (Ling-3.1 decode shape): the 64-CTA x 1-column or 32-CTA x 2-column grid, and the
// weight-once (SWAP, RT = T compile-time 1..8 for T <= 8, RT = 9 for T = 9..16 two-pass) or legacy row-major (RT = 0)
// GEMV loop. REXL3_LING_ROUTER_64=0 keeps the 32-CTA x 2-column row-major kernel (CPW = 2, RT = 0); the output bits
// are identical on every path.
template <int RT>
static inline void ling_launch_router_rt(const __nv_bfloat16* x, const __nv_bfloat16* w, float* logits,
                                         const __nv_bfloat16* sg, const float* bias, float scale, void* route,
                                         int emax, int T, int NE, int H, int K, int n_group, int topk_group,
                                         int* route_cnt, cudaStream_t st) {
    ling_router_and_route_group_kernel<1, RT><<<64, 256, 0, st>>>(x, w, logits, sg, bias, scale, route, emax, T, NE,
                                                                  H, K, n_group, topk_group, route_cnt,
                                                                  ling_fmoe_opt_route_sfu());
}
static inline void ling_launch_router(const __nv_bfloat16* x, const __nv_bfloat16* w, float* logits,
                                      const __nv_bfloat16* sg, const float* bias, float scale, void* route,
                                      int emax, int T, int NE, int H, int K, int n_group, int topk_group,
                                      int* route_cnt, bool opt64, bool swap, cudaStream_t st) {
    if (opt64) {
        if (swap) {
            switch (T) {
                case 1: ling_launch_router_rt<1>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 2: ling_launch_router_rt<2>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 3: ling_launch_router_rt<3>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 4: ling_launch_router_rt<4>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 5: ling_launch_router_rt<5>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 6: ling_launch_router_rt<6>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 7: ling_launch_router_rt<7>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                case 8: ling_launch_router_rt<8>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st); return;
                default: break;
            }
            if (T <= 16) {
                ling_launch_router_rt<9>(x, w, logits, sg, bias, scale, route, emax, T, NE, H, K, n_group, topk_group, route_cnt, st);
                return;
            }
        }
        ling_router_and_route_group_kernel<1, 0><<<64, 256, 0, st>>>(x, w, logits, sg, bias, scale, route, emax, T, NE,
                                                                      H, K, n_group, topk_group, route_cnt,
                                                                      ling_fmoe_opt_route_sfu());
    } else {
        ling_router_and_route_group_kernel<2, 0><<<32, 256, 0, st>>>(x, w, logits, sg, bias, scale, route, emax, T, NE,
                                                                      H, K, n_group, topk_group, route_cnt,
                                                                      ling_fmoe_opt_route_sfu());
    }
}

// Workspace layout (bytes, each part 256-aligned): route | part | xd | partd | y | cnt | cntd | cntc
struct FmoeWs {
    char *route, *part, *xd, *partd, *y, *cnt, *cntd, *cntc;
    size_t total;
};

static size_t al256(size_t v) { return (v + 255) & ~(size_t)255; }

static FmoeWs fmoe_layout(char* base, int emax, int H, int I, int KC) {
    FmoeWs w;
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += al256(bytes); return p; };
    w.route = take(route_bytes(emax));
    w.part = take((size_t)emax * 2 * KC * I * 4);
    w.xd = take((size_t)emax * I * 2);
    w.partd = take((size_t)emax * (I / 128) * H * 4);
    w.y = take((size_t)emax * H * 4);
    w.cnt = take((size_t)emax * (I / 128) * 4);
    w.cntd = take((size_t)emax * (H / 128) * 4);
    w.cntc = take((size_t)(H / 128) * 4);
    w.total = o;
    return w;
}

// Bytes of workspace for up to max_tokens rows (top_k routed + the shared expert). Must be zeroed once at allocation.
GB_EXPORT size_t gb_ling_fmoe_workspace_bytes(int max_tokens, int top_k, int H, int I, int KC) {
    const int emax = max_tokens * (top_k + 1);
    return fmoe_layout(nullptr, emax, H, I, KC).total;
}

// out [T][H] bf16 = MoE(x [T][H] bf16) with routing from logits [T][NE] (bf16 when logits_f32 == 0, fp32
// otherwise — Ling-3.1's router_dtype = fp32) and the shared expert gated by
// sigmoid(shared_gate [T] bf16). Pointer tables hold NE + 1 entries (the shared expert last); ktab [NE + 1][3] holds
// the EXL3 K2 (twice the bits, 2..16) of gate, up, down. T <= max_tokens of the workspace, T <= 64, NE <= 512,
// top_k <= 16, T * (top_k + 1) <= 768 (ROUTE_EMAX, with the shared expert), H % 128 == 0, I % 128 == 0, (H/128) % KC == 0.
// Routing: expert_bias == nullptr (or n_group < 2) selects the legacy top-k softmax (no bias, weight = softmax of the
// logits, no scale); otherwise the group-limited noaux_tc router runs (register-cached ling_route_group_kernel:
// sigmoid scores + expert_bias, top-2 per group, topk_group groups of NE / n_group = 64 experts, weights = normalized
// unbiased sigmoid scores * scale). SwiGLU clamps: routed_limit applies to the routed experts, shared_limit to the
// shared expert (entry NE); <= 0: none.
// Bit-identical to fmoe::forward on every input: same routing outputs, same ascending-kc float32 gate/up sum order
// (the legacy global-partial ling_gate_up_kernel), same down_kernel. The route kernel writes the route buffer; the
// gate/up and down kernels self-reset their atomic counters, so the workspace only needs its initial zeroing at
// allocation (see gb_ling_fmoe_workspace_bytes).
GB_EXPORT int gb_ling_fmoe_forward(const void* x, const void* logits, int logits_f32, const void* shared_gate, const uint64_t* gT,
                                   const uint64_t* gSu, const uint64_t* gSv, const uint64_t* uT, const uint64_t* uSu,
                                   const uint64_t* uSv, const uint64_t* dT, const uint64_t* dSu, const uint64_t* dSv,
                                   const int* ktab, void* out, int T, int NE, int top_k, int H, int I, int KC,
                                   int max_tokens, void* ws, void* stream, const float* expert_bias, int n_group,
                                   int topk_group, float routed_limit, float shared_limit, float routed_scaling, int post_silu) {
    if (T < 1 || T > 64 || T > max_tokens || NE > 512 || top_k > 16 || H % 128 || I % 128 || KC < 1 ||
        (H / 128) % KC)
        return (int)cudaErrorInvalidValue;
    // Shared-expert-less decode (Wave 13): has_shared = shared_gate != nullptr. When false the route holds KT = top_k
    // entries a token (no shared slot, no expert NE group) and the expert tables / ktab are only indexed in [0, nex)
    // (nex = NE); emax and the workspace stay sized for max_tokens * (top_k + 1) so one workspace serves both modes.
    const bool has_shared = shared_gate != nullptr;
    // the route kernels hold one entry a (token, pick) in ROUTE_EMAX-entry shared arrays: 64 rows fit up to top-11 with the
    // shared expert, and a larger product would index past them
    if (T * (top_k + (has_shared ? 1 : 0)) > ROUTE_EMAX) return (int)cudaErrorInvalidValue;
    const bool group = expert_bias != nullptr && n_group >= 2 && topk_group >= 1;
    if (group ? (NE % n_group != 0 || NE / n_group != 64 || topk_group > n_group)
              : (expert_bias != nullptr || n_group != 0 || topk_group != 0))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int kc_run = ling_fmoe_kc_run(KC, H);
    if (kc_run == 0) return (int)cudaErrorInvalidValue;
    const int nex = NE + (has_shared ? 1 : 0), KT_dec = top_k + (has_shared ? 1 : 0);
    const int emax = max_tokens * (top_k + 1);
    FmoeWs w = fmoe_layout(static_cast<char*>(ws), emax, H, I, kc_run);
    const int E = T * KT_dec;
    // Lock-free L2 y_acc down accumulation (REXL3_LING_DOWN_ATOMIC=1, default OFF): only on the v2/t1 down
    // kernels and the routed-only path (norm_w == nullptr); reuses w.y as y_acc[T][H].
    const bool down_atomic = ling_fmoe_opt_down_atomic() && group &&
                             (ling_down_t1_ok(T, H, I) || ling_down_v2_ok(H, I));

    if (group)
        ling_route_group_kernel<<<1, ling_route_threads(T), 0, st>>>(logits, logits_f32, (const __nv_bfloat16*)shared_gate,
                                                                     expert_bias, routed_scaling, w.route, emax, T, NE,
                                                                     top_k, n_group, topk_group,
                                                                     down_atomic ? (float*)w.y : nullptr, H,
                                                                     ling_fmoe_opt_route_sfu());
    else
        ling_route_kernel<<<1, ROUTE_THREADS, 0, st>>>(logits, logits_f32, (const __nv_bfloat16*)shared_gate,
                                                       w.route, emax, T, NE, top_k);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    ling_fmoe_unique_stats(w.route, st);

    GateUpArgs ga{(const __nv_bfloat16*)x, w.route, emax, gT, gSu, gSv, uT, uSu, uSv, dSu, ktab,
                  (float*)w.part, (int*)w.cnt, (half*)w.xd, H, I, kc_run, NE, nex, routed_limit, shared_limit,
                  nullptr};
    const bool prerot = ling_fmoe_opt_decode_prerot() && !down_atomic && E <= emax &&
                        (ling_gate_up_t1_ok(T, H) || ling_gate_up_v2_ok(H, I));
    if (prerot) {
        ling_launch_decode_prerot(ga, (half*)w.y, E, st);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        ga.xr_pre = (const half*)w.y;
    }
    const int jobs_a = E * 2 * (I / 128) * kc_run;
    const size_t smem_a = (size_t)WARPS * GT * ((H / 128 / kc_run) * 128 + 8) * sizeof(half);
    // the staged tokens live in dynamic shared memory: the default cap is 48 KiB, raised once per instantiation by
    // ling_launch_gate_up when a smaller KC (REXL3_LING_FMOE_KC=4 -> 66,048 B, =2 -> 131,584 B at H = 4096)
    // needs more; up to 160 KiB is allowed here (GB10: 227 KiB max a block)
    if (smem_a > 160 * 1024) return (int)cudaErrorInvalidValue;

    // The 4-CTA/SM global-partial gate/up kernel (always; the overlapped-smem ling_gate_up_kernel_smem variants are
    // gone). `__launch_bounds__(WARPS * 32, 4)` keeps 4 CTAs/SM (192 concurrent CTAs across GB10's 48 SMs) with the
    // gate and up column blocks of independent groups in flight: 104.4 ms across the decode battery vs 128.2 ms for
    // the single-CTA/SM 70.6-KiB smem variant, which serializes gate then up inside each CTA. Its atomic counters
    // (w.cnt) are self-resetting: the warp that finishes the last (group, block) job rewrites its slot to 0, so no
    // zero fills are needed between calls — the workspace contract stays "zeroed once at allocation" (bailing_moe_v3
    // does via DevBuf::zeroed).
    // m <= 8 v2 window (REXL3_LING_FMOE_V2_5CTA, default ON): 5-CTA LOW8 kernels; T = 9..16 keeps the full path.
    const bool low8 = ling_fmoe_opt_v2_5cta() && T <= 8;
    if (ling_gate_up_t1_ok(T, H))
        ling_launch_gate_up_t1(ga, E, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else if (ling_gate_up_v2_ok(H, I))
        ling_launch_gate_up_v2(ga, E, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st, low8);
    else if (T >= 2 && ling_fmoe_opt_gu_fused())
        ling_launch_gate_up_fused(ga, E * (I / 128), post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else
        ling_launch_gate_up(ga, jobs_a, smem_a, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;

    // Same story for the down kernel: its count slots (w.cntd per (group, block), w.cntc per column block) self-reset
    // when the last group finishes a column block, so the two zero_i32 launches are removed too.
    DownArgs da{(const half*)w.xd, w.route, emax, dT, dSv, ktab, (float*)w.partd, (float*)w.y, (int*)w.cntd,
                (int*)w.cntc, (__nv_bfloat16*)out, H, I, nex};
    da.atomic_y = 0;
    if (ling_down_t1_ok(T, H, I)) {
        da.atomic_y = down_atomic ? 1 : 0;
        ling_launch_down_t1(da, E, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    } else if (ling_down_v2_ok(H, I)) {
        da.atomic_y = down_atomic ? 1 : 0;
        ling_launch_down_v2(da, E, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st, low8);
    } else if (T >= 2 && ling_fmoe_opt_down_nosplit())
        ling_launch_down_nosplit(da, E * (H / 128), ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else
        ling_launch_down(da, E * (H / 128) * (I / 128), ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (da.atomic_y) ling_launch_yacc_to_bf16((const float*)w.y, (__nv_bfloat16*)out, T * H, st);
    return GB_CHECK_LAUNCH();
}

// The fused-router variant of gb_ling_fmoe_forward for the Ling-3.1 decode shape: computes the router logits
// [T][512] fp32 = x [T][4096] bf16 @ router [512][4096]^T bf16 AND routes in ONE launch (see
// ling_router_and_route_group_kernel), then gate/up and down — 3 launches instead of 4. Requires group routing,
// T <= 32, H == 4096, NE == 512; callers fall back to gb_ling_fmoe_forward (after computing logits) otherwise.
// T = 17..32: ling_router_gemv_v2_kernel<9>'s 8-row weight-once passes loop over any T, the standalone route kernel
// runs 512 threads (16 warps stride tokens, one warp per token pass), route groups still cap at GT = 8 tokens, and
// the route workspace / ROUTE_EMAX = 768 bound holds while T * (top_k + has_shared) <= 768 (T = 32 top-16 fits).
// `logits` is an OUTPUT buffer [T][NE] fp32 written with the same bits as gb_ling_bf16_linear_f32. Workspace and
// counter contracts as gb_ling_fmoe_forward (ws zeroed once at allocation; the fused router's self-resetting counter
// lives at w.cntc + H / 128, one int past the down kernel's H/128 slots, inside the 256-aligned cntc part).
GB_EXPORT int gb_ling_fmoe_forward_with_router(const void* x, const void* router_w, float* logits,
                                               const void* shared_gate, const uint64_t* gT,
                                               const uint64_t* gSu, const uint64_t* gSv, const uint64_t* uT,
                                               const uint64_t* uSu, const uint64_t* uSv, const uint64_t* dT,
                                               const uint64_t* dSu, const uint64_t* dSv, const int* ktab,
                                               void* out, int T, int NE, int top_k, int H, int I, int KC,
                                               int max_tokens, void* ws, void* stream, const float* expert_bias,
                                               int n_group, int topk_group, float routed_limit, float shared_limit,
                                               float routed_scaling, int post_silu,
                                               const void* hidden, const float* norm_w, void* norm_out, float eps,
                                               const void* suh_p0, void* xh_p0, const void* suh_p1, void* xh_p1,
                                               const void* suh_p2, void* xh_p2) {
    if (T < 1 || T > 32 || T > max_tokens || NE != 512 || top_k > 16 || H != 4096 || I % 128 || KC < 1 ||
        (H / 128) % KC)
        return (int)cudaErrorInvalidValue;
    const bool group = expert_bias != nullptr && n_group >= 2 && topk_group >= 1;
    if (!group || NE % n_group != 0 || NE / n_group != 64 || topk_group > n_group)
        return (int)cudaErrorInvalidValue;
    // The fused post-MoE epilogue (norm + prerot) is all-or-nothing and needs the counter slot cntc[NBD + 1]
    // inside the 256-aligned cntc part (right after the router's counter at cntc[NBD]).
    const bool fused_epi = norm_w != nullptr;
    if (fused_epi &&
        (hidden == nullptr || norm_out == nullptr || eps <= 0.0f ||
         (size_t)(H / 128) * 4 + 4 > 256))
        return (int)cudaErrorInvalidValue;
    if ((suh_p0 == nullptr) != (xh_p0 == nullptr) || (suh_p1 == nullptr) != (xh_p1 == nullptr) ||
        (suh_p2 == nullptr) != (xh_p2 == nullptr))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int kc_run = ling_fmoe_kc_run(KC, H);
    if (kc_run == 0) return (int)cudaErrorInvalidValue;
    const int emax = max_tokens * (top_k + 1);
    FmoeWs w = fmoe_layout(static_cast<char*>(ws), emax, H, I, kc_run);
    // Shared-expert-less decode: has_shared == false drops the shared entry from the route (KT = top_k, no expert
    // NE slot) while emax / the workspace keep the shared slot sized (see gb_ling_fmoe_forward).
    const bool has_shared = shared_gate != nullptr;
    const int nex = NE + (has_shared ? 1 : 0), KT_dec = top_k + (has_shared ? 1 : 0);
    const int E = T * KT_dec;
    // Lock-free L2 y_acc down accumulation (REXL3_LING_DOWN_ATOMIC=1, default OFF) on the routed-only path.
    const bool down_atomic = ling_fmoe_opt_down_atomic() && !fused_epi &&
                             (ling_down_t1_ok(T, H, I) || ling_down_v2_ok(H, I));

    if (ling_fmoe_opt_v2())
        ling_launch_router_v2((const __nv_bfloat16*)x, (const __nv_bfloat16*)router_w, logits,
                              (const __nv_bfloat16*)shared_gate, expert_bias, routed_scaling, w.route, emax, T, NE, H,
                              top_k, n_group, topk_group, down_atomic ? (float*)w.y : nullptr, H, st);
    else
        ling_launch_router((const __nv_bfloat16*)x, (const __nv_bfloat16*)router_w, logits,
                           (const __nv_bfloat16*)shared_gate, expert_bias, routed_scaling, w.route, emax, T, NE, H,
                           top_k, n_group, topk_group, (int*)w.cntc + H / 128, ling_router_opt_64(),
                           ling_router_opt_swap(), st);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    ling_fmoe_unique_stats(w.route, st);

    GateUpArgs ga{(const __nv_bfloat16*)x, w.route, emax, gT, gSu, gSv, uT, uSu, uSv, dSu, ktab,
                  (float*)w.part, (int*)w.cnt, (half*)w.xd, H, I, kc_run, NE, nex, routed_limit, shared_limit,
                  nullptr};
    const bool prerot = ling_fmoe_opt_decode_prerot() && !down_atomic && E <= emax &&
                        (ling_gate_up_t1_ok(T, H) || ling_gate_up_v2_ok(H, I));
    if (prerot) {
        ling_launch_decode_prerot(ga, (half*)w.y, E, st);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        ga.xr_pre = (const half*)w.y;
    }
    const int jobs_a = E * 2 * (I / 128) * kc_run;
    const size_t smem_a = (size_t)WARPS * GT * ((H / 128 / kc_run) * 128 + 8) * sizeof(half);
    if (smem_a > 160 * 1024) return (int)cudaErrorInvalidValue;
    const bool low8 = ling_fmoe_opt_v2_5cta() && T <= 8;
    if (ling_gate_up_t1_ok(T, H))
        ling_launch_gate_up_t1(ga, E, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else if (ling_gate_up_v2_ok(H, I))
        ling_launch_gate_up_v2(ga, E, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st, low8);
    else if (T >= 2 && ling_fmoe_opt_gu_fused())
        ling_launch_gate_up_fused(ga, E * (I / 128), post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else
        ling_launch_gate_up(ga, jobs_a, smem_a, post_silu, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;

    DownArgs da{(const half*)w.xd, w.route, emax, dT, dSv, ktab, (float*)w.partd, (float*)w.y, (int*)w.cntd,
                (int*)w.cntc, (__nv_bfloat16*)out, H, I, nex,
                fused_epi ? (const __nv_bfloat16*)hidden : nullptr,
                norm_w, fused_epi ? (__nv_bfloat16*)norm_out : nullptr, eps,
                (const half*)suh_p0, (half*)xh_p0,
                (const half*)suh_p1, (half*)xh_p1,
                (const half*)suh_p2, (half*)xh_p2,
                fused_epi ? (int*)w.cntc + (H >> 7) + 1 : nullptr};
    da.atomic_y = 0;
    if (ling_down_t1_ok(T, H, I)) {
        da.atomic_y = down_atomic ? 1 : 0;
        ling_launch_down_t1(da, E, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    } else if (ling_down_v2_ok(H, I)) {
        da.atomic_y = down_atomic ? 1 : 0;
        ling_launch_down_v2(da, E, ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st, low8);
    } else if (T >= 2 && ling_fmoe_opt_down_nosplit())
        ling_launch_down_nosplit(da, E * (H / 128), ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    else
        ling_launch_down(da, E * (H / 128) * (I / 128), ling_fmoe_opt_shuf(), ling_fmoe_opt_evict(), st);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (da.atomic_y) ling_launch_yacc_to_bf16((const float*)w.y, (__nv_bfloat16*)out, T * H, st);
    return GB_CHECK_LAUNCH();
}


// ===========================================================================
// Ling-owned prefill MoE fusions
// ===========================================================================
// ling_fmoe_prefill.cu — Ling-owned FrostMoE prefill (bailing_moe_v3 / Ling-3.1), bit-identical to fmoe.cu's
// gb_fmoep_forward + glue::add_rmsnorm with two fusions (scan+scatter, combine+add_rmsnorm). Split into its own
// translation unit (the combined TU tripped ptxas under -lineinfo). The helper block is a verbatim copy of
// ling_fmoe.cu's (same device functions, same math), so the kernels here see the exact same helper set.

namespace lingfmoe_prefill {

constexpr int GT = 8;             // tokens a group (mma n8)
constexpr int WARPS = 4;          // warps a block
constexpr float RS128 = 0.088388347648318440f;   // 1 / sqrt(128)
constexpr float MUL1_SCALE = 1774.0f / 262144.0f; // fp16 0x1EEE
constexpr float MUL1_BIAS = -10.3828125f;         // fp16 0xC931
constexpr uint32_t MUL1_MUL = 0x83DCD12Du;
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
}

// 16 contiguous elements a lane (8 lanes a 128-point block): the same Sylvester Hadamard butterfly as had128 in
// the same element-bit stage order (local stages 1, 2, 4, 8 then cross-lane xor 1, 2, 4 within the 8-lane group),
// so every output element gets bit-identical fp32 add/sub rounding; only the owner lane changes (lane l of the
// group holds elements 16 * (l & 7) .. +15 of the block, vs had128's 4 * (l & 31) .. +3).
__device__ __forceinline__ void had128x16(float (&v)[16], int lane) {
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & m) == 0) {
                const float x = v[i], y = v[i + m];
                v[i] = x + y;
                v[i + m] = x - y;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 8; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
}

__device__ __forceinline__ void ld_bf16x4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void ld_bf16x4_g(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void ld_f16x4(const half* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void st_f16x4(half* p, const float (&v)[4]) {
    uint2 u;
    u.x = h2u(v[0], v[1]);
    u.y = h2u(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float lpf_bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t lpf_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void lpf_unpack8(const uint4& u, float (&f)[8]) {
    f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t lpf_pack2(float a, float b) {
    return (uint32_t)lpf_f2bf(a) | ((uint32_t)lpf_f2bf(b) << 16);
}
__device__ __forceinline__ uint4 lpf_pack8(const float (&f)[8]) {
    uint4 u;
    u.x = lpf_pack2(f[0], f[1]); u.y = lpf_pack2(f[2], f[3]);
    u.z = lpf_pack2(f[4], f[5]); u.w = lpf_pack2(f[6], f[7]);
    return u;
}
__device__ __forceinline__ float lpf_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ void st_bf16x4(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }
template <int K2>
struct GeoK {
    static constexpr int NW = 4 * K2;                 // 32-bit words a tile
    static constexpr int NL = gbx::lane_words<K2>();  // words a lane's 8 windows span
};

template <int K2>
__device__ __forceinline__ void lane_origin(int lane, int& i0, int& off0) {
    constexpr int RING = 32 * GeoK<K2>::NW;
    const int s0 = (gbx::stream_end<K2>(8 * lane) - 16 + RING) % RING;
    i0 = s0 >> 5;
    off0 = s0 & 31;
}

template <int K2>
__device__ __forceinline__ void tile_load(const uint32_t* __restrict__ tile, int i0, uint32_t (&w)[GeoK<K2>::NL]) {
#pragma unroll
    for (int q = 0; q < GeoK<K2>::NL; ++q) {
        int idx = i0 + q;
        if (idx >= GeoK<K2>::NW) idx -= GeoK<K2>::NW;
        w[q] = __ldg(tile + idx);
    }
}
// Bits [SH, SH + 16) of a 32-bit word: one BFE.u32 (compile-time SH; the state loop is fully unrolled).
#if defined(__CUDA_ARCH__)
template <int SH>
__device__ __forceinline__ uint32_t bfe16c(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(r) : "r"(x), "n"(SH));
    return r;
}
#else
template <int SH>
__device__ __forceinline__ uint32_t bfe16c(uint32_t x) {
    return (x >> SH) & 0xffffu;
}
#endif

template <int K2, int J>
__device__ __forceinline__ uint32_t lane_state_at(uint32_t hi, uint32_t mid, uint32_t lo) {
    constexpr int D = gbx::stream_end<K2>(J) - gbx::stream_end<K2>(0);
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        static_assert(D <= 16, "K2 <= 4 windows lie inside hi");
        return bfe16c<16 - D>(hi);
    } else {
        return gbx::window16(hi, mid, lo, D);
    }
}

template <int K2, int J>
__device__ __forceinline__ void lane_states8_rec(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t (&s)[8]) {
    if constexpr (J < 8) {
        s[J] = lane_state_at<K2, J>(hi, mid, lo);
        lane_states8_rec<K2, J + 1>(hi, mid, lo, s);
    }
}

// Hoist hi/mid/lo ONCE per tile; K2 = 2, 3, 4 extract all 8 windows from hi with a single BFE each.
template <int K2>
__device__ __forceinline__ void lane_states8(const uint32_t* w, int off0, uint32_t (&s)[8]) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        lane_states8_rec<K2, 0>(hi, 0u, 0u, s);
    } else {
        const uint32_t c = NL > 2 ? w[2] : 0u;
        const uint32_t mid = __funnelshift_l(c, w[1], off0);
        const uint32_t lo = c << off0;
        lane_states8_rec<K2, 0>(hi, mid, lo, s);
    }
}
__device__ __forceinline__ float route_logit(const void* logits, int f32, size_t i) {
    return f32 ? __ldg(static_cast<const float*>(logits) + i)
               : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(logits) + i));
}
// The Ling-3.1 MoE router GEMV helpers: a VERBATIM copy of ling_kda_proj_fused.cu's ling_fma8_bf16 and
__device__ __forceinline__ void g2(float a, float b, float& m1, float& m2) {
    if (a >= b) {
        m1 = a;
        m2 = b;
    } else {
        m1 = b;
        m2 = a;
    }
}

__device__ __forceinline__ void g4(float a0, float a1, float a2, float a3, float& m1, float& m2) {
    float h1, l1, h2, l2;
    g2(a0, a1, h1, l1);
    g2(a2, a3, h2, l2);
    if (h1 >= h2) {
        m1 = h1;
        m2 = fmaxf(l1, h2);
    } else {
        m1 = h2;
        m2 = fmaxf(l2, h1);
    }
}
__device__ __forceinline__ void g_butterfly(float& v1, float& v2) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        g4(v1, v2, o1, o2, v1, v2);
    }
}

// The group (0..7) of expert e under the 64-expert groups of the group-limited router.
__device__ __forceinline__ int group_of(int e) { return e >> 6; }

// ---------------------------------------------------------------------------------------------------------------
// Prefill path (many tokens a call): a verbatim copy of fmoe.cu's prefill kernels (route, rotate, gate/up, down,
// combine) renamed ling_p_*, with two clean fusions:
//   * ling_p_scan_and_scatter_kernel merges p_scan_kernel and p_scatter_kernel into one launch (the scatter body
//     runs inside the scan's single 1024-thread CTA after a barrier; every sorted slot's values depend only on
//     s_tok[p]/s_exp[p], never on which slot p it was assigned, so the downstream kernels' outputs are
//     bit-identical);
//   * ling_p_combine_add_rmsnorm_kernel merges p_combine_kernel with glue's rmsnorm_k<true> (the post-MoE residual
//     add + next input norm) into one 256-thread CTA per token, staging the rounded bf16 combine codes in shared
//     memory so the normalization pass reads them once instead of re-reading global L2. With REXL3_LING_FMOE_COMB_MLP
//     (default ON; =0 rollback) each 8-column chunk issues its scattered y[pos_k] loads 4 at a time (p_comb_y8_mlp)
//     before converting/accumulating in the exact ascending k order: bit-identical fp32 sum, 4 DRAM bursts in flight.
// Bits: every expression below is the source kernel's verbatim (same operands, same order, same roundings).
// ---------------------------------------------------------------------------------------------------------------
constexpr int PT = 80;           // tokens a tile (REG: 128 STACK: 0)
// Expert-persistent prefill work items group up to this many consecutive PT-token tiles of the same expert into
// one CTA (REXL3_LING_FMOE_EPERSIST, default OFF; =1 opt-in). The FP8 gate/up and down
// kernels loop `for (sub = 0; sub < t_n; sub += PT)`, so a hot expert's weight slice stays L2-resident across
// 2..4 tiles instead of re-reading DRAM for each tile. Workspace cost: 0 bytes (t_exp/t_p0/t_n only shrink).
constexpr int MAX_TILES_PER_CTA = 4;
constexpr int PNJ = PT / 8;      // the n tiles a tile fills (acc[2][PNJ][4] and the zero-init loop MUST match this)
constexpr int PW = 8;            // warps a prefill block
constexpr int PXS = 128 + 8;     // gate/up staging row (halves): one 128-wide k block, +8 for conflict-free B reads
constexpr int POS = 128 + 4;     // gate/up output row (floats)
constexpr int PKC = 64;          // k a staged chunk (4 k tiles)
constexpr int PKS = PKC + 8;     // staged row stride (halves): conflict-free B reads; gate/up 46,080 B, 2 blocks 90 KiB

__device__ __forceinline__ uint32_t p_fma_h2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// a 16-bit window -> 0x6400 + bytesum(window * MUL1_MUL): the bits of half(1024 + bytesum)
__device__ __forceinline__ uint32_t p_bytesum_bits(uint32_t window16) {
    return __dp4a(window16 * MUL1_MUL, 0x01010101u, 0x6400u);
}

__device__ __forceinline__ uint32_t p_pair(uint32_t d0, uint32_t d1) {
    return p_fma_h2(__byte_perm(d0, d1, 0x5410), 0x1EEE1EEEu, 0xC931C931u);
}

template <int K2>
__device__ __forceinline__ void tile_decode_h(const uint32_t* w, int off0, uint32_t (&a)[4]) {
    uint32_t s[8], d[8];
    lane_states8<K2>(w, off0, s);
#pragma unroll
    for (int j = 0; j < 8; ++j) d[j] = p_bytesum_bits(s[j]);
    a[0] = p_pair(d[0], d[1]);
    a[1] = p_pair(d[4], d[5]);
    a[2] = p_pair(d[2], d[3]);
    a[3] = p_pair(d[6], d[7]);
}

// the first k tile of a tile row pair (both weight tiles of the warp)
template <int K2>
__device__ __forceinline__ void p_prime(const uint32_t* __restrict__ t0, int lane, uint32_t (&cur)[2][3]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    uint32_t w[NL];
    tile_load<K2>(t0, i0, w);
#pragma unroll
    for (int q = 0; q < NL; ++q) cur[0][q] = w[q];
    tile_load<K2>(t0 + NW, i0, w);
#pragma unroll
    for (int q = 0; q < NL; ++q) cur[1][q] = w[q];
}

__device__ __forceinline__ void p_ldsm_x4(uint32_t (&r)[4], uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr)
                 : "memory");
}
// IOPT variant (REXL3_LING_FMOE_PF_INNER_OPT): the same ldmatrix.x4 without the compiler "memory" clobber so ptxas
// can schedule the B-fragment loads against the __ldg trellis prefetch and the e4m3 MMA chain inside the k32 loop.
// The __syncthreads() / cp.async wait that precedes the loop already orders the shared-memory reads; volatile keeps
// the instruction itself in the loop body.
__device__ __forceinline__ void p_ldsm_x4_iopt(uint32_t (&r)[4], uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}

template <int K2, int NJ>
__device__ __forceinline__ void p_mm2(const uint32_t* __restrict__ t0, size_t stride_k, int nkt, bool more, uint32_t xs_lane,
                                      int lane, uint32_t (&cur)[2][3], float (&acc)[2][10][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        uint32_t nxt[2][NL];
        if (kt + 1 < nkt || more) {
            const uint32_t* row = t0 + (size_t)(kt + 1) * stride_k;
            tile_load<K2>(row, i0, nxt[0]);
            tile_load<K2>(row + NW, i0, nxt[1]);
        } else {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int q = 0; q < NL; ++q) nxt[m][q] = cur[m][q];
        }
        uint32_t a0[4], a1[4];
        tile_decode_h<K2>(cur[0], off0, a0);
        tile_decode_h<K2>(cur[1], off0, a1);
        const uint32_t base = xs_lane + (uint32_t)kt * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS * 2u));
            mma16816(acc[0][2 * jp], a0, r[0], r[1]);
            mma16816(acc[1][2 * jp], a1, r[0], r[1]);
            mma16816(acc[0][2 * jp + 1], a0, r[2], r[3]);
            mma16816(acc[1][2 * jp + 1], a1, r[2], r[3]);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int q = 0; q < NL; ++q) cur[m][q] = nxt[m][q];
    }
}

template <int NJ>
__device__ __forceinline__ bool p_mm_bits2(int k2, const uint32_t* t0, size_t stride_k, int nkt, bool more, uint32_t xs_lane,
                                           int lane, uint32_t (&cur)[2][3], float (&acc)[2][10][4]) {
    switch (k2) {
        case 2: p_mm2<2, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 3: p_mm2<3, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 4: p_mm2<4, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 5: p_mm2<5, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 6: p_mm2<6, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 7: p_mm2<7, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 8: p_mm2<8, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 10: p_mm2<10, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 12: p_mm2<12, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 14: p_mm2<14, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 16: p_mm2<16, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        default: return false;
    }
}

__device__ __forceinline__ bool p_prime_bits(int k2, const uint32_t* t0, int lane, uint32_t (&cur)[2][3]) {
    switch (k2) {
        case 2: p_prime<2>(t0, lane, cur); return true;
        case 3: p_prime<3>(t0, lane, cur); return true;
        case 4: p_prime<4>(t0, lane, cur); return true;
        case 5: p_prime<5>(t0, lane, cur); return true;
        case 6: p_prime<6>(t0, lane, cur); return true;
        case 7: p_prime<7>(t0, lane, cur); return true;
        case 8: p_prime<8>(t0, lane, cur); return true;
        case 10: p_prime<10>(t0, lane, cur); return true;
        case 12: p_prime<12>(t0, lane, cur); return true;
        case 14: p_prime<14>(t0, lane, cur); return true;
        case 16: p_prime<16>(t0, lane, cur); return true;
        default: return false;
    }
}

__device__ __forceinline__ bool p_mm_run(int ntn, int k2, const uint32_t* t0, size_t stride_k, int nkt, bool more,
                                         uint32_t xs_lane, int lane, uint32_t (&cur)[2][3], float (&acc)[2][10][4]) {
    if (ntn <= 2) return p_mm_bits2<2>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    if (ntn <= 4) return p_mm_bits2<4>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    if (ntn <= 8) return p_mm_bits2<8>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    return p_mm_bits2<10>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
}

// ==================================================================================================================
// Prefill FP8 (e4m3) path (REXL3_LING_FMOE_PREFILL_FP8, default on for __CUDA_ARCH_LIST__ >= 890; =0 runs the fp16
// path above unchanged). Two levers over the fp16 kernels:
//   * mma.sync.m16n8k32 e4m3 x e4m3 -> f32 (2x the fp16 tensor-core peak); the EXL3 mul1 weight tile (fp16 codebook
//     values, all in [-5.10, -0.16]) is converted straight to e4m3 with a fixed 64x pre-scale (max |value| 326.5 <=
//     448, no saturation), folded back into the row activation scale in the epilogue, and re-arranged into the
//     m16n8k32 A-fragment lane layout with warp shuffles;
//     the activations are e4m3 in shared memory (ldmatrix.m8n8.x4.b16 on 16-byte e4m3 rows yields the m16n8k32 B
//     fragments directly, half the staged bytes of the fp16 path).
//   * rotated inputs xr and down inputs xd are e4m3 with one max-abs scale per row (half the DRAM traffic of fp16);
//     the down output y is bf16 (half the write traffic) and the combine epilogue reads bf16.
// The FP8 path is NOT bit-identical to the fp16 one (activation quantization + e4m3 weights): ~3-4% relative L2.
// ==================================================================================================================
constexpr int PKC8 = 64;         // k a staged FP8 chunk (2 k32 steps = 4 k16 tiles): 64 was measured faster than
                                 // 128 on GB10 (Wave 6: 8,107 -> 8,314 us at 128), and a 3-stage ring of 3 x 2 mats x
                                 // PT x PKS8 = 38,400 B gate/up / 19,200 B down stays below the epilogue
constexpr int PKS8 = PKC8 + 16;  // e4m3 staged row stride (bytes): 80 = 5 x 16 B, conflict-free ldmatrix rows
constexpr int PST8 = 3;          // cp.async ring stages for the PT = 80 FP8 prefill kernels (3 x 38,400 B gate/up)
// PT = 128 one-tile-a-warp prefill (REXL3_LING_FMOE_PT128, default OFF; =1 opts in; the PT = 80 kernels are the default): a
// 512-thread gate/up block (8 gate + 8 up warps) and a 256-thread down block (8 warps) each own ONE 16-column
// weight tile a warp, so acc[PNJ128][4] = 64 float regs (down from 80), one p_a32 dequant a k32 step, and 16 QMMAs
// per dequantized weight tile. 2-stage cp.async ring: 2 x 2 mats x 128 x 80 = 40,960 B gate/up (below the 42,240 B
// old epilogue, 4 x 32-token epilogue is 2 x 32 x 132 x 4 = 33,792 B) / 2 x 128 x 80 = 20,480 B down (epilogue
// 32 x 132 x 4 = 16,896 B -> 2 CTAs/SM, 16 warps/SM).
constexpr int PT128 = 128;       // tokens a PT128 tile
constexpr int PWT = 16;          // warps a PT128 gate/up block (warp 0..7 gate, 8..15 up)
constexpr int PW8 = 8;           // warps a PT128 down block (one 16-col tile each = 128 columns)
constexpr int PST128 = 2;        // cp.async ring stages for the PT128 kernels
constexpr int HT128 = 32;        // epilogue pass height (4 passes of 32 tokens cover PT128)
constexpr int DOS128 = 128 + 4;  // PT128 down output row (floats): 128 columns + 4 pad

// mma.sync.m16n8k32 e4m3 x e4m3 -> f32 accumulate (sm_89+; the FP8 launchers refuse older targets).
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Two fp16 values (half2 bits) -> two e4m3 bytes in the low half of the word (byte 0 = first value).
// On __CUDA_ARCH__ >= 890 (CUDA 13 header) __nv_cvt_halfraw2_to_fp8x2 is already ONE instruction:
// cvt.rn.satfinite.e4m3x2.f16x2 (no half2 -> float2 -> cvt.{e4m3x2}.f32 detour).
__device__ __forceinline__ uint32_t p_cvt_e4m3x2(uint32_t h2) {
    const __half2_raw hr = *reinterpret_cast<const __half2_raw*>(&h2);
    return (uint32_t)__nv_cvt_halfraw2_to_fp8x2(hr, __NV_SATFINITE, __NV_E4M3);
}

// The mul1 codebook pair (0x1EEE / 0xC931) scaled by 64: 64 * 1774 / 262144 = 0x36EE, 64 * -10.3828125 = 0xE131.
// The real mul1 codebook ([2*MUL1_SCALE*1024 + MUL1_BIAS .. 2*MUL1_SCALE*2047 + MUL1_BIAS] over all 65,536
// windows; signed dp4a) spans [-5.1016, -0.1642]; 64x puts it in [-326.5, -10.5], inside e4m3's normal range with
// no saturation (verified over all 65,536 windows: max |e4m3| = 320). The 1/64 is folded into the epilogue's
// activation scale (XINV = 1 / (448 * 64)).
__device__ __forceinline__ uint32_t p_pair8(uint32_t d0, uint32_t d1) {
    return p_cvt_e4m3x2(p_fma_h2(__byte_perm(d0, d1, 0x5410), 0x36EE36EEu, 0xE131E131u));
}

// REXL3_LING_FMOE_PF_FAST decode pair: the canonical gbx::decode2<CB_MUL1> (half2 in the real mul1 codebook range
// [-5.1016, -0.1642]) scaled by the exact x64 the epilogue's XINV folds out (0x5400 = fp16 64.0; fma with +0 is an
// exact power-of-two multiply for normal halfs), then the single cvt.rn.satfinite.e4m3x2.f16x2. Bit-identical to
// p_pair8 over all 65,536 16-bit trellis states (fp16 RN and e4m3 RN-satfinite rounding are invariant under an exact
// x64 scale, both ranges stay normal and saturation-free; verified with a host emulator: 0/65536 diffs).
template <int K2, int JA, int JB>
__device__ __forceinline__ uint32_t p_pair8_gbx(uint32_t hi, uint32_t mid, uint32_t lo) {
    const uint32_t h2 = gbx::decode2<gbx::CB_MUL1>(lane_state_at<K2, JA>(hi, mid, lo), lane_state_at<K2, JB>(hi, mid, lo));
    return p_cvt_e4m3x2(p_fma_h2(h2, 0x54005400u, 0u));
}

// One 16x16 EXL3 tile (lane's NL words, first-window bit offset) decoded into the lane's two 32-bit e4m3 packs for
// mma.m16n8k32: X = (col g, k 2t..2t+1) | (col g+8, k 2t..2t+1) << 16, Y = (col g, k 2t+8..2t+9) | (col g+8, ...) << 16.
// (Tile row = k, col = the 16 output columns; the native lane layout is the fp16 tile_decode_h one.)
// FAST (REXL3_LING_FMOE_PF_FAST): pair-at-a-time gbx::decode2<CB_MUL1> path (no s[8]/d[8] arrays, the BFE/window16
// is compile-time indexed like the decode tile_decode) with the direct f16x2 -> e4m3 conversion; the =0 path is the
// exact pre-PF_FAST code. Both emit the same X/Y bits.
template <int K2, bool FAST>
__device__ __forceinline__ void tile_decode_e4m3(const uint32_t (&w)[GeoK<K2>::NL], int off0, uint32_t& X, uint32_t& Y) {
    uint32_t p0, p1, q0, q1;
    if constexpr (FAST) {
        constexpr int NL = GeoK<K2>::NL;
        const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
        if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
            p0 = p_pair8_gbx<K2, 0, 1>(hi, 0u, 0u);   // col g,   k 2t, 2t+1
            p1 = p_pair8_gbx<K2, 2, 3>(hi, 0u, 0u);   // col g,   k 2t+8, 2t+9
            q0 = p_pair8_gbx<K2, 4, 5>(hi, 0u, 0u);   // col g+8, k 2t, 2t+1
            q1 = p_pair8_gbx<K2, 6, 7>(hi, 0u, 0u);   // col g+8, k 2t+8, 2t+9
        } else {
            const uint32_t c = NL > 2 ? w[2] : 0u;
            const uint32_t mid = __funnelshift_l(c, w[1], off0);
            const uint32_t lo = c << off0;
            p0 = p_pair8_gbx<K2, 0, 1>(hi, mid, lo);
            p1 = p_pair8_gbx<K2, 2, 3>(hi, mid, lo);
            q0 = p_pair8_gbx<K2, 4, 5>(hi, mid, lo);
            q1 = p_pair8_gbx<K2, 6, 7>(hi, mid, lo);
        }
    } else {
        uint32_t s[8], d[8];
        lane_states8<K2>(w, off0, s);
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = p_bytesum_bits(s[j]);
        p0 = p_pair8(d[0], d[1]);   // col g,   k 2t, 2t+1
        p1 = p_pair8(d[2], d[3]);   // col g,   k 2t+8, 2t+9
        q0 = p_pair8(d[4], d[5]);   // col g+8, k 2t, 2t+1
        q1 = p_pair8(d[6], d[7]);   // col g+8, k 2t+8, 2t+9
    }
    X = __byte_perm(p0, q0, 0x5410);  // low 16 of p0 | (low 16 of q0) << 16 (0x1054 with swapped args)
    Y = __byte_perm(p1, q1, 0x5410);
}

// The m16n8k32 A fragment of one tile for lane (g, t): source lanes 4g + 2*(t&1), 4g + 2*(t&1) + 1 supply the k pairs of
// the two 8-k halves of tile rows 0..7 / 8..15; t < 2 takes the k 0..7 halves (X), t >= 2 the k 8..15 halves (Y).
// Result: a0 = A[m = g][k = 4t..4t+3], a1 = A[m = g+8][k = 4t..4t+3] (16-byte row = 16 k, so each pair of 2-byte
// k pairs is one 4-byte A word).
__device__ __forceinline__ void p_a_frag_e4m3(uint32_t X, uint32_t Y, int g, int t, uint32_t& a0, uint32_t& a1) {
    const int s0 = g * 4 + 2 * (t & 1), s1 = s0 + 1;
    const uint32_t x0 = __shfl_sync(0xffffffffu, X, s0), x1 = __shfl_sync(0xffffffffu, X, s1);
    const uint32_t y0 = __shfl_sync(0xffffffffu, Y, s0), y1 = __shfl_sync(0xffffffffu, Y, s1);
    const uint32_t w0 = (t < 2) ? x0 : y0, w1 = (t < 2) ? x1 : y1;
    a0 = __byte_perm(w0, w1, 0x5410);
    a1 = __byte_perm(w0, w1, 0x7632);
}

// Two tiles (k 0..15 and k 16..31) -> the full 16x32 m16n8k32 A fragment: a[0], a[1] = cols g / g+8 of k 0..15,
// a[2], a[3] = cols g / g+8 of k 16..31.
template <int K2, bool FAST>
__device__ __forceinline__ void p_a32(const uint32_t (&wlo)[GeoK<K2>::NL], const uint32_t (&whi)[GeoK<K2>::NL],
                                      int off0, int g, int t, uint32_t (&a)[4]) {
    uint32_t X0, Y0, X1, Y1;
    tile_decode_e4m3<K2, FAST>(wlo, off0, X0, Y0);
    tile_decode_e4m3<K2, FAST>(whi, off0, X1, Y1);
    p_a_frag_e4m3(X0, Y0, g, t, a[0], a[1]);
    p_a_frag_e4m3(X1, Y1, g, t, a[2], a[3]);
}

// Coalesced row loader (K2 = 2, 3, 4 only: 2 * NW <= 32 words for the warp's two adjacent 16-column tiles): lane l
// holds raw word l of the pair, and each lane's NL words of tile m are pulled out with __shfl_sync.
template <int K2>
__device__ __forceinline__ void p_raw_words(uint32_t raw, int i0, int m, uint32_t (&w)[GeoK<K2>::NL]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
#pragma unroll
    for (int q = 0; q < NL; ++q) {
        int idx = i0 + q;
        if (idx >= NW) idx -= NW;
        w[q] = __shfl_sync(0xffffffffu, raw, m * NW + idx);
    }
}
__device__ __forceinline__ bool p_prefetch_pair_shuf(int k2, const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                                     uint32_t (&cur)[2]) {
    switch (k2) {
        case 2: { constexpr int NW = GeoK<2>::NW; cur[0] = lane < 2 * NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < 2 * NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        case 3: { constexpr int NW = GeoK<3>::NW; cur[0] = lane < 2 * NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < 2 * NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        case 4: { constexpr int NW = GeoK<4>::NW; cur[0] = lane < 2 * NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < 2 * NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        default: return false;
    }
}

// FP8 k runner, coalesced path (K2 = 2, 3, 4): 32-k steps (2 EXL3 tiles each). cur[0], cur[1] are the raw words of
// the current 32-k step's two k rows; every lane holds one word of each row pair.
// IOPT (REXL3_LING_FMOE_PF_INNER_OPT): carry the prefetch row pointer (`prow += 2 * stride_k` instead of a 64-bit
// multiply of 2 * (k32 + 1) * stride_k each step), drop the lane predicate when the pair spans all 32 lanes (K2 = 4),
// and use the clobber-free ldmatrix so ptxas can overlap the B-fragment loads with the trellis prefetch and MMA.
template <int K2, int NJ, bool FAST, bool IOPT = false>
__device__ __forceinline__ void p_mm2_fp8_shuf(const uint32_t* __restrict__ t0, size_t stride_k, int n32, bool more,
                                               uint32_t xs_lane, int lane, uint32_t (&cur)[2],
                                               float (&acc)[2][10][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
    const uint32_t* prow = t0 + 2 * stride_k;  // IOPT: row pair of k32 = 1, advanced by 2 rows a step
#pragma unroll 1
    for (int k32 = 0; k32 < n32; ++k32) {
        uint32_t nxt[2];
        if (k32 + 1 < n32 || more) {
            if constexpr (IOPT) {
                if constexpr (2 * NW == 32) {
                    nxt[0] = __ldg(prow + lane);
                    nxt[1] = __ldg(prow + stride_k + lane);
                } else {
                    nxt[0] = lane < 2 * NW ? __ldg(prow + lane) : 0u;
                    nxt[1] = lane < 2 * NW ? __ldg(prow + stride_k + lane) : 0u;
                }
            } else {
                const uint32_t* p = t0 + (size_t)(2 * (k32 + 1)) * stride_k;
                nxt[0] = lane < 2 * NW ? __ldg(p + lane) : 0u;
                nxt[1] = lane < 2 * NW ? __ldg(p + stride_k + lane) : 0u;
            }
        } else {
            nxt[0] = cur[0];
            nxt[1] = cur[1];
        }
        uint32_t a0[4], a1[4];
        {
            uint32_t w0[NL], w1[NL], v0[NL], v1[NL];
            p_raw_words<K2>(cur[0], i0, 0, w0);
            p_raw_words<K2>(cur[0], i0, 1, w1);
            p_raw_words<K2>(cur[1], i0, 0, v0);
            p_raw_words<K2>(cur[1], i0, 1, v1);
            p_a32<K2, FAST>(w0, v0, off0, g, t, a0);
            p_a32<K2, FAST>(w1, v1, off0, g, t, a1);
        }
        const uint32_t base = xs_lane + (uint32_t)k32 * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            if constexpr (IOPT) p_ldsm_x4_iopt(r, base + (uint32_t)jp * (16u * PKS8));
            else                p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS8));
            mma_e4m3(acc[0][2 * jp], a0, r[0], r[1]);
            mma_e4m3(acc[1][2 * jp], a1, r[0], r[1]);
            mma_e4m3(acc[0][2 * jp + 1], a0, r[2], r[3]);
            mma_e4m3(acc[1][2 * jp + 1], a1, r[2], r[3]);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
        if constexpr (IOPT) prow += 2 * stride_k;
    }
}

// FP8 k runner, per-tile path (every other K2, and the rare K2 >= 5): no prefetch state, one 32-k step at a time.
template <int K2, int NJ, bool FAST, bool IOPT = false>
__device__ __forceinline__ void p_mm2_fp8_slow(const uint32_t* __restrict__ t0, size_t stride_k, int n32,
                                               uint32_t xs_lane, int lane, float (&acc)[2][10][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
    const uint32_t* r0 = t0;  // IOPT: running row-pair pointer, advanced by 2 rows a step
#pragma unroll 1
    for (int k32 = 0; k32 < n32; ++k32) {
        const uint32_t* r1 = r0 + stride_k;
        uint32_t a0[4], a1[4];
        {
            uint32_t w0[NL], w1[NL];
            tile_load<K2>(r0, i0, w0);
            tile_load<K2>(r1, i0, w1);
            p_a32<K2, FAST>(w0, w1, off0, g, t, a0);
        }
        {
            uint32_t w0[NL], w1[NL];
            tile_load<K2>(r0 + NW, i0, w0);
            tile_load<K2>(r1 + NW, i0, w1);
            p_a32<K2, FAST>(w0, w1, off0, g, t, a1);
        }
        const uint32_t base = xs_lane + (uint32_t)k32 * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            if constexpr (IOPT) p_ldsm_x4_iopt(r, base + (uint32_t)jp * (16u * PKS8));
            else                p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS8));
            mma_e4m3(acc[0][2 * jp], a0, r[0], r[1]);
            mma_e4m3(acc[1][2 * jp], a1, r[0], r[1]);
            mma_e4m3(acc[0][2 * jp + 1], a0, r[2], r[3]);
            mma_e4m3(acc[1][2 * jp + 1], a1, r[2], r[3]);
        }
        if constexpr (IOPT) r0 += 2 * stride_k;
        else r0 = t0 + (size_t)(2 * (k32 + 1)) * stride_k;
    }
}

template <int NJ, bool FAST, bool IOPT = false>
__device__ __forceinline__ bool p_mm_bits2_fp8(int k2, const uint32_t* t0, size_t stride_k, int n32, uint32_t xs_lane,
                                               int lane, float (&acc)[2][10][4]) {
    switch (k2) {
        case 2: p_mm2_fp8_slow<2, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 3: p_mm2_fp8_slow<3, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 4: p_mm2_fp8_slow<4, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 5: p_mm2_fp8_slow<5, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 6: p_mm2_fp8_slow<6, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 7: p_mm2_fp8_slow<7, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 8: p_mm2_fp8_slow<8, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 10: p_mm2_fp8_slow<10, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 12: p_mm2_fp8_slow<12, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 14: p_mm2_fp8_slow<14, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 16: p_mm2_fp8_slow<16, NJ, FAST, IOPT>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        default: return false;
    }
}

template <int NJ, bool FAST, bool IOPT = false>
__device__ __forceinline__ bool p_mm_bits2_fp8_shuf(int k2, const uint32_t* t0, size_t stride_k, int n32, bool more,
                                                    uint32_t xs_lane, int lane, uint32_t (&cur)[2],
                                                    float (&acc)[2][10][4]) {
    switch (k2) {
        case 2: p_mm2_fp8_shuf<2, NJ, FAST, IOPT>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        case 3: p_mm2_fp8_shuf<3, NJ, FAST, IOPT>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        case 4: p_mm2_fp8_shuf<4, NJ, FAST, IOPT>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        default: return false;
    }
}

template <int NJ, bool FAST>
__device__ __forceinline__ bool p_mm_run_fp8(int ntn, int k2, const uint32_t* t0, size_t stride_k, int n32, bool more,
                                             uint32_t xs_lane, int lane, uint32_t (&cur)[2], float (&acc)[2][10][4],
                                             bool shuf, bool iopt = false) {
    if (shuf) {
        if (iopt) {
            if (ntn <= 2) return p_mm_bits2_fp8_shuf<2, FAST, true>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
            if (ntn <= 4) return p_mm_bits2_fp8_shuf<4, FAST, true>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
            if (ntn <= 8) return p_mm_bits2_fp8_shuf<8, FAST, true>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
            return p_mm_bits2_fp8_shuf<10, FAST, true>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        }
        if (ntn <= 2) return p_mm_bits2_fp8_shuf<2, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        if (ntn <= 4) return p_mm_bits2_fp8_shuf<4, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        if (ntn <= 8) return p_mm_bits2_fp8_shuf<8, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        return p_mm_bits2_fp8_shuf<10, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
    }
    if (iopt) {
        if (ntn <= 2) return p_mm_bits2_fp8<2, FAST, true>(k2, t0, stride_k, n32, xs_lane, lane, acc);
        if (ntn <= 4) return p_mm_bits2_fp8<4, FAST, true>(k2, t0, stride_k, n32, xs_lane, lane, acc);
        if (ntn <= 8) return p_mm_bits2_fp8<8, FAST, true>(k2, t0, stride_k, n32, xs_lane, lane, acc);
        return p_mm_bits2_fp8<10, FAST, true>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    }
    if (ntn <= 2) return p_mm_bits2_fp8<2, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    if (ntn <= 4) return p_mm_bits2_fp8<4, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    if (ntn <= 8) return p_mm_bits2_fp8<8, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    return p_mm_bits2_fp8<10, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
}

// ---- PT = 128 one-tile-a-warp FP8 k runners (acc[16][4]: NJ in {2, 4, 8, 12, 16}) ----------------------------
// Coalesced prefetch for ONE 16-column tile (NW = 4 * K2 <= 16 words a k row): lane < NW holds raw word lane of
// the current k row, so the warp-wide load is one 32..64 B segment a row (half the words of the 2-tile pair).
__device__ __forceinline__ bool p_prefetch1_shuf(int k2, const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                                 uint32_t (&cur)[2]) {
    switch (k2) {
        case 2: { constexpr int NW = GeoK<2>::NW; cur[0] = lane < NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        case 3: { constexpr int NW = GeoK<3>::NW; cur[0] = lane < NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        case 4: { constexpr int NW = GeoK<4>::NW; cur[0] = lane < NW ? __ldg(t0 + lane) : 0u;
                  cur[1] = lane < NW ? __ldg(t0 + stride_k + lane) : 0u; return true; }
        default: return false;
    }
}

// Single-tile coalesced k runner: 32-k steps (2 EXL3 k tiles each), one p_a32 a step, 2 * NJ QMMAs (16 at NJ = 16).
template <int K2, int NJ, bool FAST>
__device__ __forceinline__ void p_mm1_fp8_shuf(const uint32_t* __restrict__ t0, size_t stride_k, int n32, bool more,
                                               uint32_t xs_lane, int lane, uint32_t (&cur)[2],
                                               float (&acc)[16][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int k32 = 0; k32 < n32; ++k32) {
        uint32_t nxt[2];
        if (k32 + 1 < n32 || more) {
            const uint32_t* prow = t0 + (size_t)(2 * (k32 + 1)) * stride_k;
            nxt[0] = lane < NW ? __ldg(prow + lane) : 0u;
            nxt[1] = lane < NW ? __ldg(prow + stride_k + lane) : 0u;
        } else {
            nxt[0] = cur[0];
            nxt[1] = cur[1];
        }
        uint32_t w0[NL], v0[NL], a0[4];
        p_raw_words<K2>(cur[0], i0, 0, w0);
        p_raw_words<K2>(cur[1], i0, 0, v0);
        p_a32<K2, FAST>(w0, v0, off0, g, t, a0);
        const uint32_t base = xs_lane + (uint32_t)k32 * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS8));
            mma_e4m3(acc[2 * jp], a0, r[0], r[1]);
            mma_e4m3(acc[2 * jp + 1], a0, r[2], r[3]);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
}

// Single-tile per-tile loader (K2 outside {2, 3, 4}): one 32-k step at a time, same 2 * NJ QMMAs.
template <int K2, int NJ, bool FAST>
__device__ __forceinline__ void p_mm1_fp8_slow(const uint32_t* __restrict__ t0, size_t stride_k, int n32,
                                               uint32_t xs_lane, int lane, float (&acc)[16][4]) {
    constexpr int NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int k32 = 0; k32 < n32; ++k32) {
        const uint32_t* r0 = t0 + (size_t)(2 * k32) * stride_k;
        const uint32_t* r1 = r0 + stride_k;
        uint32_t w0[NL], w1[NL], a0[4];
        tile_load<K2>(r0, i0, w0);
        tile_load<K2>(r1, i0, w1);
        p_a32<K2, FAST>(w0, w1, off0, g, t, a0);
        const uint32_t base = xs_lane + (uint32_t)k32 * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS8));
            mma_e4m3(acc[2 * jp], a0, r[0], r[1]);
            mma_e4m3(acc[2 * jp + 1], a0, r[2], r[3]);
        }
    }
}

template <int NJ, bool FAST>
__device__ __forceinline__ bool p_mm1_bits_fp8_shuf(int k2, const uint32_t* t0, size_t stride_k, int n32, bool more,
                                                    uint32_t xs_lane, int lane, uint32_t (&cur)[2],
                                                    float (&acc)[16][4]) {
    switch (k2) {
        case 2: p_mm1_fp8_shuf<2, NJ, FAST>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        case 3: p_mm1_fp8_shuf<3, NJ, FAST>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        case 4: p_mm1_fp8_shuf<4, NJ, FAST>(t0, stride_k, n32, more, xs_lane, lane, cur, acc); return true;
        default: return false;
    }
}

template <int NJ, bool FAST>
__device__ __forceinline__ bool p_mm1_bits_fp8(int k2, const uint32_t* t0, size_t stride_k, int n32,
                                               uint32_t xs_lane, int lane, float (&acc)[16][4]) {
    switch (k2) {
        case 2: p_mm1_fp8_slow<2, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 3: p_mm1_fp8_slow<3, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 4: p_mm1_fp8_slow<4, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 5: p_mm1_fp8_slow<5, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 6: p_mm1_fp8_slow<6, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 7: p_mm1_fp8_slow<7, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 8: p_mm1_fp8_slow<8, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 10: p_mm1_fp8_slow<10, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 12: p_mm1_fp8_slow<12, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 14: p_mm1_fp8_slow<14, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        case 16: p_mm1_fp8_slow<16, NJ, FAST>(t0, stride_k, n32, xs_lane, lane, acc); return true;
        default: return false;
    }
}

// NJ in {2, 4, 8, 12, 16} from ntn = ceil(n / 8) (n <= PT128): short experts execute no dead QMMAs.
template <bool FAST>
__device__ __forceinline__ bool p_mm_run1_fp8(int ntn, int k2, const uint32_t* t0, size_t stride_k, int n32, bool more,
                                              uint32_t xs_lane, int lane, uint32_t (&cur)[2], float (&acc)[16][4],
                                              bool shuf) {
    if (shuf) {
        if (ntn <= 2) return p_mm1_bits_fp8_shuf<2, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        if (ntn <= 4) return p_mm1_bits_fp8_shuf<4, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        if (ntn <= 8) return p_mm1_bits_fp8_shuf<8, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        if (ntn <= 12) return p_mm1_bits_fp8_shuf<12, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
        return p_mm1_bits_fp8_shuf<16, FAST>(k2, t0, stride_k, n32, more, xs_lane, lane, cur, acc);
    }
    if (ntn <= 2) return p_mm1_bits_fp8<2, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    if (ntn <= 4) return p_mm1_bits_fp8<4, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    if (ntn <= 8) return p_mm1_bits_fp8<8, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    if (ntn <= 12) return p_mm1_bits_fp8<12, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
    return p_mm1_bits_fp8<16, FAST>(k2, t0, stride_k, n32, xs_lane, lane, acc);
}

// ---- fp16-path coalesced loader (K2 = 2, 3, 4): same pair-prefetch as the FP8 path, decoded with tile_decode_h ----
__device__ __forceinline__ bool p_prime_shuf(int k2, const uint32_t* __restrict__ t0, int lane, uint32_t (&cur)[1]) {
    switch (k2) {
        case 2: cur[0] = lane < 2 * GeoK<2>::NW ? __ldg(t0 + lane) : 0u; return true;
        case 3: cur[0] = lane < 2 * GeoK<3>::NW ? __ldg(t0 + lane) : 0u; return true;
        case 4: cur[0] = lane < 2 * GeoK<4>::NW ? __ldg(t0 + lane) : 0u; return true;
        default: return false;
    }
}
template <int K2, int NJ>
__device__ __forceinline__ void p_mm2_shuf(const uint32_t* __restrict__ t0, size_t stride_k, int nkt, bool more,
                                           uint32_t xs_lane, int lane, uint32_t (&cur)[1], float (&acc)[2][10][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        uint32_t nxt;
        if (kt + 1 < nkt || more) {
            const uint32_t* row = t0 + (size_t)(kt + 1) * stride_k;
            nxt = lane < 2 * NW ? __ldg(row + lane) : 0u;
        } else {
            nxt = cur[0];
        }
        uint32_t w0[NL], w1[NL], a0[4], a1[4];
        p_raw_words<K2>(cur[0], i0, 0, w0);
        p_raw_words<K2>(cur[0], i0, 1, w1);
        tile_decode_h<K2>(w0, off0, a0);
        tile_decode_h<K2>(w1, off0, a1);
        const uint32_t base = xs_lane + (uint32_t)kt * 32u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            p_ldsm_x4(r, base + (uint32_t)jp * (16u * PKS * 2u));
            mma16816(acc[0][2 * jp], a0, r[0], r[1]);
            mma16816(acc[1][2 * jp], a1, r[0], r[1]);
            mma16816(acc[0][2 * jp + 1], a0, r[2], r[3]);
            mma16816(acc[1][2 * jp + 1], a1, r[2], r[3]);
        }
        cur[0] = nxt;
    }
}
template <int NJ>
__device__ __forceinline__ bool p_mm_bits2_shuf(int k2, const uint32_t* t0, size_t stride_k, int nkt, bool more,
                                                uint32_t xs_lane, int lane, uint32_t (&cur)[1], float (&acc)[2][10][4]) {
    switch (k2) {
        case 2: p_mm2_shuf<2, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 3: p_mm2_shuf<3, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        case 4: p_mm2_shuf<4, NJ>(t0, stride_k, nkt, more, xs_lane, lane, cur, acc); return true;
        default: return false;
    }
}
template <int NJ>
__device__ __forceinline__ bool p_mm_run_shuf(int ntn, int k2, const uint32_t* t0, size_t stride_k, int nkt, bool more,
                                              uint32_t xs_lane, int lane, uint32_t (&cur)[1], float (&acc)[2][10][4]) {
    if (ntn <= 2) return p_mm_bits2_shuf<2>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    if (ntn <= 4) return p_mm_bits2_shuf<4>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    if (ntn <= 8) return p_mm_bits2_shuf<8>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
    return p_mm_bits2_shuf<10>(k2, t0, stride_k, nkt, more, xs_lane, lane, cur, acc);
}

// 16-byte async copy to shared memory, or zeros without reading when `read` is false
__device__ __forceinline__ void p_cp16(void* dst, const void* src, bool read) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(read ? 16 : 0));
}
// 8-byte async copy (used for the NVFP4 per-row UE4M3 activation block scales); zero-fills when `read` is false
__device__ __forceinline__ void p_cp8(void* dst, const void* src, bool read) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(read ? 8 : 0));
}
__device__ __forceinline__ void p_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void p_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
// Wait until at most one async-copy group is still in flight (the 3-stage ring: stage c has landed while stage
// c + 1 is still streaming).
__device__ __forceinline__ void p_wait_one() { asm volatile("cp.async.wait_group 1;\n" ::); }

struct PGateUp {
    const half* xr;  // [sorted slot][2][H] rotated inputs
    const int *hdr, *t_exp, *t_p0, *t_n;
    const uint64_t *gT, *gSv, *uT, *uSv, *dSu;
    const int* ktab;
    half* xd;  // [sorted slot][I], rotated for down
    int H, I;
    int ne;           // routed expert count (the shared expert is entry ne)
    float routed_limit, shared_limit;  // SwiGLU clamps (<= 0: no clamp)
    const __nv_fp8_storage_t* xr8;  // FP8 path: [sorted slot][2][H] e4m3 rotated inputs
    const float* xr_scale;          // FP8 path: [sorted slot][2] max-abs per rotated row
};

// Block = (tile, 128-column block). Warps 0-3: gate, 4-7: up, 32 columns each. The tile's pre-rotated rows are staged in
// 64-wide k chunks, double buffered with async copies, while every warp runs its columns over the previous chunk.
// SHUF: the coalesced warp-shuffle row loader for K2 = 2, 3, 4 (95.7% of Ling-3.3-Flash's routed experts).
template <bool POST_SILU, bool SHUF>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_gate_up_kernel(PGateUp a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0 = a.t_p0[tile], n = a.t_n[tile];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mat = warp >> 2, wq = warp & 3;
    half* xs = reinterpret_cast<half*>(p_smem);  // [2 buffers][2 mats][PT][PKS]
    constexpr int BUF = 2 * PT * PKS;
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.I >> 4) * nwb;
    const int nt0 = cb * 8 + wq * 2;
    const int ntn = (n + 7) >> 3;
    const int NC = a.H / PKC;
    const int q8 = (threadIdx.x & 7) * 8;
    auto stage = [&](int c, int buf) {
        for (int r = threadIdx.x >> 3; r < 2 * PT; r += (PW * 32) / (PKC / 8)) {
            const int um = (r >= PT);
            const int tk = um ? (r - PT) : r;
            const bool in = tk < n;
            const half* src = a.xr + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * a.H + c * PKC + q8;
            p_cp16(xs + (size_t)buf * BUF + (size_t)r * PKS + q8, src, in);
        }
        p_commit();
    };
    float acc[2][PNJ][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < PNJ; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;

    stage(0, 0);
    uint32_t cur[2][3];
    uint32_t cur1[1];
    const bool sh_ok = SHUF && p_prime_shuf(bits, Tm + (size_t)nt0 * nwb, lane, cur1);
    if (!sh_ok) p_prime_bits(bits, Tm + (size_t)nt0 * nwb, lane, cur);
    // this lane's ldmatrix row: matrix i = lane / 8 of an x4 load is (n tile i >> 1, k half i & 1), row lane % 8 of it
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS * 2 + ((lane >> 3) & 1) * 16);
    for (int c = 0; c < NC; ++c) {
        p_wait_all();
        __syncthreads();  // chunk c landed for every thread; chunk c - 1's buffer is free
        if (c + 1 < NC) stage(c + 1, (c + 1) & 1);
        const uint32_t* t0 = Tm + (size_t)(c * (PKC / 16)) * stride_k + (size_t)nt0 * nwb;
        const uint32_t xsl = xs_lane0 + (uint32_t)(((c & 1) * BUF + mat * PT * PKS) * 2);
        if (sh_ok)
            p_mm_run_shuf<PNJ>(ntn, bits, t0, stride_k, PKC / 16, c + 1 < NC, xsl, lane, cur1, acc);
        else
            p_mm_run(ntn, bits, t0, stride_k, PKC / 16, c + 1 < NC, xsl, lane, cur, acc);
    }
    __syncthreads();

    // epilogue in two halves of PT / 2 = 40 tokens so the fp32 outputs fit in the staging area: [2][40][POS] (42,240 B)
    float* outs = reinterpret_cast<float*>(p_smem);
    constexpr int HT = PT / 2;
    constexpr int HNJ = HT / 8;
    const int g = lane >> 2, t = lane & 3;
    const int col = cb * 128 + 4 * lane;
    float sg[4], sv[4], sd[4];
    ld_f16x4(reinterpret_cast<const half*>(a.gSv[e]) + col, sg);
    ld_f16x4(reinterpret_cast<const half*>(a.uSv[e]) + col, sv);
    ld_f16x4(reinterpret_cast<const half*>(a.dSu[e]) + col, sd);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = wq * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + ((size_t)mat * HT + tk) * POS + c;
                    o[0] = acc[m][j][0];
                    o[POS] = acc[m][j][1];
                    o[8] = acc[m][j][2];
                    o[POS + 8] = acc[m][j][3];
                }
            }
        __syncthreads();
        const int nh = min(HT, n - hh * HT);
        for (int tk = warp; tk < nh; tk += PW) {
            float vg[4], vu[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vg[i] = outs[(size_t)tk * POS + 4 * lane + i];
                vu[i] = outs[((size_t)HT + tk) * POS + 4 * lane + i];
            }
            had128(vg, lane);
            had128(vu, lane);
            float act[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = vg[i] * RS128 * sg[i];
                float uv = vu[i] * RS128 * sv[i];
                if constexpr (!POST_SILU) {
                    if (limit > 0.0f) {
                        gv = fminf(gv, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                } else {
                    // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                    float sl = gv / (1.f + __expf(-gv));
                    if (limit > 0.0f) {
                        sl = fminf(sl, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = sl * uv * sd[i];
                }
            }
            had128(act, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) act[i] *= RS128;
            st_f16x4(a.xd + (size_t)(p0 + hh * HT + tk) * a.I + col, act);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PT = 128 one-tile-a-warp FP8 gate/up kernel (REXL3_LING_FMOE_PT128, default OFF; =1 opts in; PT = 80 is the default
// kernel above). grid = (I / 128, mt), block = 512 (16 warps): warps 0..7 gate, 8..15 up; each warp owns ONE
// 16-column tile, so acc[16][4] = 64 float registers (down from 80) keeps the register file under the 112 cap
// with STACK: 0, one p_a32 dequant feeds 2 * NJ QMMAs (16 at full tiles), and 128-token tiles avoid the ~35%
// of 512-expert tiles that PT = 80 split into two CTAs (double weight reads + double dequant). Staging is 2 x
// 2 mats x 128 x 80 = 40,960 B (PST128 = 2); the epilogue runs in 4 passes of HT128 = 32 tokens using
// [2 mats][32][POS] = 33,792 B inside the same buffer. Epilogue had128 spans the full 128-column block (as PT80).
// ---------------------------------------------------------------------------------------------------------------
template <bool POST_SILU, bool SHUF>
__global__ void __launch_bounds__(PWT * 32, 1) ling_p_gate_up_fp8_pt128_kernel(PGateUp a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mat = warp >> 3, wq = warp & 7;  // warps 0..7 gate, 8..15 up; one 16-col tile a warp
    __nv_fp8_storage_t* xs = reinterpret_cast<__nv_fp8_storage_t*>(p_smem);  // [PST128][2 mats][PT128][PKS8]
    constexpr int BUF = 2 * PT128 * PKS8;
    constexpr int PST = PST128;
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.I >> 4) * nwb;
    const int nt0 = cb * 8 + wq;
    constexpr int QP = PKC8 / 16;  // 16-byte chunks a staged row
    const int NC = a.H / PKC8;
    const int q16 = (threadIdx.x % QP) * 16;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS8 + ((lane >> 3) & 1) * 16);
    const int g = lane >> 2, t = lane & 3;
    const int col = cb * 128 + 4 * lane;
    constexpr float XINV = 1.0f / (448.0f * 64.0f);
    for (int sub = 0; sub < total_n; sub += PT128) {
        const int p0 = p0_base + sub;
        const int n = min(PT128, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            for (int r = threadIdx.x / QP; r < 2 * PT128; r += (PWT * 32) / QP) {
                const int um = (r >= PT128);
                const int tk = um ? (r - PT128) : r;
                const bool in = tk < n;
                const __nv_fp8_storage_t* src = a.xr8 + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * a.H + c * PKC8 + q16;
                p_cp16(xs + (size_t)buf * BUF + (size_t)r * PKS8 + q16, src, in);
            }
            p_commit();
        };
        float acc[16][4];
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
#pragma unroll
        for (int s = 0; s < PST - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        uint32_t cur[2] = {0u, 0u};
        const bool sh_ok = SHUF && p_prefetch1_shuf(bits, Tm + (size_t)nt0 * nwb, stride_k, lane, cur);
        int buf = 0;  // c % PST without a modulo in the hot loop
        for (int c = 0; c < NC; ++c) {
            if constexpr (PST == 2) p_wait_all();
            else p_wait_one();
            __syncthreads();  // chunk c landed for every thread; chunk c - 1's slot is free
            const int nk = c + PST - 1;
            if (nk < NC) stage(nk, nk % PST);
            else p_commit();
            const uint32_t* t0 = Tm + (size_t)(c * (PKC8 / 16)) * stride_k + (size_t)nt0 * nwb;
            p_mm_run1_fp8<false>(ntn, bits, t0, stride_k, PKC8 / 32, c + 1 < NC,
                          xs_lane0 + (uint32_t)(buf * BUF + mat * PT128 * PKS8), lane, cur, acc, sh_ok);
            buf = (buf + 1 == PST) ? 0 : buf + 1;
        }
        p_wait_all();
        __syncthreads();

        // epilogue in four passes of HT128 = 32 tokens: [2 mats][32][POS] (33,792 B <= 40,960 B staging)
        float* outs = reinterpret_cast<float*>(p_smem);
        constexpr int HT = HT128;
        constexpr int HNJ = HT / 8;
        float sg[4], sv[4], sd[4];
        ld_f16x4(reinterpret_cast<const half*>(a.gSv[e]) + col, sg);
        ld_f16x4(reinterpret_cast<const half*>(a.uSv[e]) + col, sv);
        ld_f16x4(reinterpret_cast<const half*>(a.dSu[e]) + col, sd);
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = wq * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + ((size_t)mat * HT + tk) * POS + c;
                    o[0] = acc[j][0];
                    o[POS] = acc[j][1];
                    o[8] = acc[j][2];
                    o[POS + 8] = acc[j][3];
                }
            }
            __syncthreads();
            const int nh = min(HT, n - hh * HT);
            for (int tk = warp; tk < nh; tk += PWT) {
                float vg[4], vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] = outs[(size_t)tk * POS + 4 * lane + i];
                    vu[i] = outs[((size_t)HT + tk) * POS + 4 * lane + i];
                }
                const size_t slot = (size_t)(p0 + hh * HT + tk);
                const float fsg = a.xr_scale[slot * 2 + 0] * XINV;
                const float fsu = a.xr_scale[slot * 2 + 1] * XINV;
                had128(vg, lane);
                had128(vu, lane);
                float act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float gv = vg[i] * RS128 * sg[i] * fsg;
                    float uv = vu[i] * RS128 * sv[i] * fsu;
                    if constexpr (!POST_SILU) {
                        if (limit > 0.0f) {
                            gv = fminf(gv, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                    } else {
                        // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                        float sl = gv / (1.f + __expf(-gv));
                        if (limit > 0.0f) {
                            sl = fminf(sl, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = sl * uv * sd[i];
                    }
                }
                had128(act, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) act[i] *= RS128;
                st_f16x4(a.xd + slot * a.I + col, act);
            }
            __syncthreads();
        }
    }
}

struct PDown {
    const half* xd;
    const int *hdr, *t_exp, *t_p0, *t_n;
    const uint64_t *dT, *dSv;
    const int* ktab;
    float* y;  // [sorted slot][H] (fp32 on the fp16 path; bf16 in the first half when y_bf16)
    int H, I;
    const __nv_fp8_storage_t* xd8;  // FP8 path: [sorted slot][I] e4m3 rotated down inputs
    const float* xd_scale;          // FP8 path: [sorted slot] max-abs per xd row
    int y_bf16;                     // FP8 path: 1 = store bf16 via 16-byte uint4 stores (REXL3_LING_FMOE_PREFILL_Y_BF16)
};

// The FP8 (e4m3) gate/up kernel: same block / column / warp mapping as ling_p_gate_up_kernel, with m16n8k32 e4m3
// MMAs over the e4m3 rotated rows (xr8, 64 k bytes staged a chunk = 2 k32 steps a barrier) and a 3-stage cp.async
// ring: stages c and c + 1 are primed, then each iteration waits for stage c only (wait_group 1, while stage
// c + 1 is still in flight), commits stage c + 2 into the freed slot and runs the MMA on stage c. Staging is
// 3 x 2 mats x PT x PKS8 = 38,400 B, below the 42,240 B epilogue (smem_gu8 = 42,240 B). 2 CTAs/SM
// (84,480 B) needs the MaxShared carveout (REXL3_LING_FMOE_PF_MAXSHM, default OFF; =1 opts in); the 48 KiB default carveout fits
// 1 CTA/SM.
// FAST selects the gbx::decode2<CB_MUL1> tile_decode_e4m3 (bit-identical, see p_pair8_gbx), opt-in under
// REXL3_LING_FMOE_PF_FAST.
// The per-row activation scale is folded into the SwiGLU inputs (xr_scale / (448 * 64)).
// SLIM (REXL3_LING_FMOE_PF_GU_SLIM, default ON; =0 rolls back): a 2-stage cp.async ring (25,600 B) plus an epilogue
// staged 16 rows a pass in 8-row j-blocks ([2 mats][16][132] = 16,896 B inside the same buffer), so the kernel's
// dynamic shared memory is 25,600 B: 2 CTAs/SM in the 64 KiB carveout (PreferredSharedMemoryCarveout = 65) with
// 36 KiB L1 intact instead of 1 CTA/SM in the 48 KiB default carveout. Bit-identical.
template <bool POST_SILU, bool SHUF, bool FAST, bool SLIM, bool IOPT = false>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_gate_up_fp8_kernel(PGateUp a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mat = warp >> 2, wq = warp & 3;
    __nv_fp8_storage_t* xs = reinterpret_cast<__nv_fp8_storage_t*>(p_smem);  // [PST8 buffers][2 mats][PT][PKS8]
    constexpr int BUF = 2 * PT * PKS8;
    constexpr int PST = SLIM ? 2 : PST8;  // cp.async ring stages
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.I >> 4) * nwb;
    const int nt0 = cb * 8 + wq * 2;
    constexpr int QP = PKC8 / 16;  // 16-byte chunks a staged row
    const int NC = a.H / PKC8;
    const int q16 = (threadIdx.x % QP) * 16;
    // this lane's ldmatrix row (bytes): matrix i = lane / 8 is (n tile i >> 1, k half i & 1), row lane % 8 of it
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS8 + ((lane >> 3) & 1) * 16);
    const int g = lane >> 2, t = lane & 3;
    const int col = cb * 128 + 4 * lane;
    constexpr float XINV = 1.0f / (448.0f * 64.0f);   // 448: e4m3 row max-abs scale; 64: weight pre-scale
    // Expert-persistent multi-tile loop (REXL3_LING_FMOE_EPERSIST): one work item covers up to
    // MAX_TILES_PER_CTA = 4 consecutive PT-token tiles of the same expert (total_n <= 4 * PT), so this CTA's
    // 98 KiB weight slice stays L2-resident across the tiles instead of re-reading DRAM for each one.
    for (int sub = 0; sub < total_n; sub += PT) {
        const int p0 = p0_base + sub;
        const int n = min(PT, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            for (int r = threadIdx.x / QP; r < 2 * PT; r += (PW * 32) / QP) {
                const int um = (r >= PT);
                const int tk = um ? (r - PT) : r;
                const bool in = tk < n;
                const __nv_fp8_storage_t* src = a.xr8 + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * a.H + c * PKC8 + q16;
                p_cp16(xs + (size_t)buf * BUF + (size_t)r * PKS8 + q16, src, in);
            }
            p_commit();
        };
        float acc[2][PNJ][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int j = 0; j < PNJ; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;
        // prime stages 0 .. PST - 2; commit even an empty group past NC so the wait_group 1 bookkeeping always has
        // its two committed groups ahead of the MMA.
#pragma unroll
        for (int s = 0; s < PST - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        uint32_t cur[2] = {0u, 0u};
        const bool sh_ok = SHUF && p_prefetch_pair_shuf(bits, Tm + (size_t)nt0 * nwb, stride_k, lane, cur);
        int buf = 0;  // c % PST without a modulo in the hot loop
        for (int c = 0; c < NC; ++c) {
            // PST = 2: one stage committed ahead, wait for it (wait_group 0); stage c + 1 streams while c's MMAs run
            if constexpr (PST == 2) p_wait_all();
            else p_wait_one();
            __syncthreads();  // chunk c landed for every thread; chunk c - 1's slot is free
            const int nk = c + PST - 1;
            if (nk < NC) stage(nk, nk % PST);
            else p_commit();
            const uint32_t* t0 = Tm + (size_t)(c * (PKC8 / 16)) * stride_k + (size_t)nt0 * nwb;
            p_mm_run_fp8<PNJ, FAST>(ntn, bits, t0, stride_k, PKC8 / 32, c + 1 < NC,
                              xs_lane0 + (uint32_t)(buf * BUF + mat * PT * PKS8), lane, cur, acc, sh_ok, IOPT);
            buf = (buf + 1 == PST) ? 0 : buf + 1;
        }
        p_wait_all();
        __syncthreads();

        // epilogue: PT / HT passes of HT tokens (same layout as the fp16 kernel, with the FP8 row scale folded
        // in). SLIM stages 16 rows a pass (8-row j-blocks; the Hadamard needs all 128 columns a row, so the split
        // is over rows): [2 mats][16][132] = 16,896 B, inside the 25,600 B 2-stage ring; =0 keeps HT = 40.
        float* outs = reinterpret_cast<float*>(p_smem);
        constexpr int HT = SLIM ? 16 : PT / 2;
        constexpr int NPASS = PT / HT;
        constexpr int HNJ = HT / 8;
        float sg[4], sv[4], sd[4];
        ld_f16x4(reinterpret_cast<const half*>(a.gSv[e]) + col, sg);
        ld_f16x4(reinterpret_cast<const half*>(a.uSv[e]) + col, sv);
        ld_f16x4(reinterpret_cast<const half*>(a.dSu[e]) + col, sd);
#pragma unroll
        for (int hh = 0; hh < NPASS; ++hh) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = wq * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + ((size_t)mat * HT + tk) * POS + c;
                    o[0] = acc[m][j][0];
                    o[POS] = acc[m][j][1];
                    o[8] = acc[m][j][2];
                    o[POS + 8] = acc[m][j][3];
                }
            }
        __syncthreads();
        const int nh = min(HT, n - hh * HT);
        for (int tk = warp; tk < nh; tk += PW) {
            float vg[4], vu[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vg[i] = outs[(size_t)tk * POS + 4 * lane + i];
                vu[i] = outs[((size_t)HT + tk) * POS + 4 * lane + i];
            }
            const size_t slot = (size_t)(p0 + hh * HT + tk);
            const float fsg = a.xr_scale[slot * 2 + 0] * XINV;
            const float fsu = a.xr_scale[slot * 2 + 1] * XINV;
            had128(vg, lane);
            had128(vu, lane);
            float act[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = vg[i] * RS128 * sg[i] * fsg;
                float uv = vu[i] * RS128 * sv[i] * fsu;
                if constexpr (!POST_SILU) {
                    if (limit > 0.0f) {
                        gv = fminf(gv, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                } else {
                    // Ling-3.2 (BailingMoeV3MLP): gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                    float sl = gv / (1.f + __expf(-gv));
                    if (limit > 0.0f) {
                        sl = fminf(sl, limit);
                        uv = fmaxf(-limit, fminf(uv, limit));
                    }
                    act[i] = sl * uv * sd[i];
                }
            }
            had128(act, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) act[i] *= RS128;
            st_f16x4(a.xd + slot * a.I + col, act);
        }
        __syncthreads();
    }
    }
}

constexpr int DOS = 256 + 4;  // down output row (floats)

// Block = (tile, 256-column block), 8 warps of 32 columns. The tile's activation rows are staged one 128-wide k block
// at a time and the epilogue runs in two halves of PT / 2 = 40 tokens; the launcher sizes shared memory to the larger of
// double-buffered staging (23,040 B) and the epilogue (41,600 B), so two blocks (83.2 KiB) fit an SM.
// SHUF: coalesced warp-shuffle row loader for K2 = 2, 3, 4.
template <bool SHUF>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_down_kernel(PDown a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0 = a.t_p0[tile], n = a.t_n[tile];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    half* xs = reinterpret_cast<half*>(p_smem);  // [2 buffers][PT][PKS]
    constexpr int BUF = PT * PKS;
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.H >> 4) * nwb;
    const int nt0 = cb * 16 + warp * 2;
    const int ntn = (n + 7) >> 3;
    const int NC = a.I / PKC;
    const int q8 = (threadIdx.x & 7) * 8;
    auto stage = [&](int c, int buf) {
        #pragma unroll
        for (int tk = threadIdx.x >> 3; tk < PT; tk += (PW * 32) / (PKC / 8)) {
            const bool in = tk < n;
            p_cp16(xs + (size_t)buf * BUF + (size_t)tk * PKS + q8, a.xd + (size_t)(p0 + (in ? tk : 0)) * a.I + c * PKC + q8, in);
        }
        p_commit();
    };
    float acc[2][PNJ][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < PNJ; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;
    stage(0, 0);
    uint32_t cur[2][3];
    uint32_t cur1[1];
    const bool sh_ok = SHUF && p_prime_shuf(bits, Tm + (size_t)nt0 * nwb, lane, cur1);
    if (!sh_ok) p_prime_bits(bits, Tm + (size_t)nt0 * nwb, lane, cur);
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS * 2 + ((lane >> 3) & 1) * 16);
    for (int c = 0; c < NC; ++c) {
        p_wait_all();
        __syncthreads();
        if (c + 1 < NC) stage(c + 1, (c + 1) & 1);
        const uint32_t* t0 = Tm + (size_t)(c * (PKC / 16)) * stride_k + (size_t)nt0 * nwb;
        const uint32_t xsl = xs_lane0 + (uint32_t)((c & 1) * BUF * 2);
        if (sh_ok)
            p_mm_run_shuf<PNJ>(ntn, bits, t0, stride_k, PKC / 16, c + 1 < NC, xsl, lane, cur1, acc);
        else
            p_mm_run(ntn, bits, t0, stride_k, PKC / 16, c + 1 < NC, xsl, lane, cur, acc);
    }
    __syncthreads();

    constexpr int HT = PT / 2;
    constexpr int HNJ = HT / 8;
    float* outs = reinterpret_cast<float*>(p_smem);  // [HT][DOS] (41,600 B at HT = 40)
    const int g = lane >> 2, t = lane & 3;
    const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = warp * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + (size_t)tk * DOS + c;
                    o[0] = acc[m][j][0];
                    o[DOS] = acc[m][j][1];
                    o[8] = acc[m][j][2];
                    o[DOS + 8] = acc[m][j][3];
                }
            }
        __syncthreads();
        const int nh = min(HT, n - hh * HT);
        for (int u = warp; u < 2 * nh; u += PW) {
            const int tk = u >> 1, hb = (u & 1) * 128;
            float v[4], sv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOS + hb + 4 * lane + i];
            const int col = cb * 256 + hb + 4 * lane;
            ld_f16x4(dsv + col, sv);
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i];
            *reinterpret_cast<float4*>(a.y + (size_t)(p0 + hh * HT + tk) * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
        }
        __syncthreads();
    }
}

// The FP8 (e4m3) down kernel: same mapping as ling_p_down_kernel, staged on the e4m3 xd8 rows (64 k bytes a chunk =
// 2 k32 steps a barrier) through the same 3-stage cp.async ring (wait_group 1; staging 3 x PT x PKS8 = 19,200 B,
// below the 41,600 B epilogue), m16n8k32 e4m3 MMAs, and bf16 outputs (half the write traffic of the fp32 y) written
// as 16-byte uint4 stores when a.y_bf16 (8 bf16 a store: even lanes gather the adjacent odd lane's 4 values, bit
// identical to the 4-value uint2 stores); a.y_bf16 = 0 (REXL3_LING_FMOE_PREFILL_Y_BF16=0) rolls back to fp32 y.
template <bool SHUF, bool FAST, bool SLIM, bool IOPT = false>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_down_fp8_kernel(PDown a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __nv_fp8_storage_t* xs = reinterpret_cast<__nv_fp8_storage_t*>(p_smem);  // [PST8 buffers][PT][PKS8]
    constexpr int BUF = PT * PKS8;
    constexpr int PST = PST8;  // cp.async ring stages
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.H >> 4) * nwb;
    const int nt0 = cb * 16 + warp * 2;
    constexpr int QP = PKC8 / 16;  // 16-byte chunks a staged row
    const int NC = a.I / PKC8;
    const int q16 = (threadIdx.x % QP) * 16;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS8 + ((lane >> 3) & 1) * 16);
    const int g = lane >> 2, t = lane & 3;
    constexpr float XINV = 1.0f / (448.0f * 64.0f);
    // Expert-persistent multi-tile loop (REXL3_LING_FMOE_EPERSIST): up to MAX_TILES_PER_CTA = 4 consecutive
    // PT-token tiles of the same expert per work item (total_n <= 4 * PT) keep this CTA's weight slice L2-hot.
    for (int sub = 0; sub < total_n; sub += PT) {
        const int p0 = p0_base + sub;
        const int n = min(PT, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
#pragma unroll
            for (int tk = threadIdx.x / QP; tk < PT; tk += (PW * 32) / QP) {
                const bool in = tk < n;
                p_cp16(xs + (size_t)buf * BUF + (size_t)tk * PKS8 + q16,
                       a.xd8 + (size_t)(p0 + (in ? tk : 0)) * a.I + c * PKC8 + q16, in);
            }
            p_commit();
        };
        float acc[2][PNJ][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int j = 0; j < PNJ; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;
#pragma unroll
        for (int s = 0; s < PST - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        uint32_t cur[2] = {0u, 0u};
        const bool sh_ok = SHUF && p_prefetch_pair_shuf(bits, Tm + (size_t)nt0 * nwb, stride_k, lane, cur);
        int buf = 0;  // c % PST
        for (int c = 0; c < NC; ++c) {
            if constexpr (PST == 2) p_wait_all();
            else p_wait_one();
            __syncthreads();
            const int nk = c + PST - 1;
            if (nk < NC) stage(nk, nk % PST);
            else p_commit();
            p_mm_run_fp8<PNJ, FAST>(ntn, bits, Tm + (size_t)(c * (PKC8 / 16)) * stride_k + (size_t)nt0 * nwb, stride_k, PKC8 / 32,
                              c + 1 < NC, xs_lane0 + (uint32_t)(buf * BUF), lane, cur, acc, sh_ok, IOPT);
            buf = (buf + 1 == PST) ? 0 : buf + 1;
        }
        p_wait_all();
        __syncthreads();

        constexpr int HT = PT / 2;
        constexpr int HNJ = HT / 8;
        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
        __nv_bfloat16* y16 = reinterpret_cast<__nv_bfloat16*>(a.y);
        if constexpr (SLIM) {
            // Slim epilogue (REXL3_LING_FMOE_PF_DN_SLIM, default ON): ONE 128-column half a pass, [HT][DOSS] =
            // 40 x 130 x 4 = 20,800 B instead of [HT][DOS] = 41,600 B; the 19,200 B 3-stage ring fits inside it,
            // so the kernel's dynamic shared memory is 20,800 B and 2 CTAs/SM (41,600 B) run in the DEFAULT 48 KiB
            // carveout with the 52 KiB L1 cache intact (the old 41,600 B only fit 1 CTA/SM in 48 KiB, or 2 CTAs/SM
            // in the MaxShared carveout that evicted L1). had128 spans a full 128-column block, so the split is over
            // the block's two 128-column halves: warps 0..3 write columns 0..127, warps 4..7 columns 128..255.
            constexpr int DOSS = 128 + 2;  // half-width output row (floats): 128 columns + 2 pad
            float* outs = reinterpret_cast<float*>(p_smem);  // [HT][DOSS] (20,800 B)
            const int ch = warp >> 2;  // this warp's column half
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                for (int com = 0; com < 2; ++com) {
                    if (ch == com) {
#pragma unroll
                        for (int m = 0; m < 2; ++m)
#pragma unroll
                            for (int jj = 0; jj < HNJ; ++jj) {
                                const int j = hh * HNJ + jj;
                                if (j < ntn) {
                                    const int c = warp * 32 + m * 16 + g - com * 128, tk = jj * 8 + 2 * t;
                                    float* o = outs + (size_t)tk * DOSS + c;
                                    o[0] = acc[m][j][0];
                                    o[DOSS] = acc[m][j][1];
                                    o[8] = acc[m][j][2];
                                    o[DOSS + 8] = acc[m][j][3];
                                }
                            }
                    }
                    __syncthreads();
                    const int nh = min(HT, n - hh * HT);
                    for (int tk = warp; tk < nh; tk += PW) {
                        float v[4], sv[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOSS + 4 * lane + i];
                        const int col = cb * 256 + com * 128 + 4 * lane;
                        ld_f16x4(dsv + col, sv);
                        const size_t slot = (size_t)(p0 + hh * HT + tk);
                        const float xf = a.xd_scale[slot] * XINV;
                        had128(v, lane);
#pragma unroll
                        for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i] * xf;
                        if (a.y_bf16) {
                            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
                            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
                            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
                            const uint32_t o0 = __shfl_down_sync(0xffffffffu, w0, 1);
                            const uint32_t o1 = __shfl_down_sync(0xffffffffu, w1, 1);
                            if ((lane & 1) == 0)
                                *reinterpret_cast<uint4*>(y16 + slot * a.H + col) = make_uint4(w0, w1, o0, o1);
                        } else {
                            *reinterpret_cast<float4*>(a.y + slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
        float* outs = reinterpret_cast<float*>(p_smem);  // [HT][DOS] (41,600 B at HT = 40)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = warp * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + (size_t)tk * DOS + c;
                    o[0] = acc[m][j][0];
                    o[DOS] = acc[m][j][1];
                    o[8] = acc[m][j][2];
                    o[DOS + 8] = acc[m][j][3];
                }
            }
        __syncthreads();
        const int nh = min(HT, n - hh * HT);
        for (int u = warp; u < 2 * nh; u += PW) {
            const int tk = u >> 1, hb = (u & 1) * 128;
            float v[4], sv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOS + hb + 4 * lane + i];
            const int col = cb * 256 + hb + 4 * lane;
            ld_f16x4(dsv + col, sv);
            const size_t slot = (size_t)(p0 + hh * HT + tk);
            const float xf = a.xd_scale[slot] * XINV;
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i] * xf;
            if (a.y_bf16) {
                // 8 bf16 = 16 B a store: lanes 2q / 2q + 1 own contiguous 4-column halves of an aligned 16-byte
                // chunk, so even lanes gather the odd lane's two words and issue one uint4 store (half the store
                // requests of st_bf16x4's uint2, same bytes).
                __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
                const uint32_t o0 = __shfl_down_sync(0xffffffffu, w0, 1);
                const uint32_t o1 = __shfl_down_sync(0xffffffffu, w1, 1);
                if ((lane & 1) == 0)
                    *reinterpret_cast<uint4*>(y16 + slot * a.H + col) = make_uint4(w0, w1, o0, o1);
            } else {
                *reinterpret_cast<float4*>(a.y + slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        __syncthreads();
        }
        }
    }
}

// Launch helpers: dispatch the slim (default) or full FP8 prefill instantiation. Both are bit-identical; the slim
// ones are gated by REXL3_LING_FMOE_PF_DN_SLIM / REXL3_LING_FMOE_PF_GU_SLIM (=0 rolls back).
template <bool POST_SILU, bool SHUF, bool FAST>
static inline void ling_launch_gate_up_fp8(const PGateUp& ga, dim3 grid, size_t smem, cudaStream_t st, bool slim,
                                           bool iopt = false) {
    if (slim) {
        if (iopt) ling_p_gate_up_fp8_kernel<POST_SILU, SHUF, FAST, true, true><<<grid, PW * 32, smem, st>>>(ga);
        else      ling_p_gate_up_fp8_kernel<POST_SILU, SHUF, FAST, true, false><<<grid, PW * 32, smem, st>>>(ga);
    } else {
        if (iopt) ling_p_gate_up_fp8_kernel<POST_SILU, SHUF, FAST, false, true><<<grid, PW * 32, smem, st>>>(ga);
        else      ling_p_gate_up_fp8_kernel<POST_SILU, SHUF, FAST, false, false><<<grid, PW * 32, smem, st>>>(ga);
    }
}
template <bool SHUF, bool FAST>
static inline void ling_launch_down_fp8(const PDown& da, dim3 grid, size_t smem, cudaStream_t st, bool slim,
                                        bool iopt = false) {
    if (slim) {
        if (iopt) ling_p_down_fp8_kernel<SHUF, FAST, true, true><<<grid, PW * 32, smem, st>>>(da);
        else      ling_p_down_fp8_kernel<SHUF, FAST, true, false><<<grid, PW * 32, smem, st>>>(da);
    } else {
        if (iopt) ling_p_down_fp8_kernel<SHUF, FAST, false, true><<<grid, PW * 32, smem, st>>>(da);
        else      ling_p_down_fp8_kernel<SHUF, FAST, false, false><<<grid, PW * 32, smem, st>>>(da);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PT = 128 one-tile-a-warp FP8 down kernel (REXL3_LING_FMOE_PT128, default OFF; =1 opts in; PT = 80 is the default).
// grid = (H / 128, mt), block = 256 (8 warps): each warp owns ONE 16-column tile = the block's 128 columns, so
// acc[16][4] = 64 float registers and the staging is 2 x 128 x 80 = 20,480 B (half of the PT = 80 ring -> 2 CTAs/SM
// = 16 warps/SM). The epilogue runs in 4 passes of HT128 = 32 tokens using [32][DOS128 = 132] = 16,896 B inside
// the same buffer, had128 over the 128-column block, and the Y_BF16 uint4 store (or fp32 y when =0).
// ---------------------------------------------------------------------------------------------------------------
template <bool SHUF>
__global__ void __launch_bounds__(PW8 * 32, 2) ling_p_down_fp8_pt128_kernel(PDown a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __nv_fp8_storage_t* xs = reinterpret_cast<__nv_fp8_storage_t*>(p_smem);  // [PST128][PT128][PKS8]
    constexpr int BUF = PT128 * PKS8;
    constexpr int PST = PST128;
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const size_t nwb = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.H >> 4) * nwb;
    const int nt0 = cb * 8 + warp;
    constexpr int QP = PKC8 / 16;  // 16-byte chunks a staged row
    const int NC = a.I / PKC8;
    const int q16 = (threadIdx.x % QP) * 16;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS8 + ((lane >> 3) & 1) * 16);
    const int g = lane >> 2, t = lane & 3;
    constexpr float XINV = 1.0f / (448.0f * 64.0f);
    for (int sub = 0; sub < total_n; sub += PT128) {
        const int p0 = p0_base + sub;
        const int n = min(PT128, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
#pragma unroll
            for (int tk = threadIdx.x / QP; tk < PT128; tk += (PW8 * 32) / QP) {
                const bool in = tk < n;
                p_cp16(xs + (size_t)buf * BUF + (size_t)tk * PKS8 + q16,
                       a.xd8 + (size_t)(p0 + (in ? tk : 0)) * a.I + c * PKC8 + q16, in);
            }
            p_commit();
        };
        float acc[16][4];
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
#pragma unroll
        for (int s = 0; s < PST - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        uint32_t cur[2] = {0u, 0u};
        const bool sh_ok = SHUF && p_prefetch1_shuf(bits, Tm + (size_t)nt0 * nwb, stride_k, lane, cur);
        int buf = 0;  // c % PST
        for (int c = 0; c < NC; ++c) {
            if constexpr (PST == 2) p_wait_all();
            else p_wait_one();
            __syncthreads();
            const int nk = c + PST - 1;
            if (nk < NC) stage(nk, nk % PST);
            else p_commit();
            p_mm_run1_fp8<false>(ntn, bits, Tm + (size_t)(c * (PKC8 / 16)) * stride_k + (size_t)nt0 * nwb, stride_k,
                          PKC8 / 32, c + 1 < NC, xs_lane0 + (uint32_t)(buf * BUF), lane, cur, acc, sh_ok);
            buf = (buf + 1 == PST) ? 0 : buf + 1;
        }
        p_wait_all();
        __syncthreads();

        constexpr int HT = HT128;
        constexpr int HNJ = HT / 8;
        float* outs = reinterpret_cast<float*>(p_smem);  // [HT][DOS128] (16,896 B)
        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
        __nv_bfloat16* y16 = reinterpret_cast<__nv_bfloat16*>(a.y);
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = warp * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + (size_t)tk * DOS128 + c;
                    o[0] = acc[j][0];
                    o[DOS128] = acc[j][1];
                    o[8] = acc[j][2];
                    o[DOS128 + 8] = acc[j][3];
                }
            }
            __syncthreads();
            const int nh = min(HT, n - hh * HT);
            for (int tk = warp; tk < nh; tk += PW8) {
                float v[4], sv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOS128 + 4 * lane + i];
                const int col = cb * 128 + 4 * lane;
                ld_f16x4(dsv + col, sv);
                const size_t slot = (size_t)(p0 + hh * HT + tk);
                const float xf = a.xd_scale[slot] * XINV;
                had128(v, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= RS128 * sv[i] * xf;
                if (a.y_bf16) {
                    // 8 bf16 = 16 B a store: even lanes gather the adjacent odd lane's two words (same as PT = 80).
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
                    const uint32_t o0 = __shfl_down_sync(0xffffffffu, w0, 1);
                    const uint32_t o1 = __shfl_down_sync(0xffffffffu, w1, 1);
                    if ((lane & 1) == 0)
                        *reinterpret_cast<uint4*>(y16 + slot * a.H + col) = make_uint4(w0, w1, o0, o1);
                } else {
                    *reinterpret_cast<float4*>(a.y + slot * a.H + col) = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
            __syncthreads();
        }
    }
}

// ==================================================================================================================
// Wave 14: opt-in NVFP4 (E2M1 x E2M1, UE4M3 block-16 scales) prefill path, REXL3_LING_FMOE_PREFILL_NVFP4=1
// (default 0; sm_120a+ only, see ling_fmoe_prefill_nvfp4_on) replacing the E4M3 m16n8k32 arm (~1,318 ms on 4K):
//   * mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 (PTX ISA
//     8.7 block-scaled mma, sm_120a, PTX >= 8.8): 2x the e4m3 m16n8k32 tensor-core rate/k step.
//   * PKC4 = 128: one staged chunk covers two k64 MMA substeps (8 k16 trellis tiles) through a 2-stage cp.async ring
//     (PST = 2), half the __syncthreads() barriers and cp.async commits of the PKC4 = 64 arm (NC = H/128 = 32). Row
//     stride PKS4 = 80 B: bytes 0..63 = 64 packed E2M1 (two k64 substeps of 32 B), bytes 64..71 = that chunk's 8
//     UE4M3 activation block scales (words 16, 17), bytes 72..79 pad. 2 stages x 2 mats x PT x 80 = 25,600 B for
//     gate/up (12,800 B down), still under the 42,240 / 41,600 B epilogue -> zero extra shared memory.
//   * weights: 4 consecutive 16x16 EXL3 MUL1 trellis tiles (k = 64) of a 16-column block are decoded pair-at-a-time
//     in the lane's native m16n8k16 layout (col g / g+8; k 2t, 2t+1, 2t+8, 2t+9), converted to E2M1 in registers,
//     and byte-transposed within each quad into the m16n8k64 A fragment (PTX layout, thread-id-a = 0): a0/a1 =
//     row g / g+8, k = 8t..8t+7 (bytes t*4..t*4+3 of the packed row); a2/a3 = the same at k 32+8t..8t+7. The byte
//     transpose keeps the natural k order (internal k == model k), so the staged activation rows need no permutation.
//     The E2M1x2 bytes are packed with __byte_perm (PRMT) instead of shift-and-OR bitmasks (Wave 13's 1,604
//     LOP3.LUT dequant overhead).
//   * weight block scales: SFA is now per-16-k UE4M3 per output column: a 16x16 tile's 16 k weights of a column are
//     split 4/lane across the quad, so the block max-abs is two __shfl_xor_sync (1, 2) per column (lane t = 0
//     carries col g's 4 scale bytes, lane t = 1 col g+8's, per PTX metadata {byte-id-a, thread-id-a} = {0, 0};
//     lanes t = 2, 3 keep 0). The divisor is NVFP4_WS_DIV = 4.3, NOT the textbook 6.0: the MUL1 codebook is
//     all-negative [-5.1016, -0.1642] with a near-uniform 16-value block max around 4.3 and a native fixed grid of
//     1.0. On 4,800 real 16x16 blocks sampled from DSV4.1-Flash-1214 1.55bpw trellis tiles (K2 = 2, 3, 4, 5, 8) the
//     host verifier measured weight-operand cos 0.9936 for amax/6 (WORSE than fixed 1.0's 0.99615: /6 puts the
//     E2M1 4->6 gap inside the block's value span), 0.99644 for amax/4.3 (above 0.996 on every K2), 0.99703 for a
//     brute-force E4M3 code search. No decode constant folding: the weight pair is the plain decode2<CB_MUL1>
//     half2 and cvt.rn.satfinite.e2m1x2 of it scaled by 1/sd.
//   * activations: per-16-k UE4M3 block scales, row-normalized like the E4M3 arm (q = v * 448 / row_amax, scale =
//     cvt_e4m3(block_amax_q / 6)), so the epilogue keeps the xr_scale / 448 convention. The scale bytes are staged
//     into smem with cp.async (8 B a row) together with the E2M1 data, so the inner loop reads sfb from the staged
//     row (rp[16 + sub], a shared-memory load) and issues ZERO global b.sf loads (Wave 13: 640 strided global
//     reads per warp). xd is quantized per 16-k block inside the gate/up epilogue (no ling_p_quant_xd_kernel).
//   * no new workspace: xr4 [E][2][H/2] + xr4s [E][2][H/16] fit in the E4M3 xr8 region (44% smaller), xd4 [E][I/2] +
//     xd4s [E][I/16] fit in the xd8 region.
//   * SFB lane contract: {byte-id-a, thread-id-a} = {0, 0} and {byte-id-b, thread-id-b} = {0, 3}, so lane (g, 3)
//     carries SFB column g's four UE4M3 scale bytes (PTX ISA "Block Scaling for mma.sync" Figs. 46-48; pyptx
//     nvfp4_gemm GPU test). SFA lanes (g, 0) / (g, 1) carry A row g / row g+8's four block scales. B fragments are
//     loaded with ldmatrix.m8n8.x4 (p_ldsm_x4) over the 80 B rows: matrix i = (j tile i >> 1, k half i & 1), row
//     lane % 8, so one LDSM delivers b0/b1 for two 8-token j tiles conflict-free.
//   * NJ template: p_nvfp4_chunk<K2, SHUF, NJ> over NJ in {2, 4, 8, 10} (selected once per token tile from
//     ntn = ceil(n/8), like the E4M3 p_mm_run_fp8 arm), eliminating Wave 13's runtime `if (j < b.ntn)` inside the
//     unrolled j loop (243 @!P0 + 190 ISETP + 43 BRA in SASS) and the dead MMAs on short experts.
// ==================================================================================================================
constexpr int PKC4 = 128;         // k of a staged NVFP4 chunk = two m16n8k64 steps (8 k16 trellis tiles)
constexpr int PKS4 = 80;          // staged row stride (bytes): 64 E2M1 + 8 UE4M3 scale bytes at +64 + 8 pad
constexpr float NVFP4_WS_DIV = 4.3f;  // weight block scale: sfa = ue4m3(block_amax / NVFP4_WS_DIV), see above
constexpr float NVFP4_XINV = 1.0f / 448.0f;     // row-normalized activation epilogue factor: xr_scale * this
constexpr float NVFP4_XD_SCALE = 32.0f;         // boosts post-SwiGLU act out of UE4M3 subnormal underflow ([0.003, 84])
// NVFP4 prefill sub-tile height: PT4 = PT = 80 (10 M tiles), ONE single weight pass over experts with 49..80 tokens
// (Wave 36's PT4 = 48 doubled the weight passes and regressed +420 ms @ 4K / +1,260 ms @ 11K). Both kernels stay at
// __launch_bounds__(PW * 32, 2) (2 full CTAs/SM, 16 warps/SM) with the 5-pass 16-row slim epilogue:
//   * gate/up: 2-stage ring 2 * 2 * 80 * 80 = 25,600 B, epilogue [2][16][POS] = 16,896 B -> smem_gu4 = 25,600 B,
//     which needs the 64 KiB carveout (PreferredSharedMemoryCarveout = 65, 36 KiB L1): 2 * (25,600 + 512) <= 65,536.
//   * down: 3-stage cp.async ring (PST4_DN = 3, p_wait_one()) 3 * 80 * 80 = 19,200 B, epilogue [16][DOS] =
//     16,640 B -> smem_dn4 = 19,200 B (+512 B static LUT = 19,712 B; 2 CTAs = 39,424 B) which still fits 2
//     CTAs/SM inside the 48 KiB default carveout with the full 52 KiB L1 cache.
// (Wave 34's 40-row epilogues were 42,240 B / 41,600 B and throttled both kernels to 1 CTA/SM.)
constexpr int PT4 = PT;           // NVFP4 prefill tokens a tile (10 m8n8 M tiles, 1 weight pass)
constexpr int PNJ4 = PT4 / 8;     // the n tiles an NVFP4 tile fills (acc[2][PNJ4][4] and the zero-init loop match)

// mma.sync.m16n8k64 NVFP4: D += (A * SFA) @ (B * SFB)^T; M = 16 output columns, N = 8 tokens, K = 64.
__device__ __forceinline__ void p_mma_nvfp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Two floats -> one E2M1x2 byte, first value in the low nibble (cvt.rn.satfinite.e2m1x2.f32 d, a, b puts a's code
// in d's HIGH nibble and b's in its LOW nibble, so the asm passes hi first; = cuda_fp4.h's pack2(lo, hi)).
__device__ __forceinline__ uint32_t p_cvt_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n\tcvt.u32.u8 %0, b;\n\t}\n"
        : "=r"(r)
        : "f"(hi), "f"(lo));
    return r;  // cvt.u32.u8 zero-extends: the low byte is the packed E2M1x2 codes (no mask LOP3)
#else
    (void)lo; (void)hi;
    return 0u;
#endif
}

// One value pair of a lane's stream, decoded straight from the funnel-shifted hi:mid:lo (pair-at-a-time, no s[8])
// with the canonical decode2<CB_MUL1> (the half2 is the raw codebook value in [-5.1016, -0.1642]).
template <int K2, int JA, int JB>
__device__ __forceinline__ uint32_t p_pair_q(uint32_t hi, uint32_t mid, uint32_t lo) {
    return gbx::decode2<gbx::CB_MUL1>(lane_state_at<K2, JA>(hi, mid, lo), lane_state_at<K2, JB>(hi, mid, lo));
}

// One EXL3 16x16 tile (lane's NL words, first-window bit offset) -> the lane's per-16-k UE4M3 block-scaled E2M1:
//   gw low 16 bits: byte 0 = (col g,   k 2t, 2t+1), byte 1 = (col g,   k 2t+8, 2t+9)
//   hw low 16 bits: byte 0 = (col g+8, k 2t, 2t+1), byte 1 = (col g+8, k 2t+8, 2t+9)
// (the tile_decode / tile_decode_h lane layout: (0,1) col g, (4,5) col g+8, (2,3) col g, (6,7) col g+8)
//   sc_g / sc_h: the block's UE4M3 scale code ue4m3(amax_block / NVFP4_WS_DIV) for col g / col g+8; the block's 16
//   values are 4 a lane across the quad, so the max-abs is two __shfl_xor_sync per column (the quad's lanes all
//   hold the identical reduced amax, so any lane can carry the scale byte for its SFA row).
template <int K2>
__device__ __forceinline__ void p_tile_q_e2m1(const uint32_t (&w)[GeoK<K2>::NL], int off0, uint32_t& gw,
                                              uint32_t& hw, uint32_t& sc_g, uint32_t& sc_h) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    uint32_t qa, qb, qc, qd;
    if constexpr (K2 == 2 || K2 == 3 || K2 == 4) {
        qa = p_pair_q<K2, 0, 1>(hi, 0u, 0u);
        qb = p_pair_q<K2, 4, 5>(hi, 0u, 0u);
        qc = p_pair_q<K2, 2, 3>(hi, 0u, 0u);
        qd = p_pair_q<K2, 6, 7>(hi, 0u, 0u);
    } else {
        const uint32_t c = NL > 2 ? w[2] : 0u;
        const uint32_t mid = __funnelshift_l(c, w[1], off0);
        const uint32_t lo = c << off0;
        qa = p_pair_q<K2, 0, 1>(hi, mid, lo);
        qb = p_pair_q<K2, 4, 5>(hi, mid, lo);
        qc = p_pair_q<K2, 2, 3>(hi, mid, lo);
        qd = p_pair_q<K2, 6, 7>(hi, mid, lo);
    }
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&qa));  // col g,   k 2t, 2t+1
    const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&qc));  // col g,   k 2t+8, 2t+9
    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&qb));  // col g+8, k 2t, 2t+1
    const float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&qd));  // col g+8, k 2t+8, 2t+9
    float amg = fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fc.x), fabsf(fc.y)));
    float amh = fmaxf(fmaxf(fabsf(fb.x), fabsf(fb.y)), fmaxf(fabsf(fd.x), fabsf(fd.y)));
    amg = fmaxf(amg, __shfl_xor_sync(0xffffffffu, amg, 1));
    amg = fmaxf(amg, __shfl_xor_sync(0xffffffffu, amg, 2));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 1));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 2));
    sc_g = (uint32_t)__nv_cvt_float_to_fp8(amg * (1.0f / NVFP4_WS_DIV), __NV_SATFINITE, __NV_E4M3);
    sc_h = (uint32_t)__nv_cvt_float_to_fp8(amh * (1.0f / NVFP4_WS_DIV), __NV_SATFINITE, __NV_E4M3);
    const float sdg = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sc_g, __NV_E4M3)));
    const float sdh = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sc_h, __NV_E4M3)));
    const float qg = (sdg > 0.f) ? (1.0f / sdg) : 0.f;
    const float qh = (sdh > 0.f) ? (1.0f / sdh) : 0.f;
    const uint32_t b0 = p_cvt_e2m1x2(fa.x * qg, fa.y * qg);
    const uint32_t b2 = p_cvt_e2m1x2(fc.x * qg, fc.y * qg);
    const uint32_t b1 = p_cvt_e2m1x2(fb.x * qh, fb.y * qh);
    const uint32_t b3 = p_cvt_e2m1x2(fd.x * qh, fd.y * qh);
    gw = __byte_perm(b0, b2, 0x0040);  // byte0 = b0, byte1 = b2 (PRMT instead of shifts + ORs)
    hw = __byte_perm(b1, b3, 0x0040);
}

// Wave 15: direct constant-scale (SFA = 0x2E2E2E2E, UE4M3 0x2E = 0.4375) CB_MUL1 -> E2M1 shared-memory LUT.
// For CB_MUL1 the half2 codebook value depends only on sum4 = __dp4a(s * MUL1_MUL, 0x01010101, 0u) (in [0, 1005],
// strictly monotonic in s: byte sums of s * 0x83DCD12D range [-3.4531, +3.3477], std = 1.0003). kMul1E2m1Lut[b] is
// the E2M1 code (low 3 bits magnitude, bit 3 sign) for every state whose sum4 falls in bucket b = sum4 >> 2: a
// majority vote over the bucket's states gives cos 0.993872 across all 65,536 CB_MUL1 states at the fixed E2M1
// scale 0.4375 (higher than the Wave-14 per-16-k amax/4.3 path's 0.9936). Indexing is
// `lut[__dp4a(s * MUL1_MUL, 0x01010101, 0u) >> 2]` (IMUL + IDP4A + SHR + LDS.U8) and the pair byte is
// `lut[sum_lo >> 2] | lut_hi[sum_hi >> 2]` (the hi table holds code << 4, so one OR packs the E2M1x2). This
// deletes every per-tile half2/float2 decode, fmaxf/fabsf amax reduction, __shfl_xor_sync, cvt_fp8, 1/sd
// division, fmul, cvt.e2m1x2 and UE4M3 scale packing of p_tile_q_e2m1, and SFA becomes the compile-time constant
// 0x2E2E2E2E on lanes t < 2 (UE4M3 = 0.4375).
__device__ __constant__ uint8_t kMul1E2m1Lut[256] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 14,
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 13, 13, 13, 13, 13, 13, 13, 13, 13,
    13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10,
    10, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8,
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
};
constexpr uint32_t NVFP4_SFA_CONST = 0x2E2E2E2Eu;  // UE4M3 0x2E = 0.4375 in all four 16-k block-scale bytes

// Direct 1-cycle shared-memory byte load from a 32-bit shared address (the LUT path: avoids the generic
// ld.global/ld.shared pointer dispatch and the 64-bit address registers of a const uint8_t* table pointer).
__device__ __forceinline__ uint32_t p_lds_u8(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

// The LUT tile quantizer: same byte layout as p_tile_q_e2m1 (gw: col g, bytes (2t, 2t+1) / (2t+8, 2t+9);
// hw: col g+8) with each state mapped through the 256-entry constant-scale LUT in shared memory: s_lut_addr is
// the shared-window address of a 512-byte table holding `lut` (code) at +0..255 and `luth` (code << 4) at
// +256..511, so every lookup is one direct ld.shared.u8 (`p_lds_u8(addr + idx)`).
template <int K2>
__device__ __forceinline__ void p_tile_q_e2m1_lut(const uint32_t (&w)[GeoK<K2>::NL], int off0, uint32_t& gw,
                                                  uint32_t& hw, uint32_t s_lut_addr) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    uint32_t mid = 0u, lo = 0u;
    if constexpr (!(K2 == 2 || K2 == 3 || K2 == 4)) {
        const uint32_t c = NL > 2 ? w[2] : 0u;
        mid = __funnelshift_l(c, w[1], off0);
        lo = c << off0;
    }
    auto pair = [&](uint32_t sa, uint32_t sb) -> uint32_t {
        const uint32_t ia = __dp4a(sa * MUL1_MUL, 0x01010101u, 0u) >> 2;
        const uint32_t ib = __dp4a(sb * MUL1_MUL, 0x01010101u, 0u) >> 2;
        return p_lds_u8(s_lut_addr + ia) | p_lds_u8(s_lut_addr + 256u + ib);
    };
    const uint32_t qa = pair(lane_state_at<K2, 0>(hi, mid, lo), lane_state_at<K2, 1>(hi, mid, lo));
    const uint32_t qb = pair(lane_state_at<K2, 4>(hi, mid, lo), lane_state_at<K2, 5>(hi, mid, lo));
    const uint32_t qc = pair(lane_state_at<K2, 2>(hi, mid, lo), lane_state_at<K2, 3>(hi, mid, lo));
    const uint32_t qd = pair(lane_state_at<K2, 6>(hi, mid, lo), lane_state_at<K2, 7>(hi, mid, lo));
    gw = qa | (qc << 8);
    hw = qb | (qd << 8);
}

// Quad byte transpose: target lane (g, t) gathers byte t of `x` from source lanes (g, 0..3) into the 4 bytes of a
// m16n8k64 fragment register (result byte t' = byte t of source lane (g, t')). s01 = t | ((t + 4) << 4).
__device__ __forceinline__ uint32_t p_quad_bytes(uint32_t x, int g, uint32_t s01) {
    const uint32_t v0 = __shfl_sync(0xffffffffu, x, g * 4 + 0);
    const uint32_t v1 = __shfl_sync(0xffffffffu, x, g * 4 + 1);
    const uint32_t v2 = __shfl_sync(0xffffffffu, x, g * 4 + 2);
    const uint32_t v3 = __shfl_sync(0xffffffffu, x, g * 4 + 3);
    const uint32_t lo = __byte_perm(v0, v1, s01);
    const uint32_t hi = __byte_perm(v2, v3, s01);
    return __byte_perm(lo, hi, 0x5410);
}

// B side of one NVFP4 PKC4 = 128 chunk (this lane's activation view).
struct Nv4B {
    const uint32_t* xs;  // staged rows of this warp's mat: PT rows x (PKS4 / 4 = 20) words; words 16, 17 hold the
                         // chunk's 8 UE4M3 activation block scales of that token row (staged by p_cp8, no global sf)
};

// One staged chunk (two k64 MMA substeps = 8 k16 trellis tiles) for one column-tile lane group:
//  * decode the 4 k16 trellis tiles x 2 column tiles of each substep into the m16n8k64 A fragments (quad byte
//    transpose, PRMT byte packing) with the per-16-k UE4M3 SFA word of each 16-column tile,
//  * load the B fragments for two 8-token j tiles at a time with one ldmatrix.x4 over the 80 B staged rows
//    (b0/b1 from the 32-byte k half of this substep at row offset sub * 32),
//  * read SFB from the staged row (rp[16 + sub], shared memory) on lane t == 3 only, zero elsewhere,
//  * run exactly NJ x 2 m16n8k64 MMAs per substep (NJ template: no runtime j < ntn predicate, no dead MMA).
// SHUF (K2 = 2, 3, 4): cur[0], cur[1] hold the raw words of the current 4-row k16 group's first two k16 rows
// (primed by p_nvfp4_prime at chunk 0, advanced by 4 k16 rows per substep -> 8 per chunk when `more`).
// m = 0 and m = 1 run sequentially over ONE afr[4] (4 live A-fragment registers instead of afr[2][4] = 8):
// each acc[m][...] receives only its own m's MMAs in the identical (sub, jp) k order, so the accumulation is
// bit-identical while the live register set drops by 4 across the hottest region of the loop.
template <int K2, bool SHUF, int NJ, bool LUT>
__device__ __forceinline__ void p_nvfp4_chunk(const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                              uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                              uint32_t s_lut_addr, float (&acc)[2][PNJ4][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    constexpr bool SHUF_ARM = SHUF && (K2 == 2 || K2 == 3 || K2 == 4);
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
    const uint32_t s01 = (uint32_t)t | (((uint32_t)t + 4u) << 4);
    const uint32_t* xrow = b.xs;  // PKS4 / 4 = 20 words a row
    constexpr int SW = PKS4 / 4;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const uint32_t* ts = t0 + (size_t)(sub * 4) * stride_k;
        uint32_t nxt[2];
        if constexpr (SHUF_ARM) {
            const uint32_t* r2 = ts + 2 * stride_k;
            nxt[0] = lane < 2 * NW ? __ldg(r2 + lane) : 0u;
            nxt[1] = lane < 2 * NW ? __ldg(r2 + stride_k + lane) : 0u;
        }
        // LUT: constant-scale code from the shared table (sfa contribution 0, overridden below);
        // else: Wave-14 per-16-k amax/4.3 UE4M3 scale for lane t == 0 (col g) / t == 1 (col g+8).
        auto tq = [&](const uint32_t (&ww)[NL], uint32_t& gq, uint32_t& hq) -> uint32_t {
            if constexpr (LUT) {
                p_tile_q_e2m1_lut<K2>(ww, off0, gq, hq, s_lut_addr);
                return 0u;
            } else {
                uint32_t scg = 0u, sch = 0u;
                p_tile_q_e2m1<K2>(ww, off0, gq, hq, scg, sch);
                return (t == 0) ? scg : ((t == 1) ? sch : 0u);
            }
        };
        const uint32_t sbase = xsl + (uint32_t)(sub * 32);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint32_t afr[4];
            uint32_t sfa = 0u;
            {
                uint32_t w[NL], g0, h0, g1, h1;
                if constexpr (SHUF_ARM) {
                    p_raw_words<K2>(cur[0], i0, m, w);
                    sfa = tq(w, g0, h0);
                    p_raw_words<K2>(cur[1], i0, m, w);
                    sfa |= tq(w, g1, h1) << 8;
                    afr[0] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                    afr[1] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                    p_raw_words<K2>(nxt[0], i0, m, w);
                    sfa |= tq(w, g0, h0) << 16;
                    p_raw_words<K2>(nxt[1], i0, m, w);
                    sfa |= tq(w, g1, h1) << 24;
                    afr[2] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                    afr[3] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                } else {
                    tile_load<K2>(ts + m * NW, i0, w);
                    sfa = tq(w, g0, h0);
                    tile_load<K2>(ts + stride_k + m * NW, i0, w);
                    sfa |= tq(w, g1, h1) << 8;
                    afr[0] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                    afr[1] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                    tile_load<K2>(ts + 2 * stride_k + m * NW, i0, w);
                    sfa |= tq(w, g0, h0) << 16;
                    tile_load<K2>(ts + 3 * stride_k + m * NW, i0, w);
                    sfa |= tq(w, g1, h1) << 24;
                    afr[2] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                    afr[3] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                }
            }
            if constexpr (LUT) sfa = (t < 2) ? NVFP4_SFA_CONST : 0u;
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                uint32_t r[4];
                p_ldsm_x4(r, sbase + (uint32_t)jp * (16u * PKS4));
                const int row0 = (2 * jp) * 8 + g, row1 = (2 * jp + 1) * 8 + g;
                uint32_t sfb0 = 0u, sfb1 = 0u;
                if (t == 3) {
                    sfb0 = xrow[(size_t)row0 * SW + 16 + sub];
                    sfb1 = xrow[(size_t)row1 * SW + 16 + sub];
                }
                p_mma_nvfp4(acc[m][2 * jp], afr, r[0], r[1], sfa, sfb0);
                p_mma_nvfp4(acc[m][2 * jp + 1], afr, r[2], r[3], sfa, sfb1);
            }
        }
        if constexpr (SHUF_ARM) {
            if (sub == 0 || more) {
                const uint32_t* r4 = ts + 4 * stride_k;
                cur[0] = lane < 2 * NW ? __ldg(r4 + lane) : 0u;
                cur[1] = lane < 2 * NW ? __ldg(r4 + stride_k + lane) : 0u;
            }
        }
    }
}

// Runtime k2 dispatch of p_nvfp4_chunk (same 11 K2 values as p_mm_run_fp8), one NJ template per call. Used by
// the cold generic loop (K2 >= 5, and the SHUF = false kernels); the hot K2 in {2, 3, 4} loop is specialized by
// p_nvfp4_loop_k so ptxas never merges the K2 = 16 register set into the hot chunk loop.
template <bool SHUF, int NJ, bool LUT>
__device__ __forceinline__ void p_nvfp4_run_nj(int k2, const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                               uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                               uint32_t s_lut_addr, float (&acc)[2][PNJ4][4]) {
    switch (k2) {
        case 2: p_nvfp4_chunk<2, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 3: p_nvfp4_chunk<3, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 4: p_nvfp4_chunk<4, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 5: p_nvfp4_chunk<5, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 6: p_nvfp4_chunk<6, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 7: p_nvfp4_chunk<7, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 8: p_nvfp4_chunk<8, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 10: p_nvfp4_chunk<10, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 12: p_nvfp4_chunk<12, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 14: p_nvfp4_chunk<14, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 16: p_nvfp4_chunk<16, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        default: return;
    }
}

// NJ in {2, 4, 8, 10} from the active 8-token group count (PT4 = 80 -> at most 10 M tiles), like the E4M3 arm.
template <bool SHUF, bool LUT>
__device__ __forceinline__ void p_nvfp4_run(int ntn, int k2, const uint32_t* __restrict__ t0, size_t stride_k,
                                            int lane, uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                            uint32_t s_lut_addr, float (&acc)[2][PNJ4][4]) {
    if (ntn <= 2) p_nvfp4_run_nj<SHUF, 2, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else if (ntn <= 4) p_nvfp4_run_nj<SHUF, 4, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else if (ntn <= 8) p_nvfp4_run_nj<SHUF, 8, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else p_nvfp4_run_nj<SHUF, 10, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
}

// One full NC-chunk loop for compile-time K2 in {2, 3, 4} (100% of Ling-3.3-Flash 1.60bpw routed experts; NL = 2,
// no mid/lo registers): the whole chunk loop is instantiated per K2 so the switch(k2) never lives inside the
// c = 0..NC-1 loop and ptxas does not merge the K2 = 16 register set into the hot path. PST is the cp.async ring
// depth (2 for gate/up, 3 for down) and `stage(c, buf)` issues chunk c's async copies + p_commit into slot buf;
// buf = c % PST (the caller pre-stages chunks 0..PST-2 and the loop stages chunk c + PST - 1, or commits an empty
// group on the tail so p_wait_one() keeps draining the ring to the last chunk).
template <int K2, bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_loop_k(int ntn, const uint32_t* __restrict__ trow0, size_t stride_k,
                                               int NC, int lane, uint32_t (&cur)[2], uint32_t s_lut_addr,
                                               size_t mat_off, size_t BUF, const uint8_t* xs, uint32_t xs_lane0,
                                               StageFn& stage, float (&acc)[2][PNJ4][4]) {
    int buf = 0;
    for (int c = 0; c < NC; ++c) {
        if constexpr (PST == 2) p_wait_all(); else p_wait_one();
        __syncthreads();  // chunk c landed for every thread; slot nk's previous use is done
        const int nk = c + PST - 1;
        if (nk < NC) stage(nk, nk % PST);
        else p_commit();
        const Nv4B b{reinterpret_cast<const uint32_t*>(xs + (size_t)buf * BUF + mat_off)};
        const uint32_t xsl = xs_lane0 + (uint32_t)(buf * BUF + mat_off);
        const uint32_t* tc = trow0 + (size_t)(c * 8) * stride_k;
        if (ntn <= 2)
            p_nvfp4_chunk<K2, SHUF, 2, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else if (ntn <= 4)
            p_nvfp4_chunk<K2, SHUF, 4, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else if (ntn <= 8)
            p_nvfp4_chunk<K2, SHUF, 8, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else
            p_nvfp4_chunk<K2, SHUF, 10, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        buf = (buf + 1 == PST) ? 0 : buf + 1;
    }
}

// Cold generic NC-chunk loop (runtime k2: K2 >= 5, or SHUF = false kernels).
template <bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_loop_dyn(int ntn, int k2, const uint32_t* __restrict__ trow0,
                                                 size_t stride_k, int NC, int lane, uint32_t (&cur)[2],
                                                 uint32_t s_lut_addr, size_t mat_off, size_t BUF,
                                                 const uint8_t* xs, uint32_t xs_lane0, StageFn& stage,
                                                 float (&acc)[2][PNJ4][4]) {
    int buf = 0;
    for (int c = 0; c < NC; ++c) {
        if constexpr (PST == 2) p_wait_all(); else p_wait_one();
        __syncthreads();
        const int nk = c + PST - 1;
        if (nk < NC) stage(nk, nk % PST);
        else p_commit();
        const Nv4B b{reinterpret_cast<const uint32_t*>(xs + (size_t)buf * BUF + mat_off)};
        const uint32_t xsl = xs_lane0 + (uint32_t)(buf * BUF + mat_off);
        p_nvfp4_run<SHUF, LUT>(ntn, k2, trow0 + (size_t)(c * 8) * stride_k, stride_k, lane, cur, c + 1 < NC, b,
                               xsl, s_lut_addr, acc);
        buf = (buf + 1 == PST) ? 0 : buf + 1;
    }
}

// K2 dispatch hoisted OUTSIDE the chunk loop: K2 in {2, 3, 4} with SHUF get their own specialized loop.
template <bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_run_all(int ntn, int k2, const uint32_t* __restrict__ trow0,
                                                size_t stride_k, int NC, int lane, uint32_t (&cur)[2],
                                                uint32_t s_lut_addr, size_t mat_off, size_t BUF,
                                                const uint8_t* xs, uint32_t xs_lane0, StageFn& stage,
                                                float (&acc)[2][PNJ4][4]) {
    if constexpr (SHUF) {
        if (k2 == 2) {
            p_nvfp4_loop_k<2, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                              xs_lane0, stage, acc);
            return;
        }
        if (k2 == 3) {
            p_nvfp4_loop_k<3, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                              xs_lane0, stage, acc);
            return;
        }
        if (k2 == 4) {
            p_nvfp4_loop_k<4, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                              xs_lane0, stage, acc);
            return;
        }
    }
    p_nvfp4_loop_dyn<SHUF, LUT, PST>(ntn, k2, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                     xs_lane0, stage, acc);
}

// Prime cur[0], cur[1] with k16 rows 0 and 1 of the warp's column-tile pair (SHUF K2 = 2, 3, 4 only).
template <bool SHUF>
__device__ __forceinline__ void p_nvfp4_prime(int k2, const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                              uint32_t (&cur)[2]) {
    cur[0] = 0u;
    cur[1] = 0u;
    if constexpr (SHUF) {
        switch (k2) {
            case 2: { constexpr int NW = GeoK<2>::NW;
                      if (lane < 2 * NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            case 3: { constexpr int NW = GeoK<3>::NW;
                      if (lane < 2 * NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            case 4: { constexpr int NW = GeoK<4>::NW;
                      if (lane < 2 * NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            default: return;
        }
    }
}

// Per-16-k E2M1 quantizer of four fp32 values (a 4-lane quad = one 16-k block, same convention as the dense NVFP4
// arm: amax over the 16 values, UE4M3 scale = cvt_e4m3(amax / 6), code = cvt_e2m1(v / sd)). Returns the two E2M1x2
// bytes (low byte = first pair) and the scale code.
__device__ __forceinline__ uint32_t p_quant4_e2m1(const float (&v)[4], uint32_t& scode) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    scode = (uint32_t)__nv_cvt_float_to_fp8(amax * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)scode, __NV_E4M3)));
    const float qmul = (sd > 0.f) ? (1.0f / sd) : 0.f;
    return p_cvt_e2m1x2(v[0] * qmul, v[1] * qmul) | (p_cvt_e2m1x2(v[2] * qmul, v[3] * qmul) << 8);
}

// NVFP4 rotate, H == 4096 (register-resident, same rotation and fp16 rounding as ling_p_rotate_fp8_h4096_kernel):
// xr4 [E][2][H/2] packed E2M1 + xr4s [E][2][H/16] UE4M3 block scales + rs [E][2] row max-abs. Each warp's 128-wide
// k block splits into eight 16-k blocks, one per 4-lane quad (accumulating the exact per-block max-abs in two
// shfl_xor steps), so the packed 2-byte stores stay 64 B a warp.
__global__ void __launch_bounds__(256) ling_p_rotate_nvfp4_h4096_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ s_tok, const int* __restrict__ s_exp,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, uint8_t* __restrict__ xr4,
    uint8_t* __restrict__ xr4s, float* __restrict__ rs, int E) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = blockIdx.x;
    if (p >= E) return;
    const int e = s_exp[p], tok = s_tok[p];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const __nv_bfloat16* xrow = x + (size_t)tok * H;
    uint32_t gs[4][2], us[4][2];
    float mg = 0.f, mu = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kb = w + 8 * i;
        const int k = kb * 128 + 4 * lane;
        float v[4], a[4], b[4], g4[4], u4[4];
        ld_bf16x4_g(xrow + k, v);
        ld_f16x4(sg + k, g4);
        ld_f16x4(su + k, u4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = v[j] * g4[j];
            b[j] = v[j] * u4[j];
        }
        had128(a, lane);
        had128(b, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] *= RS128;
            b[j] *= RS128;
            mg = fmaxf(mg, fabsf(a[j]));
            mu = fmaxf(mu, fabsf(b[j]));
        }
        gs[i][0] = h2u(a[0], a[1]);
        gs[i][1] = h2u(a[2], a[3]);
        us[i][0] = h2u(b[0], b[1]);
        us[i][1] = h2u(b[2], b[3]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
        mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, o));
    }
    if (lane == 0) {
        s_max[0][w] = mg;
        s_max[1][w] = mu;
    }
    __syncthreads();
    float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        amg = fmaxf(amg, s_max[0][i]);
        amu = fmaxf(amu, s_max[1][i]);
    }
    amg = __half2float(__float2half_rn(amg));
    amu = __half2float(__float2half_rn(amu));
    if (threadIdx.x == 0) {
        rs[(size_t)p * 2 + 0] = amg;
        rs[(size_t)p * 2 + 1] = amu;
    }
    const float ig = 448.f / fmaxf(amg, 1e-30f);
    const float iu = 448.f / fmaxf(amu, 1e-30f);
    uint8_t* og = xr4 + (size_t)p * 2 * (H / 2);
    uint8_t* ou = og + H / 2;
    uint8_t* sg4 = xr4s + (size_t)p * 2 * (H / 16);
    uint8_t* su4 = sg4 + H / 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kb = w + 8 * i;
        const int k = kb * 128 + 4 * lane;
        auto quant = [&](const uint32_t (&q)[2], float inv_row, uint8_t* base4, uint8_t* bases) {
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&q[0]));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&q[1]));
            float v[4] = {fa.x * inv_row, fa.y * inv_row, fb.x * inv_row, fb.y * inv_row};
            uint32_t sc;
            const uint32_t pk = p_quant4_e2m1(v, sc);
            *reinterpret_cast<uint16_t*>(base4 + k / 2) = (uint16_t)pk;
            if ((lane & 3) == 0) bases[k / 16] = (uint8_t)sc;
        };
        quant(gs[i], ig, og, sg4);
        quant(us[i], iu, ou, su4);
    }
}

// Wave 15: balanced tile-hoisted NVFP4 rotate, H == 4096 (grid = (n_tiles, 1, 1)). Each 256-thread CTA owns one
// routing tile of <= PT tokens of the same expert (t_exp/t_p0/t_n, built before the rotate launch), hoists this
// lane's 16 fp16 gSu[e] and 16 fp16 uSu[e] values ONCE into registers for every token of the tile (deleting the
// redundant suh reads of the per-sorted-slot kernel), and runs the exact ling_p_rotate_nvfp4_h4096_kernel math
// in the same operation order (same ld_bf16x4_g / ld_f16x4 / had128 / fp16 rounding / p_quant4_e2m1) ->
// bit-identical xr4 / xr4s / rs, 0 byte diffs. All slot indexing is size_t so rows = 8192 stays overflow-free.
__global__ void __launch_bounds__(256) ling_p_rotate_nvfp4_h4096_tile_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ s_tok, const int* __restrict__ t_exp,
    const int* __restrict__ t_p0, const int* __restrict__ t_n, const int* __restrict__ hdr,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, uint8_t* __restrict__ xr4,
    uint8_t* __restrict__ xr4s, float* __restrict__ rs) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    if (tile >= hdr[0]) return;
    const int n = t_n[tile];
    if (n <= 0) return;
    const int e = t_exp[tile], p0 = t_p0[tile];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    // Hoist this lane's 16 fp16 suh values per matrix (the raw half2 words ld_f16x4 reads) once for the whole tile.
    uint2 gh[4], uh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = (w + 8 * i) * 128 + 4 * lane;
        gh[i] = __ldg(reinterpret_cast<const uint2*>(sg + k));
        uh[i] = __ldg(reinterpret_cast<const uint2*>(su + k));
    }
    for (int q = 0; q < n; ++q) {
        const int pos = p0 + q;
        const int tok = s_tok[pos];
        const __nv_bfloat16* xrow = x + (size_t)tok * H;
        uint32_t gs[4][2], us[4][2];
        float mg = 0.f, mu = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kb = w + 8 * i;
            const int k = kb * 128 + 4 * lane;
            float v[4], a[4], b[4], g4[4], u4[4];
            ld_bf16x4_g(xrow + k, v);
            const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gh[i].x));
            const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gh[i].y));
            const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uh[i].x));
            const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uh[i].y));
            g4[0] = g0.x; g4[1] = g0.y; g4[2] = g1.x; g4[3] = g1.y;
            u4[0] = u0.x; u4[1] = u0.y; u4[2] = u1.x; u4[3] = u1.y;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = v[j] * g4[j];
                b[j] = v[j] * u4[j];
            }
            had128(a, lane);
            had128(b, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] *= RS128;
                b[j] *= RS128;
                mg = fmaxf(mg, fabsf(a[j]));
                mu = fmaxf(mu, fabsf(b[j]));
            }
            gs[i][0] = h2u(a[0], a[1]);
            gs[i][1] = h2u(a[2], a[3]);
            us[i][0] = h2u(b[0], b[1]);
            us[i][1] = h2u(b[2], b[3]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
            mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, o));
        }
        if (lane == 0) {
            s_max[0][w] = mg;
            s_max[1][w] = mu;
        }
        __syncthreads();
        float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            amg = fmaxf(amg, s_max[0][i]);
            amu = fmaxf(amu, s_max[1][i]);
        }
        amg = __half2float(__float2half_rn(amg));
        amu = __half2float(__float2half_rn(amu));
        if (threadIdx.x == 0) {
            rs[(size_t)pos * 2 + 0] = amg;
            rs[(size_t)pos * 2 + 1] = amu;
        }
        const float ig = 448.f / fmaxf(amg, 1e-30f);
        const float iu = 448.f / fmaxf(amu, 1e-30f);
        uint8_t* og = xr4 + (size_t)pos * 2 * (H / 2);
        uint8_t* ou = og + H / 2;
        uint8_t* sg4 = xr4s + (size_t)pos * 2 * (H / 16);
        uint8_t* su4 = sg4 + H / 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kb = w + 8 * i;
            const int k = kb * 128 + 4 * lane;
            auto quant = [&](const uint32_t (&qw)[2], float inv_row, uint8_t* base4, uint8_t* bases) {
                const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&qw[0]));
                const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&qw[1]));
                float v[4] = {fa.x * inv_row, fa.y * inv_row, fb.x * inv_row, fb.y * inv_row};
                uint32_t sc;
                const uint32_t pk = p_quant4_e2m1(v, sc);
                *reinterpret_cast<uint16_t*>(base4 + k / 2) = (uint16_t)pk;
                if ((lane & 3) == 0) bases[k / 16] = (uint8_t)sc;
            };
            quant(gs[i], ig, og, sg4);
            quant(us[i], iu, ou, su4);
        }
        __syncthreads();  // every thread read s_max before the next token's lane 0 rewrites it
    }
}

struct PGateUp4 {
    const int *hdr, *t_exp, *t_p0, *t_n;
    const uint64_t *gT, *gSv, *uT, *uSv, *dSu;
    const int* ktab;
    int H, I;
    int ne;
    float routed_limit, shared_limit;
    const uint8_t* xr4;     // [sorted slot][2][H/2] packed E2M1 rotated inputs
    const uint8_t* xr4s;    // [sorted slot][2][H/16] UE4M3 block scales
    const float* xr_scale;  // [sorted slot][2] row max-abs (fp16-rounded)
    uint8_t* xd4;           // [sorted slot][I/2] packed E2M1 down inputs (quantized in the epilogue)
    uint8_t* xd4s;          // [sorted slot][I/16] UE4M3 block scales
};

// The NVFP4 gate/up kernel: same block / column / warp mapping and epilogue layout as ling_p_gate_up_fp8_kernel, with
// E2M1 + packed UE4M3 activation scale staging (PKC4 = 128, PKS4 = 80 B a row, 2-stage cp.async ring = 25,600 B)
// and two m16n8k64 MMAs a staged chunk. The epilogue quantizes the post-SwiGLU / had128 activation per 16-k block
// (4-lane quad) straight into xd4 + xd4s, replacing the fp16 xd write and the ling_p_quant_xd_kernel launch.
template <bool POST_SILU, bool SHUF, bool LUT>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_gate_up_nvfp4_kernel(PGateUp4 a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mat = warp >> 2, wq = warp & 3;
    uint8_t* xs = reinterpret_cast<uint8_t*>(p_smem);  // [2 buffers][2 mats][PT4][PKS4]
    constexpr int BUF = 2 * PT4 * PKS4;
    // LUT (Wave 15): ONE 512-byte shared table: constant-scale CB_MUL1 -> E2M1 at +0..255, code << 4 at
    // +256..511, addressed by a single 32-bit shared-window address (ld.shared.u8, no generic pointer).
    __shared__ __align__(16) uint8_t s_lut[512];
    if constexpr (LUT) {
        if (threadIdx.x < 256) {
            const uint8_t c = kMul1E2m1Lut[threadIdx.x];
            s_lut[threadIdx.x] = c;
            s_lut[256 + threadIdx.x] = (uint8_t)(c << 4);
        }
        __syncthreads();
    }
    const uint32_t s_lut_addr = (uint32_t)__cvta_generic_to_shared(s_lut);
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const size_t nwb = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.I >> 4) * nwb;
    const int nt0 = cb * 8 + wq * 2;
    const int NC = a.H / PKC4;
    const int g = lane >> 2, t = lane & 3;
    const int col = cb * 128 + 4 * lane;
    // this lane's ldmatrix row (bytes) for k-half 0: matrix i = lane / 8 is (j tile i >> 1, k half i & 1),
    // row lane % 8 of it
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS4 + ((lane >> 3) & 1) * 16);
    for (int sub = 0; sub < total_n; sub += PT4) {
        const int p0 = p0_base + sub;
        const int n = min(PT4, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            // E2M1 data: 64 B a row = 4 x 16 B async copies; rows >= n are zero-filled
            for (int u = threadIdx.x; u < 2 * PT4 * 4; u += PW * 32) {
                const int r = u >> 2, q = u & 3;
                const int um = (r >= PT4);
                const int tk = um ? (r - PT4) : r;
                const bool in = tk < n;
                const uint8_t* src = a.xr4 + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * (a.H / 2) +
                                     (size_t)c * (PKC4 / 2) + q * 16;
                p_cp16(xs + (size_t)buf * BUF + (size_t)r * PKS4 + q * 16, src, in);
            }
            // UE4M3 block scales: 8 B a row, staged at +64 (words 16, 17) instead of global loads in the j loop
            for (int r = threadIdx.x; r < 2 * PT4; r += PW * 32) {
                const int um = (r >= PT4);
                const int tk = um ? (r - PT4) : r;
                const bool in = tk < n;
                const uint8_t* ssrc = a.xr4s + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * (a.H / 16) +
                                      (size_t)c * 8;
                p_cp8(xs + (size_t)buf * BUF + (size_t)r * PKS4 + 64, ssrc, in);
            }
            p_commit();
        };
        float acc[2][PNJ4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int j = 0; j < PNJ4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;
        stage(0, 0);
        const uint32_t* trow0 = Tm + (size_t)nt0 * nwb;
        uint32_t cur[2];
        p_nvfp4_prime<SHUF>(bits, trow0, stride_k, lane, cur);
        p_nvfp4_run_all<SHUF, LUT, 2>(ntn, bits, trow0, stride_k, NC, lane, cur, s_lut_addr,
                                      (size_t)mat * PT4 * PKS4, BUF, xs, xs_lane0, stage, acc);
        __syncthreads();

        // epilogue in PT4 / ET = 5 passes of ET = 16 tokens (2 M tiles each): [2][16][POS] floats = 16,896 B
        float* outs = reinterpret_cast<float*>(p_smem);
        constexpr int ET = 16;
        constexpr int HNJ = ET / 8;
        constexpr int NPASS = PT4 / ET;
        float sg[4], sv[4], sd[4];
        ld_f16x4(reinterpret_cast<const half*>(a.gSv[e]) + col, sg);
        ld_f16x4(reinterpret_cast<const half*>(a.uSv[e]) + col, sv);
        ld_f16x4(reinterpret_cast<const half*>(a.dSu[e]) + col, sd);
#pragma unroll
        for (int hh = 0; hh < NPASS; ++hh) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int jj = 0; jj < HNJ; ++jj) {
                    const int j = hh * HNJ + jj;
                    if (j < ntn) {
                        const int c = wq * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                        float* o = outs + ((size_t)mat * ET + tk) * POS + c;
                        o[0] = acc[m][j][0];
                        o[POS] = acc[m][j][1];
                        o[8] = acc[m][j][2];
                        o[POS + 8] = acc[m][j][3];
                    }
                }
            __syncthreads();
            const int nh = min(ET, n - hh * ET);
            for (int tk = warp; tk < nh; tk += PW) {
                float vg[4], vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] = outs[(size_t)tk * POS + 4 * lane + i];
                    vu[i] = outs[((size_t)ET + tk) * POS + 4 * lane + i];
                }
                const size_t slot = (size_t)(p0 + hh * ET + tk);
                const float fsg = a.xr_scale[slot * 2 + 0] * NVFP4_XINV;
                const float fsu = a.xr_scale[slot * 2 + 1] * NVFP4_XINV;
                had128(vg, lane);
                had128(vu, lane);
                float act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float gv = vg[i] * RS128 * sg[i] * fsg;
                    float uv = vu[i] * RS128 * sv[i] * fsu;
                    if constexpr (!POST_SILU) {
                        if (limit > 0.0f) {
                            gv = fminf(gv, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                    } else {
                        float sl = gv / (1.f + __expf(-gv));
                        if (limit > 0.0f) {
                            sl = fminf(sl, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = sl * uv * sd[i];
                    }
                }
                had128(act, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) act[i] *= RS128 * NVFP4_XD_SCALE;
                uint32_t sc;
                const uint32_t pk = p_quant4_e2m1(act, sc);
                *reinterpret_cast<uint16_t*>(a.xd4 + slot * (a.I / 2) + (col / 2)) = (uint16_t)pk;
                if ((lane & 3) == 0) a.xd4s[slot * (a.I / 16) + (col / 16)] = (uint8_t)sc;
            }
            __syncthreads();
        }
    }
}

struct PDown4 {
    const int *hdr, *t_exp, *t_p0, *t_n;
    const uint64_t *dT, *dSv;
    const int* ktab;
    __nv_bfloat16* y16;     // [sorted slot][H] bf16 outputs (first half of the fp32 y buffer)
    int H, I;
    const uint8_t* xd4;     // [sorted slot][I/2] packed E2M1 down inputs
    const uint8_t* xd4s;    // [sorted slot][I/16] UE4M3 block scales
};

// The NVFP4 down kernel: same mapping / epilogue as ling_p_down_fp8_kernel over the E2M1 xd4 rows (PKC4 = 128,
// PKS4 = 80 B a row, 3-stage cp.async ring PST4_DN = 3 -> 19,200 B with p_wait_one() overlapping the next chunk's
// copies 100% with the MMAs, UE4M3 activation scales staged at +64), m16n8k64 MMAs, bf16 outputs (the activation
// scale is already folded into the stored UE4M3 codes, so no xd_scale factor).
template <bool SHUF, bool LUT>
__global__ void __launch_bounds__(PW * 32, 2) ling_p_down_nvfp4_kernel(PDown4 a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint8_t* xs = reinterpret_cast<uint8_t*>(p_smem);  // [PST4_DN buffers][PT4][PKS4]
    constexpr int BUF = PT4 * PKS4;
    // ONE 512-byte shared LUT (+0..255 code, +256..511 code << 4) addressed by a 32-bit shared address.
    __shared__ __align__(16) uint8_t s_lut[512];
    if constexpr (LUT) {
        if (threadIdx.x < 256) {
            const uint8_t c = kMul1E2m1Lut[threadIdx.x];
            s_lut[threadIdx.x] = c;
            s_lut[256 + threadIdx.x] = (uint8_t)(c << 4);
        }
        __syncthreads();
    }
    const uint32_t s_lut_addr = (uint32_t)__cvta_generic_to_shared(s_lut);
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const size_t nwb = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.H >> 4) * nwb;
    const int nt0 = cb * 16 + warp * 2;
    const int NC = a.I / PKC4;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS4 + ((lane >> 3) & 1) * 16);
    for (int sub = 0; sub < total_n; sub += PT4) {
        const int p0 = p0_base + sub;
        const int n = min(PT4, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            for (int u = threadIdx.x; u < PT4 * 4; u += PW * 32) {
                const int tk = u >> 2, q = u & 3;
                const bool in = tk < n;
                p_cp16(xs + (size_t)buf * BUF + (size_t)tk * PKS4 + q * 16,
                       a.xd4 + (size_t)(p0 + (in ? tk : 0)) * (a.I / 2) + (size_t)c * (PKC4 / 2) + q * 16, in);
            }
            for (int tk = threadIdx.x; tk < PT4; tk += PW * 32) {
                const bool in = tk < n;
                p_cp8(xs + (size_t)buf * BUF + (size_t)tk * PKS4 + 64,
                      a.xd4s + (size_t)(p0 + (in ? tk : 0)) * (a.I / 16) + (size_t)c * 8, in);
            }
            p_commit();
        };
        float acc[2][PNJ4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int j = 0; j < PNJ4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;
        // PST4_DN = 3: pre-stage chunks 0 and 1 (two cp.async groups in flight); the chunk loop waits with
        // p_wait_one() so stage c + 2 streams while chunk c computes.
        constexpr int PST4_DN = 3;
#pragma unroll
        for (int s = 0; s < PST4_DN - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        const uint32_t* trow0 = Tm + (size_t)nt0 * nwb;
        uint32_t cur[2];
        p_nvfp4_prime<SHUF>(bits, trow0, stride_k, lane, cur);
        p_nvfp4_run_all<SHUF, LUT, PST4_DN>(ntn, bits, trow0, stride_k, NC, lane, cur, s_lut_addr, 0, BUF, xs,
                                            xs_lane0, stage, acc);
        __syncthreads();

        constexpr int ET = 16;
        constexpr int HNJ = ET / 8;
        constexpr int NPASS = PT4 / ET;
        float* outs = reinterpret_cast<float*>(p_smem);  // [ET][DOS]
        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
#pragma unroll
        for (int hh = 0; hh < NPASS; ++hh) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int jj = 0; jj < HNJ; ++jj) {
                    const int j = hh * HNJ + jj;
                    if (j < ntn) {
                        const int c = warp * 32 + m * 16 + g, tk = jj * 8 + 2 * t;
                        float* o = outs + (size_t)tk * DOS + c;
                        o[0] = acc[m][j][0];
                        o[DOS] = acc[m][j][1];
                        o[8] = acc[m][j][2];
                        o[DOS + 8] = acc[m][j][3];
                    }
                }
            __syncthreads();
            const int nh = min(ET, n - hh * ET);
            for (int u = warp; u < 2 * nh; u += PW) {
                const int tk = u >> 1, hb = (u & 1) * 128;
                float v[4], sv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOS + hb + 4 * lane + i];
                const int col = cb * 256 + hb + 4 * lane;
                ld_f16x4(dsv + col, sv);
                const size_t slot = (size_t)(p0 + hh * ET + tk);
                had128(v, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= (RS128 * (1.0f / NVFP4_XD_SCALE)) * sv[i];
                st_bf16x4(a.y16 + slot * a.H + col, v);
            }
            __syncthreads();
        }
    }
}

// ==================================================================================================================
// PT = 128 one-tile-a-warp NVFP4 prefill (REXL3_LING_FMOE_NVFP4_PT128, default ON when REXL3_LING_FMOE_PREFILL_NVFP4=1;
// =0 rolls back to the PT = 80 kernels above). Mirrors the PT = 128 FP8 arm: a 512-thread gate/up block (8 gate + 8 up
// warps) and a 512-thread down block (16 warps) each own ONE 16-column weight tile a warp, so acc[PNJ128][4] = 64 float
// regs (down from 80) keeps the register file at STACK: 0 with 16 warps/SM, one weight dequant feeds 2 * NJ QMMAs, and
// 128-token tiles stop PT = 80 splitting 81..128-token experts into two weight passes. 2-stage cp.async ring gate/up:
// 2 x 2 x 128 x 80 = 40,960 B (+ 512 B LUT = 41,472 B <= 48 KiB default cap -> full 52 KiB L1); 3-stage p_wait_one()
// ring down: 3 x 128 x 80 = 30,720 B (+ 512 B LUT <= 48 KiB). Epilogues: gate/up 4 passes x HT128 = 32 rows
// ([2][32][POS] = 33,792 B <= 40,960 B), down 8 passes x ET = 16 rows ([16][DOS] = 16,640 B <= 30,720 B).
// ------------------------------------------------------------------------------------------------------------------
constexpr int PNJ128 = PT128 / 8;  // 16 M tiles an NVFP4 PT128 tile fills

// The single-tile (m = 0 only) twin of p_nvfp4_chunk: one 16-column weight tile a warp over the PT128 tiles, so the
// chunk decodes ONE tile pair per sub (afr[4] live instead of afr[2][4]) and accumulates into acc[PNJ128][4] = 64 regs.
// NJ dispatch (2/4/8/12/16 from ntn = ceil(n / 8)): no dead QMMAs on short experts.
template <int K2, bool SHUF, int NJ, bool LUT>
__device__ __forceinline__ void p_nvfp4_1tile_chunk(const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                                    uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                                    uint32_t s_lut_addr, float (&acc)[PNJ128][4]) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    constexpr bool SHUF_ARM = SHUF && (K2 == 2 || K2 == 3 || K2 == 4);
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
    const int g = lane >> 2, t = lane & 3;
    const uint32_t s01 = (uint32_t)t | (((uint32_t)t + 4u) << 4);
    const uint32_t* xrow = b.xs;  // PKS4 / 4 = 20 words a row
    constexpr int SW = PKS4 / 4;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const uint32_t* ts = t0 + (size_t)(sub * 4) * stride_k;
        uint32_t nxt[2];
        if constexpr (SHUF_ARM) {
            const uint32_t* r2 = ts + 2 * stride_k;
            nxt[0] = lane < NW ? __ldg(r2 + lane) : 0u;
            nxt[1] = lane < NW ? __ldg(r2 + stride_k + lane) : 0u;
        }
        auto tq = [&](const uint32_t (&ww)[NL], uint32_t& gq, uint32_t& hq) -> uint32_t {
            if constexpr (LUT) {
                p_tile_q_e2m1_lut<K2>(ww, off0, gq, hq, s_lut_addr);
                return 0u;
            } else {
                uint32_t scg = 0u, sch = 0u;
                p_tile_q_e2m1<K2>(ww, off0, gq, hq, scg, sch);
                return (t == 0) ? scg : ((t == 1) ? sch : 0u);
            }
        };
        const uint32_t sbase = xsl + (uint32_t)(sub * 32);
        uint32_t afr[4];
        uint32_t sfa = 0u;
        {
            uint32_t w[NL], g0, h0, g1, h1;
            if constexpr (SHUF_ARM) {
                p_raw_words<K2>(cur[0], i0, 0, w);
                sfa = tq(w, g0, h0);
                p_raw_words<K2>(cur[1], i0, 0, w);
                sfa |= tq(w, g1, h1) << 8;
                afr[0] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                afr[1] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                p_raw_words<K2>(nxt[0], i0, 0, w);
                sfa |= tq(w, g0, h0) << 16;
                p_raw_words<K2>(nxt[1], i0, 0, w);
                sfa |= tq(w, g1, h1) << 24;
                afr[2] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                afr[3] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
            } else {
                tile_load<K2>(ts, i0, w);
                sfa = tq(w, g0, h0);
                tile_load<K2>(ts + stride_k, i0, w);
                sfa |= tq(w, g1, h1) << 8;
                afr[0] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                afr[1] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
                tile_load<K2>(ts + 2 * stride_k, i0, w);
                sfa |= tq(w, g0, h0) << 16;
                tile_load<K2>(ts + 3 * stride_k, i0, w);
                sfa |= tq(w, g1, h1) << 24;
                afr[2] = p_quad_bytes(__byte_perm(g0, g1, 0x5410), g, s01);
                afr[3] = p_quad_bytes(__byte_perm(h0, h1, 0x5410), g, s01);
            }
        }
        if constexpr (LUT) sfa = (t < 2) ? NVFP4_SFA_CONST : 0u;
#pragma unroll
        for (int jp = 0; jp < NJ / 2; ++jp) {
            uint32_t r[4];
            p_ldsm_x4(r, sbase + (uint32_t)jp * (16u * PKS4));
            const int row0 = (2 * jp) * 8 + g, row1 = (2 * jp + 1) * 8 + g;
            uint32_t sfb0 = 0u, sfb1 = 0u;
            if (t == 3) {
                sfb0 = xrow[(size_t)row0 * SW + 16 + sub];
                sfb1 = xrow[(size_t)row1 * SW + 16 + sub];
            }
            p_mma_nvfp4(acc[2 * jp], afr, r[0], r[1], sfa, sfb0);
            p_mma_nvfp4(acc[2 * jp + 1], afr, r[2], r[3], sfa, sfb1);
        }
        if constexpr (SHUF_ARM) {
            if (sub == 0 || more) {
                const uint32_t* r4 = ts + 4 * stride_k;
                cur[0] = lane < NW ? __ldg(r4 + lane) : 0u;
                cur[1] = lane < NW ? __ldg(r4 + stride_k + lane) : 0u;
            }
        }
    }
}

template <bool SHUF, int NJ, bool LUT>
__device__ __forceinline__ void p_nvfp4_1tile_run_nj(int k2, const uint32_t* __restrict__ t0, size_t stride_k, int lane,
                                                      uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                                      uint32_t s_lut_addr, float (&acc)[PNJ128][4]) {
    switch (k2) {
        case 2: p_nvfp4_1tile_chunk<2, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 3: p_nvfp4_1tile_chunk<3, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 4: p_nvfp4_1tile_chunk<4, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 5: p_nvfp4_1tile_chunk<5, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 6: p_nvfp4_1tile_chunk<6, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 7: p_nvfp4_1tile_chunk<7, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 8: p_nvfp4_1tile_chunk<8, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 10: p_nvfp4_1tile_chunk<10, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 12: p_nvfp4_1tile_chunk<12, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 14: p_nvfp4_1tile_chunk<14, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        case 16: p_nvfp4_1tile_chunk<16, SHUF, NJ, LUT>(t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc); return;
        default: return;
    }
}

// NJ in {2, 4, 8, 12, 16} from the active 8-token group count (PT128 = 128 -> at most 16 M tiles).
template <bool SHUF, bool LUT>
__device__ __forceinline__ void p_nvfp4_1tile_run(int ntn, int k2, const uint32_t* __restrict__ t0, size_t stride_k,
                                                  int lane, uint32_t (&cur)[2], bool more, const Nv4B& b, uint32_t xsl,
                                                  uint32_t s_lut_addr, float (&acc)[PNJ128][4]) {
    if (ntn <= 2) p_nvfp4_1tile_run_nj<SHUF, 2, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else if (ntn <= 4) p_nvfp4_1tile_run_nj<SHUF, 4, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else if (ntn <= 8) p_nvfp4_1tile_run_nj<SHUF, 8, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else if (ntn <= 12) p_nvfp4_1tile_run_nj<SHUF, 12, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
    else p_nvfp4_1tile_run_nj<SHUF, 16, LUT>(k2, t0, stride_k, lane, cur, more, b, xsl, s_lut_addr, acc);
}

template <int K2, bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_1tile_loop_k(int ntn, const uint32_t* __restrict__ trow0, size_t stride_k,
                                                     int NC, int lane, uint32_t (&cur)[2], uint32_t s_lut_addr,
                                                     size_t mat_off, size_t BUF, const uint8_t* xs,
                                                     uint32_t xs_lane0, StageFn& stage,
                                                     float (&acc)[PNJ128][4]) {
    int buf = 0;
    for (int c = 0; c < NC; ++c) {
        if constexpr (PST == 2) p_wait_all(); else p_wait_one();
        __syncthreads();
        const int nk = c + PST - 1;
        if (nk < NC) stage(nk, nk % PST);
        else p_commit();
        const Nv4B b{reinterpret_cast<const uint32_t*>(xs + (size_t)buf * BUF + mat_off)};
        const uint32_t xsl = xs_lane0 + (uint32_t)(buf * BUF + mat_off);
        const uint32_t* tc = trow0 + (size_t)(c * 8) * stride_k;
        if (ntn <= 2)
            p_nvfp4_1tile_chunk<K2, SHUF, 2, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else if (ntn <= 4)
            p_nvfp4_1tile_chunk<K2, SHUF, 4, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else if (ntn <= 8)
            p_nvfp4_1tile_chunk<K2, SHUF, 8, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else if (ntn <= 12)
            p_nvfp4_1tile_chunk<K2, SHUF, 12, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        else
            p_nvfp4_1tile_chunk<K2, SHUF, 16, LUT>(tc, stride_k, lane, cur, c + 1 < NC, b, xsl, s_lut_addr, acc);
        buf = (buf + 1 == PST) ? 0 : buf + 1;
    }
}

template <bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_1tile_loop_dyn(int ntn, int k2, const uint32_t* __restrict__ trow0,
                                                       size_t stride_k, int NC, int lane, uint32_t (&cur)[2],
                                                       uint32_t s_lut_addr, size_t mat_off, size_t BUF,
                                                       const uint8_t* xs, uint32_t xs_lane0, StageFn& stage,
                                                       float (&acc)[PNJ128][4]) {
    int buf = 0;
    for (int c = 0; c < NC; ++c) {
        if constexpr (PST == 2) p_wait_all(); else p_wait_one();
        __syncthreads();
        const int nk = c + PST - 1;
        if (nk < NC) stage(nk, nk % PST);
        else p_commit();
        const Nv4B b{reinterpret_cast<const uint32_t*>(xs + (size_t)buf * BUF + mat_off)};
        const uint32_t xsl = xs_lane0 + (uint32_t)(buf * BUF + mat_off);
        p_nvfp4_1tile_run<SHUF, LUT>(ntn, k2, trow0 + (size_t)(c * 8) * stride_k, stride_k, lane, cur, c + 1 < NC,
                                     b, xsl, s_lut_addr, acc);
        buf = (buf + 1 == PST) ? 0 : buf + 1;
    }
}

template <bool SHUF, bool LUT, int PST, typename StageFn>
__device__ __forceinline__ void p_nvfp4_1tile_run_all(int ntn, int k2, const uint32_t* __restrict__ trow0,
                                                      size_t stride_k, int NC, int lane, uint32_t (&cur)[2],
                                                      uint32_t s_lut_addr, size_t mat_off, size_t BUF,
                                                      const uint8_t* xs, uint32_t xs_lane0, StageFn& stage,
                                                      float (&acc)[PNJ128][4]) {
    if constexpr (SHUF) {
        if (k2 == 2) {
            p_nvfp4_1tile_loop_k<2, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                                    xs_lane0, stage, acc);
            return;
        }
        if (k2 == 3) {
            p_nvfp4_1tile_loop_k<3, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                                    xs_lane0, stage, acc);
            return;
        }
        if (k2 == 4) {
            p_nvfp4_1tile_loop_k<4, SHUF, LUT, PST>(ntn, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                                    xs_lane0, stage, acc);
            return;
        }
    }
    p_nvfp4_1tile_loop_dyn<SHUF, LUT, PST>(ntn, k2, trow0, stride_k, NC, lane, cur, s_lut_addr, mat_off, BUF, xs,
                                           xs_lane0, stage, acc);
}

// Prime cur[0], cur[1] with k16 rows 0 and 1 of the warp's SINGLE column tile (one NW-word tile row).
template <bool SHUF>
__device__ __forceinline__ void p_nvfp4_prime_1tile(int k2, const uint32_t* __restrict__ t0, size_t stride_k,
                                                    int lane, uint32_t (&cur)[2]) {
    cur[0] = 0u;
    cur[1] = 0u;
    if constexpr (SHUF) {
        switch (k2) {
            case 2: { constexpr int NW = GeoK<2>::NW;
                      if (lane < NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            case 3: { constexpr int NW = GeoK<3>::NW;
                      if (lane < NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            case 4: { constexpr int NW = GeoK<4>::NW;
                      if (lane < NW) { cur[0] = __ldg(t0 + lane); cur[1] = __ldg(t0 + stride_k + lane); }
                      return; }
            default: return;
        }
    }
}

// The PT = 128 NVFP4 gate/up kernel: grid = (I / 128, mt), block = 512 (16 warps: 0..7 gate, 8..15 up); one
// 16-column weight tile a warp (acc[PNJ128][4] = 64 floats -> STACK: 0 at 16 warps/SM). 2-stage cp.async ring
// 2 x 2 x 128 x 80 = 40,960 B stays under the 48 KiB default carveout (full 52 KiB L1); the 4-pass 32-row epilogue
// uses [2 mats][HT128][POS] = 33,792 B inside the same buffer. Writes xd4 / xd4s exactly as ling_p_gate_up_nvfp4_kernel.
template <bool POST_SILU, bool SHUF, bool LUT>
__global__ void __launch_bounds__(PWT * 32, 1) ling_p_gate_up_nvfp4_pt128_kernel(PGateUp4 a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const float limit = (e == a.ne) ? a.shared_limit : a.routed_limit;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mat = warp >> 3, wq = warp & 7;  // warps 0..7 gate, 8..15 up; one 16-col tile a warp
    uint8_t* xs = reinterpret_cast<uint8_t*>(p_smem);  // [2 stages][2 mats][PT128][PKS4]
    constexpr int BUF = 2 * PT128 * PKS4;
    __shared__ __align__(16) uint8_t s_lut[512];
    if constexpr (LUT) {
        if (threadIdx.x < 256) {
            const uint8_t c = kMul1E2m1Lut[threadIdx.x];
            s_lut[threadIdx.x] = c;
            s_lut[256 + threadIdx.x] = (uint8_t)(c << 4);
        }
        __syncthreads();
    }
    const uint32_t s_lut_addr = (uint32_t)__cvta_generic_to_shared(s_lut);
    const int bits = a.ktab[e * 3 + mat];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(mat ? a.uT[e] : a.gT[e]);
    const size_t nwb = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.I >> 4) * nwb;
    const int nt0 = cb * 8 + wq;
    const int NC = a.H / PKC4;
    const int g = lane >> 2, t = lane & 3;
    const int col = cb * 128 + 4 * lane;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS4 + ((lane >> 3) & 1) * 16);
    for (int sub = 0; sub < total_n; sub += PT128) {
        const int p0 = p0_base + sub;
        const int n = min(PT128, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            for (int u = threadIdx.x; u < 2 * PT128 * 4; u += PWT * 32) {
                const int r = u >> 2, q = u & 3;
                const int um = (r >= PT128);
                const int tk = um ? (r - PT128) : r;
                const bool in = tk < n;
                const uint8_t* src = a.xr4 + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * (a.H / 2) +
                                     (size_t)c * (PKC4 / 2) + q * 16;
                p_cp16(xs + (size_t)buf * BUF + (size_t)r * PKS4 + q * 16, src, in);
            }
            for (int r = threadIdx.x; r < 2 * PT128; r += PWT * 32) {
                const int um = (r >= PT128);
                const int tk = um ? (r - PT128) : r;
                const bool in = tk < n;
                const uint8_t* ssrc = a.xr4s + ((size_t)(p0 + (in ? tk : 0)) * 2 + um) * (a.H / 16) +
                                      (size_t)c * 8;
                p_cp8(xs + (size_t)buf * BUF + (size_t)r * PKS4 + 64, ssrc, in);
            }
            p_commit();
        };
        float acc[PNJ128][4];
#pragma unroll
        for (int j = 0; j < PNJ128; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
        stage(0, 0);
        const uint32_t* trow0 = Tm + (size_t)nt0 * nwb;
        uint32_t cur[2];
        p_nvfp4_prime_1tile<SHUF>(bits, trow0, stride_k, lane, cur);
        p_nvfp4_1tile_run_all<SHUF, LUT, 2>(ntn, bits, trow0, stride_k, NC, lane, cur, s_lut_addr,
                                            (size_t)mat * PT128 * PKS4, BUF, xs, xs_lane0, stage, acc);
        __syncthreads();

        // epilogue in four passes of HT128 = 32 tokens: [2 mats][32][POS] (33,792 B <= 40,960 B staging)
        float* outs = reinterpret_cast<float*>(p_smem);
        constexpr int HT = HT128;
        constexpr int HNJ = HT / 8;
        constexpr int NPASS = PT128 / HT;
        float sg[4], sv[4], sd[4];
        ld_f16x4(reinterpret_cast<const half*>(a.gSv[e]) + col, sg);
        ld_f16x4(reinterpret_cast<const half*>(a.uSv[e]) + col, sv);
        ld_f16x4(reinterpret_cast<const half*>(a.dSu[e]) + col, sd);
#pragma unroll
        for (int hh = 0; hh < NPASS; ++hh) {
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = wq * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + ((size_t)mat * HT + tk) * POS + c;
                    o[0] = acc[j][0];
                    o[POS] = acc[j][1];
                    o[8] = acc[j][2];
                    o[POS + 8] = acc[j][3];
                }
            }
            __syncthreads();
            const int nh = min(HT, n - hh * HT);
            for (int tk = warp; tk < nh; tk += PWT) {
                float vg[4], vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] = outs[(size_t)tk * POS + 4 * lane + i];
                    vu[i] = outs[((size_t)HT + tk) * POS + 4 * lane + i];
                }
                const size_t slot = (size_t)(p0 + hh * HT + tk);
                const float fsg = a.xr_scale[slot * 2 + 0] * NVFP4_XINV;
                const float fsu = a.xr_scale[slot * 2 + 1] * NVFP4_XINV;
                had128(vg, lane);
                had128(vu, lane);
                float act[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float gv = vg[i] * RS128 * sg[i] * fsg;
                    float uv = vu[i] * RS128 * sv[i] * fsu;
                    if constexpr (!POST_SILU) {
                        if (limit > 0.0f) {
                            gv = fminf(gv, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = gv / (1.f + __expf(-gv)) * uv * sd[i];
                    } else {
                        float sl = gv / (1.f + __expf(-gv));
                        if (limit > 0.0f) {
                            sl = fminf(sl, limit);
                            uv = fmaxf(-limit, fminf(uv, limit));
                        }
                        act[i] = sl * uv * sd[i];
                    }
                }
                had128(act, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) act[i] *= RS128 * NVFP4_XD_SCALE;
                uint32_t sc;
                const uint32_t pk = p_quant4_e2m1(act, sc);
                *reinterpret_cast<uint16_t*>(a.xd4 + slot * (a.I / 2) + (col / 2)) = (uint16_t)pk;
                if ((lane & 3) == 0) a.xd4s[slot * (a.I / 16) + (col / 16)] = (uint8_t)sc;
            }
            __syncthreads();
        }
    }
}

// The PT = 128 NVFP4 down kernel: grid = (H / 256, mt), block = 512 (16 warps), each warp owns ONE 16-column tile
// (nt0 = cb * 16 + warp, 256 columns a block; acc[PNJ128][4] = 64 floats -> STACK: 0 at 16 warps/SM). 3-stage
// p_wait_one() cp.async ring: 3 x 128 x 80 = 30,720 B (+ 512 B LUT <= 48 KiB default cap -> full 52 KiB L1); the
// 8-pass 16-row epilogue uses [16][DOS] = 16,640 B inside the same buffer. Writes y16 exactly as ling_p_down_nvfp4_kernel.
template <bool SHUF, bool LUT>
__global__ void __launch_bounds__(PWT * 32, 1) ling_p_down_nvfp4_pt128_kernel(PDown4 a) {
    extern __shared__ __align__(16) unsigned char p_smem[];
    const int cb = blockIdx.x, tile = blockIdx.y;
    if (tile >= a.hdr[0]) return;
    const int e = a.t_exp[tile], p0_base = a.t_p0[tile], total_n = a.t_n[tile];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint8_t* xs = reinterpret_cast<uint8_t*>(p_smem);  // [3 stages][PT128][PKS4]
    constexpr int BUF = PT128 * PKS4;
    __shared__ __align__(16) uint8_t s_lut[512];
    if constexpr (LUT) {
        if (threadIdx.x < 256) {
            const uint8_t c = kMul1E2m1Lut[threadIdx.x];
            s_lut[threadIdx.x] = c;
            s_lut[256 + threadIdx.x] = (uint8_t)(c << 4);
        }
        __syncthreads();
    }
    const uint32_t s_lut_addr = (uint32_t)__cvta_generic_to_shared(s_lut);
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* Tm = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const size_t nwb = 4 * (size_t)bits;
    const size_t stride_k = (size_t)(a.H >> 4) * nwb;
    const int nt0 = cb * 16 + warp;
    const int NC = a.I / PKC4;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t xs_lane0 = (uint32_t)__cvta_generic_to_shared(xs) +
                              (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * PKS4 + ((lane >> 3) & 1) * 16);
    for (int sub = 0; sub < total_n; sub += PT128) {
        const int p0 = p0_base + sub;
        const int n = min(PT128, total_n - sub);
        const int ntn = (n + 7) >> 3;
        auto stage = [&](int c, int buf) {
            for (int u = threadIdx.x; u < PT128 * 4; u += PWT * 32) {
                const int tk = u >> 2, q = u & 3;
                const bool in = tk < n;
                p_cp16(xs + (size_t)buf * BUF + (size_t)tk * PKS4 + q * 16,
                       a.xd4 + (size_t)(p0 + (in ? tk : 0)) * (a.I / 2) + (size_t)c * (PKC4 / 2) + q * 16, in);
            }
            for (int tk = threadIdx.x; tk < PT128; tk += PWT * 32) {
                const bool in = tk < n;
                p_cp8(xs + (size_t)buf * BUF + (size_t)tk * PKS4 + 64,
                      a.xd4s + (size_t)(p0 + (in ? tk : 0)) * (a.I / 16) + (size_t)c * 8, in);
            }
            p_commit();
        };
        float acc[PNJ128][4];
#pragma unroll
        for (int j = 0; j < PNJ128; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
        constexpr int PST4_DN = 3;
#pragma unroll
        for (int s = 0; s < PST4_DN - 1; ++s) {
            if (s < NC) stage(s, s);
            else p_commit();
        }
        const uint32_t* trow0 = Tm + (size_t)nt0 * nwb;
        uint32_t cur[2];
        p_nvfp4_prime_1tile<SHUF>(bits, trow0, stride_k, lane, cur);
        p_nvfp4_1tile_run_all<SHUF, LUT, PST4_DN>(ntn, bits, trow0, stride_k, NC, lane, cur, s_lut_addr, 0, BUF, xs,
                                                  xs_lane0, stage, acc);
        __syncthreads();

        constexpr int ET = 16;
        constexpr int HNJ = ET / 8;
        constexpr int NPASS = PT128 / ET;
        float* outs = reinterpret_cast<float*>(p_smem);  // [ET][DOS] (16,640 B <= 30,720 B)
        const half* dsv = reinterpret_cast<const half*>(a.dSv[e]);
#pragma unroll
        for (int hh = 0; hh < NPASS; ++hh) {
#pragma unroll
            for (int jj = 0; jj < HNJ; ++jj) {
                const int j = hh * HNJ + jj;
                if (j < ntn) {
                    const int c = warp * 16 + g, tk = jj * 8 + 2 * t;
                    float* o = outs + (size_t)tk * DOS + c;
                    o[0] = acc[j][0];
                    o[DOS] = acc[j][1];
                    o[8] = acc[j][2];
                    o[DOS + 8] = acc[j][3];
                }
            }
            __syncthreads();
            const int nh = min(ET, n - hh * ET);
            for (int u = warp; u < 2 * nh; u += PWT) {
                const int tk = u >> 1, hb = (u & 1) * 128;
                float v[4], sv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = outs[(size_t)tk * DOS + hb + 4 * lane + i];
                const int col = cb * 256 + hb + 4 * lane;
                ld_f16x4(dsv + col, sv);
                const size_t slot = (size_t)(p0 + hh * ET + tk);
                had128(v, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= (RS128 * (1.0f / NVFP4_XD_SCALE)) * sv[i];
                st_bf16x4(a.y16 + slot * a.H + col, v);
            }
            __syncthreads();
        }
    }
}

// Route, one warp a token: top-k softmax (lowest index wins ties), the shared expert as entry K with sigmoid(gate).
__global__ void __launch_bounds__(256) ling_p_route_kernel(const void* __restrict__ logits, int logits_f32,
                                                           const __nv_bfloat16* __restrict__ shared_gate,
                                                           int* __restrict__ ent_exp, float* __restrict__ ent_w,
                                                           int* __restrict__ cnt, int T, int NE, int K) {
    __shared__ float s_vk[8][16];
    __shared__ int s_ik[8][16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tok = blockIdx.x * 8 + warp;
    if (tok >= T) return;
    const int KT = K + (shared_gate ? 1 : 0);
    float l[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        l[i] = e < NE ? route_logit(logits, logits_f32, (size_t)tok * NE + e) : -INFINITY;
    }
    float* vk = s_vk[warp];
    int* ik = s_ik[warp];
    float top_v = 0.f;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (l[i] > bv) { bv = l[i]; bi = lane + 32 * i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (lane + 32 * i == bi) l[i] = -INFINITY;
        if (k == 0) top_v = bv;
        if (bi >= NE) bi = k;  // NaN-safe: keep a valid expert id
        if (lane == 0) { vk[k] = bv; ik[k] = bi; }
    }
    if (lane == 0) {
        float sum = 0.f;
        for (int k = 0; k < K; ++k) sum += expf(vk[k] - top_v);
        const float inv = 1.f / sum;
        for (int k = 0; k < K; ++k) {
            ent_exp[tok * KT + k] = ik[k];
            ent_w[tok * KT + k] = expf(vk[k] - top_v) * inv;
            atomicAdd(cnt + ik[k], 1);
        }
        if (shared_gate) {
            ent_exp[tok * KT + K] = NE;
            ent_w[tok * KT + K] = 1.f / (1.f + expf(-__bfloat162float(shared_gate[tok])));
            atomicAdd(cnt + NE, 1);
        }
    }
}

// Fusion A2: the p_scan_and_scatter_kernel body run by the LAST route-group CTA (a self-resetting arrival counter
// in hdr[1]) on this block's 256 threads: each thread covers experts e = tid, tid + 256, tid + 512, tid + 768
// (the same Hillis-Steele inclusive scan math over 1024 shared slots as the standalone kernel), then the scatter
// body over E entries. Bit-identical to the separate ling_p_scan_and_scatter_kernel launch (same prefix sums, same
// hdr[0] total, same per-entry atomicAdd slot order). `s_c`/`s_t` are the kernel's shared scan slots (the device
// function cannot allocate shared memory of its own).
__device__ void p_scan_scatter_fused(int* __restrict__ s_c, int* __restrict__ s_t,
                                     int* __restrict__ cnt, int* __restrict__ cur, int* __restrict__ eoff,
                                     int* __restrict__ t_exp, int* __restrict__ t_p0, int* __restrict__ t_n,
                                     int* __restrict__ hdr, const int* __restrict__ ent_exp,
                                     int* __restrict__ s_tok, int* __restrict__ s_exp, int* __restrict__ e_pos,
                                     int NEX, int E, int KT, int mtpc, int pt) {
    const int tid = threadIdx.x;
    for (int e = tid; e < 1024; e += 256) {
        const int c = e < NEX ? cnt[e] : 0;
        const int nt = (c + pt - 1) / pt;
        const int nw = (nt + mtpc - 1) / mtpc;  // expert-persistent work items: up to mtpc tiles each
        s_c[e] = c;
        s_t[e] = nw;
    }
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        int ac[4], bc[4], ec[4];
        int n = 0;
        for (int e = tid; e < 1024; e += 256) {
            ec[n] = e;
            ac[n] = e >= o ? s_c[e - o] : 0;
            bc[n] = e >= o ? s_t[e - o] : 0;
            ++n;
        }
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            s_c[ec[i]] += ac[i];
            s_t[ec[i]] += bc[i];
        }
        __syncthreads();
    }
    for (int e = tid; e < NEX; e += 256) {
        const int c = cnt[e];
        const int nt = (c + pt - 1) / pt;
        const int nw = (nt + mtpc - 1) / mtpc;
        const int eo = s_c[e] - c, to = s_t[e] - nw;
        eoff[e] = eo;
        cur[e] = 0;
        cnt[e] = 0;
        for (int j = 0; j < nw; ++j) {
            const int j0 = j * mtpc;
            t_exp[to + j] = e;
            t_p0[to + j] = eo + j0 * pt;
            t_n[to + j] = min(pt * mtpc, c - j0 * pt);
        }
    }
    if (tid == 0) {
        hdr[0] = s_t[1023];
        hdr[2] = 1;   // cnt is clean after this scan (zeroed for e < NEX)
    }
    __syncthreads();
    for (int i = tid; i < E; i += 256) {
        const int ex = ent_exp[i];
        const int p = eoff[ex] + atomicAdd(cur + ex, 1);
        s_tok[p] = i / KT;
        s_exp[p] = ex;
        e_pos[i] = p;
    }
}

// Route, one warp a token: the group-limited noaux_tc route (see ling_route_group_body), the shared expert as entry K.
__global__ void __launch_bounds__(256) ling_p_route_group_kernel(const void* __restrict__ logits, int logits_f32,
                                                                 const __nv_bfloat16* __restrict__ shared_gate,
                                                                 const float* __restrict__ expert_bias, float scale,
                                                                 int* __restrict__ ent_exp, float* __restrict__ ent_w,
                                                                 int* __restrict__ cnt, int T, int NE, int K, int n_group,
                                                                 int topk_group, int* __restrict__ cur,
                                                                 int* __restrict__ eoff, int* __restrict__ t_exp,
                                                                 int* __restrict__ t_p0, int* __restrict__ t_n,
                                                                 int* __restrict__ hdr, int* __restrict__ s_tok,
                                                                 int* __restrict__ s_exp, int* __restrict__ e_pos,
                                                                 int E, int KT, int NEX, int mtpc, int pt) {
    __shared__ float s_suk[8][16];
    __shared__ int s_ik[8][16];
    __shared__ bool s_last_block;
    __shared__ int s_c[1024], s_t[1024];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tok = blockIdx.x * 8 + warp;
    // Invalid tail warps (tok >= T) skip the route body but still arrive at the grid-wide barrier below, so
    // the last CTA's fused scan can use all 256 threads.
    if (tok < T) {
    float sb[16], su[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        if (e < NE) {
            const float lg = route_logit(logits, logits_f32, (size_t)tok * NE + e);
            su[i] = 1.0f / (1.0f + expf(-lg));
            sb[i] = su[i] + expert_bias[e];
        } else {
            su[i] = -INFINITY;
            sb[i] = -INFINITY;
        }
    }
    float* suk = s_suk[warp];
    int* ik = s_ik[warp];
    float gs[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float a, b;
        g2(sb[2 * g], sb[2 * g + 1], a, b);
        g_butterfly(a, b);
        gs[g] = a + b;
    }
    uint32_t sel = 0u;  // bit g: group g selected (register state)
    for (int q = 0; q < topk_group; ++q) {
        float bv = -INFINITY;
        int bg = 0x7fffffff;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            if (!(sel & (1u << g)) && (gs[g] > bv || (gs[g] == bv && g < bg))) {
                bv = gs[g];
                bg = g;
            }
        if (bg >= 8) bg = q;  // NaN-safe: never select a bogus group
        sel |= 1u << bg;
    }
    uint32_t excl = 0u;  // bit i: expert lane + 32i already picked (per-lane register state)
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        float bsu = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (excl & (1u << i)) continue;
            const int e = lane + 32 * i;
            if (e >= NE || !(sel & (1u << group_of(e)))) continue;
            const float lg = route_logit(logits, logits_f32, (size_t)tok * NE + e);
            const float su = 1.0f / (1.0f + expf(-lg));
            const float sb = su + expert_bias[e];
            if (sb > bv) { bv = sb; bsu = su; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float osu = __shfl_xor_sync(0xffffffffu, bsu, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bsu = osu;
                bi = oi;
            }
        }
        if ((bi & 31) == lane && bi < NE) excl |= 1u << (bi >> 5);
        if (bi >= NE) bi = k;  // NaN-safe: keep a valid expert id
        if (lane == 0) { suk[k] = bsu; ik[k] = bi; }
    }
    if (lane == 0) {
        float sum = 0.f;
        for (int k = 0; k < K; ++k) sum += suk[k];
        const float inv = 1.f / (sum + 1e-20f);
        for (int k = 0; k < K; ++k) {
            ent_exp[tok * KT + k] = ik[k];
            ent_w[tok * KT + k] = suk[k] * inv * scale;
            atomicAdd(cnt + ik[k], 1);
        }
        if (shared_gate) {
            ent_exp[tok * KT + K] = NE;
            ent_w[tok * KT + K] = 1.f / (1.f + expf(-__bfloat162float(shared_gate[tok])));
            atomicAdd(cnt + NE, 1);
        }
    }
    }  // if (tok < T)
    // Fused scan+scatter: the LAST CTA to finish routing (a grid-wide arrival counter in hdr[1]) runs the exact
    // p_scan_and_scatter_kernel body on this block's 256 threads, so the standalone scan launch disappears. The
    // counter is self-resetting; the host re-zeroes it every call as a guard against a failed launch leaving it
    // dirty.
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int done = atomicAdd(hdr + 1, 1);
        s_last_block = done == (int)gridDim.x - 1;
        if (s_last_block) {
            hdr[1] = 0;
        }
    }
    __syncthreads();
    if (s_last_block) {
        __threadfence();
        p_scan_scatter_fused(s_c, s_t, cnt, cur, eoff, t_exp, t_p0, t_n, hdr, ent_exp, s_tok, s_exp, e_pos, NEX, E, KT,
                             mtpc, pt);
    }
}

// Fusion A: the scan (one block of 1024: per expert the first sorted slot and its tiles; the tile table; counters back
// to zero) with the scatter body (every entry's sorted slot assignment) in the SAME CTA. The scan's eoff/cur/cnt/t_*
// writes are visible block-wide after the barrier; the atomicAdd assigns slots in the same per-entry order as the
// separate launch, and each sorted slot's values depend only on s_tok[p]/s_exp[p] (never on which slot p it was
// assigned), so downstream rows are bit-identical.
__global__ void __launch_bounds__(1024) ling_p_scan_and_scatter_kernel(int* __restrict__ cnt, int* __restrict__ cur,
                                                                       int* __restrict__ eoff, int* __restrict__ t_exp,
                                                                       int* __restrict__ t_p0, int* __restrict__ t_n,
                                                                       int* __restrict__ hdr,
                                                                       const int* __restrict__ ent_exp,
                                                                       int* __restrict__ s_tok, int* __restrict__ s_exp,
                                                                       int* __restrict__ e_pos,
                                                                       int NEX, int E, int KT, int mtpc, int pt) {
    __shared__ int s_c[1024], s_t[1024];
    const int e = threadIdx.x;
    const int c = e < NEX ? cnt[e] : 0;
    const int nt = (c + pt - 1) / pt;
    const int nw = (nt + mtpc - 1) / mtpc;
    s_c[e] = c;
    s_t[e] = nw;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int a = e >= o ? s_c[e - o] : 0, b = e >= o ? s_t[e - o] : 0;
        __syncthreads();
        s_c[e] += a;
        s_t[e] += b;
        __syncthreads();
    }
    if (e < NEX) {
        const int eo = s_c[e] - c, to = s_t[e] - nw;
        eoff[e] = eo;
        cur[e] = 0;
        cnt[e] = 0;
        for (int j = 0; j < nw; ++j) {
            const int j0 = j * mtpc;
            t_exp[to + j] = e;
            t_p0[to + j] = eo + j0 * pt;
            t_n[to + j] = min(pt * mtpc, c - j0 * pt);
        }
    }
    if (e == 1023) hdr[0] = s_t[1023];
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += 1024) {
        const int ex = ent_exp[i];
        const int p = eoff[ex] + atomicAdd(cur + ex, 1);
        s_tok[p] = i / KT;
        s_exp[p] = ex;
        e_pos[i] = p;
    }
}

// Every sorted slot's token rotated ONCE per matrix: xr[p][m][k] = fp16(H(x[tok] * suh_m[e]) / sqrt(128))[k], so the
// gate/up blocks (five column blocks a tile) only copy their rows. One block per (slot, matrix): its 8 warps split the
// 32 independent 128-wide k blocks (warp w takes kb = w, w+8, w+16, w+24), so all warps stream the SAME token row and
// expert scale rows (an 8x smaller L1 working set). Each kb is an independent 128-wide Sylvester Hadamard run wholly by
// one warp, so the output is bit-for-bit identical to one warp per entry.
__global__ void __launch_bounds__(256) ling_p_rotate_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ s_tok,
                                                            const int* __restrict__ s_exp, const uint64_t* __restrict__ gSu,
                                                            const uint64_t* __restrict__ uSu, half* __restrict__ xr, int E,
                                                            int H) {
    const int lane = threadIdx.x & 31;
    const int KB = H >> 7;
    const int p = blockIdx.x;
    if (p >= E) return;
    const int e = s_exp[p], tok = s_tok[p];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const __nv_bfloat16* xrow = x + (size_t)tok * H;
    half* dg = xr + ((size_t)p * 2) * H;
    half* du = dg + H;
    const int w = threadIdx.x >> 5;
#pragma unroll 4
    for (int kb = w; kb < KB; kb += 8) {
        const int k = kb * 128 + 4 * lane;
        float v[4], a[4], b[4], g4[4], u4[4];
        ld_bf16x4_g(xrow + k, v);
        ld_f16x4(sg + k, g4);
        ld_f16x4(su + k, u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = v[i] * g4[i];
            b[i] = v[i] * u4[i];
        }
        had128(a, lane);
        had128(b, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= RS128;
            b[i] *= RS128;
        }
        st_f16x4(dg + k, a);
        st_f16x4(du + k, b);
    }
}

// FP8 rotate: the same rotation as ling_p_rotate_kernel, staged as fp16 in shared memory ([2][H] halves = 4 * H bytes,
// 16,384 B at H = 4096), reduced to one max-abs scale per row (gate, up) and stored as e4m3 (xr8, half the DRAM traffic
// of the fp16 xr) with the row's max-abs in rs[p * 2 + m] (the exl3_linear.cu E4M3 convention: q = v * 448 / rs).
__global__ void __launch_bounds__(256) ling_p_rotate_fp8_kernel(const __nv_bfloat16* __restrict__ x,
                                                               const int* __restrict__ s_tok, const int* __restrict__ s_exp,
                                                               const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu,
                                                               __nv_fp8_storage_t* __restrict__ xr8, float* __restrict__ rs,
                                                               int E, int H) {
    extern __shared__ __align__(16) half s_rot[];   // [2][H] fp16-rounded rotated rows (gate, up)
    __shared__ float s_max[2][8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int KB = H >> 7;
    const int p = blockIdx.x;
    if (p >= E) return;
    const int e = s_exp[p], tok = s_tok[p];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const __nv_bfloat16* xrow = x + (size_t)tok * H;
    half* dg = s_rot;
    half* du = s_rot + H;
    float mg = 0.f, mu = 0.f;
#pragma unroll 4
    for (int kb = w; kb < KB; kb += 8) {
        const int k = kb * 128 + 4 * lane;
        float v[4], a[4], b[4], g4[4], u4[4];
        ld_bf16x4_g(xrow + k, v);
        ld_f16x4(sg + k, g4);
        ld_f16x4(su + k, u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = v[i] * g4[i];
            b[i] = v[i] * u4[i];
        }
        had128(a, lane);
        had128(b, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= RS128;
            b[i] *= RS128;
            mg = fmaxf(mg, fabsf(a[i]));
            mu = fmaxf(mu, fabsf(b[i]));
        }
        st_f16x4(dg + k, a);
        st_f16x4(du + k, b);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
        mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, o));
    }
    if (lane == 0) {
        s_max[0][w] = mg;
        s_max[1][w] = mu;
    }
    __syncthreads();
    float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        amg = fmaxf(amg, s_max[0][i]);
        amu = fmaxf(amu, s_max[1][i]);
    }
    amg = __half2float(__float2half_rn(amg));   // the scale is the max-abs of the fp16-rounded staged row
    amu = __half2float(__float2half_rn(amu));
    if (threadIdx.x == 0) {
        rs[(size_t)p * 2 + 0] = amg;
        rs[(size_t)p * 2 + 1] = amu;
    }
    const float ig = 448.f / fmaxf(amg, 1e-30f);
    const float iu = 448.f / fmaxf(amu, 1e-30f);
    __nv_fp8_storage_t* og = xr8 + (size_t)p * 2 * H;
    __nv_fp8_storage_t* ou = og + H;
#pragma unroll 4
    for (int kb = w; kb < KB; kb += 8) {
        const int k = kb * 128 + 4 * lane;
        const uint2 ug = *reinterpret_cast<const uint2*>(dg + k);
        const uint2 uu = *reinterpret_cast<const uint2*>(du + k);
        const float2 ga = __half22float2(*reinterpret_cast<const half2*>(&ug.x));
        const float2 gb = __half22float2(*reinterpret_cast<const half2*>(&ug.y));
        const float2 ua = __half22float2(*reinterpret_cast<const half2*>(&uu.x));
        const float2 ub = __half22float2(*reinterpret_cast<const half2*>(&uu.y));
        const uint32_t pg = (uint32_t)__nv_cvt_float_to_fp8(ga.x * ig, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(ga.y * ig, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(gb.x * ig, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(gb.y * ig, __NV_SATFINITE, __NV_E4M3) << 24);
        const uint32_t pu = (uint32_t)__nv_cvt_float_to_fp8(ua.x * iu, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(ua.y * iu, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(ub.x * iu, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(ub.y * iu, __NV_SATFINITE, __NV_E4M3) << 24);
        *reinterpret_cast<uint32_t*>(og + k) = pg;
        *reinterpret_cast<uint32_t*>(ou + k) = pu;
    }
}

// One lane's 16-point slice of the H == 4096 rotation (x * suh, had128x16, RS128 scale, row max-abs, 16 fp16-rounded
// outputs packed as 8 half2 words), fed from the lane's hoisted 8-word fp16 suh copy. The exact operation order of
// ling_p_rotate_fp8_h4096_kernel, so the expert-tile kernel below stays bit-identical.
__device__ __forceinline__ float ling_p_rot16_h4096(const __nv_bfloat16* __restrict__ xrow, int base, int lane,
                                                    const uint32_t (&sp)[8], uint32_t (&out)[8]) {
    float a[16];
#pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const int k = base + 4 * c4;
        float v[4];
        ld_bf16x4_g(xrow + k, v);
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sp[2 * c4]));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sp[2 * c4 + 1]));
        const float s4[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) a[4 * c4 + j] = v[j] * s4[j];
    }
    had128x16(a, lane);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] *= RS128;
        m = fmaxf(m, fabsf(a[j]));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = h2u(a[2 * j], a[2 * j + 1]);
    return m;
}

// Same one-lane 16-point rotation, fed from the lane's register-resident norm[tok] slice (two uint4 bf16 loads)
// instead of re-reading xrow from DRAM. Bit-identical to ling_p_rot16_h4096.
__device__ __forceinline__ float ling_p_rot16_h4096_reg(const uint4& x0, const uint4& x1, int lane,
                                                        const uint32_t (&sp)[8], uint32_t (&out)[8]) {
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float a[16];
#pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const uint32_t w0 = xw[2 * c4], w1 = xw[2 * c4 + 1];
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1));
        const float v4[4] = {v0.x, v0.y, v1.x, v1.y};
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sp[2 * c4]));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sp[2 * c4 + 1]));
        const float s4[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) a[4 * c4 + j] = v4[j] * s4[j];
    }
    had128x16(a, lane);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] *= RS128;
        m = fmaxf(m, fabsf(a[j]));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = h2u(a[2 * j], a[2 * j + 1]);
    return m;
}

// FP8 rotate, H == 4096 fast path (register-resident, 16 contiguous k a lane = two 16-byte uint4 e4m3 stores):
// 8 lanes own one 128-point block (lane 16 * (lane & 7) .. +15) and warp w owns blocks 4w .. 4w + 3, so every
// thread keeps its 16 fp16-rounded rotated values per matrix in registers (8 half2 packs each) and writes two
// 16-byte uint4 stores per matrix (32 bytes a lane vs eight 4-byte stores in the previous 4-a-lane layout), with
// the same math and the same per-row max-abs (the fp16-rounded fp32 max) as ling_p_rotate_kernel -> bit-identical
// xr8 / rs.
__global__ void __launch_bounds__(256) ling_p_rotate_fp8_h4096_kernel(const __nv_bfloat16* __restrict__ x,
                                                                     const int* __restrict__ s_tok,
                                                                     const int* __restrict__ s_exp,
                                                                     const uint64_t* __restrict__ gSu,
                                                                     const uint64_t* __restrict__ uSu,
                                                                     __nv_fp8_storage_t* __restrict__ xr8,
                                                                     float* __restrict__ rs, int E) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = blockIdx.x;
    if (p >= E) return;
    const int e = s_exp[p], tok = s_tok[p];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const __nv_bfloat16* xrow = x + (size_t)tok * H;
    const int base = (w * 4 + (lane >> 3)) * 128 + (lane & 7) * 16;
    uint32_t gs[8], us[8];
    float mg = 0.f, mu = 0.f;
    {
        float a[16], b[16];
#pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            const int k = base + 4 * c4;
            float v[4], g4[4], u4[4];
            ld_bf16x4_g(xrow + k, v);
            ld_f16x4(sg + k, g4);
            ld_f16x4(su + k, u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[4 * c4 + j] = v[j] * g4[j];
                b[4 * c4 + j] = v[j] * u4[j];
            }
        }
        had128x16(a, lane);
        had128x16(b, lane);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            a[j] *= RS128;
            b[j] *= RS128;
            mg = fmaxf(mg, fabsf(a[j]));
            mu = fmaxf(mu, fabsf(b[j]));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            gs[j] = h2u(a[2 * j], a[2 * j + 1]);
            us[j] = h2u(b[2 * j], b[2 * j + 1]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, o));
        mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, o));
    }
    if (lane == 0) {
        s_max[0][w] = mg;
        s_max[1][w] = mu;
    }
    __syncthreads();
    float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        amg = fmaxf(amg, s_max[0][i]);
        amu = fmaxf(amu, s_max[1][i]);
    }
    amg = __half2float(__float2half_rn(amg));
    amu = __half2float(__float2half_rn(amu));
    if (threadIdx.x == 0) {
        rs[(size_t)p * 2 + 0] = amg;
        rs[(size_t)p * 2 + 1] = amu;
    }
    const float ig = 448.f / fmaxf(amg, 1e-30f);
    const float iu = 448.f / fmaxf(amu, 1e-30f);
    __nv_fp8_storage_t* og = xr8 + (size_t)p * 2 * H;
    __nv_fp8_storage_t* ou = og + H;
    auto pack4 = [](uint32_t h0, uint32_t h1, float inv) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h1));
        return (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
               ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
    };
    const uint4 pg = make_uint4(pack4(gs[0], gs[1], ig), pack4(gs[2], gs[3], ig),
                                pack4(gs[4], gs[5], ig), pack4(gs[6], gs[7], ig));
    const uint4 pu = make_uint4(pack4(us[0], us[1], iu), pack4(us[2], us[3], iu),
                                pack4(us[4], us[5], iu), pack4(us[6], us[7], iu));
    *reinterpret_cast<uint4*>(og + base) = pg;
    *reinterpret_cast<uint4*>(ou + base) = pu;
}

// Token-centric FP8 rotate, H == 4096 (REXL3_LING_FMOE_ROT_TOKEN, default ON; =0 rolls back): ONE 256-thread CTA
// per token (grid = (T, 1, 1) — perfectly balanced across 48 SMs). Each lane loads its 16 bf16 norm[tok] values
// ONCE into two uint4 registers (8 words instead of 16 floats) and loops over the token's KT sorted slots
// (pos = e_pos[tok * KT + j], expert e = s_exp[pos]), reading only that expert's fp16 suh slice per slot. This
// deletes the 8x redundant norm[tok] DRAM reads of the per-slot kernel (~18 GB at 4K) while every slot's rotation,
// row max-abs, fp16 rounding and e4m3 quantization use the exact ling_p_rotate_fp8_h4096_kernel math and operation
// order -> bit-identical xr8 / xr_scale, 0 ulp. All slot indexing is size_t so rows = 8192 stays overflow-free.
__global__ void __launch_bounds__(256) ling_p_rotate_fp8_h4096_token_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ e_pos, const int* __restrict__ s_exp,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, __nv_fp8_storage_t* __restrict__ xr8,
    float* __restrict__ rs, int T, int KT) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int base = (w * 4 + (lane >> 3)) * 128 + (lane & 7) * 16;
    const __nv_bfloat16* xrow = x + (size_t)tok * H;
    // Load this lane's 16 bf16 norm[tok] values ONCE for every slot of the token.
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xrow + base));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xrow + base + 8));
    auto pack4 = [](uint32_t h0, uint32_t h1, float inv) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h1));
        return (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
               ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
    };
    const int* ep = e_pos + (size_t)tok * KT;
    for (int j = 0; j < KT; ++j) {
        const int pos = ep[j];
        const int e = s_exp[pos];
        const half* sg = reinterpret_cast<const half*>(gSu[e]);
        const half* su = reinterpret_cast<const half*>(uSu[e]);
        uint32_t sp[8], gs[8], us[8];
        {
            const uint4 s0 = __ldg(reinterpret_cast<const uint4*>(sg + base));
            const uint4 s1 = __ldg(reinterpret_cast<const uint4*>(sg + base + 8));
            sp[0] = s0.x; sp[1] = s0.y; sp[2] = s0.z; sp[3] = s0.w;
            sp[4] = s1.x; sp[5] = s1.y; sp[6] = s1.z; sp[7] = s1.w;
        }
        const float mg = ling_p_rot16_h4096_reg(x0, x1, lane, sp, gs);
        {
            const uint4 s0 = __ldg(reinterpret_cast<const uint4*>(su + base));
            const uint4 s1 = __ldg(reinterpret_cast<const uint4*>(su + base + 8));
            sp[0] = s0.x; sp[1] = s0.y; sp[2] = s0.z; sp[3] = s0.w;
            sp[4] = s1.x; sp[5] = s1.y; sp[6] = s1.z; sp[7] = s1.w;
        }
        const float mu = ling_p_rot16_h4096_reg(x0, x1, lane, sp, us);
        float rmg = mg, rmu = mu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            rmg = fmaxf(rmg, __shfl_xor_sync(0xffffffffu, rmg, o));
            rmu = fmaxf(rmu, __shfl_xor_sync(0xffffffffu, rmu, o));
        }
        if (lane == 0) {
            s_max[0][w] = rmg;
            s_max[1][w] = rmu;
        }
        __syncthreads();
        float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            amg = fmaxf(amg, s_max[0][k]);
            amu = fmaxf(amu, s_max[1][k]);
        }
        amg = __half2float(__float2half_rn(amg));
        amu = __half2float(__float2half_rn(amu));
        if (threadIdx.x == 0) {
            rs[(size_t)pos * 2 + 0] = amg;
            rs[(size_t)pos * 2 + 1] = amu;
        }
        const float ig = 448.f / fmaxf(amg, 1e-30f);
        const float iu = 448.f / fmaxf(amu, 1e-30f);
        __nv_fp8_storage_t* og = xr8 + (size_t)pos * 2 * H;
        __nv_fp8_storage_t* ou = og + H;
        const uint4 pg = make_uint4(pack4(gs[0], gs[1], ig), pack4(gs[2], gs[3], ig),
                                    pack4(gs[4], gs[5], ig), pack4(gs[6], gs[7], ig));
        const uint4 pu = make_uint4(pack4(us[0], us[1], iu), pack4(us[2], us[3], iu),
                                    pack4(us[4], us[5], iu), pack4(us[6], us[7], iu));
        *reinterpret_cast<uint4*>(og + base) = pg;
        *reinterpret_cast<uint4*>(ou + base) = pu;
        __syncthreads();  // every thread read s_max before the next slot's lane 0 rewrites it
    }
}

// Expert-tile hoisted FP8 rotate, H == 4096 (REXL3_LING_FMOE_ROT_EXPERT, default ON; =0 rolls back to the per-slot
// ling_p_rotate_fp8_h4096_kernel): ONE 256-thread CTA per expert work item `tile` (= blockIdx.x, mt <= 922 at 4K and
// <= 1,333 at 8K rows) instead of one CTA per sorted slot (E = 32,768 at 4K). Each lane loads its 16 fp16 gSu[e]
// values and 16 fp16 uSu[e] values ONCE into 16 uint32 registers (two 16-byte uint4 loads a matrix), then loops over
// the tile's n tokens: the routing's t_exp/t_p0/t_n partition has all slots p0 .. p0 + n - 1 of expert e contiguous,
// so the suh reads drop from E * 16 KiB to mt * 16 KiB (~50x less DRAM traffic; -35.7 GB at 4K) while every token's
// rotation, row max-abs, e4m3 quantization and uint4 stores use the exact ling_p_rotate_fp8_h4096_kernel math and
// order -> bit-identical xr8_g / xr8_u / xr_scale, 0 ulp. All slot indexing is size_t so rows = 8192 (E = 65,536)
// stays overflow-free.
__global__ void __launch_bounds__(256) ling_p_rotate_fp8_h4096_expert_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ s_tok, const int* __restrict__ t_exp,
    const int* __restrict__ t_p0, const int* __restrict__ t_n, const int* __restrict__ hdr,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, __nv_fp8_storage_t* __restrict__ xr8,
    float* __restrict__ rs) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    if (tile >= hdr[0]) return;
    const int n = t_n[tile];
    if (n <= 0) return;
    const int e = t_exp[tile], p0 = t_p0[tile];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const int base = (w * 4 + (lane >> 3)) * 128 + (lane & 7) * 16;
    // Hoist this lane's 16 fp16 suh values per matrix out of DRAM once for every token of the tile.
    uint32_t sgp[8], sup[8];
    {
        const uint4 g0 = __ldg(reinterpret_cast<const uint4*>(sg + base));
        const uint4 g1 = __ldg(reinterpret_cast<const uint4*>(sg + base + 8));
        const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(su + base));
        const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(su + base + 8));
        sgp[0] = g0.x; sgp[1] = g0.y; sgp[2] = g0.z; sgp[3] = g0.w;
        sgp[4] = g1.x; sgp[5] = g1.y; sgp[6] = g1.z; sgp[7] = g1.w;
        sup[0] = u0.x; sup[1] = u0.y; sup[2] = u0.z; sup[3] = u0.w;
        sup[4] = u1.x; sup[5] = u1.y; sup[6] = u1.z; sup[7] = u1.w;
    }
    auto pack4 = [](uint32_t h0, uint32_t h1, float inv) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h1));
        return (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
               ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
    };
    for (int i = 0; i < n; ++i) {
        const int pos = p0 + i;
        const int tok = s_tok[pos];
        const __nv_bfloat16* xrow = x + (size_t)tok * H;
        uint32_t gs[8], us[8];
        const float mg = ling_p_rot16_h4096(xrow, base, lane, sgp, gs);
        const float mu = ling_p_rot16_h4096(xrow, base, lane, sup, us);
        float rmg = mg, rmu = mu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            rmg = fmaxf(rmg, __shfl_xor_sync(0xffffffffu, rmg, o));
            rmu = fmaxf(rmu, __shfl_xor_sync(0xffffffffu, rmu, o));
        }
        if (lane == 0) {
            s_max[0][w] = rmg;
            s_max[1][w] = rmu;
        }
        __syncthreads();
        float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            amg = fmaxf(amg, s_max[0][k]);
            amu = fmaxf(amu, s_max[1][k]);
        }
        amg = __half2float(__float2half_rn(amg));
        amu = __half2float(__float2half_rn(amu));
        if (threadIdx.x == 0) {
            rs[(size_t)pos * 2 + 0] = amg;
            rs[(size_t)pos * 2 + 1] = amu;
        }
        const float ig = 448.f / fmaxf(amg, 1e-30f);
        const float iu = 448.f / fmaxf(amu, 1e-30f);
        __nv_fp8_storage_t* og = xr8 + (size_t)pos * 2 * H;
        __nv_fp8_storage_t* ou = og + H;
        const uint4 pg = make_uint4(pack4(gs[0], gs[1], ig), pack4(gs[2], gs[3], ig),
                                    pack4(gs[4], gs[5], ig), pack4(gs[6], gs[7], ig));
        const uint4 pu = make_uint4(pack4(us[0], us[1], iu), pack4(us[2], us[3], iu),
                                    pack4(us[4], us[5], iu), pack4(us[6], us[7], iu));
        *reinterpret_cast<uint4*>(og + base) = pg;
        *reinterpret_cast<uint4*>(ou + base) = pu;
        __syncthreads();  // every thread read s_max before the next token's lane 0 rewrites it
    }
}

// Balanced expert-tile hoisted FP8 rotate, H == 4096 (REXL3_LING_FMOE_ROT_TILE, default ON; =0 rolls back to the
// per-slot ling_p_rotate_fp8_h4096_kernel). ONE 256-thread CTA per routing tile `tile` = blockIdx.x from the
// t_exp/t_p0/t_n table (built by route/scan_and_scatter BEFORE the rotate launch; each tile holds n <= PT tokens of
// the SAME expert, so tiles stay balanced across the 48 SMs and label >= 922 tiles at 4K). Each lane loads its 16
// fp16 gSu[e] and 16 fp16 uSu[e] values ONCE into 16 uint32 registers (two 16-byte uint4 loads a matrix), then for
// every token of the tile loads its bf16 norm row ONCE (two uint4 loads) and runs the exact ling_p_rot16_h4096_reg
// math for gate and up. Rotation, row max-abs, fp16 rounding and e4m3 quantization use the exact
// ling_p_rotate_fp8_h4096_kernel operation order (ling_p_rot16_h4096_reg is bit-identical to ling_p_rot16_h4096)
// -> bit-identical xr8 / rs, 0 ulp. All slot indexing is size_t so rows = 8192 stays overflow-free.
__global__ void __launch_bounds__(256) ling_p_rotate_fp8_h4096_tile_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ s_tok, const int* __restrict__ t_exp,
    const int* __restrict__ t_p0, const int* __restrict__ t_n, const int* __restrict__ hdr,
    const uint64_t* __restrict__ gSu, const uint64_t* __restrict__ uSu, __nv_fp8_storage_t* __restrict__ xr8,
    float* __restrict__ rs) {
    __shared__ float s_max[2][8];
    constexpr int H = 4096;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    if (tile >= hdr[0]) return;
    const int n = t_n[tile];
    if (n <= 0) return;
    const int e = t_exp[tile], p0 = t_p0[tile];
    const half* sg = reinterpret_cast<const half*>(gSu[e]);
    const half* su = reinterpret_cast<const half*>(uSu[e]);
    const int base = (w * 4 + (lane >> 3)) * 128 + (lane & 7) * 16;
    // Hoist this lane's 16 fp16 suh values per matrix out of DRAM once for every token of the tile.
    uint32_t sgp[8], sup[8];
    {
        const uint4 g0 = __ldg(reinterpret_cast<const uint4*>(sg + base));
        const uint4 g1 = __ldg(reinterpret_cast<const uint4*>(sg + base + 8));
        const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(su + base));
        const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(su + base + 8));
        sgp[0] = g0.x; sgp[1] = g0.y; sgp[2] = g0.z; sgp[3] = g0.w;
        sgp[4] = g1.x; sgp[5] = g1.y; sgp[6] = g1.z; sgp[7] = g1.w;
        sup[0] = u0.x; sup[1] = u0.y; sup[2] = u0.z; sup[3] = u0.w;
        sup[4] = u1.x; sup[5] = u1.y; sup[6] = u1.z; sup[7] = u1.w;
    }
    auto pack4 = [](uint32_t h0, uint32_t h1, float inv) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h0));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h1));
        return (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
               ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
               ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
    };
    for (int i = 0; i < n; ++i) {
        const int pos = p0 + i;
        const int tok = s_tok[pos];
        const __nv_bfloat16* xrow = x + (size_t)tok * H;
        // Read this lane's 16 bf16 norm[tok] values ONCE for both matrices (same values ld_bf16x4_g produces).
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xrow + base));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xrow + base + 8));
        uint32_t gs[8], us[8];
        const float mg = ling_p_rot16_h4096_reg(x0, x1, lane, sgp, gs);
        const float mu = ling_p_rot16_h4096_reg(x0, x1, lane, sup, us);
        float rmg = mg, rmu = mu;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            rmg = fmaxf(rmg, __shfl_xor_sync(0xffffffffu, rmg, o));
            rmu = fmaxf(rmu, __shfl_xor_sync(0xffffffffu, rmu, o));
        }
        if (lane == 0) {
            s_max[0][w] = rmg;
            s_max[1][w] = rmu;
        }
        __syncthreads();
        float amg = s_max[0][0], amu = s_max[1][0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            amg = fmaxf(amg, s_max[0][k]);
            amu = fmaxf(amu, s_max[1][k]);
        }
        amg = __half2float(__float2half_rn(amg));
        amu = __half2float(__float2half_rn(amu));
        if (threadIdx.x == 0) {
            rs[(size_t)pos * 2 + 0] = amg;
            rs[(size_t)pos * 2 + 1] = amu;
        }
        const float ig = 448.f / fmaxf(amg, 1e-30f);
        const float iu = 448.f / fmaxf(amu, 1e-30f);
        __nv_fp8_storage_t* og = xr8 + (size_t)pos * 2 * H;
        __nv_fp8_storage_t* ou = og + H;
        const uint4 pg = make_uint4(pack4(gs[0], gs[1], ig), pack4(gs[2], gs[3], ig),
                                    pack4(gs[4], gs[5], ig), pack4(gs[6], gs[7], ig));
        const uint4 pu = make_uint4(pack4(us[0], us[1], iu), pack4(us[2], us[3], iu),
                                    pack4(us[4], us[5], iu), pack4(us[6], us[7], iu));
        *reinterpret_cast<uint4*>(og + base) = pg;
        *reinterpret_cast<uint4*>(ou + base) = pu;
        __syncthreads();  // every thread read s_max before the next token's lane 0 rewrites it
    }
}

// xd [E][I] fp16 -> xd8 [E][I] e4m3 + rs [E] max-abs (one 256-thread CTA per slot; the row is staged in I * 2 bytes of
// shared memory). The same per-row E4M3 quantize as exl3_linear.cu's quant_rows_e4m3_kernel.
__global__ void __launch_bounds__(256) ling_p_quant_xd_kernel(const half* __restrict__ xd,
                                                              __nv_fp8_storage_t* __restrict__ xd8,
                                                              float* __restrict__ rs, int E, int I) {
    extern __shared__ __align__(16) half s_row[];   // I halves
    __shared__ float sh[8];
    const int p = blockIdx.x;
    if (p >= E) return;
    const half* src = xd + (size_t)p * I;
    for (int i = threadIdx.x; i < (I >> 3); i += 256)
        *reinterpret_cast<uint4*>(s_row + i * 8) = *reinterpret_cast<const uint4*>(src + i * 8);
    __syncthreads();
    float mx = 0.f;
    for (int i = threadIdx.x * 8; i < I; i += 256 * 8)
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__half2float(s_row[i + j])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    float s = sh[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = fmaxf(s, sh[w]);
    if (threadIdx.x == 0) rs[p] = s;
    const float inv = 448.f / fmaxf(s, 1e-30f);
    __nv_fp8_storage_t* dst = xd8 + (size_t)p * I;
    for (int i = threadIdx.x * 4; i < I; i += 256 * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(s_row + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const uint32_t pk = (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
        *reinterpret_cast<uint32_t*>(dst + i) = pk;
    }
}

// Balanced expert-tile hoisted xd FP8 quantize (REXL3_LING_FMOE_QXD_TILE, default ON; =0 rolls back to the per-slot
// ling_p_quant_xd_kernel). ONE 256-thread CTA per balanced routing tile `tile` from the t_exp/t_p0/t_n table built by
// route/scan_and_scatter BEFORE this launch (each tile holds n <= PT slots of the SAME expert; ~974 tiles at 4K vs
// 36,896 per-slot CTAs). The tile's slots p0 .. p0 + n - 1 are contiguous rows of xd, so the CTA stages each row in
// shared memory and runs the EXACT ling_p_quant_xd_kernel max-abs reduction + E4M3 quantize math -> bit-identical
// xd8 / xd_scale (0 byte diffs), REG <= 64, STACK 0.
__global__ void __launch_bounds__(256) ling_p_quant_xd_tile_kernel(
    const half* __restrict__ xd, __nv_fp8_storage_t* __restrict__ xd8, float* __restrict__ rs,
    const int* __restrict__ t_p0, const int* __restrict__ t_n, const int* __restrict__ hdr, int I) {
    extern __shared__ __align__(16) half s_row[];   // I halves
    __shared__ float sh[8];
    const int tile = blockIdx.x;
    if (tile >= hdr[0]) return;
    const int n = t_n[tile];
    if (n <= 0) return;
    const int p0 = t_p0[tile];
    for (int t = 0; t < n; ++t) {
        const int p = p0 + t;
        const half* src = xd + (size_t)p * I;
        for (int i = threadIdx.x; i < (I >> 3); i += 256)
            *reinterpret_cast<uint4*>(s_row + i * 8) = *reinterpret_cast<const uint4*>(src + i * 8);
        __syncthreads();
        float mx = 0.f;
        for (int i = threadIdx.x * 8; i < I; i += 256 * 8)
#pragma unroll
            for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__half2float(s_row[i + j])));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
        __syncthreads();
        float s = sh[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) s = fmaxf(s, sh[w]);
        if (threadIdx.x == 0) rs[p] = s;
        const float inv = 448.f / fmaxf(s, 1e-30f);
        __nv_fp8_storage_t* dst = xd8 + (size_t)p * I;
        for (int i = threadIdx.x * 4; i < I; i += 256 * 4) {
            const uint2 u = *reinterpret_cast<const uint2*>(s_row + i);
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            const uint32_t pk = (uint32_t)__nv_cvt_float_to_fp8(a.x * inv, __NV_SATFINITE, __NV_E4M3) |
                                ((uint32_t)__nv_cvt_float_to_fp8(a.y * inv, __NV_SATFINITE, __NV_E4M3) << 8) |
                                ((uint32_t)__nv_cvt_float_to_fp8(b.x * inv, __NV_SATFINITE, __NV_E4M3) << 16) |
                                ((uint32_t)__nv_cvt_float_to_fp8(b.y * inv, __NV_SATFINITE, __NV_E4M3) << 24);
            *reinterpret_cast<uint32_t*>(dst + i) = pk;
        }
        __syncthreads();   // every thread finished reading s_row / sh before the next row overwrites them
    }
}

// y load for the combine kernels: fp32 on the fp16 path, bf16 (first half of the same buffer) on the FP8 path.
template <bool YBF16>
__device__ __forceinline__ void p_ld_y4(const float* __restrict__ y, size_t off, float (&v)[4]) {
    if constexpr (YBF16) {
        const uint2 u = __ldcg(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(y) + off));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const float4 x = ldcg4(y + off);
        v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w;
    }
}

// Raw 16-byte y load of one 8-column chunk: one uint4 of 8 bf16 on the BF16 path (the same `__ldcg` as before), two
// float4s on the fp32 path. Split out of p_ld_y8 so the combine kernel can issue several scattered y[pos] loads
// before converting any of them (bit-identical values, only the load issue order changes).
template <bool YBF16>
struct PY8Raw {
    uint4 u;        // YBF16: 8 bf16
    float4 f0, f1;  // fp32: 8 floats
};

template <bool YBF16>
__device__ __forceinline__ PY8Raw<YBF16> p_ld_y8_raw(const float* __restrict__ y, size_t off) {
    PY8Raw<YBF16> r;
    if constexpr (YBF16) {
        r.u = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(y) + off));
    } else {
        r.f0 = ldcg4(y + off);
        r.f1 = ldcg4(y + off + 4);
    }
    return r;
}

// The exact conversion p_ld_y8 always applied: __bfloat1622float2 on the four 32-bit bf16 pairs, direct on fp32.
template <bool YBF16>
__device__ __forceinline__ void p_unpack_y8(const PY8Raw<YBF16>& r, float (&v)[8]) {
    if constexpr (YBF16) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.u.y));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.u.z));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.u.w));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        v[4] = c.x; v[5] = c.y; v[6] = d.x; v[7] = d.y;
    } else {
        v[0] = r.f0.x; v[1] = r.f0.y; v[2] = r.f0.z; v[3] = r.f0.w;
        v[4] = r.f1.x; v[5] = r.f1.y; v[6] = r.f1.z; v[7] = r.f1.w;
    }
}

// 8-value y load (one 16-byte uint4 of 8 bf16 on the BF16 path, two float4s on the fp32 path).
template <bool YBF16>
__device__ __forceinline__ void p_ld_y8(const float* __restrict__ y, size_t off, float (&v)[8]) {
    p_unpack_y8<YBF16>(p_ld_y8_raw<YBF16>(y, off), v);
}

// out[tok] = sum over its entries in top-k order of weight * y[slot of the entry]
template <bool YBF16>
__global__ void __launch_bounds__(256) ling_p_combine_kernel(const float* __restrict__ y, const int* __restrict__ e_pos,
                                                             const float* __restrict__ ent_w, __nv_bfloat16* __restrict__ out,
                                                             int H, int KT) {
    const int tok = blockIdx.x;
    const int c = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (c >= H) return;
    const int base = tok * KT;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (KT == 9) {
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int p = __ldg(e_pos + base + k);
            const float w = __ldg(ent_w + base + k);
            float x[4];
            p_ld_y4<YBF16>(y, (size_t)p * H + c, x);
            v[0] += w * x[0]; v[1] += w * x[1]; v[2] += w * x[2]; v[3] += w * x[3];
        }
    } else {
        for (int k = 0; k < KT; ++k) {
            const int p = __ldg(e_pos + base + k);
            const float w = __ldg(ent_w + base + k);
            float x[4];
            p_ld_y4<YBF16>(y, (size_t)p * H + c, x);
            v[0] += w * x[0]; v[1] += w * x[1]; v[2] += w * x[2]; v[3] += w * x[3];
        }
    }
    st_bf16x4(out + (size_t)tok * H + c, v);
}

// Combine one 8-column chunk serially: load y[pos_k], then acc += w_k * x in ascending k order (the reference
// expression, unchanged; KT == 9 is fully unrolled as before).
template <bool YBF16>
__device__ __forceinline__ void p_comb_y8_serial(const float* __restrict__ y, const int* __restrict__ e_pos,
                                                 const float* __restrict__ ent_w, int base, int KT, int H, int c0,
                                                 float (&acc)[8]) {
    if (KT == 9) {
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int p = __ldg(e_pos + base + k);
            const float w = __ldg(ent_w + base + k);
            float x[8];
            p_ld_y8<YBF16>(y, (size_t)p * H + c0, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += w * x[i];
        }
    } else {
        for (int k = 0; k < KT; ++k) {
            const int p = __ldg(e_pos + base + k);
            const float w = __ldg(ent_w + base + k);
            float x[8];
            p_ld_y8<YBF16>(y, (size_t)p * H + c0, x);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += w * x[i];
        }
    }
}

// REXL3_LING_FMOE_COMB_MLP: issue NB = 4 scattered y[pos] loads of an 8-column chunk up front (4 independent DRAM
// burst requests in flight per lane, each a 16-byte uint4 on the BF16 path / two float4s on fp32), then convert and
// accumulate them in the exact ascending k order with the same `acc[i] += w * x[i]` expression, so the fp32 sum is
// bit-identical to p_comb_y8_serial. 4 raw chunks are 16 registers on the BF16 path (32 on fp32), keeping the
// 256-thread CTA at REG <= 72, STACK 0.
template <bool YBF16, int NB>
__device__ __forceinline__ void p_comb_y8_batch(const float* __restrict__ y, const int* __restrict__ e_pos,
                                                const float* __restrict__ ent_w, int base, int k0, int H, int c0,
                                                float (&acc)[8]) {
    int p[NB];
    float w[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        p[j] = __ldg(e_pos + base + k0 + j);
        w[j] = __ldg(ent_w + base + k0 + j);
    }
    PY8Raw<YBF16> raw[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) raw[j] = p_ld_y8_raw<YBF16>(y, (size_t)p[j] * H + c0);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        float x[8];
        p_unpack_y8<YBF16>(raw[j], x);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += w[j] * x[i];
    }
}

// 4-way batched combine over k = 0..KT-1 with a 0..3 tail (KT = 8 -> two 4-batches, KT = 9 -> 4 + 4 + 1, KT = 4 ->
// one 4-batch). Same ascending k order and fma as the serial loop.
template <bool YBF16>
__device__ __forceinline__ void p_comb_y8_mlp(const float* __restrict__ y, const int* __restrict__ e_pos,
                                              const float* __restrict__ ent_w, int base, int KT, int H, int c0,
                                              float (&acc)[8]) {
    const int nfull = KT >> 2;
#pragma unroll 1
    for (int g = 0; g < nfull; ++g) p_comb_y8_batch<YBF16, 4>(y, e_pos, ent_w, base, g * 4, H, c0, acc);
    const int k0 = nfull * 4, rem = KT - k0;
    if (rem == 3)      p_comb_y8_batch<YBF16, 3>(y, e_pos, ent_w, base, k0, H, c0, acc);
    else if (rem == 2) p_comb_y8_batch<YBF16, 2>(y, e_pos, ent_w, base, k0, H, c0, acc);
    else if (rem == 1) p_comb_y8_batch<YBF16, 1>(y, e_pos, ent_w, base, k0, H, c0, acc);
}

struct PCombEP {
    const float* y;
    const int* e_pos;
    const float* ent_w;
    __nv_bfloat16* out;        // moe_out
    const __nv_bfloat16* hidden;      // input hidden (bf16)
    __nv_bfloat16* hidden_out;        // output hidden (in place, aliases hidden)
    const float* norm_w;
    __nv_bfloat16* norm_out;
    int H, KT;
    float eps;
    const half* next_suh;     // next layer's first projection suh (fp16 [H]) or null
    half* next_xh;            // next layer's rotated input (fp16 [T][H]) or null
    int mlp;                  // REXL3_LING_FMOE_COMB_MLP: 1 = 4-way batched y loads, 0 = serial k loop
};

// Fusion B: p_combine_kernel's weight sum + glue's rmsnorm_k<true> (post-MoE residual add + next input norm) in ONE
// 256-thread CTA per token. Each thread owns 8 columns per iteration (two adjacent 4-column combine groups: c0 =
// v*8, c1 = v*8+4, exactly the separate launch's (blockIdx.y, threadIdx.x) owner pair), writes the rounded bf16
// combine codes to `out` AND stages them in shared `s_h` (same bits as the global write, so the norm pass reads them
// once instead of re-reading L2), then runs the exact rmsnorm add/accumulate in the source kernel's order and the
// exact block_sum reduction on 8 warps.
template <bool YBF16>
__global__ void __launch_bounds__(256) ling_p_combine_add_rmsnorm_kernel(PCombEP a) {
    extern __shared__ __align__(16) uint16_t s_h[];
    __shared__ float sm[8];
    const int tok = blockIdx.x;
    const int base = tok * a.KT;
    const int nvec = a.H / 8;
    float ss = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        const int c0 = v * 8;
        const size_t y0 = (size_t)tok * a.H + c0;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (a.mlp) p_comb_y8_mlp<YBF16>(a.y, a.e_pos, a.ent_w, base, a.KT, a.H, c0, acc);
        else       p_comb_y8_serial<YBF16>(a.y, a.e_pos, a.ent_w, base, a.KT, a.H, c0, acc);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]), b1 = __floats2bfloat162_rn(acc[2], acc[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]), b3 = __floats2bfloat162_rn(acc[6], acc[7]);
        uint4 u0;
        u0.x = *reinterpret_cast<uint32_t*>(&b0); u0.y = *reinterpret_cast<uint32_t*>(&b1);
        u0.z = *reinterpret_cast<uint32_t*>(&b2); u0.w = *reinterpret_cast<uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(a.out + y0) = u0;
        *reinterpret_cast<uint4*>(s_h + v * 8) = u0;
        float f[8];
        lpf_unpack8(*(const uint4*)(a.hidden + y0), f);
        const uint16_t* sh = s_h + v * 8;
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rf = lpf_bf2f(lpf_f2bf(f[i] + lpf_bf2f(sh[i])));
            f[i] = rf;
            o[i] = rf;
            ss = __fadd_rn(ss, __fmul_rn(rf, rf));
        }
        const uint4 pk = lpf_pack8(f);
        *(uint4*)(a.hidden_out + y0) = pk;
        *(uint4*)(s_h + v * 8) = pk;
    }
    ss = lpf_warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    const float inv = 1.0f / sqrtf(s / (float)a.H + a.eps);
    __syncthreads();
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], o[8];
        lpf_unpack8(*(const uint4*)(s_h + v * 8), f);
        const float4 w0 = *(const float4*)(a.norm_w + (size_t)v * 8), w1 = *(const float4*)(a.norm_w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (f[i] * inv) * wv[i];
        const uint4 pk = lpf_pack8(o);
        *(uint4*)(a.norm_out + (size_t)tok * a.H + v * 8) = pk;
        *(uint4*)(s_h + v * 8) = pk;   // the normed row for the fused next-projection rotation below
    }
    __syncthreads();
    // Fusion B2: the next layer's first projection input rotation fused into the combine epilogue: the 8 warps
    // rotate the normed row (staged in s_h) by next_suh into next_xh with the exact gb_glm_p2_rotate math
    // (bf16 -> fp32, the suh fp16 scale, the 128-point Walsh-Hadamard butterfly, HAD_SCALE, fp16 stores), so the
    // next layer's P2 GEMM skips its rotate launch. Bit-identical to a separate rotate on the norm_out row.
    if (a.next_suh && a.next_xh) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const size_t base = (size_t)tok * a.H;
        for (int blk = warp; blk < a.H / 128; blk += 8) {
            const int col = blk * 128 + 4 * lane;
            float s[4], v[4];
            const uint2 su = *reinterpret_cast<const uint2*>(a.next_suh + col);
            const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
            const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
            s[0] = sa.x; s[1] = sa.y; s[2] = sb.x; s[3] = sb.y;
            v[0] = lpf_bf2f(s_h[col]);
            v[1] = lpf_bf2f(s_h[col + 1]);
            v[2] = lpf_bf2f(s_h[col + 2]);
            v[3] = lpf_bf2f(s_h[col + 3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= s[j];
            gbx::fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
            half2 p0 = __floats2half2_rn(v[0], v[1]), p1 = __floats2half2_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(a.next_xh + base + col) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
        }
    }
}

struct PWs {
    int *hdr, *cnt, *cur, *eoff, *t_exp, *t_p0, *t_n, *ent_exp, *s_tok, *s_exp, *e_pos;
    float *ent_w, *y;
    half *xd, *xr;
    // FP8 carve-outs inside the SAME buffers (p_layout's total bytes are unchanged):
    //   xr: [emax][2][H] e4m3 xr8 | float xr_scale[emax * 2] | (spare) | [emax][I] e4m3 xd8 | float xd_scale[emax]
    //   xd: [emax][I] fp16 (gate/up still writes fp16; ling_p_quant_xd_kernel converts it into xd8)
    //   y:  [emax][H] bf16 y16 in the first half of the fp32 y buffer (p_layout) or the whole xr8 slot
    //       (pws_bind_fp8: `y`/`y16` alias `xr8`, same 2 * emax * H bytes, 100% lifetime-disjoint)
    __nv_fp8_storage_t *xr8, *xd8;
    float *xr_scale, *xd_scale;
    __nv_bfloat16 *y16;
    size_t fp8_xr_used;   // bytes of xr the FP8 carve-outs need (must be <= emax * 2 * H * 2)
    size_t total;
};

static int p_max_tiles(int entries, int nex) {
    const int upper = (entries + PT - 1) / PT + nex;
    return entries < upper ? entries : upper;
}

static size_t p_al256(size_t v) { return (v + 255) & ~(size_t)255; }

static PWs p_layout(char* base, int max_tokens, int top_k, int NE, int H, int I) {
    const int nex = NE + 1, emax = max_tokens * (top_k + 1), mt = p_max_tiles(emax, nex);
    PWs w;
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += p_al256(bytes); return p; };
    w.hdr = (int*)take(16);
    w.cnt = (int*)take((size_t)nex * 4);
    w.cur = (int*)take((size_t)nex * 4);
    w.eoff = (int*)take((size_t)nex * 4);
    w.t_exp = (int*)take((size_t)mt * 4);
    w.t_p0 = (int*)take((size_t)mt * 4);
    w.t_n = (int*)take((size_t)mt * 4);
    w.ent_exp = (int*)take((size_t)emax * 4);
    w.ent_w = (float*)take((size_t)emax * 4);
    w.s_tok = (int*)take((size_t)emax * 4);
    w.s_exp = (int*)take((size_t)emax * 4);
    w.e_pos = (int*)take((size_t)emax * 4);
    w.xd = (half*)take((size_t)emax * I * 2);
    w.xr = (half*)take((size_t)emax * 2 * H * 2);
    w.y = (float*)take((size_t)emax * H * 4);
    w.total = o;
    // FP8 carve-outs (offsets from the xr buffer's start; xr is 256-aligned, so every part stays 16-byte aligned)
    size_t xo = p_al256((size_t)emax * 2 * H);
    auto xat = [&](size_t off) -> char* { return w.xr ? reinterpret_cast<char*>(w.xr) + off : nullptr; };
    w.xr8 = reinterpret_cast<__nv_fp8_storage_t*>(w.xr);
    w.xr_scale = reinterpret_cast<float*>(xat(xo));
    xo += p_al256((size_t)emax * 2 * 4);
    w.xd8 = reinterpret_cast<__nv_fp8_storage_t*>(xat(xo));
    xo += p_al256((size_t)emax * I);
    w.xd_scale = reinterpret_cast<float*>(xat(xo));
    xo += p_al256((size_t)emax * 4);
    w.fp8_xr_used = xo;
    w.y16 = reinterpret_cast<__nv_bfloat16*>(w.y);
    return w;
}

// Compact FP8 prefill workspace layout: the routing/scan buffers and `xd` are identical to p_layout, but `xr` is
// sized to the FP8 carve-outs only (e4m3 xr8 [emax][2][H] | float xr_scale [emax * 2] | e4m3 xd8 [emax][I] |
// float xd_scale [emax], each part 256-aligned) and `y` is aliased onto the SAME bytes as `xr8` (bf16 [emax][H]
// = 2 * emax * H bytes = exactly xr8's size): `xr8` is written by the rotate kernel and only read by the gate/up
// kernel, while `y`/`y16` is only written by the down kernel (which runs after gate/up and quant_xd on the same
// stream) and read by the combine launch, so the two lifetimes are 100% disjoint. The NVFP4 arm's xr4 (emax * H)
// + xr4s (emax * H / 8) also live inside xr8 and are dead before down_nvfp4 writes y16. Removing the separate `y`
// slot saves exactly al256(emax * H * 2) bytes (288 MiB at chunk = 4096, 576 MiB at chunk = 8192).
//   (al(emax * 2 * H * 2) + al(emax * H * 4)) - (al(emax * 2 * H) + al(emax * 8) + al(emax * I) + al(emax * 4))
// Must match crates/cuda/src/ling_fmoe.rs `prefill_fp8_workspace_bytes` byte for byte.
static PWs pws_bind_fp8(char* base, int max_tokens, int top_k, int NE, int H, int I) {
    const int nex = NE + 1, emax = max_tokens * (top_k + 1), mt = p_max_tiles(emax, nex);
    PWs w;
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += p_al256(bytes); return p; };
    w.hdr = (int*)take(16);
    w.cnt = (int*)take((size_t)nex * 4);
    w.cur = (int*)take((size_t)nex * 4);
    w.eoff = (int*)take((size_t)nex * 4);
    w.t_exp = (int*)take((size_t)mt * 4);
    w.t_p0 = (int*)take((size_t)mt * 4);
    w.t_n = (int*)take((size_t)mt * 4);
    w.ent_exp = (int*)take((size_t)emax * 4);
    w.ent_w = (float*)take((size_t)emax * 4);
    w.s_tok = (int*)take((size_t)emax * 4);
    w.s_exp = (int*)take((size_t)emax * 4);
    w.e_pos = (int*)take((size_t)emax * 4);
    w.xd = (half*)take((size_t)emax * I * 2);
    const size_t xr8_b = (size_t)emax * 2 * H, xrs_b = (size_t)emax * 2 * 4;
    const size_t xd8_b = (size_t)emax * I, xds_b = (size_t)emax * 4;
    const size_t xr_tot = p_al256(xr8_b) + p_al256(xrs_b) + p_al256(xd8_b) + p_al256(xds_b);
    char* xrb = (char*)take(xr_tot);
    w.xr = (half*)xrb;
    // y (bf16 [emax][H] = emax * H * 2 bytes) aliases xr8 (emax * 2 * H bytes): same size, lifetime-disjoint.
    w.y = (float*)xrb;
    w.total = o;
    // FP8 carve-outs (offsets from the xr buffer's start; xr is 256-aligned, so every part stays 16-byte aligned)
    size_t xo = p_al256(xr8_b);
    auto xat = [&](size_t off) -> char* { return xrb ? xrb + off : nullptr; };
    w.xr8 = reinterpret_cast<__nv_fp8_storage_t*>(xrb);
    w.xr_scale = reinterpret_cast<float*>(xat(xo));
    xo += p_al256(xrs_b);
    w.xd8 = reinterpret_cast<__nv_fp8_storage_t*>(xat(xo));
    xo += p_al256(xd8_b);
    w.xd_scale = reinterpret_cast<float*>(xat(xo));
    xo += p_al256(xds_b);
    w.fp8_xr_used = xo;
    w.y16 = reinterpret_cast<__nv_bfloat16*>(w.y);
    return w;
}
}  // namespace lingfmoe_prefill

using namespace lingfmoe_prefill;

// Bytes of prefill workspace for up to max_tokens rows a call (the same layout as fmoe::prefill_workspace_bytes).
// Its contents on entry never matter (the expert counters are zeroed by the call itself), so one workspace serves
// every layer of a stream.
GB_EXPORT size_t gb_ling_fmoep_workspace_bytes(int max_tokens, int top_k, int NE, int H, int I) {
    if (max_tokens < 1 || top_k < 1 || NE < 1) return 0;
    return p_layout(nullptr, max_tokens, top_k, NE, H, I).total;
}

// Bytes of the compact FP8 prefill workspace when the FP8 path runs (pws_bind_fp8; matches ling_fmoe.rs
// prefill_fp8_workspace_bytes). A caller may pass either this or gb_ling_fmoep_workspace_bytes to
// gb_ling_fmoep_forward_with_epilogue_sz; the smaller one only works while the FP8 path is taken.
GB_EXPORT size_t gb_ling_fmoep_fp8_workspace_bytes(int max_tokens, int top_k, int NE, int H, int I) {
    if (max_tokens < 1 || top_k < 1 || NE < 1) return 0;
    return pws_bind_fp8(nullptr, max_tokens, top_k, NE, H, I).total;
}

// REXL3_LING_FMOE_PREFILL_FP8: the FP8 (e4m3 m16n8k32) prefill path, default on for __CUDA_ARCH_LIST__ >= 890
// (sm_89+); =0 runs the exact fp16 prefill path (bit-identical to the pre-FP8 behaviour). Not bit-identical to the
// fp16 path (~3-4% relative L2 from the e4m3 activation quantization and e4m3 weights).
static inline bool ling_fmoe_prefill_fp8_on() {
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 890
    static int v = -1;
    if (v < 0) v = ling_env_off("REXL3_LING_FMOE_PREFILL_FP8") ? 0 : 1;
    return v != 0;
#else
    return false;
#endif
}

// REXL3_LING_FMOE_PREFILL_NVFP4: opt-in (default 0, =1 enables) NVFP4 (E2M1 x E2M1, UE4M3 block-16 scales,
// mma.sync.m16n8k64 kind::mxf4nvf4.scale_vec::4X) prefill path, sm_120a+ only (__CUDA_ARCH_LIST__ >= 1200; the
// kernels guard every NVFP4 instruction with __CUDA_ARCH__ >= 1200 and fall back to the E4M3 arm otherwise).
// Not bit-identical to the E4M3 or fp16 paths (host-verified weight-operand cos >= 0.996 on sampled real 1.55bpw
// trellis tiles for K2 = 2..8 with the per-16-k UE4M3 weight block scales; E2M1 x E2M1 still has a ~0.991
// full-matmul format floor, so the live A/B quality gate decides).
static inline bool ling_fmoe_prefill_nvfp4_on() {
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1200
    static int v = -1;
    if (v < 0) v = ling_env_on("REXL3_LING_FMOE_PREFILL_NVFP4") ? 1 : 0;
    return v != 0;
#else
    return false;
#endif
}

// REXL3_LING_FMOE_NVFP4_LUT (default ON when REXL3_LING_FMOE_PREFILL_NVFP4=1; =0 rolls back to the Wave-14
// per-16-k amax/4.3 weight-scale NVFP4 path): the constant-scale (SFA = 0x2E2E2E2E, UE4M3 0.4375) CB_MUL1 ->
// E2M1 shared-memory LUT prefill gate/up + down kernels (p_tile_q_e2m1_lut, cos 0.993872 over all 65,536
// CB_MUL1 states) and the balanced tile-hoisted NVFP4 rotate kernel (ling_p_rotate_nvfp4_h4096_tile_kernel,
// bit-identical xr4 / xr4s / rs to ling_p_rotate_nvfp4_h4096_kernel).
static inline bool ling_fmoe_prefill_nvfp4_lut_on() {
    static int v = -1;
    if (v < 0) v = ling_env_off("REXL3_LING_FMOE_NVFP4_LUT") ? 0 : 1;
    return v != 0;
}

// REXL3_LING_FMOE_NVFP4_PT128 (unset = auto: PT=80 for T < 5120 -> 4K 1,376 tok/s, PT=128 for T >= 5120 -> 11K 1,358
// & 22K 1,413 tok/s; =1 forces PT=128; =0 forces PT=80): the PT = 128 16-warp one-tile-a-warp NVFP4 kernels.
static inline int ling_fmoe_nvfp4_pt128_mode() {
    static int v = -2;
    if (v == -2) {
        const char* s = std::getenv("REXL3_LING_FMOE_NVFP4_PT128");
        if (!s || !*s) v = -1;  // auto by chunk token count T
        else if (s[0] == '0' && s[1] == '\0') v = 0;
        else v = 1;
    }
    return v;
}
static inline bool ling_fmoe_nvfp4_pt128_for(int T) {
    const int m = ling_fmoe_nvfp4_pt128_mode();
    return (m < 0) ? (T >= 5120) : (m != 0);
}

// Prefill MoE: out [T][H] bf16 from x [T][H] bf16, router logits [T][NE] (bf16 or fp32, `logits_f32`) and the
// shared expert gated by sigmoid(shared_gate [T] bf16). Same tables as gb_fmoe_forward (ktab holds K2, 2..16).
// T <= max_tokens, NE <= 512, top_k <= 16, H % 256 == 0, I % 128 == 0. Routing and SwiGLU clamps as
// gb_fmoe_forward. Bit-identical to gb_fmoep_forward + glue::add_rmsnorm with the same arguments (the combine launch
// fuses the scan+scatter and the combine+add_rmsnorm kernels: -2 launches per call). When `norm_w` is null the
// combine launch runs alone (the plain gb_fmoep_forward equivalent, still with the scan+scatter fusion).
static int ling_fmoep_forward_impl(
    const void* x, const void* logits, int logits_f32, const void* shared_gate, const uint64_t* gT,
    const uint64_t* gSu, const uint64_t* gSv, const uint64_t* uT, const uint64_t* uSu,
    const uint64_t* uSv, const uint64_t* dT, const uint64_t* dSu, const uint64_t* dSv,
    const int* ktab, void* out, int T, int NE, int top_k, int H, int I, int max_tokens,
    void* ws, size_t ws_bytes, void* stream, const float* expert_bias, int n_group, int topk_group,
    float routed_limit, float shared_limit, float routed_scaling, int post_silu,
    const void* hidden, const float* norm_w, void* norm_out, float eps,
    const void* next_suh, void* next_xh) {
    // NE <= 512: both route kernels score 16 experts a lane (512 a warp), the grouped one 8 groups of 64
    if (T < 1 || T > max_tokens || NE < 1 || NE > 512 || top_k < 1 || top_k > 16 || H % 256 || I % 128)
        return (int)cudaErrorInvalidValue;
    const bool group = expert_bias != nullptr && n_group >= 2 && topk_group >= 1;
    if (group ? (NE % n_group != 0 || NE / n_group != 64 || topk_group > n_group)
              : (expert_bias != nullptr || n_group != 0 || topk_group != 0))
        return (int)cudaErrorInvalidValue;
    const bool fused_epi = norm_w != nullptr;
    if (fused_epi && (hidden == nullptr || norm_out == nullptr || eps <= 0.0f))
        return (int)cudaErrorInvalidValue;
    if ((next_suh == nullptr) != (next_xh == nullptr) || (next_suh && !fused_epi))
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const bool has_shared = shared_gate != nullptr;
    const int nex = NE + (has_shared ? 1 : 0), KT = top_k + (has_shared ? 1 : 0), E = T * KT;
    const int emax = max_tokens * (top_k + 1);
    const int mt = p_max_tiles(E, nex);
    const size_t smem_gu_s = (size_t)2 * 2 * PT * PKS * 2, smem_gu_e = (size_t)2 * (PT / 2) * POS * 4;
    const size_t smem_gu = smem_gu_s > smem_gu_e ? smem_gu_s : smem_gu_e;  // double-buffered staging, epilogue half
    const size_t smem_d = (size_t)2 * PT * PKS * 2, smem_d2 = (size_t)(PT / 2) * DOS * 4;  // staging, epilogue half
    const size_t smem_dn = smem_d > smem_d2 ? smem_d : smem_d2;
    // FP8 path: 2-stage cp.async ring staging is 46,080 B (gate/up, PKC8 = 128, PKS8 = 144) / 23,040 B (down);
    // gate/up is capped by the 42,240 B epilogue (46,080 B total <= 48 KiB default cap -> 2 CTAs/SM) and down by
    // the 41,600 B epilogue (staging fits inside it, zero extra shared memory). The rotate
    // kernel stages [2][H] halves (4 * H B, only on the non-H=4096 fallback; the H = 4096 kernel is register-resident)
    // and the xd quantizer [I] halves (2 * I B); both must fit the default cap for the FP8 path to be taken.
    // Slim FP8 prefill epilogues (REXL3_LING_FMOE_PF_DN_SLIM / REXL3_LING_FMOE_PF_GU_SLIM, both default ON;
    // =0 rolls back): the down epilogue stages ONE 128-column half a pass ([PT / 2][130] = 20,800 B, the 19,200 B
    // 3-stage ring fits inside it) and the gate/up kernel stages a 2-stage ring (25,600 B) with a 16-row-pass
    // epilogue ([2][16][132] = 16,896 B inside it). Both are <= 25,600 B, so 2 CTAs/SM run in a 48 KiB / 64 KiB
    // carveout with the L1 cache intact (the full kernels are 41,600 / 42,240 B: 1 CTA/SM in the 48 KiB default).
    const bool pf_dn_slim = ling_fmoe_opt_pf_dn_slim();
    const bool pf_gu_slim = ling_fmoe_opt_pf_gu_slim();
    const size_t smem_gu_slim = (size_t)2 * 2 * PT * PKS8;           // 25,600 B (PST = 2 ring)
    const size_t smem_dn_slim = (size_t)(PT / 2) * (128 + 2) * 4;    // 20,800 B ([40][130] epilogue half)
    static_assert(smem_gu_slim >= (size_t)2 * 16 * POS * 4, "slim gate/up epilogue must fit the 2-stage ring");
    static_assert(smem_dn_slim >= (size_t)PST8 * PT * PKS8, "slim down ring must fit the half-width epilogue");
    const size_t smem_gu8 = pf_gu_slim ? smem_gu_slim
                                       : (((size_t)PST8 * 2 * PT * PKS8 > smem_gu_e) ? (size_t)PST8 * 2 * PT * PKS8
                                                                                     : smem_gu_e);
    // PT = 128 FP8 arm: 2-stage ring 40,960 B gate/up (epilogue 4 x 32 tokens = 33,792 B) / 20,480 B down
    // (epilogue 16,896 B) -- both under the 48 KiB default cap.
    const size_t smem_gu128 = (size_t)PST128 * 2 * PT128 * PKS8;
    const size_t smem_dn128 = (size_t)PST128 * PT128 * PKS8;
    static_assert(smem_gu128 >= (size_t)2 * HT128 * POS * 4, "PT128 gate/up epilogue must fit the staging buffer");
    static_assert(smem_dn128 >= (size_t)HT128 * DOS128 * 4, "PT128 down epilogue must fit the staging buffer");
    const size_t smem_dn8 = pf_dn_slim ? smem_dn_slim
                                       : (((size_t)PST8 * PT * PKS8 > smem_d2) ? (size_t)PST8 * PT * PKS8 : smem_d2);
    // NVFP4 path: PT4 = PT = 80 (10 M tiles, 1 weight pass), 5-pass 16-row epilogue: gate/up [2][16][POS] = 16,896 B
    // (ring 25,600 B larger -> smem_gu4 = 25,600 B, 2 CTAs/SM in the 64 KiB carveout with 36 KiB L1), down
    // [16][DOS] = 16,640 B (3-stage ring 19,200 B larger -> 2 CTAs/SM in the 48 KiB default carveout, 52 KiB L1).
    // H == 4096 only (register-resident rotate).
    const size_t smem_gu4_ring = (size_t)2 * 2 * PT4 * PKS4, smem_gu4_epi = (size_t)2 * 16 * POS * 4;
    const size_t smem_gu4 = smem_gu4_ring > smem_gu4_epi ? smem_gu4_ring : smem_gu4_epi;
    const size_t smem_dn4_ring = (size_t)3 * PT4 * PKS4, smem_dn4_epi = (size_t)16 * DOS * 4;
    const size_t smem_dn4 = smem_dn4_ring > smem_dn4_epi ? smem_dn4_ring : smem_dn4_epi;
    // PT = 128 NVFP4 arm: 2-stage ring 2 x 2 x 128 x 80 = 40,960 B gate/up (epilogue 4 x 32 rows = 33,792 B),
    // 3-stage ring 3 x 128 x 80 = 30,720 B down (epilogue 8 x 16 rows = 16,640 B); both <= 48 KiB default cap.
    const size_t smem_gu4_128 = (size_t)2 * 2 * PT128 * PKS4;
    const size_t smem_dn4_128 = (size_t)3 * PT128 * PKS4;
    static_assert(smem_gu4_128 >= (size_t)2 * HT128 * POS * 4, "PT128 NVFP4 gate/up epilogue must fit the staging buffer");
    static_assert(smem_dn4_128 >= (size_t)16 * DOS * 4, "PT128 NVFP4 down epilogue must fit the staging buffer");
    const size_t smem_rot = (size_t)2 * H * 2, smem_qx = (size_t)I * 2;
    const bool shuf = ling_fmoe_opt_shuf();
    const bool nv4_shape = ling_fmoe_prefill_nvfp4_on() && H == 4096 && smem_gu4 <= 48 * 1024 && smem_dn4 <= 48 * 1024;
    const bool fp8_shape = ling_fmoe_prefill_fp8_on() && smem_gu8 <= 48 * 1024 && smem_dn8 <= 48 * 1024 &&
                           (H == 4096 || smem_rot <= 48 * 1024) && smem_qx <= 48 * 1024;
    const bool ybf16 = ling_fmoe_opt_prefill_y_bf16();
    const bool pf_fast = ling_fmoe_opt_pf_fast();
    const bool pf_inner = ling_fmoe_opt_pf_inner_opt();
    const bool pf_maxshm = ling_fmoe_opt_pf_maxshm();
    // Both the FP8 and the NVFP4 arms carve out the same compact pws regions, so bind the compact layout for either.
    // With REXL3_LING_FMOE_PREFILL_Y_BF16=0 the FP8 arm writes fp32 y and needs the legacy p_layout buffer.
    const bool use8 = (fp8_shape && ybf16) || nv4_shape;
    // Bind the layout against the caller's workspace size: the compact FP8 layout when the FP8 path runs (also
    // fits inside any p_layout-sized buffer), the legacy p_layout otherwise. A workspace too small for the layout
    // the call needs (e.g. the compact FP8 one while REXL3_LING_FMOE_PREFILL_FP8=0 forces the fp16 path, or
    // PREFILL_Y_BF16=0 needs the fp32 y) is refused BEFORE any launch or memset, so nothing is ever written out of
    // bounds.
    const size_t known = ws_bytes;
    PWs w;
    bool fp8 = false;
    if (known != ~(size_t)0 && use8 && known >= pws_bind_fp8(nullptr, max_tokens, top_k, NE, H, I).total) {
        w = pws_bind_fp8(static_cast<char*>(ws), max_tokens, top_k, NE, H, I);
        fp8 = true;
    } else if (use8) {
        const PWs wl = p_layout(static_cast<char*>(ws), max_tokens, top_k, NE, H, I);
        if (known != ~(size_t)0 && known < wl.total) return (int)cudaErrorInvalidValue;
        w = wl;
        fp8 = wl.fp8_xr_used <= (size_t)emax * 2 * (size_t)H * 2;
    } else {
        const PWs wl = p_layout(static_cast<char*>(ws), max_tokens, top_k, NE, H, I);
        if (known != ~(size_t)0 && known < wl.total) return (int)cudaErrorInvalidValue;
        w = wl;
        fp8 = fp8_shape && wl.fp8_xr_used <= (size_t)emax * 2 * (size_t)H * 2;
    }
    // NVFP4 carve-outs inside the E4M3 regions (44% smaller: xr4 = emax * H bytes, xr4s = emax * H / 8, both inside
    // the emax * 2 * H xr8 region; xd4 = emax * I / 2, xd4s = emax * I / 16, both inside the emax * I xd8 region).
    const bool nvfp4 = nv4_shape && fp8;
    uint8_t* xr4 = reinterpret_cast<uint8_t*>(w.xr8);
    uint8_t* xr4s = xr4 + (size_t)emax * H;
    uint8_t* xd4 = reinterpret_cast<uint8_t*>(w.xd8);
    uint8_t* xd4s = xd4 + (size_t)emax * (I / 2);
    // PT = 128 plan (REXL3_LING_FMOE_PT128 for FP8, REXL3_LING_FMOE_NVFP4_PT128 for NVFP4, both default OFF / ON
    // respectively): a 128-token tile partition with the one-tile-a-warp kernels. p_max_tiles(E, nex) is an upper
    // bound for both (ceil(c / 128) <= ceil(c / 80)), so the workspace buffers are unchanged.
    const bool nv4_pt128 = nv4_shape && fp8 && ling_fmoe_nvfp4_pt128_for(T);
    const bool pt128 = (fp8 && !nvfp4 && ling_fmoe_opt_pt128()) || nv4_pt128;
    const int plan_pt = pt128 ? PT128 : PT;
    // Expert-persistent prefill work items: only the FP8 kernels consume multi-tile items (t_n up to 4 * PT);
    // the fp16 kernels and the =0 rollback keep exactly one PT-token tile per work item.
    const int mtpc = (fp8 && ling_fmoe_opt_epersist()) ? MAX_TILES_PER_CTA : 1;
    static const cudaError_t c1a = cudaFuncSetAttribute(ling_p_gate_up_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_gu);
    if (c1a != cudaSuccess) return (int)c1a;
    static const cudaError_t c1b = cudaFuncSetAttribute(ling_p_gate_up_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_gu);
    if (c1b != cudaSuccess) return (int)c1b;
    static const cudaError_t c1c = cudaFuncSetAttribute(ling_p_gate_up_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_gu);
    if (c1c != cudaSuccess) return (int)c1c;
    static const cudaError_t c1d = cudaFuncSetAttribute(ling_p_gate_up_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_gu);
    if (c1d != cudaSuccess) return (int)c1d;
    static const cudaError_t c2a = cudaFuncSetAttribute(ling_p_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_dn);
    if (c2a != cudaSuccess) return (int)c2a;
    static const cudaError_t c2b = cudaFuncSetAttribute(ling_p_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_dn);
    if (c2b != cudaSuccess) return (int)c2b;
    // REXL3_LING_FMOE_PF_MAXSHM (default OFF; =1 opts in): the FP8 prefill gate/up (42,240 B) and down (41,600 B)
    // dynamic shared memory fit 2 CTAs/SM (84,480 B / 83,200 B <= 100 KiB) ONLY in the MaxShared carveout; the 48 KiB
    // default carveout throttles both to 1 CTA/SM. The <FAST = false> (p_bytesum_bits) instantiation gets this by
    // default, decoupled from REXL3_LING_FMOE_PF_FAST's p_pair8_gbx decode; the <FAST = true> and PT = 128
    // instantiations get it under PF_FAST. One-time per instantiation (static flag per kernel pointer).
    if (pf_maxshm) {
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, false, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, false, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, false, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, false, false>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<false, false, false>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<true, false, false>>();
        if (pf_inner) {
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, false, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, false, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, false, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, false, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<false, false, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<true, false, false, true>>();
        }
    }
    if (pf_fast) {
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<false, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<true, true, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_pt128_kernel<false, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_pt128_kernel<false, true>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_pt128_kernel<true, false>>();
        ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_pt128_kernel<true, true>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_pt128_kernel<false>>();
        ling_prefer_max_shared_carveout<ling_p_down_fp8_pt128_kernel<true>>();
        if (pf_inner) {
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, true, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, true, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, true, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, true, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<false, true, false, true>>();
            ling_prefer_max_shared_carveout<ling_p_down_fp8_kernel<true, true, false, true>>();
        }
    }
    // The slim gate/up kernel (25,600 B, default ON) fits 2 CTAs/SM (51,200 B) only in the 64 KiB carveout
    // (PreferredSharedMemoryCarveout = 65), which keeps 36 KiB of L1 instead of evicting it as MaxShared does.
    // The slim down kernel (20,800 B, 2 x = 41,600 B) already fits the 48 KiB default carveout with 52 KiB L1.
    if (pf_gu_slim) {
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, false, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, false, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, false, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, false, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, true, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, true, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, true, true>>(65);
        ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, true, true>>(65);
        if (pf_inner) {
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, false, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, false, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, false, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, false, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, false, true, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<false, true, true, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, false, true, true, true>>(65);
            ling_prefer_shared_carveout<ling_p_gate_up_fp8_kernel<true, true, true, true, true>>(65);
        }
    }
    // NVFP4 prefill gate/up (PT4 = 80, 25,600 B ring): 2 CTAs/SM (51,200 B) in the 64 KiB carveout with 36 KiB L1
    // intact. The NVFP4 down kernel (16,640 B, 2 x = 33,280 B) already fits the 48 KiB default carveout.
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<false, false, false>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<false, true, false>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<true, false, false>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<true, true, false>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<false, false, true>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<false, true, true>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<true, false, true>>(65);
    ling_prefer_shared_carveout<ling_p_gate_up_nvfp4_kernel<true, true, true>>(65);

    // The workspace may alias another mutually exclusive prefill phase in the shared prefill arena (e.g., KDA
    // prefill record or CSA attention work), so always zero both `cnt` (~2 KiB) and the arrival counter `hdr[1]`
    // before routing instead of assuming `moe_pws` remained zeroed across phases.
    const bool fused_scan = group;
    int rc = (int)cudaMemsetAsync(w.cnt, 0, (size_t)nex * sizeof(int), st);
    if (rc) return rc;
    if (fused_scan) {
        rc = (int)cudaMemsetAsync(w.hdr + 1, 0, sizeof(int), st);
        if (rc) return rc;
    }
    if (group)
        ling_p_route_group_kernel<<<(T + 7) / 8, 256, 0, st>>>(logits, logits_f32, (const __nv_bfloat16*)shared_gate,
                                                                expert_bias, routed_scaling, w.ent_exp, w.ent_w, w.cnt, T, NE,
                                                                top_k, n_group, topk_group, w.cur, w.eoff, w.t_exp,
                                                                w.t_p0, w.t_n, w.hdr, w.s_tok, w.s_exp, w.e_pos, E, KT, nex,
                                                                mtpc, plan_pt);
    else
        ling_p_route_kernel<<<(T + 7) / 8, 256, 0, st>>>(logits, logits_f32, (const __nv_bfloat16*)shared_gate,
                                                          w.ent_exp, w.ent_w, w.cnt, T, NE, top_k);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (!fused_scan) {
        ling_p_scan_and_scatter_kernel<<<1, 1024, 0, st>>>(w.cnt, w.cur, w.eoff, w.t_exp, w.t_p0, w.t_n, w.hdr,
                                                            w.ent_exp, w.s_tok, w.s_exp, w.e_pos, nex, E, KT, mtpc,
                                                            plan_pt);
        if ((rc = GB_CHECK_LAUNCH())) return rc;
    }
    if (nvfp4) {
        const bool nv4_lut = ling_fmoe_prefill_nvfp4_lut_on();
        if (nv4_lut)
            ling_p_rotate_nvfp4_h4096_tile_kernel<<<(unsigned)mt, 256, 0, st>>>(
                (const __nv_bfloat16*)x, w.s_tok, w.t_exp, w.t_p0, w.t_n, w.hdr, gSu, uSu, xr4, xr4s, w.xr_scale);
        else
            ling_p_rotate_nvfp4_h4096_kernel<<<(unsigned)E, 256, 0, st>>>((const __nv_bfloat16*)x, w.s_tok, w.s_exp,
                                                                            gSu, uSu, xr4, xr4s, w.xr_scale, E);
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        PGateUp4 ga{w.hdr, w.t_exp, w.t_p0, w.t_n, gT, gSv, uT, uSv, dSu, ktab, H, I, NE, routed_limit, shared_limit,
                    xr4, xr4s, w.xr_scale, xd4, xd4s};
        if (nv4_pt128) {
            if (post_silu) {
                if (shuf) {
                    if (nv4_lut) ling_p_gate_up_nvfp4_pt128_kernel<true, true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                    else         ling_p_gate_up_nvfp4_pt128_kernel<true, true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                } else {
                    if (nv4_lut) ling_p_gate_up_nvfp4_pt128_kernel<true, false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                    else         ling_p_gate_up_nvfp4_pt128_kernel<true, false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                }
            } else {
                if (shuf) {
                    if (nv4_lut) ling_p_gate_up_nvfp4_pt128_kernel<false, true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                    else         ling_p_gate_up_nvfp4_pt128_kernel<false, true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                } else {
                    if (nv4_lut) ling_p_gate_up_nvfp4_pt128_kernel<false, false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                    else         ling_p_gate_up_nvfp4_pt128_kernel<false, false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu4_128, st>>>(ga);
                }
            }
        } else if (post_silu) {
            if (shuf) {
                if (nv4_lut) ling_p_gate_up_nvfp4_kernel<true, true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
                else         ling_p_gate_up_nvfp4_kernel<true, true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
            } else {
                if (nv4_lut) ling_p_gate_up_nvfp4_kernel<true, false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
                else         ling_p_gate_up_nvfp4_kernel<true, false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
            }
        } else {
            if (shuf) {
                if (nv4_lut) ling_p_gate_up_nvfp4_kernel<false, true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
                else         ling_p_gate_up_nvfp4_kernel<false, true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
            } else {
                if (nv4_lut) ling_p_gate_up_nvfp4_kernel<false, false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
                else         ling_p_gate_up_nvfp4_kernel<false, false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu4, st>>>(ga);
            }
        }
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        PDown4 da{w.hdr, w.t_exp, w.t_p0, w.t_n, dT, dSv, ktab, w.y16, H, I, xd4, xd4s};
        if (nv4_pt128) {
            if (shuf) {
                if (nv4_lut) ling_p_down_nvfp4_pt128_kernel<true, true><<<dim3((unsigned)(H / 256), (unsigned)mt), PWT * 32, smem_dn4_128, st>>>(da);
                else         ling_p_down_nvfp4_pt128_kernel<true, false><<<dim3((unsigned)(H / 256), (unsigned)mt), PWT * 32, smem_dn4_128, st>>>(da);
            } else {
                if (nv4_lut) ling_p_down_nvfp4_pt128_kernel<false, true><<<dim3((unsigned)(H / 256), (unsigned)mt), PWT * 32, smem_dn4_128, st>>>(da);
                else         ling_p_down_nvfp4_pt128_kernel<false, false><<<dim3((unsigned)(H / 256), (unsigned)mt), PWT * 32, smem_dn4_128, st>>>(da);
            }
        } else if (shuf) {
            if (nv4_lut) ling_p_down_nvfp4_kernel<true, true><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn4, st>>>(da);
            else         ling_p_down_nvfp4_kernel<true, false><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn4, st>>>(da);
        } else {
            if (nv4_lut) ling_p_down_nvfp4_kernel<false, true><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn4, st>>>(da);
            else         ling_p_down_nvfp4_kernel<false, false><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn4, st>>>(da);
        }
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        if (fused_epi) {
            PCombEP ca{w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, (const __nv_bfloat16*)hidden,
                       (__nv_bfloat16*)hidden, norm_w, (__nv_bfloat16*)norm_out, H, KT, eps,
                       (const half*)next_suh, (half*)next_xh, ling_fmoe_opt_comb_mlp() ? 1 : 0};
            ling_p_combine_add_rmsnorm_kernel<true><<<T, 256, (size_t)H * 2, st>>>(ca);
        } else {
            ling_p_combine_kernel<true><<<dim3(T, (unsigned)((H + 1023) / 1024)), 256, 0, st>>>(w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, H, KT);
        }
        return GB_CHECK_LAUNCH();
    }
    if (fp8) {
        if (H == 4096) {
            if (ling_fmoe_opt_rot_token())
                ling_p_rotate_fp8_h4096_token_kernel<<<(unsigned)T, 256, 0, st>>>(
                    (const __nv_bfloat16*)x, w.e_pos, w.s_exp, gSu, uSu, w.xr8, w.xr_scale, T, KT);
            else if (ling_fmoe_opt_rot_expert())
                ling_p_rotate_fp8_h4096_expert_kernel<<<(unsigned)mt, 256, 0, st>>>(
                    (const __nv_bfloat16*)x, w.s_tok, w.t_exp, w.t_p0, w.t_n, w.hdr, gSu, uSu, w.xr8, w.xr_scale);
            else if (ling_fmoe_opt_rot_tile())
                ling_p_rotate_fp8_h4096_tile_kernel<<<(unsigned)mt, 256, 0, st>>>(
                    (const __nv_bfloat16*)x, w.s_tok, w.t_exp, w.t_p0, w.t_n, w.hdr, gSu, uSu, w.xr8, w.xr_scale);
            else
                ling_p_rotate_fp8_h4096_kernel<<<(unsigned)E, 256, 0, st>>>((const __nv_bfloat16*)x, w.s_tok, w.s_exp,
                                                                             gSu, uSu, w.xr8, w.xr_scale, E);
        } else
            ling_p_rotate_fp8_kernel<<<(unsigned)E, 256, smem_rot, st>>>((const __nv_bfloat16*)x, w.s_tok, w.s_exp,
                                                                          gSu, uSu, w.xr8, w.xr_scale, E, H);
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        PGateUp ga{w.xr, w.hdr, w.t_exp, w.t_p0, w.t_n, gT, gSv, uT, uSv, dSu, ktab, w.xd, H, I, NE, routed_limit,
                   shared_limit, w.xr8, w.xr_scale};
        if (pt128) {
            if (post_silu) {
                if (shuf) ling_p_gate_up_fp8_pt128_kernel<true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu128, st>>>(ga);
                else      ling_p_gate_up_fp8_pt128_kernel<true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu128, st>>>(ga);
            } else {
                if (shuf) ling_p_gate_up_fp8_pt128_kernel<false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu128, st>>>(ga);
                else      ling_p_gate_up_fp8_pt128_kernel<false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PWT * 32, smem_gu128, st>>>(ga);
            }
        } else if (post_silu) {
            if (shuf) {
                if (pf_fast) ling_launch_gate_up_fp8<true, true, true>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
                else         ling_launch_gate_up_fp8<true, true, false>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
            } else {
                if (pf_fast) ling_launch_gate_up_fp8<true, false, true>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
                else         ling_launch_gate_up_fp8<true, false, false>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
            }
        } else {
            if (shuf) {
                if (pf_fast) ling_launch_gate_up_fp8<false, true, true>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
                else         ling_launch_gate_up_fp8<false, true, false>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
            } else {
                if (pf_fast) ling_launch_gate_up_fp8<false, false, true>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
                else         ling_launch_gate_up_fp8<false, false, false>(ga, dim3((unsigned)(I / 128), (unsigned)mt), smem_gu8, st, pf_gu_slim, pf_inner);
            }
        }
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        if (ling_fmoe_opt_qxd_tile())
            ling_p_quant_xd_tile_kernel<<<(unsigned)mt, 256, smem_qx, st>>>(w.xd, w.xd8, w.xd_scale, w.t_p0, w.t_n,
                                                                             w.hdr, I);
        else
            ling_p_quant_xd_kernel<<<(unsigned)E, 256, smem_qx, st>>>(w.xd, w.xd8, w.xd_scale, E, I);
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        PDown da{w.xd, w.hdr, w.t_exp, w.t_p0, w.t_n, dT, dSv, ktab, w.y, H, I, w.xd8, w.xd_scale, ybf16 ? 1 : 0};
        if (pt128) {
            if (shuf) ling_p_down_fp8_pt128_kernel<true><<<dim3((unsigned)(H / 128), (unsigned)mt), PW8 * 32, smem_dn128, st>>>(da);
            else      ling_p_down_fp8_pt128_kernel<false><<<dim3((unsigned)(H / 128), (unsigned)mt), PW8 * 32, smem_dn128, st>>>(da);
        } else if (shuf) {
            if (pf_fast) ling_launch_down_fp8<true, true>(da, dim3((unsigned)(H / 256), (unsigned)mt), smem_dn8, st, pf_dn_slim, pf_inner);
            else         ling_launch_down_fp8<true, false>(da, dim3((unsigned)(H / 256), (unsigned)mt), smem_dn8, st, pf_dn_slim, pf_inner);
        } else {
            if (pf_fast) ling_launch_down_fp8<false, true>(da, dim3((unsigned)(H / 256), (unsigned)mt), smem_dn8, st, pf_dn_slim, pf_inner);
            else         ling_launch_down_fp8<false, false>(da, dim3((unsigned)(H / 256), (unsigned)mt), smem_dn8, st, pf_dn_slim, pf_inner);
        }
        if ((rc = GB_CHECK_LAUNCH())) return rc;
        if (fused_epi) {
            PCombEP ca{w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, (const __nv_bfloat16*)hidden,
                       (__nv_bfloat16*)hidden, norm_w, (__nv_bfloat16*)norm_out, H, KT, eps,
                       (const half*)next_suh, (half*)next_xh, ling_fmoe_opt_comb_mlp() ? 1 : 0};
            if (ybf16) ling_p_combine_add_rmsnorm_kernel<true><<<T, 256, (size_t)H * 2, st>>>(ca);
            else       ling_p_combine_add_rmsnorm_kernel<false><<<T, 256, (size_t)H * 2, st>>>(ca);
        } else {
            if (ybf16)
                ling_p_combine_kernel<true><<<dim3(T, (unsigned)((H + 1023) / 1024)), 256, 0, st>>>(w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, H, KT);
            else
                ling_p_combine_kernel<false><<<dim3(T, (unsigned)((H + 1023) / 1024)), 256, 0, st>>>(w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, H, KT);
        }
        return GB_CHECK_LAUNCH();
    }
    ling_p_rotate_kernel<<<(unsigned)E, 256, 0, st>>>((const __nv_bfloat16*)x, w.s_tok, w.s_exp, gSu, uSu, w.xr, E, H);
    if ((rc = GB_CHECK_LAUNCH())) return rc;
    PGateUp ga{w.xr, w.hdr, w.t_exp, w.t_p0, w.t_n, gT, gSv, uT, uSv, dSu, ktab, w.xd, H, I, NE, routed_limit, shared_limit,
               w.xr8, w.xr_scale};
    if (post_silu) {
        if (shuf) ling_p_gate_up_kernel<true, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu, st>>>(ga);
        else      ling_p_gate_up_kernel<true, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu, st>>>(ga);
    } else {
        if (shuf) ling_p_gate_up_kernel<false, true><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu, st>>>(ga);
        else      ling_p_gate_up_kernel<false, false><<<dim3((unsigned)(I / 128), (unsigned)mt), PW * 32, smem_gu, st>>>(ga);
    }
    if ((rc = GB_CHECK_LAUNCH())) return rc;
    PDown da{w.xd, w.hdr, w.t_exp, w.t_p0, w.t_n, dT, dSv, ktab, w.y, H, I, w.xd8, w.xd_scale, 0};
    if (shuf) ling_p_down_kernel<true><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn, st>>>(da);
    else      ling_p_down_kernel<false><<<dim3((unsigned)(H / 256), (unsigned)mt), PW * 32, smem_dn, st>>>(da);
    if ((rc = GB_CHECK_LAUNCH())) return rc;
    if (fused_epi) {
        PCombEP ca{w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, (const __nv_bfloat16*)hidden,
                   (__nv_bfloat16*)hidden, norm_w, (__nv_bfloat16*)norm_out, H, KT, eps,
                   (const half*)next_suh, (half*)next_xh, ling_fmoe_opt_comb_mlp() ? 1 : 0};
        ling_p_combine_add_rmsnorm_kernel<false><<<T, 256, (size_t)H * 2, st>>>(ca);
    } else {
        ling_p_combine_kernel<false><<<dim3(T, (unsigned)((H + 1023) / 1024)), 256, 0, st>>>(w.y, w.e_pos, w.ent_w, (__nv_bfloat16*)out, H, KT);
    }
    return GB_CHECK_LAUNCH();
}

// gb_ling_fmoep_forward_with_epilogue: legacy entry point (no workspace size known to the launcher; the buffer is
// assumed to hold either layout, as gb_ling_fmoep_workspace_bytes does).
GB_EXPORT int gb_ling_fmoep_forward_with_epilogue(
    const void* x, const void* logits, int logits_f32, const void* shared_gate, const uint64_t* gT,
    const uint64_t* gSu, const uint64_t* gSv, const uint64_t* uT, const uint64_t* uSu,
    const uint64_t* uSv, const uint64_t* dT, const uint64_t* dSu, const uint64_t* dSv,
    const int* ktab, void* out, int T, int NE, int top_k, int H, int I, int max_tokens,
    void* ws, void* stream, const float* expert_bias, int n_group, int topk_group,
    float routed_limit, float shared_limit, float routed_scaling, int post_silu,
    const void* hidden, const float* norm_w, void* norm_out, float eps,
    const void* next_suh, void* next_xh) {
    return ling_fmoep_forward_impl(x, logits, logits_f32, shared_gate, gT, gSu, gSv, uT, uSu, uSv, dT, dSu, dSv,
                                   ktab, out, T, NE, top_k, H, I, max_tokens, ws, ~(size_t)0, stream, expert_bias,
                                   n_group, topk_group, routed_limit, shared_limit, routed_scaling, post_silu,
                                   hidden, norm_w, norm_out, eps, next_suh, next_xh);
}

// gb_ling_fmoep_forward_with_epilogue_sz: takes the caller's workspace size so a buffer sized by
// gb_ling_fmoep_fp8_workspace_bytes is accepted when the FP8 path runs and refused (cudaErrorInvalidValue) when
// the fp16 path is forced (REXL3_LING_FMOE_PREFILL_FP8=0 or a pre-sm_89 build) and needs the larger layout.
GB_EXPORT int gb_ling_fmoep_forward_with_epilogue_sz(
    const void* x, const void* logits, int logits_f32, const void* shared_gate, const uint64_t* gT,
    const uint64_t* gSu, const uint64_t* gSv, const uint64_t* uT, const uint64_t* uSu,
    const uint64_t* uSv, const uint64_t* dT, const uint64_t* dSu, const uint64_t* dSv,
    const int* ktab, void* out, int T, int NE, int top_k, int H, int I, int max_tokens,
    void* ws, size_t ws_bytes, void* stream, const float* expert_bias, int n_group, int topk_group,
    float routed_limit, float shared_limit, float routed_scaling, int post_silu,
    const void* hidden, const float* norm_w, void* norm_out, float eps,
    const void* next_suh, void* next_xh) {
    return ling_fmoep_forward_impl(x, logits, logits_f32, shared_gate, gT, gSu, gSv, uT, uSu, uSv, dT, dSu, dSv,
                                   ktab, out, T, NE, top_k, H, I, max_tokens, ws, ws_bytes, stream, expert_bias,
                                   n_group, topk_group, routed_limit, shared_limit, routed_scaling, post_silu,
                                   hidden, norm_w, norm_out, eps, next_suh, next_xh);
}
