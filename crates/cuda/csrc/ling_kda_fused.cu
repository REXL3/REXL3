// gb-nvcc: --fmad=false
// Ling-3.1 (bailing_moe_v3) KDA decode-stage fusion: the three independent per-layer stages that follow the qkv/f/g
// projections — prep (conv+silu+l2norm of the qkv rows), the b_proj gate (beta) and the full-rank f/g gate (g_decay + z)
// — run as ONE launch of one kernel instead of three sequential launches. Each block computes exactly the expressions of
// its source kernel (kda.cu's prep_kernel<true> with tile_rows=1, beta_from_b_kernel<X_BF16,1>, full_fg_gate_kernel<1>,
// the decode/verify profile rows <= 8), same operand order, same rounding, so every output bit is unchanged; only the
// launch count and the inter-kernel serialization differ. Ling-owned: no other family calls this entry.
#include "common.cuh"
#include "exl3_linear_decode.cuh"
#include <cstdlib>   // getenv (REXL3_LING_KDA_FUSED_OPT)

// Bit-exact fused-KDA opt-in (read once per process; cached). Default 0 (GB10 nsys A/B measured 64.6 us vs 67.4 us
// because the larger shared-memory footprint of OPT=true lowers concurrent CTAs/SM on sm_121).
static inline bool ling_kda_fused_env_on(const char* name) {
    const char* v = getenv(name);
    return v != nullptr && v[0] == '1';
}
static inline bool ling_kda_fused_opt() {
    static const bool on = ling_kda_fused_env_on("REXL3_LING_KDA_FUSED_OPT");
    return on;
}
// P2 prefill kernel optimizations (bit-exact restructures): default ON, `REXL3_LING_KDA_PREFILL_OPT=0` reverts verbatim.
static inline bool ling_kda_prefill_opt() {
    const char* v = getenv("REXL3_LING_KDA_PREFILL_OPT");
    return !(v != nullptr && v[0] == '0');
}
// P2 prefill BF16-IO packing (default ON): `prep_gate_fgg` stores q, k, g_decay and z_gate as bf16 in the first half of
// their existing f32 buffers, and `chunk_norm_commit` reads them back as bf16 (the two launches are paired with no other
// reader in between, see model.rs `prefill && !p1_dense`). The default BF16 consumer is the 2-CTA VS = 64
// `opt_kernel<RZ, true>` (128 CTAs, exact FP32 recurrence, half the DRAM reads); `REXL3_LING_KDA_PREFILL_MMA=1` opts
// into the 1-CTA VS = 128 tensor-core kernel instead. `REXL3_LING_KDA_PREFILL_BF16=0` (or PREFILL_OPT=0) reverts to
// the exact f32 bit-identical path. Read per call so a test process can toggle it between launches like PREFILL_OPT.
static inline bool ling_kda_prefill_bf16() {
    const char* v = getenv("REXL3_LING_KDA_PREFILL_BF16");
    return !(v != nullptr && v[0] == '0') && ling_kda_prefill_opt();
}
// P2 prefill 1-CTA MMA chunk kernel (opt-in, default 0): the VS = 128 tensor-core kernel measured 658 ms at
// chunk = 4096 on GB10 vs 542 ms for the 2-CTA opt kernel (1 CTA/SM with r = 165 and a 48 + 16 wave-2 tail on 48 SMs),
// so `REXL3_LING_KDA_PREFILL_MMA=1` selects it explicitly and the default BF16 path stays the 2-CTA opt kernel.
static inline bool ling_kda_prefill_mma() {
    const char* v = getenv("REXL3_LING_KDA_PREFILL_MMA");
    return v != nullptr && v[0] == '1';
}
// P2 prefill C = 32 two-stage WY/UT BF16-MMA KDA (default ON; `REXL3_LING_KDA_PREFILL_WY=0` rolls back to the BF16-IO
// `opt_kernel<64, RZ, true>`). Stage 1 (`ling_kda_prefill_wy_stage1_kernel`, 256 threads x 3 CTAs/SM, 31.625 KiB static
// smem + 1 KiB reserved = 33,408 B, 3 x 33,408 = 100,224 B <= the MaxShared 100 KiB carveout) is chunk-parallel over
// (chunk, head): it builds every intra-chunk decay factor as a cumulative product of row
// gates g in (0, 1] (`__launch_bounds__(256, 3)`; no log/exp/division, so nothing can overflow), computes the akk/aqk
// lower triangles with exact row-anchored factor splits (L1 16x16 via anchor 15, L2 two 8x8 via anchors 7/23, L3-L5
// 4x4/2x2/1x1 packed tiles) as bf16 `mma.sync.m16n8k16`, inverts the 32x32 lower-triangular system once
// (Mb = (I + diag(beta) akk)^-1 diag(beta)) on warp 0, then runs U = Mb V, O_intra = aqk U, W_k = Mb X and
// Q_eff = Yq - aqk W_k as bf16 `mma.sync.m16n8k16` (half-tiled 64 columns a pass) into five bf16 scratch planes (the
// unused second halves of q, k, g, z + v overwritten in place) plus P_end in the free `y` buffer. Stage 2
// (`ling_kda_prefill_wy_stage2_kernel`) is the state scan over chunks
// with bf16 `mma.sync.m16n8k16` (no exp/log, no solve) and the fused gated RMSNorm + k.o rotation epilogue. Needs the
// bf16-packed q/k/g/z inputs (`ling_kda_prefill_bf16`) and rows >= 2 (P_end must fit in `y`).
static inline bool ling_kda_prefill_wy() {
    const char* v = getenv("REXL3_LING_KDA_PREFILL_WY");
    return !(v != nullptr && v[0] == '0') && ling_kda_prefill_bf16();
}
// Wave 25: row-block-major CTA swizzle for the fused prep/fgg kernel (`ling_kda_prefill_prep_gate_fgg_rot_kernel`).
// The prep branch used to map `blockIdx.x` head-major (`ug = b / prep_rt_blocks; rt = b % prep_rt_blocks`): the 24
// unit groups of a launch run consecutively (each over every row block), so a wave of CTAs reads the same eight heads
// out of every 48 KiB `qkv_raw` row (256 B per row = 1/192 of the row) and streams 64 separate 64-row windows.
// Row-block-major (`rt = b / ngroups; ug = b % ngroups`) puts all 24 unit groups of one 64-row window on the SMs
// together: every `qkv_raw` row is read contiguously across its full 48 KiB (q, k and v) while hot in L2. Purely a
// grid-index permutation (each CTA's unit/row0 and every per-element expression is unchanged), so all outputs stay
// bit-identical. Wave 25 live A/B on the 4K prefill (with the 3-CTA `wy_stage1`): `REXL3_LING_KDA_PREP_FAST=1` lost
// +30 ms (3.49 s vs the head-major order's record 3.46 s / 1,331.6 tok/s), so the swizzle is OFF by default;
// `REXL3_LING_KDA_PREP_FAST=1` opts in.
static inline bool ling_kda_prep_fast() {
    const char* v = getenv("REXL3_LING_KDA_PREP_FAST");
    return v != nullptr && v[0] == '1';
}
// Wave 30: tail-only rotated-row scratch writes in the fused prefill rot+prep launch (`ling_prefill_prep_rot_block`).
// The consumer of `raw_out` (`rec.qkv`) is `chunk_norm_commit_fused`, whose commit-tail conv shift reads ONLY the last
// KEEP rows of each sequence (`raw[(rows - KEEP + i) * conv_dim + ch]`); every earlier row is dead. Persisting only the
// KEEP tail rows per sequence keeps the conv shift bit-identical while deleting the dead full-chunk DRAM stores (default
// ON; `REXL3_LING_KDA_PREP_TAIL_ONLY=0` reverts to storing every row). Read per call so a test can toggle it.
static inline bool ling_kda_prep_tail_only() {
    const char* v = getenv("REXL3_LING_KDA_PREP_TAIL_ONLY");
    return !(v != nullptr && v[0] == '0');
}
// Wave 21: GB10's default 48 KiB shared-memory carveout throttled both WY kernels to 1 CTA/SM on `sm_121` (stage 1 =
// 32,384 B static now, 3 x 33,408 B incl. the reserved 1 KiB; stage 2 = 44,544 B dynamic, 2 x 45,568 B). Opting the
// functions into `cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared` (100 KiB) lets the
// driver place the intended 3 (stage 1) / 2 (stage 2) CTAs/SM (`__launch_bounds__(256, 3)` / (256, 2)). Default ON;
// `REXL3_LING_KDA_PF_MAX_SMEM=0` skips the carveout opt-in.
static inline bool ling_kda_pf_max_smem() {
    const char* v = getenv("REXL3_LING_KDA_PF_MAX_SMEM");
    return !(v != nullptr && v[0] == '0');
}
// REXL3_LING_KDA_WY_FAST_EXP (default OFF; "1" = opt in): the hardware SFU `__expf` (`EX2.APPROX`) sigmoid in the
// stage-2 gated-RMSNorm epilogue. Wave 21 coupled this to the carveout knob, and its ~3e-7 perturbation of the
// 32-row chunk state dropped PROSE_200 AL 2.94 -> 2.60 (35.7 -> 30.4 tok/s). The stage-2 sigmoid is exact IEEE
// `expf` by default again (stage 1 has no exp/log/division anywhere by construction); the `MaxShared` carveout stays
// on either way. "1" re-enables the SFU sigmoid for A/B only.
static inline bool ling_kda_wy_fast_exp() {
    const char* v = getenv("REXL3_LING_KDA_WY_FAST_EXP");
    return v != nullptr && v[0] == '1';
}
// 1-CTA-per-head 256-thread decode/verify kernel (default ON): the 4-CTA `ling_kda_prep_beta_fgg_window_norm_kernel`
// redundantly runs prep/fgg/beta in all 4 CTAs of a head (4x the conv/beta DRAM traffic) and round-trips `y` through
// global memory with a `head_cnt` atomic + `__threadfence`. `REXL3_LING_KDA_DEC_1CTA=0` reverts to that 4-CTA path.
static inline bool ling_kda_dec_1cta() {
    const char* v = getenv("REXL3_LING_KDA_DEC_1CTA");
    return !(v != nullptr && v[0] == '0');
}
// 2-CTA-per-head V-split decode/verify kernel (default OFF; `REXL3_LING_KDA_2CTA=1` opts in, otherwise the 1-CTA
// kernel runs): grid `(2, heads, n_seq)`, 256 threads (8 warps), each CTA owns 64 of the head's 128 value rows and a
// 13.6 KiB static shared-memory footprint (no s_z/s_y staging: a one-warp-per-row epilogue kernel does the gated
// RMSNorm + o_xh rotation off the y/z buffers the fused stage already writes). Each warp runs ONE R = 8 pass over its
// 8 value rows (value0_loc = warp * 8), so every thread holds only 32 state floats (8 value rows x 4 keys) instead of
// the block = 128 version's 64 (two sequential passes) and the state loads stay fully coalesced float4 rows. All 64
// heads x 2 halves = 128 CTAs at n_seq = 1 and 256 at n_seq = 2, i.e. one wave on 48 SMs (4+ CTAs/SM) instead of the
// 64-CTA grid's 2x SM imbalance (16 SMs ran 2 CTAs, 32 ran 1). Wave-17's block = 128 version measured slower than
// the 1-CTA kernel (51.8 vs 49.1 us) because each CTA still did two R = 8 passes per thread and duplicated the
// q/k conv1d prep; the default stays 1-CTA until this block = 256 version wins live.
static inline bool ling_kda_dec_2cta() {
    const char* v = getenv("REXL3_LING_KDA_2CTA");
    return v != nullptr && v[0] == '1';
}
// Hardware SFU `__expf` (`EX2.APPROX`, cos >= 0.9999999) in the decode/verify prep/fgg/beta/norm paths, default ON;
// `REXL3_LING_KDA_FAST_EXP=0` reverts to the software `expf` (bit-identical to the pre-fast-exp path).
static inline bool ling_kda_decode_fast_exp() {
    const char* v = getenv("REXL3_LING_KDA_FAST_EXP");
    return !(v != nullptr && v[0] == '0');
}
// Wave 28: `S` state load/store vectorization for the 1-CTA decode/verify kernel, default OFF
// (`REXL3_LING_KDA_S_VEC4=1` opts in). Live A/B showed the scalar elementwise path beats the float4 path by
// -4.0 ms/rd on CODE and -1.0 ms/rd on PROSE and reaches 1,350.6 tok/s at 4K prefill. `S` is
// `[slot][2][heads][D=128][D=128]` FP32 and each thread owns 4 lane-contiguous key columns (`lane * 4`, 16-byte
// aligned) of 8 value rows, so the whole state slice is a bijection onto 16-byte aligned `float4` words: both paths
// load and store the identical 4 floats per (row, lane), so every bit of `S`, `y` and `out` is unchanged.
static inline bool ling_kda_s_vec4() {
    const char* v = getenv("REXL3_LING_KDA_S_VEC4");
    return v != nullptr && v[0] == '1';
}
// Wave 33: stage-1 recursive factor-split scaling vectorization, default OFF (`REXL3_LING_KDA_WY1_OPT=1` opts in).
// Wave 32 shipped this ON, but the Wave 32 (ab32) sweep proved the scalar 16-bit sharing path is faster end to end:
// WY1_OPT=0 moved 4K prefill 3.40 -> 3.33 s (1,391 tok/s), 11K 9.11 -> 8.98 s (1,287 tok/s) and 22K 16.70 -> 16.64 s
// (1,346 tok/s). The opt path runs ku/kl as packed bf16x2 on disjoint warp groups instead of the scalar 16-bit
// sharing helper path; per-column arithmetic and rounding are unchanged (bit-identical), it just loses on the
// real pipeline. The kernel is templated on the flag so each instantiation keeps its own (<= 80 reg) budget.
static inline bool ling_kda_wy1_opt() {
    const char* v = getenv("REXL3_LING_KDA_WY1_OPT");
    return v != nullptr && v[0] == '1';
}
// Wave 33: stage-2 prefill scan micro-opt, default OFF (`REXL3_LING_KDA_WY2_OPT=1` opts in). Pure bit-identical
// changes (same DRAM bytes, same arithmetic): one fewer `__syncthreads()` per 32-row chunk (the U/P_end staging moves
// from the loop top to the dead window after the first half-GEMM, so the end-of-chunk barrier is no longer needed to
// retire DT/pend reads), read-only `__ldg` on the W_k/Q_eff/O_intra staging loads and the K_tail words, a branch-free
// full-chunk K_tail path, and 64-bit `float2` state load/store pairs. Rollout is opt-in until it is measured on GB10.
static inline bool ling_kda_wy2_opt() {
    const char* v = getenv("REXL3_LING_KDA_WY2_OPT");
    return v != nullptr && v[0] == '1';
}
// Wave 28: V-split for the WY stage-2 prefill kernel, default OFF (`REXL3_LING_KDA_WY2_VSPLIT=1` opts in). Live
// ab28 measured the 4-way V-split (256 CTAs of DV = 32) + follow-up epilogue +390 ms SLOWER than the 64-CTA per-head
// kernel at 4K prefill, so the per-head kernel is the default again. Outputs are bit-identical.
static inline bool ling_kda_wy2_vsplit() {
    const char* v = getenv("REXL3_LING_KDA_WY2_VSPLIT");
    return v != nullptr && v[0] == '1';
}

namespace {

constexpr int D = 128;                 // key dim == value dim (kda.cu)
constexpr int KEEP = 3;                // conv history rows
constexpr int W_STEP = 4;              // warps per state-kernel block (kda.cu)
constexpr float Q_SCALE = 0.08838834764831845f;  // 1/sqrt(128)
constexpr float L2_EPS = 1e-6f;

__device__ __forceinline__ float ling_warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

template <int N>
__device__ __forceinline__ int ling_log2c() {
    return N == 32 ? 5 : N == 16 ? 4 : N == 8 ? 3 : N == 4 ? 2 : 1;
}

template <int N>
__device__ __forceinline__ int ling_owned_index(int lane) {
    int idx = 0;
#pragma unroll
    for (int i = 0; i < ling_log2c<N>(); ++i) idx += ((lane >> (4 - i)) & 1) * (N >> (i + 1));
    return idx;
}

template <int N>
__device__ __forceinline__ float ling_halve_reduce(float (&v)[N], int lane) {
#pragma unroll
    for (int step = 0; step < ling_log2c<N>(); ++step) {
        const int half = N >> (step + 1);
        const int off = 16 >> step;
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int j = 0; j < half; ++j) {
            const float keep = hi ? v[half + j] : v[j];
            const float send = hi ? v[j] : v[half + j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
    float x = v[0];
#pragma unroll
    for (int off = 16 >> ling_log2c<N>(); off; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

__device__ __forceinline__ float ling_round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ling_sigmoid_ieee(float x) { return 1.0f / (1.0f + expf(-x)); }
// Wave 21: hardware SFU `__expf` (`EX2.APPROX`, cos >= 0.9999999) in the stage-2 per-element gated-RMSNorm sigmoid;
// `fast == false` keeps the software `expf` rollback path. Uniform branch, so both exp paths never execute together.
__device__ __forceinline__ float ling_sigmoid_fast(bool fast, float x) {
    if (fast) return 1.0f / (1.0f + __expf(-x));
    return ling_sigmoid_ieee(x);
}
// Decode/verify fast-exp variants: `FAST = true` swaps the software `expf` for the hardware SFU `__expf` (same
// expression shape, same IEEE division/rounding around it); `FAST = false` is bit-identical to the old code.
template <bool FAST>
__device__ __forceinline__ float ling_exp_t(float x) { return FAST ? __expf(x) : expf(x); }
template <bool FAST>
__device__ __forceinline__ float ling_sigmoid_t(float x) {
    return 1.0f / (1.0f + (FAST ? __expf(-x) : expf(-x)));
}

__device__ __forceinline__ void ling_load4_bf16(const __nv_bfloat16* p, float (&x)[4]) {
    // One 64-bit coalesced read-only load (was two 32-bit bf16x2 loads: same bytes, twice the LSU work and a
    // half-utilized sector per instruction). Every caller's pointer is 4-half (8-byte) aligned.
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const __nv_bfloat162 a = p2[0], b = p2[1];
    x[0] = __low2float(a);
    x[1] = __high2float(a);
    x[2] = __low2float(b);
    x[3] = __high2float(b);
}

// L2-coherent (L1-bypassing) variant of ling_load4_bf16: used for the norm epilogue's read of `y`, which the other
// CTAs of the same head wrote earlier in the same launch. Same bits, but no read-only-cache staleness risk.
__device__ __forceinline__ void ling_load4_bf16_cg(const __nv_bfloat16* p, float (&x)[4]) {
    const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    x[0] = __low2float(p2[0]);
    x[1] = __high2float(p2[0]);
    x[2] = __low2float(p2[1]);
    x[3] = __high2float(p2[1]);
}

__device__ __forceinline__ void ling_load_raw4_f32(const void* base, size_t idx, float (&x)[4]) {
    const float4 t = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + idx));
    x[0] = ling_round_bf16(t.x);
    x[1] = ling_round_bf16(t.y);
    x[2] = ling_round_bf16(t.z);
    x[3] = ling_round_bf16(t.w);
}

__device__ __forceinline__ int ling_find_seq(const int* __restrict__ seq_start, int n_seq, int row) {
    int lo = 0, hi = n_seq - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (seq_start[mid] <= row) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// Load 8 bf16 (one uint4 = 16 B) as raw bits (no conversion); ling_unpack_x8_bf16_u4 converts on use.
__device__ __forceinline__ uint4 ling_load_x8_u4(const void* x, size_t idx8) {
    return __ldg(reinterpret_cast<const uint4*>(x) + idx8);
}
// Unpack 8 raw bf16 lanes of a uint4 into floats (bit-exact: bf16 -> fp32 is exact).
__device__ __forceinline__ void ling_unpack_x8_bf16_u4(const uint4& u, float (&f)[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    f[0] = __low2float(b2[0]); f[1] = __high2float(b2[0]);
    f[2] = __low2float(b2[1]); f[3] = __high2float(b2[1]);
    f[4] = __low2float(b2[2]); f[5] = __high2float(b2[2]);
    f[6] = __low2float(b2[3]); f[7] = __high2float(b2[3]);
}
__device__ __forceinline__ void ling_load_x8_bf16(const void* x, size_t idx8, float (&f)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(x) + idx8);
    ling_unpack_x8_bf16_u4(u, f);
}

// Phase 0: prep_kernel<FROM_F32=true> with tile_rows = 1 (decode/verify batches of single rows), blockDim 128 in the
// source; here the block is 256 threads and threads 128..255 are idle (the grid mapping and per-thread math are the
// source's). One block per (1-row tile, 4-unit group).
template <bool FAST = false>
__device__ __forceinline__ void ling_prep_block(
        const void* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep, int n_seq, int rows, int heads,
        bool emit_q, bool skip_full, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ sq_sm,
        float* __restrict__ sk_sm, __nv_bfloat16* __restrict__ sv_sm, int unit, int row0, int row_last,
        int lr0, int v_lo = 0, int v_hi = D, int v_stride = D) {
    const int lane = threadIdx.x & 31;
    if (!emit_q && !raw_out && unit < heads && sq_sm == nullptr) return;
    const int row_end = min(row_last, rows);
    const size_t conv_dim = (size_t)3 * heads * D;
    const int ch0 = unit * D + lane * 4;

    const __nv_bfloat162* w02 = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)ch0 * 4);
    const __nv_bfloat162 wa0 = __ldg(w02), wa1 = __ldg(w02 + 1), wa2 = __ldg(w02 + 2), wa3 = __ldg(w02 + 3);
    const __nv_bfloat162* w12 = w02 + 4;
    const __nv_bfloat162 wb0 = __ldg(w12), wb1 = __ldg(w12 + 1), wb2 = __ldg(w12 + 2), wb3 = __ldg(w12 + 3);
    float wt[16];
    wt[0] = __low2float(wa0); wt[1] = __high2float(wa0);
    wt[2] = __low2float(wa1); wt[3] = __high2float(wa1);
    wt[4] = __low2float(wa2); wt[5] = __high2float(wa2);
    wt[6] = __low2float(wa3); wt[7] = __high2float(wa3);
    wt[8] = __low2float(wb0); wt[9] = __high2float(wb0);
    wt[10] = __low2float(wb1); wt[11] = __high2float(wb1);
    wt[12] = __low2float(wb2); wt[13] = __high2float(wb2);
    wt[14] = __low2float(wb3); wt[15] = __high2float(wb3);
    int seq = 0, start = 0, send = 0, n_lim = 0;
    size_t pool = 0;
    bool have = false;
    float xw[3][4];
    for (int row = row0; row < row_end; ++row) {
        const int lr = lr0 + (row - row0);
        if (row >= send) {
            seq = ling_find_seq(seq_start, n_seq, row);
            start = seq_start[seq];
            send = seq_start[seq + 1];
            pool = (size_t)slot[seq] * KEEP;
            n_lim = send - start;
            if (keep) {
                const int n = min(max(keep[seq], 0), n_lim);
                n_lim = (skip_full && n >= n_lim) ? 0 : n;
            }
            have = false;
        }
        const int lt = row - start;
        if (lt >= n_lim) continue;
        if (!have) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = lt - 3 + j;
                if (idx >= 0) ling_load_raw4_f32(qkv, (size_t)(start + idx) * conv_dim + ch0, xw[j]);
                else ling_load4_bf16(conv_pool + (pool + 3 + idx) * conv_dim + ch0, xw[j]);
            }
            have = true;
        }
        float x0[4];
        ling_load_raw4_f32(qkv, (size_t)row * conv_dim + ch0, x0);
        if (raw_out) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(x0[0], x0[1]), b = __floats2bfloat162_rn(x0[2], x0[3]);
            *reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) = a;
            *(reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) + 1) = b;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], j < 3 ? xw[j][c] : x0[c], acc[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            xw[0][c] = xw[1][c];
            xw[1][c] = xw[2][c];
            xw[2][c] = x0[c];
        }
        float c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float e = FAST ? __expf(-acc[i]) : expf(-acc[i]);
            c[i] = ling_round_bf16(acc[i] / (1.0f + e));
        }

        if (unit < 2 * heads) {
            const bool is_q = unit < heads;
            if (!is_q || emit_q || (sq_sm != nullptr)) {
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = ss + c[i] * c[i];
                ss = ling_warp_sum(ss);
                const float inv = 1.0f / sqrtf(ss + L2_EPS);
                const float t0 = c[0] * inv, t1 = c[1] * inv, t2 = c[2] * inv, t3 = c[3] * inv;
                const float4 out = is_q ? make_float4(t0 * Q_SCALE, t1 * Q_SCALE, t2 * Q_SCALE, t3 * Q_SCALE)
                                        : make_float4(t0, t1, t2, t3);
                if (sq_sm && is_q)
                    *reinterpret_cast<float4*>(sq_sm + (size_t)lr * D + lane * 4) = out;
                else if (sk_sm && !is_q)
                    *reinterpret_cast<float4*>(sk_sm + (size_t)lr * D + lane * 4) = out;
                if (q && is_q && emit_q) {
                    float* dst = q + ((size_t)row * heads + unit) * D + lane * 4;
                    *reinterpret_cast<float4*>(dst) = out;
                } else if (k && !is_q) {
                    float* dst = k + ((size_t)row * heads + (unit - heads)) * D + lane * 4;
                    *reinterpret_cast<float4*>(dst) = out;
                }
            }
        } else {
            const int hv = unit - 2 * heads;
            const int lane_col = lane * 4;
            const bool in_win = lane_col >= v_lo && lane_col < v_hi;
            const __nv_bfloat162 a = __floats2bfloat162_rn(c[0], c[1]), b = __floats2bfloat162_rn(c[2], c[3]);
            if (sv_sm && in_win) {
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sv_sm + (size_t)lr * v_stride + (lane_col - v_lo));
                dst[0] = a;
                dst[1] = b;
            }
            if (v && in_win) {
                *reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane_col) = a;
                *(reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane_col) + 1) = b;
            }
        }
    }
}

// Phase 1: beta_from_b_kernel<X_BF16, 1> (the decode profile's rows <= 8 instantiation): one head per block, BG_RT = 8
// rows, BG_NT = 256 threads.
__device__ __forceinline__ void ling_beta_block(
        const void* x, const __nv_bfloat16* w_b, int rows, int hidden, int heads, float* beta, int h, int rblk) {
    __shared__ float sm[8][8];  // [BG_RT][BG_NT/32]
    const int r0 = rblk * 8;
    const int nvec = hidden / 8;
    const __nv_bfloat16* wrow = w_b + (size_t)h * hidden;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float wf[8];
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow) + v);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 t = __bfloat1622float2(b2[i]);
            wf[2 * i] = t.x;
            wf[2 * i + 1] = t.y;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < rows) {
                float xf[8];
                ling_load_x8_bf16(x, (size_t)(r0 + r) * nvec + v, xf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
            }
        }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float flat[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) flat[r] = acc[r];
    const float part = ling_halve_reduce<8>(flat, lane);
    const int idx = ling_owned_index<8>(lane);
    if ((lane & 3) == 0) sm[idx % 8][wid] = part;
    __syncthreads();
    if (threadIdx.x < 8) {
        const int rr = threadIdx.x;
        if (r0 + rr < rows) {
            float s = sm[rr][0];
            for (int wv = 1; wv < 8; ++wv) s = s + sm[rr][wv];
            beta[(size_t)(r0 + rr) * heads + h] = ling_round_bf16(ling_sigmoid_ieee(s));
        }
    }
}

// Phase 2: full_fg_gate_kernel<1>: 4 columns per thread, RT = 1 row per block row.
__device__ __forceinline__ void ling_fgg_block(
        const half* f, const half* g, const float* a_log, const float* dt_bias, float lower, int rows, int heads,
        float* g_decay, float* z, int cblock, int r) {
    const int C = heads * 128;
    const int idx = (cblock * 256 + threadIdx.x) * 4;
    if (idx >= C) return;
    if (r >= rows) return;
    const float decay = expf(__ldg(a_log + (idx >> 7)));
    const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + idx));
    const size_t off = (size_t)r * C + idx;
    const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f + off));
    const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g + off));
    const half2* hf = reinterpret_cast<const half2*>(&uf);
    const half2* hg = reinterpret_cast<const half2*>(&ug);
    const float2 fa = __half22float2(hf[0]);
    const float2 fb = __half22float2(hf[1]);
    const float2 za = __half22float2(hg[0]);
    const float2 zb = __half22float2(hg[1]);
    const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
    const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
    const float4 d = make_float4(
        expf(lower * ling_sigmoid_ieee(decay * (fv.x + dtb.x))),
        expf(lower * ling_sigmoid_ieee(decay * (fv.y + dtb.y))),
        expf(lower * ling_sigmoid_ieee(decay * (fv.z + dtb.z))),
        expf(lower * ling_sigmoid_ieee(decay * (fv.w + dtb.w))));
    *reinterpret_cast<float4*>(g_decay + off) = d;
    *reinterpret_cast<float4*>(z + off) = zv;
}

}  // namespace

// Fused decode-stage kernel: blockDim 256. grid.x = prep blocks + beta blocks + fgg blocks (in that order). Only the
// rows <= 8 profile (decode/verify windows of up to 8 rows in one call) is implemented; the caller falls back to the
// three separate kernels above it.
__global__ void __launch_bounds__(256) ling_kda_prep_beta_fgg_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x, const __nv_bfloat16* __restrict__ b_weight,
        const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_pool,
        const int* __restrict__ seq_start, const int* __restrict__ slot, const int* __restrict__ keep,
        const half* __restrict__ f_out, const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta) {
    const int prep_units = 3 * heads / 4;
    const int prep_blocks = rows * prep_units;      // tile_rows = 1: grid (rows, prep_units)
    const int beta_blocks = heads * ((rows + 7) / 8);
    const int C = heads * 128;
    const int cx = (C / 4 + 255) / 256;
    const int fgg_blocks = cx * rows;
    const int b = blockIdx.x;
    if (b < prep_blocks) {
        if (threadIdx.x < 128) {
            const int row = b % rows;
            const int unit = (b / rows) * 4 + (threadIdx.x >> 5);
            ling_prep_block(qkv, conv_w, conv_pool, seq_start, slot, keep, n_seq, rows, heads, emit_q != 0,
                            skip_full != 0, raw_out, q, k, v, nullptr, nullptr, nullptr, unit, row,
                            min(row + 1, rows), 0);
        }
    } else if (b < prep_blocks + beta_blocks) {
        const int bb = b - prep_blocks;
        const int h = bb % heads;
        const int rblk = bb / heads;
        ling_beta_block(x, b_weight, rows, hidden, heads, beta, h, rblk);
    } else {
        const int fb = b - prep_blocks - beta_blocks;
        const int cblock = fb % cx;
        const int r = fb / cx;
        ling_fgg_block(f_out, g_out, a_log, dt_bias, lower, rows, heads, g_decay, z_gate, cblock, r);
    }
}

GB_EXPORT int gb_ling_kda_prep_beta_fgg(const void* qkv, const void* x, const void* b_weight, const void* conv_w,
                                        const void* conv_pool, const int* seq_start, const int* slot, const int* keep,
                                        const void* f_out, const void* g_out, const float* a_log, const float* dt_bias,
                                        float lower, int n_seq, int rows, int heads, int hidden, int emit_q,
                                        int skip_full, void* raw_out, float* q, float* k, void* v, float* g_decay,
                                        float* z_gate, float* beta, void* stream) {
    if (rows < 1 || rows > 8 || n_seq < 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0)
        return (int)cudaErrorInvalidValue;
    const int C = heads * 128;
    const int prep_units = 3 * heads / 4;
    const int prep_blocks = rows * prep_units;
    const int beta_blocks = heads * ((rows + 7) / 8);
    const int cx = (C / 4 + 255) / 256;
    const int fgg_blocks = cx * rows;
    const int grid = prep_blocks + beta_blocks + fgg_blocks;
    ling_kda_prep_beta_fgg_kernel<<<grid, 256, 0, gb_stream(stream)>>>(
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
        seq_start, slot, keep, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads,
        hidden, emit_q, skip_full, (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Batched commit tail (`gb_ling_kda_commit_tail_all`, `kda::commit_tail_all`):
// one launch replacing the `gb_kda_commit_tail` launch of every KDA layer of a
// flush (the conv shift of the record's accepted rows + the parity flip). One
// (sequence, channel) thread per block; blockIdx.z selects the layer from a
// small descriptor table built once at model init (fixed device pointers).
// Bit-identical per layer to `commit_tail_kernel` (kda.cu): the same thread ->
// element mapping, the same KEEP history read/write order, the same parity flip.
// ---------------------------------------------------------------------------
struct LingKdaCommitLayer {
    const void* raw;
    void* conv_pool;
    int* parity;
};

__global__ void __launch_bounds__(256) ling_kda_commit_tail_all_kernel(
        const LingKdaCommitLayer* __restrict__ layers, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep, int conv_dim, bool flip) {
    const LingKdaCommitLayer L = layers[blockIdx.z];
    const __nv_bfloat16* __restrict__ raw = (const __nv_bfloat16*)L.raw;
    __nv_bfloat16* conv_pool = (__nv_bfloat16*)L.conv_pool;
    int* parity = L.parity;
    const int seq = blockIdx.y, ch = blockIdx.x * 256 + threadIdx.x;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    const int n = keep ? min(max(keep[seq], 0), len) : len;
    if (n <= 0 || ch >= conv_dim) return;
    __nv_bfloat16* pool = conv_pool + (size_t)slot[seq] * KEEP * conv_dim + ch;
    __nv_bfloat16 nw[KEEP];
#pragma unroll
    for (int i = 0; i < KEEP; ++i) {
        const int e = n + i;
        nw[i] = e < KEEP ? pool[(size_t)e * conv_dim] : raw[(size_t)(begin + e - KEEP) * conv_dim + ch];
    }
#pragma unroll
    for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim] = nw[i];
    if (flip && blockIdx.x == 0 && threadIdx.x == 0) parity[slot[seq]] ^= 1;
}

GB_EXPORT int gb_ling_kda_commit_tail_all(const void* layers, int n_layers, const int* seq_start,
                                          const int* slot, const int* keep, int n_seq, int conv_dim,
                                          int flip, void* stream) {
    if (n_layers < 1 || n_seq < 1 || conv_dim < 1 || conv_dim % 256 != 0) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)n_seq, (unsigned)n_layers);
    ling_kda_commit_tail_all_kernel<<<grid, 256, 0, gb_stream(stream)>>>(
        (const LingKdaCommitLayer*)layers, seq_start, slot, keep, conv_dim, flip != 0);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Fused linear epilogue + residual add + RMSNorm (`gb_ling_linear_add_rmsnorm`,
// ling_kda_proj_fused.cu): one launch of one 256-thread block per row replaces the
// `rot_out_kernel` + `rmsnorm_k<true>` pair of the KDA o_proj, MLA dense and dense
// FFN down_proj decode projections.
//
//   * Step A (8 warps, each 4 128-column blocks) computes the exact `rot_out_kernel`
//     output of this row into shared memory: the SK fp32 split partials added in
//     split order (`__ldcg` loads, the same q0 = 1, 9, ... chunking), the `svh`
//     scale, `fwht128`, `HAD_SCALE`, rounded to bf16. The rot_out math has no
//     FMA expression (pure FADD / FSUB / FMUL), so its bits do not depend on the
//     --fmad flag.
//   * Step B runs glue.cu's exact `rmsnorm_k<true>` loop over `dim / 8` vectors
//     (this file is compiled with --fmad=false like glue.cu, so the `ss = ss +
//     f[i] * f[i]` accumulation stays two roundings): hidden + res -> h_out (bf16),
//     then y = rmsnorm(h_out; w, eps). `h_out` may alias `x` (the model's residual
//     stream is updated in place), exactly as `gb_add_rmsnorm` allows.
//   * The hidden stream (`x`) is read from global memory while `res` is read from
//     shared memory; the bf16 codes are the same bytes the separate rot_out launch
//     would have written to global, so every output bit is the separate launches'.
//
// Grid: `m` blocks of 256. `n` must be <= 4096 (the shared `s_res`).
// One 128-column block of the next sub-layer's input rotation, computed from the bf16 codes this epilogue just
// wrote to `y` (staged in `s_y`): exactly `ling_rot_in_kernel`'s per-element math (`load4` of the bf16 row, the
// `suh` scale, `fwht128`, `HAD_SCALE`), stored back as fp16. Bit-identical per element to the separate launch.
__device__ __forceinline__ void ling_prerot_rot4(const uint16_t* sy, const half* suh, int col, int lane,
                                                 __half2 (&oh)[2]) {
    float v[4];
    v[0] = __uint_as_float((uint32_t)sy[col] << 16);
    v[1] = __uint_as_float((uint32_t)sy[col + 1] << 16);
    v[2] = __uint_as_float((uint32_t)sy[col + 2] << 16);
    v[3] = __uint_as_float((uint32_t)sy[col + 3] << 16);
    const uint2 us = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const half2* hs = reinterpret_cast<const half2*>(&us);
    const float2 sa = __half22float2(hs[0]);
    const float2 sb = __half22float2(hs[1]);
    float s[4] = {sa.x, sa.y, sb.x, sb.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    gbx::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
    oh[0] = __floats2half2_rn(v[0], v[1]);
    oh[1] = __floats2half2_rn(v[2], v[3]);
}

__global__ void __launch_bounds__(256) ling_rot_out_add_rmsnorm_k(
    const float* __restrict__ c, const half* __restrict__ svh,
    const uint16_t* __restrict__ x, const float* __restrict__ w,
    uint16_t* __restrict__ h_out, uint16_t* __restrict__ y,
    int n, int sk, int dim, float eps,
    const half* __restrict__ suh_p0, const half* __restrict__ suh_p1, const half* __restrict__ suh_p2,
    half* __restrict__ xh_p0, half* __restrict__ xh_p1, half* __restrict__ xh_p2) {
    __shared__ uint16_t s_res[4096];
    __shared__ uint16_t s_y[4096];
    __shared__ float sm[8];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t base = (size_t)row * dim;
    const size_t m = gridDim.x;

    // Step A: the rot_out_kernel finish of this row. One warp per 128-wide block,
    // each warp covering 4 blocks (the grid.y = 8 CTA layout of rot_out_kernel
    // folded into the 8 warps of this block). Per-column math identical.
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) {
        const int blk = warp + 8 * bb;
        const int col = blk * 128 + 4 * lane;
        const size_t at = (size_t)row * n + col;
        float4 s = __ldcg(reinterpret_cast<const float4*>(c + at));
        for (int q0 = 1; q0 < sk; q0 += 8) {
            float4 u[8];
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) u[d] = __ldcg(reinterpret_cast<const float4*>(c + (size_t)(q0 + d) * m * n + at));
#pragma unroll
            for (int d = 0; d < 8; ++d)
                if (q0 + d < sk) { s.x += u[d].x; s.y += u[d].y; s.z += u[d].z; s.w += u[d].w; }
        }
        float v[4] = {s.x, s.y, s.z, s.w};
        gbx::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * gbx::HAD_SCALE * __half2float(__ldg(svh + col + j));
        const uint32_t x0 = __bfloat16_as_ushort(__float2bfloat16_rn(v[0]));
        const uint32_t x1 = __bfloat16_as_ushort(__float2bfloat16_rn(v[1]));
        const uint32_t x2 = __bfloat16_as_ushort(__float2bfloat16_rn(v[2]));
        const uint32_t x3 = __bfloat16_as_ushort(__float2bfloat16_rn(v[3]));
        uint4 u;
        u.x = x0 | (x1 << 16);
        u.y = x2 | (x3 << 16);
        *reinterpret_cast<uint4*>(s_res + col) = u;
    }

    __syncthreads();

    // Step B: glue.cu's rmsnorm_k<true>, verbatim (unpack8/rbf/pack8/block_sum).
    const int nvec = dim / 8;
    float ss = 0.f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float f[8], r[8];
        const uint4 xu = *(const uint4*)(x + base + (size_t)v * 8);
        f[0] = __uint_as_float(xu.x << 16); f[1] = __uint_as_float(xu.x & 0xFFFF0000u);
        f[2] = __uint_as_float(xu.y << 16); f[3] = __uint_as_float(xu.y & 0xFFFF0000u);
        f[4] = __uint_as_float(xu.z << 16); f[5] = __uint_as_float(xu.z & 0xFFFF0000u);
        f[6] = __uint_as_float(xu.w << 16); f[7] = __uint_as_float(xu.w & 0xFFFF0000u);
        const uint4 ru = *(const uint4*)(s_res + (size_t)v * 8);
        r[0] = __uint_as_float(ru.x << 16); r[1] = __uint_as_float(ru.x & 0xFFFF0000u);
        r[2] = __uint_as_float(ru.y << 16); r[3] = __uint_as_float(ru.y & 0xFFFF0000u);
        r[4] = __uint_as_float(ru.z << 16); r[5] = __uint_as_float(ru.z & 0xFFFF0000u);
        r[6] = __uint_as_float(ru.w << 16); r[7] = __uint_as_float(ru.w & 0xFFFF0000u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t bi = __bfloat16_as_ushort(__float2bfloat16_rn(f[i] + r[i]));
            f[i] = __uint_as_float((uint32_t)bi << 16);
        }
        uint4 ho;
        ho.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[1])) << 16);
        ho.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[3])) << 16);
        ho.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[5])) << 16);
        ho.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f[7])) << 16);
        *(uint4*)(h_out + base + (size_t)v * 8) = ho;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = ss + f[i] * f[i];
    }
    ss = ling_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float s = sm[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = s + sm[w];
    __syncthreads();
    const float inv = 1.0f / sqrtf(s / (float)dim + eps);
    for (int v = threadIdx.x; v < nvec; v += 256) {
        uint4 src = *(uint4*)(h_out + base + (size_t)v * 8);
        float f[8];
        f[0] = __uint_as_float(src.x << 16); f[1] = __uint_as_float(src.x & 0xFFFF0000u);
        f[2] = __uint_as_float(src.y << 16); f[3] = __uint_as_float(src.y & 0xFFFF0000u);
        f[4] = __uint_as_float(src.z << 16); f[5] = __uint_as_float(src.z & 0xFFFF0000u);
        f[6] = __uint_as_float(src.w << 16); f[7] = __uint_as_float(src.w & 0xFFFF0000u);
        const float4 w0 = *(const float4*)(w + (size_t)v * 8), w1 = *(const float4*)(w + (size_t)v * 8 + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = (f[i] * inv) * wv[i];
        uint4 out;
        out.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[1])) << 16);
        out.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[3])) << 16);
        out.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[5])) << 16);
        out.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(o[7])) << 16);
        *(uint4*)(y + base + (size_t)v * 8) = out;
        *(uint4*)(s_y + (size_t)v * 8) = out;
    }

    // Next sub-layer input rotation fused into this epilogue: rotate this row's rmsnorm output (`y`, staged in
    // shared memory as the bf16 codes the separate rot_in launches read back) with the next stage's suh vectors
    // into its rotated inputs (`xh_p*`). Same grid partition as `ling_rot_in_kernel` (one warp per 128-column
    // block, 4 elements per lane), so every output element's bits are the separate launch's. With no prerot
    // arguments the single `__syncthreads()` is the only added cost; `s_y` is not written.
    __syncthreads();
    const bool p0 = suh_p0 && xh_p0;
    const bool p1 = suh_p1 && xh_p1;
    const bool p2 = suh_p2 && xh_p2;
    if (p0 || p1 || p2) {
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int blk = warp + 8 * bb;
            const int col = blk * 128 + 4 * lane;
            if (col >= dim) break;
            __half2 oh[2];
            if (p0) {
                ling_prerot_rot4(s_y, suh_p0, col, lane, oh);
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(xh_p0 + base + col) = ou;
            }
            if (p1) {
                ling_prerot_rot4(s_y, suh_p1, col, lane, oh);
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(xh_p1 + base + col) = ou;
            }
            if (p2) {
                ling_prerot_rot4(s_y, suh_p2, col, lane, oh);
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(xh_p2 + base + col) = ou;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused KDA window + gated norm (`gb_ling_kda_window_and_norm`, `kda::window`
// + `kda::norm` on the decode profile: rows <= 8, no keep, write_final). The
// state step is `state_kernel<R, true, RZ>` verbatim (same helpers, same
// expressions, same order, same --fmad=false); after the G_X blocks of a
// (seq, head) pair have written their y slices, the last of them — found with
// a per-(seq, head) atomic counter (`head_cnt`, zeroed at allocation,
// self-reset here) — runs the `norm_kernel<1>` math for every row of that
// sequence, while the non-last blocks overlap their store_state DRAM writes.
// y, S and out are bit-identical to the two separate launches.
// ---------------------------------------------------------------------------
template <int N>
__device__ __forceinline__ int ling_lane_of_index(int i) {
    int l = 0;
#pragma unroll
    for (int b = 0; b < ling_log2c<N>(); ++b) l |= ((i >> (ling_log2c<N>() - 1 - b)) & 1) << (4 - b);
    return l;
}

template <int R>
__device__ __forceinline__ int ling_row_of_lane(int lane) {
    return ling_owned_index<R>(lane);
}

template <int R>
__device__ __forceinline__ int ling_lane_of_row(int r) {
    return ling_lane_of_index<R>(r);
}

template <int R>
__device__ __forceinline__ float ling_reduce_rows(const float (&v)[R], int lane) {
    float a[R];
#pragma unroll
    for (int i = 0; i < R; ++i) a[i] = v[i];
    return ling_halve_reduce<R>(a, lane);
}

template <int R>
__device__ __forceinline__ void ling_update(float (&s)[R][4], const float (&k)[4], const float (&g)[4], float v_mine,
                                            float beta, int lane) {
    float mem[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        mem[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[r][i] = s[r][i] * g[i];
            mem[r] = mem[r] + s[r][i] * k[i];
        }
    }
    const float delta_mine = (v_mine - ling_reduce_rows<R>(mem, lane)) * beta;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float delta = __shfl_sync(0xffffffffu, delta_mine, ling_lane_of_row<R>(r));
#pragma unroll
        for (int i = 0; i < 4; ++i) s[r][i] = s[r][i] + k[i] * delta;
    }
}

template <int R>
__device__ __forceinline__ float ling_readout(const float (&s)[R][4], const float (&q)[4], int lane) {
    float out[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        out[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) out[r] = out[r] + s[r][i] * q[i];
    }
    return ling_reduce_rows<R>(out, lane);
}

template <int R>
struct ling_RowIn {
    float q[4], k[4], g[4], v, beta;

    __device__ __forceinline__ void load(const float* __restrict__ qp, const float* __restrict__ kp,
                                         const __nv_bfloat16* __restrict__ vp, const float* __restrict__ gp,
                                         const float* __restrict__ bp, int row, int head, int heads, int value0,
                                         int lane) {
        const size_t key = ((size_t)row * heads + head) * D + lane * 4;
        const float4 kk = __ldg(reinterpret_cast<const float4*>(kp + key));
        const float4 gg = __ldg(reinterpret_cast<const float4*>(gp + key));
        k[0] = kk.x; k[1] = kk.y; k[2] = kk.z; k[3] = kk.w;
        g[0] = gg.x; g[1] = gg.y; g[2] = gg.z; g[3] = gg.w;
        const float4 qq = __ldg(reinterpret_cast<const float4*>(qp + key));
        q[0] = qq.x; q[1] = qq.y; q[2] = qq.z; q[3] = qq.w;
        v = __bfloat162float(vp[((size_t)row * heads + head) * D + value0 + ling_row_of_lane<R>(lane)]);
        beta = bp[(size_t)row * heads + head];
    }
};

// `VEC4 = true` (opt-in, `REXL3_LING_KDA_S_VEC4=1`): one 16-byte aligned `__ldg(float4)` / `float4` store per state
// row. `VEC4 = false` (default): the same 4 elements per row as scalar `float` accesses, in
// the same order, so the bits are identical. Compile-time selected (no runtime branch in the state loop).
template <int R, bool VEC4 = true>
__device__ __forceinline__ void ling_load_state(float (&s)[R][4], const float* __restrict__ base, int value0, int lane) {
    if constexpr (VEC4) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 t = __ldg(reinterpret_cast<const float4*>(base + (size_t)(value0 + r) * D + lane * 4));
            s[r][0] = t.x; s[r][1] = t.y; s[r][2] = t.z; s[r][3] = t.w;
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float* p = base + (size_t)(value0 + r) * D + lane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) s[r][c] = p[c];
        }
    }
}

template <int R, bool VEC4 = true>
__device__ __forceinline__ void ling_store_state(float* __restrict__ base, const float (&s)[R][4], int value0, int lane) {
    if constexpr (VEC4) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            *reinterpret_cast<float4*>(base + (size_t)(value0 + r) * D + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float* p = base + (size_t)(value0 + r) * D + lane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) p[c] = s[r][c];
        }
    }
}

template <int R, bool RZ>
__global__ void __launch_bounds__(32 * W_STEP) ling_kda_window_norm_kernel(
        const float* __restrict__ q, const float* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, float* S, const int* __restrict__ parity,
        const int* __restrict__ seq_start, const int* __restrict__ slot, int heads, int* __restrict__ head_cnt,
        float eps, __nv_bfloat16* __restrict__ y, const float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int value0 = (blockIdx.x * W_STEP + warp) * R;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    if (len <= 0) return;
    const size_t s_head = (size_t)D * D;
    const int sl = slot[seq], cur = parity[sl] & 1;
    const float* rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
    float* wr = S + (((size_t)sl * 2 + (cur ^ 1)) * heads + head) * s_head;
    float s[R][4];
    ling_load_state<R>(s, rd, value0, lane);
    ling_RowIn<R> next;
    next.load(q, k, v, g, beta, begin, head, heads, value0, lane);
    for (int j = 0; j < len; ++j) {
        const ling_RowIn<R> in = next;
        if (j + 1 < len) next.load(q, k, v, g, beta, begin + j + 1, head, heads, value0, lane);
        ling_update<R>(s, in.k, in.g, in.v, in.beta, lane);
        const float yv = ling_readout<R>(s, in.q, lane);
        if ((lane & (R == 8 ? 3 : 7)) == 0)
            y[((size_t)(begin + j) * heads + head) * D + value0 + ling_row_of_lane<R>(lane)] =
                RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
    }
    ling_store_state<R>(wr, s, value0, lane);

    // last-block handshake per (seq, head): the block whose atomicAdd returns G_X - 1
    // resets the counter and runs the norm (y is fully visible: every block fenced and
    // added before this one observed the count).
    __syncthreads();
    __threadfence();
    __shared__ int is_last_blk;
    if (threadIdx.x == 0) {
        const int idx = seq * heads + head;
        const int prev = atomicAdd(head_cnt + idx, 1);
        if (prev == (int)gridDim.x - 1) {
            head_cnt[idx] = 0;
            is_last_blk = 1;
        } else {
            is_last_blk = 0;
        }
    }
    __syncthreads();
    if (!is_last_blk) return;

    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    for (int j = warp; j < len; j += W_STEP) {
        const int row = begin + j;
        const size_t off = ((size_t)row * heads + head) * D + lane * 4;
        float x[4];
        ling_load4_bf16(y + off, x);
        const float4 zv = __ldg(reinterpret_cast<const float4*>(z + off));
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
        ss = ling_warp_sum(ss);
        const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
        const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
        __half2 h[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = 2 * i + e;
                o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_ieee(zz[c]);
            }
            h[i] = __floats2half2_rn(o[0], o[1]);
        }
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&h[0]);
        u.y = *reinterpret_cast<const unsigned*>(&h[1]);
        *reinterpret_cast<uint2*>(out + off) = u;
        // The next consumer of `out` (the KDA o_proj's input rotation) fused into this epilogue: rotate the
        // fp16 codes just written with `o_suh` into `o_xh` (the o_proj's rotated input), exactly
        // `ling_rot_in_kernel`'s math (`load4` of the f16 row, the `suh` scale, `fwht128`, `HAD_SCALE`).
        // Bit-identical per element to the separate launch; with `o_suh == nullptr` nothing is written.
        if (o_suh) {
            float v[4];
            const float2 f0 = __half22float2(h[0]);
            const float2 f1 = __half22float2(h[1]);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
            const half2* hs = reinterpret_cast<const half2*>(&us);
            const float2 sa = __half22float2(hs[0]);
            const float2 sb = __half22float2(hs[1]);
            float s[4] = {sa.x, sa.y, sb.x, sb.y};
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= s[j];
            gbx::fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
            __half2 oh[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
            uint2 ou;
            ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
            ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
            *reinterpret_cast<uint2*>(o_xh + off) = ou;
        }
    }
}

GB_EXPORT int gb_ling_kda_window_and_norm(const float* q, const float* k, const void* v, const float* g,
                                          const float* beta, float* S, const int* parity, const int* seq_start,
                                          const int* slot, int n_seq, int heads, int rz, int r_step, void* y,
                                          int* head_cnt, float eps, const float* z, const void* norm_w, void* out,
                                          const void* o_suh, void* o_xh, void* stream) {
    if (n_seq < 0 || heads < 1 || heads % 4 != 0 || (r_step != 4 && r_step != 8)) return (int)cudaErrorInvalidValue;
    if ((o_suh == nullptr) != (o_xh == nullptr)) return (int)cudaErrorInvalidValue;
    if (n_seq == 0) return 0;
    const int gx = D / (r_step * W_STEP);
    cudaStream_t st = gb_stream(stream);
    const int block = 32 * W_STEP;
    if (r_step == 8) {
        if (rz)
            ling_kda_window_norm_kernel<8, true><<<dim3(gx, heads, n_seq), block, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, seq_start, slot, heads, head_cnt, eps,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh);
        else
            ling_kda_window_norm_kernel<8, false><<<dim3(gx, heads, n_seq), block, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, seq_start, slot, heads, head_cnt, eps,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh);
    } else {
        if (rz)
            ling_kda_window_norm_kernel<4, true><<<dim3(gx, heads, n_seq), block, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, seq_start, slot, heads, head_cnt, eps,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh);
        else
            ling_kda_window_norm_kernel<4, false><<<dim3(gx, heads, n_seq), block, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, seq_start, slot, heads, head_cnt, eps,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh);
    }
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Fully fused decode/verify stage (`gb_ling_kda_prep_beta_fgg_window_norm`,
// replacing the sequential `prep_gate_fused` + `window_and_norm` pair): prep +
// beta + fgg + window + norm in ONE launch. Grid `(gx, heads, n_seq)`, 128
// threads per block, zero cross-block barriers (the per-`(seq, head)` last-block
// norm handshake is unchanged). Step 1: warps 0..2 run `ling_prep_block` for
// `head`'s q/k/v and warp 3 the fgg of `head`, staging the per-`(seq, head)`
// slices `s_q/s_k/s_v/s_g`; the global q/k/v/raw_out/g_decay/z writes that keep
// the buffers bit-identical to the separate launches are gated on
// `blockIdx.x == 0`. Step 2: `beta` for `head` over all rows, the source beta
// kernel's 256 logical threads mapped onto our 128 (each thread runs `vt = tid`
// and `vt = tid + 128`, the same acc/reduce math per logical thread and the same
// `sm_beta[wid]` sum order). Step 3: the exact
// `ling_kda_window_norm_kernel<R, RZ>` body reads q/k/v/g/beta from shared.
// Every output element computes the same expressions in the same order as the
// two separate launches.
// ---------------------------------------------------------------------------
template <int R, int MR>
__device__ __forceinline__ void ling_row_in_shared(
        const float (&sq)[MR][128], const float (&sk)[MR][128],
        const __nv_bfloat16 (&sv)[MR][128], const float (&sg)[MR][128],
        const float (&sb)[MR], int sb_idx, int j, int value0, int lane,
        float (&q)[4], float (&k)[4], float (&g)[4], float& v, float& beta) {
    const float4 kk = *reinterpret_cast<const float4*>(&sk[j][lane * 4]);
    const float4 gg = *reinterpret_cast<const float4*>(&sg[j][lane * 4]);
    const float4 qq = *reinterpret_cast<const float4*>(&sq[j][lane * 4]);
    k[0] = kk.x; k[1] = kk.y; k[2] = kk.z; k[3] = kk.w;
    g[0] = gg.x; g[1] = gg.y; g[2] = gg.z; g[3] = gg.w;
    q[0] = qq.x; q[1] = qq.y; q[2] = qq.z; q[3] = qq.w;
    v = __bfloat162float(sv[j][value0 + ling_row_of_lane<R>(lane)]);
    beta = sb[sb_idx];
}

// 2-CTA V-split variant: `sv` holds only this CTA's 64 value columns (indexed by the in-half value row) and `sb` is
// indexed by the row tile's local row `j`.
template <int R, int MR>
__device__ __forceinline__ void ling_row_in_shared_v64(
        const float (&sq)[MR][128], const float (&sk)[MR][128],
        const __nv_bfloat16 (&sv)[MR][64], const float (&sg)[MR][128],
        const float (&sb)[MR], int j, int value0_loc, int lane,
        float (&q)[4], float (&k)[4], float (&g)[4], float& v, float& beta) {
    const float4 kk = *reinterpret_cast<const float4*>(&sk[j][lane * 4]);
    const float4 gg = *reinterpret_cast<const float4*>(&sg[j][lane * 4]);
    const float4 qq = *reinterpret_cast<const float4*>(&sq[j][lane * 4]);
    k[0] = kk.x; k[1] = kk.y; k[2] = kk.z; k[3] = kk.w;
    g[0] = gg.x; g[1] = gg.y; g[2] = gg.z; g[3] = gg.w;
    q[0] = qq.x; q[1] = qq.y; q[2] = qq.z; q[3] = qq.w;
    v = __bfloat162float(sv[j][value0_loc + ling_row_of_lane<R>(lane)]);
    beta = sb[j];
}

template <int R, bool RZ, bool OPT, int MR>
__global__ void __launch_bounds__(128) ling_kda_prep_beta_fgg_window_norm_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x,
        const __nv_bfloat16* __restrict__ b_weight, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep, const half* __restrict__ f_out,
        const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta, float* S,
        const int* __restrict__ parity, int* __restrict__ head_cnt, float eps,
        __nv_bfloat16* __restrict__ y, float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh) {
    __shared__ float s_q[MR][128];
    __shared__ float s_k[MR][128];
    __shared__ float s_g[MR][128];
    __shared__ __nv_bfloat16 s_v[MR][128];
    __shared__ float s_beta[MR];
    __shared__ float sm_beta[MR][8];
    __shared__ float s_z[OPT ? MR : 1][OPT ? 128 : 1];
    __shared__ int is_last_blk;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int value0 = (blockIdx.x * W_STEP + warp) * R;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    if (len <= 0) return;
    const bool g0 = blockIdx.x == 0;

    const size_t s_head = (size_t)D * D;
    const float* rd;
    float* wr;
    if constexpr (OPT) {
        // Resolve the state slice pointer up front and start the DRAM read of this CTA's 16 KB state slice into L2
        // while step 1 (prep/fgg) and step 2 (beta) run. The state read is independent of q/k/v/g/beta and is the
        // kernel's largest DRAM phase; prefetch overlaps it with the prep/beta compute + L2 phase without keeping
        // any state values live in registers (so the register count of the recurrence is untouched).
        const int sl = slot[seq], cur = parity[sl] & 1;
        rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
        wr = S + (((size_t)sl * 2 + (cur ^ 1)) * heads + head) * s_head;
        {
            constexpr int SLICE_LINES = (W_STEP * R * D * 4) / 128;   // 128 B lines in W_STEP * R rows of D floats
            if (threadIdx.x < SLICE_LINES) {
                const float* pfx = rd + (size_t)blockIdx.x * (W_STEP * R) * D + (size_t)threadIdx.x * 32;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx));
            }
        }
    }

    // Step 1: prep q/k/v of `head` (warps 0..2), fgg of `head` (warp 3).
    if (warp < 3) {
        const int unit = warp * heads + head;
        ling_prep_block(qkv, conv_w, conv_pool, seq_start, slot, keep, n_seq, rows, heads,
                        emit_q != 0, skip_full != 0, g0 ? raw_out : nullptr, g0 ? q : nullptr,
                        g0 ? k : nullptr, g0 ? v : nullptr, (float*)s_q, (float*)s_k,
                        (__nv_bfloat16*)s_v, unit, begin, begin + len, 0);
    } else {
        const int C = heads * 128;
        const int ch0 = head * 128 + lane * 4;
        const float decay = expf(__ldg(a_log + head));
        const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + ch0));
        for (int j = 0; j < len; ++j) {
            const size_t off = (size_t)(begin + j) * C + ch0;
            const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f_out + off));
            const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g_out + off));
            const half2* hf = reinterpret_cast<const half2*>(&uf);
            const half2* hg = reinterpret_cast<const half2*>(&ug);
            const float2 fa = __half22float2(hf[0]);
            const float2 fb = __half22float2(hf[1]);
            const float2 za = __half22float2(hg[0]);
            const float2 zb = __half22float2(hg[1]);
            const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
            const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
            const float4 d = make_float4(
                expf(lower * ling_sigmoid_ieee(decay * (fv.x + dtb.x))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.y + dtb.y))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.z + dtb.z))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.w + dtb.w))));
            *reinterpret_cast<float4*>(&s_g[j][lane * 4]) = d;
            if constexpr (OPT) *reinterpret_cast<float4*>(&s_z[j][lane * 4]) = zv;
            if (g0) {
                *reinterpret_cast<float4*>(g_decay + off) = d;
                *reinterpret_cast<float4*>(z + off) = zv;
            }
        }
    }

    // Step 2: beta for `head` over all rows (source beta kernel's 256 threads on
    // our 128: each thread runs vt = tid and vt = tid + 128).
    {
        const int nvec = hidden / 8;
        const __nv_bfloat16* wrow = b_weight + (size_t)head * hidden;
#pragma unroll
        for (int half_w = 0; half_w < 2; ++half_w) {
            const int vt = threadIdx.x + half_w * 128;
            const int wid = vt >> 5;
            const int vlane = vt & 31;
            float acc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
            for (int v = vt; v < nvec; v += 256) {
                float wf[8];
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow) + v);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 t = __bfloat1622float2(b2[i]);
                    wf[2 * i] = t.x;
                    wf[2 * i + 1] = t.y;
                }
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    if (r < rows) {
                        float xf[8];
                        ling_load_x8_bf16(x, (size_t)r * nvec + v, xf);
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                    }
                }
            }
            float flat[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) flat[r] = acc[r];
            const float part = ling_halve_reduce<MR>(flat, vlane);
            const int idx = ling_owned_index<MR>(vlane);
            if ((vlane & ((1 << (5 - ling_log2c<MR>())) - 1)) == 0) sm_beta[idx % MR][wid] = part;
        }
        __syncthreads();
        if (threadIdx.x < MR) {
            const int rr = threadIdx.x;
            if (rr < rows) {
                float s = sm_beta[rr][0];
                for (int wv = 1; wv < 8; ++wv) s = s + sm_beta[rr][wv];
                const float bv = ling_round_bf16(ling_sigmoid_ieee(s));
                s_beta[rr] = bv;
                if (g0 && rr >= begin && rr < begin + len) beta[(size_t)rr * heads + head] = bv;
            }
        }
    }

    __syncthreads();

    // Step 3: the exact `ling_kda_window_norm_kernel<R, RZ>` body, reading
    // q/k/v/g/beta from shared.
    if constexpr (!OPT) {
        const int sl = slot[seq], cur = parity[sl] & 1;
        rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
        wr = S + (((size_t)sl * 2 + (cur ^ 1)) * heads + head) * s_head;
    }
    float s[R][4];
    ling_load_state<R>(s, rd, value0, lane);

    if constexpr (OPT) {
        // Load each row straight from shared memory instead of keeping the next row's q/k/g/v/beta in registers
        // across the update (the same values in the same expressions; the lookahead only cost ~13 live registers).
        for (int j = 0; j < len; ++j) {
            float qq[4], kk[4], gg[4], vv, bb;
            ling_row_in_shared<R, MR>(s_q, s_k, s_v, s_g, s_beta, begin + j, j, value0, lane, qq, kk, gg, vv, bb);
            ling_update<R>(s, kk, gg, vv, bb, lane);
            const float yv = ling_readout<R>(s, qq, lane);
            if ((lane & (R == 8 ? 3 : 7)) == 0)
                y[((size_t)(begin + j) * heads + head) * D + value0 + ling_row_of_lane<R>(lane)] =
                    RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
        }
    } else {
        float cq[4], ck[4], cg[4], cv, cb;
        ling_row_in_shared<R, MR>(s_q, s_k, s_v, s_g, s_beta, begin, 0, value0, lane, cq, ck, cg, cv, cb);
        for (int j = 0; j < len; ++j) {
            // capture the current row first (like the original `const in = next`), then load the next
            float qq[4], kk[4], gg[4], vv, bb;
            qq[0] = cq[0]; qq[1] = cq[1]; qq[2] = cq[2]; qq[3] = cq[3];
            kk[0] = ck[0]; kk[1] = ck[1]; kk[2] = ck[2]; kk[3] = ck[3];
            gg[0] = cg[0]; gg[1] = cg[1]; gg[2] = cg[2]; gg[3] = cg[3];
            vv = cv;
            bb = cb;
            if (j + 1 < len)
                ling_row_in_shared<R, MR>(s_q, s_k, s_v, s_g, s_beta, begin + j + 1, j + 1, value0, lane, cq, ck, cg, cv, cb);
            ling_update<R>(s, kk, gg, vv, bb, lane);
            const float yv = ling_readout<R>(s, qq, lane);
            if ((lane & (R == 8 ? 3 : 7)) == 0)
                y[((size_t)(begin + j) * heads + head) * D + value0 + ling_row_of_lane<R>(lane)] =
                    RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
        }
    }

    if constexpr (OPT) {
        // Handshake first: it only waits on the `y` (and, for g0, `z`/`g_decay`) writes of the recurrence, not on
        // the 16 KiB/CTA state stores. The state write is not consumed inside this kernel, so kernel completion
        // makes it visible; issuing it after the fence lets the stores drain while the last CTA runs the norm.
        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            const int idx = seq * heads + head;
            const int prev = atomicAdd(head_cnt + idx, 1);
            if (prev == (int)gridDim.x - 1) {
                head_cnt[idx] = 0;
                is_last_blk = 1;
            } else {
                is_last_blk = 0;
            }
        }
        __syncthreads();
        ling_store_state<R>(wr, s, value0, lane);
        if (!is_last_blk) return;
    } else {
        ling_store_state<R>(wr, s, value0, lane);

        __syncthreads();
        __threadfence();
        if (threadIdx.x == 0) {
            const int idx = seq * heads + head;
            const int prev = atomicAdd(head_cnt + idx, 1);
            if (prev == (int)gridDim.x - 1) {
                head_cnt[idx] = 0;
                is_last_blk = 1;
            } else {
                is_last_blk = 0;
            }
        }
        __syncthreads();
        if (!is_last_blk) return;
    }

    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    float ssuh_opt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (OPT) {
        if (o_suh) {
            const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
            const half2* hs = reinterpret_cast<const half2*>(&us);
            const float2 sa = __half22float2(hs[0]);
            const float2 sb = __half22float2(hs[1]);
            ssuh_opt[0] = sa.x; ssuh_opt[1] = sa.y; ssuh_opt[2] = sb.x; ssuh_opt[3] = sb.y;
        }
    }
    for (int j = warp; j < len; j += W_STEP) {
        const int row = begin + j;
        const size_t off = ((size_t)row * heads + head) * D + lane * 4;
        float x[4];
        if constexpr (OPT)
            ling_load4_bf16_cg(y + off, x);
        else
            ling_load4_bf16(y + off, x);
        float4 zv;
        if constexpr (OPT)
            zv = *reinterpret_cast<const float4*>(&s_z[j][lane * 4]);
        else
            zv = __ldg(reinterpret_cast<const float4*>(z + off));
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
        ss = ling_warp_sum(ss);
        const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
        const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
        __half2 h[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = 2 * i + e;
                o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_ieee(zz[c]);
            }
            h[i] = __floats2half2_rn(o[0], o[1]);
        }
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&h[0]);
        u.y = *reinterpret_cast<const unsigned*>(&h[1]);
        *reinterpret_cast<uint2*>(out + off) = u;
        // The next consumer of `out` (the KDA o_proj's input rotation) fused into this epilogue: rotate the
        // fp16 codes just written with `o_suh` into `o_xh`, exactly `ling_rot_in_kernel`'s math. Bit-identical
        // per element to the separate launch; with `o_suh == nullptr` nothing is written.
        if (o_suh) {
            float v[4];
            const float2 f0 = __half22float2(h[0]);
            const float2 f1 = __half22float2(h[1]);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            float ssuh[4];
            if constexpr (OPT) {
                ssuh[0] = ssuh_opt[0]; ssuh[1] = ssuh_opt[1]; ssuh[2] = ssuh_opt[2]; ssuh[3] = ssuh_opt[3];
            } else {
                const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
                const half2* hs = reinterpret_cast<const half2*>(&us);
                const float2 sa = __half22float2(hs[0]);
                const float2 sb = __half22float2(hs[1]);
                ssuh[0] = sa.x; ssuh[1] = sa.y; ssuh[2] = sb.x; ssuh[3] = sb.y;
            }
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) v[jj] *= ssuh[jj];
            gbx::fwht128(v, lane);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) v[jj] *= gbx::HAD_SCALE;
            __half2 oh[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
            uint2 ou;
            ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
            ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
            *reinterpret_cast<uint2*>(o_xh + off) = ou;
        }
    }
}

// Shared-memory variant of `ling_load4_bf16` (no `__ldg`: the operand is a shared pointer). Same conversions, same bits.
__device__ __forceinline__ void ling_load4_bf16_smem(const __nv_bfloat16* p, float (&x)[4]) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(p);
    const __nv_bfloat162 a = p2[0], b = p2[1];
    x[0] = __low2float(a);
    x[1] = __high2float(a);
    x[2] = __low2float(b);
    x[3] = __high2float(b);
}

// ---------------------------------------------------------------------------
// 1-CTA-per-head decode/verify stage (fallback of `REXL3_LING_KDA_2CTA=0`, and
// the path when `y == nullptr`; `REXL3_LING_KDA_DEC_1CTA=0` reverts further to
// the 4-CTA `ling_kda_prep_beta_fgg_window_norm_kernel` above). Grid
// `(1, heads, n_seq)`, 256 threads (8 warps), `__launch_bounds__(256, 2)`.
// Fixed 8-row staging tile (20,768 B static smem for every n_seq / rows; longer
// sequences run the tile loop twice carrying state through `wr`), so the norm
// epilogue reads `s_y`/`s_z` of the current tile with no `head_cnt` atomic.
//   * Prefetch the head's whole 64 KiB state slice into L2 (2 lines/thread).
//   * Step 1 (warps 0..2: `ling_prep_block` q/k/v; warp 3: fgg) and Step 2
//     (warps 4..7: `beta`) are independent and run concurrently before one
//     `__syncthreads()`. The beta mapping is the 4-CTA kernel's 256 logical
//     threads on warps 4..7 (`vt = (tid - 128) + half_w * 128`), so the same
//     `sm_beta[8][8]` parts are summed in the same order -> identical bits.
//   * Step 3: each warp runs two R = 8 passes (`value0 = warp * 16 + p * 8`)
//     with the exact `ling_load_state<8>` / `ling_row_in_shared<8, 8>` /
//     `ling_update<8>` / `ling_readout<8>` / `ling_store_state<8>` helpers,
//     writing `yv` to shared `s_y` and (if non-null) global `y`.
//   * Step 4: `for (j = warp; j < tn; j += 8)` gated RMSNorm + `fwht128`
//     rotation from the tile's `s_y` / `s_z`.
// Every output element computes the same expressions in the same order as the
// 4-CTA kernel, so every byte of raw/q/k/v/g_decay/z/beta/y/S/out/o_xh matches.
// ---------------------------------------------------------------------------
template <bool RZ, bool FAST, bool SVEC4 = true>
__global__ void __launch_bounds__(256, 2) ling_kda_prep_beta_fgg_window_norm_1cta_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x,
        const __nv_bfloat16* __restrict__ b_weight, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep, const half* __restrict__ f_out,
        const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta, float* S,
        const int* __restrict__ parity, float eps,
        __nv_bfloat16* __restrict__ y, float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh) {
    // Fixed 8-row staging tile: static shared memory is 20,768 B for EVERY n_seq / rows (the old MR = rows
    // template doubled it to 41,536 B at rows = 12 because rows summed across sequences; each CTA only ever
    // handles ONE sequence `blockIdx.z`). A sequence longer than 8 rows (only possible when rows > 8) runs the
    // tile loop twice with the state carried through `wr`.
    __shared__ float s_q[8][128];
    __shared__ float s_k[8][128];
    __shared__ float s_g[8][128];
    __shared__ float s_z[8][128];
    __shared__ __nv_bfloat16 s_v[8][128];
    __shared__ __nv_bfloat16 s_y[8][128];
    __shared__ float s_beta[8];
    __shared__ float sm_beta[8][8];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, seq = blockIdx.z;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    if (len <= 0) return;

    const size_t s_head = (size_t)D * D;
    const int sl = slot[seq], cur = parity[sl] & 1;
    const float* rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
    float* wr = S + (((size_t)sl * 2 + (cur ^ 1)) * heads + head) * s_head;
    {
        // Prefetch the head's whole 64 KiB state slice into L2 (512 128-byte lines = 2 per thread) so it arrives
        // while Step 1 + Step 2 run.
        const float* pfx = rd + (size_t)threadIdx.x * 32;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx + 256 * 32));
    }

    for (int t0 = 0; t0 < len; t0 += 8) {
        const int r0 = begin + t0;
        const int tn = min(8, len - t0);
        // Step 1 (warps 0..3) + Step 2 (warps 4..7) concurrently; one sync after both. With grid.x == 1 every
        // global q/k/v/raw_out/g_decay/z/beta write is unconditional.
        if (warp < 3) {
            const int unit = warp * heads + head;
            ling_prep_block<FAST>(qkv, conv_w, conv_pool, seq_start, slot, keep, n_seq, rows, heads,
                            emit_q != 0, skip_full != 0, raw_out, q, k, v, (float*)s_q, (float*)s_k,
                            (__nv_bfloat16*)s_v, unit, r0, r0 + tn, 0);
        } else if (warp == 3) {
            const int C = heads * 128;
            const int ch0 = head * 128 + lane * 4;
            const float decay = ling_exp_t<FAST>(__ldg(a_log + head));
            const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + ch0));
            for (int j = 0; j < tn; ++j) {
                const size_t off = (size_t)(r0 + j) * C + ch0;
                const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f_out + off));
                const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g_out + off));
                const half2* hf = reinterpret_cast<const half2*>(&uf);
                const half2* hg = reinterpret_cast<const half2*>(&ug);
                const float2 fa = __half22float2(hf[0]);
                const float2 fb = __half22float2(hf[1]);
                const float2 za = __half22float2(hg[0]);
                const float2 zb = __half22float2(hg[1]);
                const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
                const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
                const float4 d = make_float4(
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.x + dtb.x))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.y + dtb.y))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.z + dtb.z))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.w + dtb.w))));
                *reinterpret_cast<float4*>(&s_g[j][lane * 4]) = d;
                *reinterpret_cast<float4*>(&s_z[j][lane * 4]) = zv;
                *reinterpret_cast<float4*>(g_decay + off) = d;
                *reinterpret_cast<float4*>(z + off) = zv;
            }
        } else {
            const int nvec = hidden / 8;
            const __nv_bfloat16* wrow = b_weight + (size_t)head * hidden;
            const int tid_b = threadIdx.x - 128;  // 0..127, the 4-CTA kernel's threadIdx.x
#pragma unroll
            for (int half_w = 0; half_w < 2; ++half_w) {
                const int vt = tid_b + half_w * 128;
                const int wid = vt >> 5;
                const int vlane = vt & 31;
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
                for (int v = vt; v < nvec; v += 256) {
                    float wf[8];
                    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow) + v);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 t = __bfloat1622float2(b2[i]);
                        wf[2 * i] = t.x;
                        wf[2 * i + 1] = t.y;
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < tn) {
                            float xf[8];
                            ling_load_x8_bf16(x, (size_t)(r0 + r) * nvec + v, xf);
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                        }
                    }
                }
                float flat[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) flat[r] = acc[r];
                const float part = ling_halve_reduce<8>(flat, vlane);
                const int idx = ling_owned_index<8>(vlane);
                if ((vlane & 3) == 0) sm_beta[idx % 8][wid] = part;
            }
        }
        __syncthreads();

        if (threadIdx.x < 8) {
            const int rr = threadIdx.x;
            if (rr < tn) {
                float s = sm_beta[rr][0];
                for (int wv = 1; wv < 8; ++wv) s = s + sm_beta[rr][wv];
                const float bv = ling_round_bf16(ling_sigmoid_t<FAST>(s));
                s_beta[rr] = bv;
                beta[(size_t)(r0 + rr) * heads + head] = bv;
            }
        }
        __syncthreads();

        // Step 3: the 4-CTA kernel's recurrence body, 8 warps x two R = 8 passes = all 128 value rows of the head.
        for (int p = 0; p < 2; ++p) {
            const int value0 = warp * 16 + p * 8;
            float s[8][4];
            if (t0 == 0) ling_load_state<8, SVEC4>(s, rd, value0, lane);
            else ling_load_state<8, SVEC4>(s, wr, value0, lane);
            for (int j = 0; j < tn; ++j) {
                float qq[4], kk[4], gg[4], vv, bb;
                ling_row_in_shared<8, 8>(s_q, s_k, s_v, s_g, s_beta, j, j, value0, lane, qq, kk, gg, vv, bb);
                ling_update<8>(s, kk, gg, vv, bb, lane);
                const float yv = ling_readout<8>(s, qq, lane);
                if ((lane & 3) == 0) {
                    const __nv_bfloat16 bv = RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
                    const int row_v = value0 + ling_row_of_lane<8>(lane);
                    s_y[j][row_v] = bv;
                    if (y != nullptr) y[((size_t)(r0 + j) * heads + head) * D + row_v] = bv;
                }
            }
            ling_store_state<8, SVEC4>(wr, s, value0, lane);
        }

        // Step 4: gated RMSNorm + o_xh rotation straight off shared `s_y` / `s_z` (no cross-CTA handshake).
        __syncthreads();
        float wt[4];
        ling_load4_bf16(norm_w + lane * 4, wt);
        float ssuh_opt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (o_suh) {
            const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
            const half2* hs = reinterpret_cast<const half2*>(&us);
            const float2 sa = __half22float2(hs[0]);
            const float2 sb = __half22float2(hs[1]);
            ssuh_opt[0] = sa.x; ssuh_opt[1] = sa.y; ssuh_opt[2] = sb.x; ssuh_opt[3] = sb.y;
        }
        for (int j = warp; j < tn; j += 8) {
            const int row = r0 + j;
            const size_t off = ((size_t)row * heads + head) * D + lane * 4;
            float xv[4];
            ling_load4_bf16_smem(&s_y[j][lane * 4], xv);
            const float4 zv = *reinterpret_cast<const float4*>(&s_z[j][lane * 4]);
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + xv[i] * xv[i];
            ss = ling_warp_sum(ss);
            const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
            const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
            __half2 h[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float o[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * i + e;
                    o[e] = ((xv[c] * wt[c]) * rmf) * ling_sigmoid_t<FAST>(zz[c]);
                }
                h[i] = __floats2half2_rn(o[0], o[1]);
            }
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&h[0]);
            u.y = *reinterpret_cast<const unsigned*>(&h[1]);
            *reinterpret_cast<uint2*>(out + off) = u;
            if (o_suh) {
                float v[4];
                const float2 f0 = __half22float2(h[0]);
                const float2 f1 = __half22float2(h[1]);
                v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
                float ssuh[4];
                ssuh[0] = ssuh_opt[0]; ssuh[1] = ssuh_opt[1]; ssuh[2] = ssuh_opt[2]; ssuh[3] = ssuh_opt[3];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) v[jj] *= ssuh[jj];
                gbx::fwht128(v, lane);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) v[jj] *= gbx::HAD_SCALE;
                __half2 oh[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
                uint2 ou;
                ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
                ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
                *reinterpret_cast<uint2*>(o_xh + off) = ou;
            }
        }
        if (t0 + 8 < len) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Zero-extra-VRAM speculative tree verify / commit for the 1-CTA decode stage.
//
// Tree contract (`rows in [2..=8]`, `n_seq == 1`, root = node 0, topological order `0 <= parent[r] < r`):
//   `tree_parents` byte r (`(tree_parents >> (8 * r)) & 0xFF`) is `(uint8_t)parent[r]`, with
//   `parent[0] = 0xFF`. EVERY valid 2..=8 node topology is supported: leaf children are evaluated
//   read-only from the register state (ZERO extra DRAM traffic), and any branch whose parent is not
//   the node currently in registers reloads the old committed state `pool[rd]` and replays its tiny
//   root-to-parent ancestor chain in registers (ZERO extra VRAM, exact on multi-fork trees). The
//   verify kernel never flips `parity`; the commit kernel replays the winning path from the old
//   committed state and flips it exactly once.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int ling_tree_parent(uint64_t tree_parents, int node) {
    if (node < 0) return -1;
    const int p = (int)((tree_parents >> (8 * node)) & 0xFF);
    return p == 0xFF ? -1 : p;
}

// Tree variant of `ling_prep_block`: the 3 causal conv taps of node `row` are its 3 ancestors on the
// root-to-row path (walking `parent`), falling back to `conv_pool[slot][2], [1], [0]` past the root.
// Every node computes the same conv1d -> silu -> l2norm -> Q_SCALE expressions as the linear sequence
// along its own root-to-node path, and writes raw/q/k/v into the record/workspace and shared staging.
template <bool FAST = false>
__device__ __forceinline__ void ling_prep_block_tree(
        const void* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, int slot0, uint64_t tree_parents,
        int rows, int heads, bool emit_q, __nv_bfloat16* __restrict__ raw_out,
        float* __restrict__ q, float* __restrict__ k, __nv_bfloat16* __restrict__ v,
        float* __restrict__ sq_sm, float* __restrict__ sk_sm, __nv_bfloat16* __restrict__ sv_sm,
        int unit) {
    const int lane = threadIdx.x & 31;
    const size_t conv_dim = (size_t)3 * heads * D;
    const int ch0 = unit * D + lane * 4;
    const size_t pool_base = (size_t)slot0 * KEEP;

    const __nv_bfloat162* w02 = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)ch0 * 4);
    const __nv_bfloat162 wa0 = __ldg(w02), wa1 = __ldg(w02 + 1), wa2 = __ldg(w02 + 2), wa3 = __ldg(w02 + 3);
    const __nv_bfloat162* w12 = w02 + 4;
    const __nv_bfloat162 wb0 = __ldg(w12), wb1 = __ldg(w12 + 1), wb2 = __ldg(w12 + 2), wb3 = __ldg(w12 + 3);
    float wt[16];
    wt[0] = __low2float(wa0); wt[1] = __high2float(wa0);
    wt[2] = __low2float(wa1); wt[3] = __high2float(wa1);
    wt[4] = __low2float(wa2); wt[5] = __high2float(wa2);
    wt[6] = __low2float(wa3); wt[7] = __high2float(wa3);
    wt[8] = __low2float(wb0); wt[9] = __high2float(wb0);
    wt[10] = __low2float(wb1); wt[11] = __high2float(wb1);
    wt[12] = __low2float(wb2); wt[13] = __high2float(wb2);
    wt[14] = __low2float(wb3); wt[15] = __high2float(wb3);

    for (int row = 0; row < rows; ++row) {
        float x0[4];
        ling_load_raw4_f32(qkv, (size_t)row * conv_dim + ch0, x0);
        if (raw_out) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(x0[0], x0[1]);
            const __nv_bfloat162 b = __floats2bfloat162_rn(x0[2], x0[3]);
            *reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) = a;
            *(reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) + 1) = b;
        }
        const int a1 = ling_tree_parent(tree_parents, row);
        const int a2 = ling_tree_parent(tree_parents, a1);
        const int a3 = ling_tree_parent(tree_parents, a2);
        // Depth along the root-to-row path (number of tokens before `row` in its path): a tap missing
        // past the root consumes `conv_pool[slot][slot_idx + depth]`, matching the linear window shift.
        int depth = 0;
        for (int cur = row; ; ) {
            const int p = ling_tree_parent(tree_parents, cur);
            if (p < 0) break;
            ++depth;
            cur = p;
        }
        float xw[3][4];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int node = (j == 0) ? a1 : (j == 1) ? a2 : a3;
            const int slot_idx = 2 - j;
            if (node >= 0) ling_load_raw4_f32(qkv, (size_t)node * conv_dim + ch0, xw[slot_idx]);
            else ling_load4_bf16(conv_pool + (pool_base + (size_t)(slot_idx + depth)) * conv_dim + ch0,
                                 xw[slot_idx]);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], j < 3 ? xw[j][c] : x0[c], acc[c]);
        }
        float cc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float e = FAST ? __expf(-acc[i]) : expf(-acc[i]);
            cc[i] = ling_round_bf16(acc[i] / (1.0f + e));
        }
        if (unit < 2 * heads) {
            const bool is_q = unit < heads;
            if (!is_q || emit_q || (sq_sm != nullptr)) {
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = ss + cc[i] * cc[i];
                ss = ling_warp_sum(ss);
                const float inv = 1.0f / sqrtf(ss + L2_EPS);
                const float t0 = cc[0] * inv, t1 = cc[1] * inv, t2 = cc[2] * inv, t3 = cc[3] * inv;
                const float4 out = is_q ? make_float4(t0 * Q_SCALE, t1 * Q_SCALE, t2 * Q_SCALE, t3 * Q_SCALE)
                                        : make_float4(t0, t1, t2, t3);
                if (sq_sm && is_q)
                    *reinterpret_cast<float4*>(sq_sm + (size_t)row * D + lane * 4) = out;
                else if (sk_sm && !is_q)
                    *reinterpret_cast<float4*>(sk_sm + (size_t)row * D + lane * 4) = out;
                if (q && is_q && emit_q) {
                    float* dst = q + ((size_t)row * heads + unit) * D + lane * 4;
                    *reinterpret_cast<float4*>(dst) = out;
                } else if (k && !is_q) {
                    float* dst = k + ((size_t)row * heads + (unit - heads)) * D + lane * 4;
                    *reinterpret_cast<float4*>(dst) = out;
                }
            }
        } else {
            const int hv = unit - 2 * heads;
            const int lane_col = lane * 4;
            const __nv_bfloat162 a = __floats2bfloat162_rn(cc[0], cc[1]);
            const __nv_bfloat162 b = __floats2bfloat162_rn(cc[2], cc[3]);
            if (sv_sm) {
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sv_sm + (size_t)row * D + lane_col);
                dst[0] = a;
                dst[1] = b;
            }
            if (v) {
                *reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane_col) = a;
                *(reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane_col) + 1) = b;
            }
        }
    }
}

// 1-CTA-per-head tree verify. Same 256-thread / 8-warp layout and shared staging as the linear 1-CTA
// kernel, with a general tree schedule built by thread 0: chain nodes are visited by continuing at a
// child while possible (state already in registers), otherwise the old committed state `pool[rd]` is
// reloaded and the node's root-to-parent ancestor chain is replayed in registers (`t_reload`).
// Leaf children are evaluated READ-ONLY from the register state `s` (exact expression order of
// `ling_update` + `ling_readout`, without mutating `s`): zero extra state registers, zero extra DRAM
// traffic. `parity` is never changed here.
template <bool RZ, bool FAST, bool SVEC4 = true, bool META_DEV = false>
__global__ void __launch_bounds__(256, 2) ling_kda_prep_beta_fgg_window_norm_tree_1cta_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x,
        const __nv_bfloat16* __restrict__ b_weight, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ slot,
        const half* __restrict__ f_out, const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int rows, int heads, int hidden,
        int emit_q, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta, float* S,
        const int* __restrict__ parity, float eps,
        __nv_bfloat16* __restrict__ y, float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh, uint64_t tree_parents_arg,
        const uint64_t* __restrict__ tree_meta) {
    // CUDA-graph-safe `_dev` path: the per-round tree topology is read from the 64-byte device
    // buffer `tree_meta` (tree_parents = tree_meta[0]) instead of a host scalar, so the launch has
    // no per-round host dependency and can be captured in a graph.
    const uint64_t tree_parents = META_DEV ? __ldg(tree_meta) : tree_parents_arg;
    __shared__ float s_q[8][128];
    __shared__ float s_k[8][128];
    __shared__ float s_g[8][128];
    __shared__ float s_z[8][128];
    __shared__ __nv_bfloat16 s_v[8][128];
    __shared__ __nv_bfloat16 s_y[8][128];
    __shared__ float s_beta[8];
    __shared__ float sm_beta[8][8];
    // Traversal schedule built once by thread 0 from `tree_parents`: the non-leaf ("chain") nodes in
    // visit order, plus for each step flagged `t_reload` the ancestor chain (root..parent) that must be
    // replayed from the old state before applying that node. Every valid 2..=8 node tree is covered.
    __shared__ int t_par[8];
    __shared__ unsigned char t_leaf[8];
    __shared__ unsigned char t_order[8];
    __shared__ unsigned char t_reload[8];
    __shared__ unsigned char t_replay[8][8];
    __shared__ unsigned char t_replay_len[8];
    __shared__ unsigned char t_emitted[8];
    __shared__ int t_order_len;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y;
    const int sl = slot[0];
    const size_t s_head = (size_t)D * D;
    const int cur = parity[sl] & 1;
    const float* rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
    {
        const float* pfx = rd + (size_t)threadIdx.x * 32;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx + 256 * 32));
    }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            t_par[r] = -1;
            t_leaf[r] = 1;
            t_order[r] = 0;
            t_reload[r] = 0;
            t_replay_len[r] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) t_replay[r][k] = 0;
        }
        for (int r = 0; r < 8; ++r) t_emitted[r] = 0;
        for (int r = 0; r < rows; ++r) {
            const int p = (int)((tree_parents >> (8 * r)) & 0xFF);
            t_par[r] = (r == 0 || p == 0xFF) ? -1 : p;
        }
        for (int r = 1; r < rows; ++r)
            if (t_par[r] >= 0) t_leaf[t_par[r]] = 0;
        // Chain schedule: root first, then greedily continue at children of the node currently in `s`
        // (reload = 0, no state recompute); when no unvisited chain child of the current node remains,
        // pick the next unvisited chain node whose parent is already emitted and flag it `reload = 1`
        // together with its root..parent ancestor chain to replay from `pool[rd]`.
        int ol = 0;
        t_order[ol] = 0;
        t_reload[ol] = 0;
        t_replay_len[ol] = 0;
        t_emitted[0] = 1;
        ++ol;
        int cur_n = 0;
        while (ol < rows) {
            int pick = -1;
            for (int r = 1; r < rows; ++r) {
                if (t_emitted[r] || t_leaf[r]) continue;
                if (t_par[r] == cur_n) { pick = r; break; }
            }
            int reload = 0;
            if (pick < 0) {
                for (int r = 1; r < rows; ++r) {
                    if (t_emitted[r] || t_leaf[r]) continue;
                    const int p = t_par[r];
                    if (p >= 0 && !t_emitted[p]) continue;
                    pick = r;
                    reload = 1;
                    break;
                }
            }
            if (pick < 0) break;
            t_order[ol] = (unsigned char)pick;
            t_reload[ol] = (unsigned char)reload;
            if (reload) {
                // Collect ancestors parent..root into t_replay then reverse to root..parent.
                int rl = 0;
                for (int c = t_par[pick]; c >= 0 && rl < 8; c = t_par[c])
                    t_replay[ol][rl++] = (unsigned char)c;
                for (int a = 0, b = rl - 1; a < b; ++a, --b) {
                    const unsigned char tmp = t_replay[ol][a];
                    t_replay[ol][a] = t_replay[ol][b];
                    t_replay[ol][b] = tmp;
                }
                t_replay_len[ol] = (unsigned char)rl;
            } else {
                t_replay_len[ol] = 0;
            }
            t_emitted[pick] = 1;
            ++ol;
            cur_n = pick;
        }
        t_order_len = ol;
    }

    if (warp < 3) {
        const int unit = warp * heads + head;
        ling_prep_block_tree<FAST>(qkv, conv_w, conv_pool, sl, tree_parents, rows, heads, emit_q != 0,
                                   raw_out, q, k, v, (float*)s_q, (float*)s_k, (__nv_bfloat16*)s_v, unit);
    } else if (warp == 3) {
        const int C = heads * 128;
        const int ch0 = head * 128 + lane * 4;
        const float decay = ling_exp_t<FAST>(__ldg(a_log + head));
        const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + ch0));
        for (int j = 0; j < rows; ++j) {
            const size_t off = (size_t)j * C + ch0;
            const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f_out + off));
            const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g_out + off));
            const half2* hf = reinterpret_cast<const half2*>(&uf);
            const half2* hg = reinterpret_cast<const half2*>(&ug);
            const float2 fa = __half22float2(hf[0]);
            const float2 fb = __half22float2(hf[1]);
            const float2 za = __half22float2(hg[0]);
            const float2 zb = __half22float2(hg[1]);
            const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
            const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
            const float4 d = make_float4(
                ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.x + dtb.x))),
                ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.y + dtb.y))),
                ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.z + dtb.z))),
                ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.w + dtb.w))));
            *reinterpret_cast<float4*>(&s_g[j][lane * 4]) = d;
            *reinterpret_cast<float4*>(&s_z[j][lane * 4]) = zv;
            *reinterpret_cast<float4*>(g_decay + off) = d;
            *reinterpret_cast<float4*>(z + off) = zv;
        }
    } else {
        const int nvec = hidden / 8;
        const __nv_bfloat16* wrow = b_weight + (size_t)head * hidden;
        const int tid_b = threadIdx.x - 128;
#pragma unroll
        for (int half_w = 0; half_w < 2; ++half_w) {
            const int vt = tid_b + half_w * 128;
            const int wid = vt >> 5;
            const int vlane = vt & 31;
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int v = vt; v < nvec; v += 256) {
                float wf[8];
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow) + v);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 t = __bfloat1622float2(b2[i]);
                    wf[2 * i] = t.x;
                    wf[2 * i + 1] = t.y;
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        float xf[8];
                        ling_load_x8_bf16(x, (size_t)r * nvec + v, xf);
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                    }
                }
            }
            float flat[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) flat[r] = acc[r];
            const float part = ling_halve_reduce<8>(flat, vlane);
            const int idx = ling_owned_index<8>(vlane);
            if ((vlane & 3) == 0) sm_beta[idx % 8][wid] = part;
        }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const int rr = threadIdx.x;
        if (rr < rows) {
            float s = sm_beta[rr][0];
            for (int wv = 1; wv < 8; ++wv) s = s + sm_beta[rr][wv];
            const float bv = ling_round_bf16(ling_sigmoid_t<FAST>(s));
            s_beta[rr] = bv;
            beta[(size_t)rr * heads + head] = bv;
        }
    }
    __syncthreads();

    // Step 3: tree recurrence per warp, two R = 8 passes covering all 128 value rows of the head.
    for (int p = 0; p < 2; ++p) {
        const int value0 = warp * 16 + p * 8;
        float s[8][4];
        ling_load_state<8, SVEC4>(s, rd, value0, lane);
        for (int idx = 0; idx < t_order_len; ++idx) {
            const int node = (int)t_order[idx];
            if (t_reload[idx]) {
                // Reload the old committed state and replay root..parent[node] in registers so this
                // branch starts from the exact state its parent reached on the sequential path.
                ling_load_state<8, SVEC4>(s, rd, value0, lane);
                const int rl = (int)t_replay_len[idx];
                for (int k = 0; k < rl; ++k) {
                    const int a = (int)t_replay[idx][k];
                    float aq[4], ak[4], ag[4], av, ab;
                    ling_row_in_shared<8, 8>(s_q, s_k, s_v, s_g, s_beta, a, a, value0, lane, aq, ak, ag, av, ab);
                    ling_update<8>(s, ak, ag, av, ab, lane);
                }
            }
            float qq[4], kk[4], gg[4], vv, bb;
            ling_row_in_shared<8, 8>(s_q, s_k, s_v, s_g, s_beta, node, node, value0, lane, qq, kk, gg, vv, bb);
            ling_update<8>(s, kk, gg, vv, bb, lane);
            const float yv = ling_readout<8>(s, qq, lane);
            if ((lane & 3) == 0) {
                const __nv_bfloat16 bv = RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
                const int row_v = value0 + ling_row_of_lane<8>(lane);
                s_y[node][row_v] = bv;
                if (y != nullptr) y[((size_t)node * heads + head) * D + row_v] = bv;
            }
            // Leaf children of `node`: exact one-step read-only evaluation from `s`, never mutating it.
            for (int c = 0; c < rows; ++c) {
                if (c == node || t_par[c] != node || !t_leaf[c]) continue;
                float qc[4], kc[4], gc[4], vc, bc;
                ling_row_in_shared<8, 8>(s_q, s_k, s_v, s_g, s_beta, c, c, value0, lane, qc, kc, gc, vc, bc);
                float tmp[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float dec = s[r][i] * gc[i];
                        acc = acc + dec * kc[i];
                    }
                    tmp[r] = acc;
                }
                const float sk_mine = ling_reduce_rows<8>(tmp, lane);
                const float delta_mine = (vc - sk_mine) * bc;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float delta = __shfl_sync(0xffffffffu, delta_mine, ling_lane_of_row<8>(r));
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float dec = s[r][i] * gc[i];
                        acc = acc + (dec + kc[i] * delta) * qc[i];
                    }
                    tmp[r] = acc;
                }
                const float yc = ling_reduce_rows<8>(tmp, lane);
                if ((lane & 3) == 0) {
                    const __nv_bfloat16 bv = RZ ? __float2bfloat16_rz(yc) : __float2bfloat16_rn(yc);
                    const int row_v = value0 + ling_row_of_lane<8>(lane);
                    s_y[c][row_v] = bv;
                    if (y != nullptr) y[((size_t)c * heads + head) * D + row_v] = bv;
                }
            }
        }
    }

    // Step 4: gated RMSNorm + optional o_xh rotation, one node row per warp-strided iteration.
    __syncthreads();
    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    float ssuh_opt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o_suh) {
        const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
        const half2* hs = reinterpret_cast<const half2*>(&us);
        const float2 sa = __half22float2(hs[0]);
        const float2 sb = __half22float2(hs[1]);
        ssuh_opt[0] = sa.x; ssuh_opt[1] = sa.y; ssuh_opt[2] = sb.x; ssuh_opt[3] = sb.y;
    }
    for (int j = warp; j < rows; j += 8) {
        const size_t off = ((size_t)j * heads + head) * D + lane * 4;
        float xv[4];
        ling_load4_bf16_smem(&s_y[j][lane * 4], xv);
        const float4 zv = *reinterpret_cast<const float4*>(&s_z[j][lane * 4]);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + xv[i] * xv[i];
        ss = ling_warp_sum(ss);
        const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
        const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
        __half2 h[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = 2 * i + e;
                o[e] = ((xv[c] * wt[c]) * rmf) * ling_sigmoid_t<FAST>(zz[c]);
            }
            h[i] = __floats2half2_rn(o[0], o[1]);
        }
        uint2 u;
        u.x = *reinterpret_cast<const unsigned*>(&h[0]);
        u.y = *reinterpret_cast<const unsigned*>(&h[1]);
        *reinterpret_cast<uint2*>(out + off) = u;
        if (o_suh) {
            float v[4];
            const float2 f0 = __half22float2(h[0]);
            const float2 f1 = __half22float2(h[1]);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            float ssuh[4];
            ssuh[0] = ssuh_opt[0]; ssuh[1] = ssuh_opt[1]; ssuh[2] = ssuh_opt[2]; ssuh[3] = ssuh_opt[3];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) v[jj] *= ssuh[jj];
            gbx::fwht128(v, lane);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) v[jj] *= gbx::HAD_SCALE;
            __half2 oh[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
            uint2 ou;
            ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
            ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
            *reinterpret_cast<uint2*>(o_xh + off) = ou;
        }
    }
}

// Winning-path prep for the commit step: recompute the exact `conv1d -> silu -> l2norm` f32 `k`
// and `conv1d -> silu` bf16 `v` for steps `0..win_len-1` of the winning path from THIS layer's raw
// rows (`rec.qkv` / `raw`) and `conv_pool` plus `conv_w`. The shared decode workspace `ws.k`/`ws.v`
// is overwritten by every KDA layer, so the commit must never read it as an input; it only uses it
// as scratch output. Grid (1, heads), block 64 (warp 0 = k, warp 1 = v), same expressions and order
// as `ling_prep_block`.
__global__ void __launch_bounds__(64) ling_kda_commit_tree_prep_kernel(
        const void* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, int slot, int heads, int conv_dim,
        uint64_t win_path, int win_len, float* __restrict__ k, __nv_bfloat16* __restrict__ v) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp > 1) return;
    const int head = blockIdx.y;
    const int unit = (warp == 0) ? (heads + head) : (2 * heads + head);
    const int ch0 = unit * D + lane * 4;
    const __nv_bfloat162* w02 = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)ch0 * 4);
    const __nv_bfloat162 wa0 = __ldg(w02), wa1 = __ldg(w02 + 1), wa2 = __ldg(w02 + 2), wa3 = __ldg(w02 + 3);
    const __nv_bfloat162* w12 = w02 + 4;
    const __nv_bfloat162 wb0 = __ldg(w12), wb1 = __ldg(w12 + 1), wb2 = __ldg(w12 + 2), wb3 = __ldg(w12 + 3);
    float wt[16];
    wt[0] = __low2float(wa0); wt[1] = __high2float(wa0);
    wt[2] = __low2float(wa1); wt[3] = __high2float(wa1);
    wt[4] = __low2float(wa2); wt[5] = __high2float(wa2);
    wt[6] = __low2float(wa3); wt[7] = __high2float(wa3);
    wt[8] = __low2float(wb0); wt[9] = __high2float(wb0);
    wt[10] = __low2float(wb1); wt[11] = __high2float(wb1);
    wt[12] = __low2float(wb2); wt[13] = __high2float(wb2);
    wt[14] = __low2float(wb3); wt[15] = __high2float(wb3);
    const size_t pool_base = (size_t)slot * KEEP * (size_t)conv_dim;
    float xw[3][4];
#pragma unroll
    for (int j = 0; j < 3; ++j)
        ling_load4_bf16(conv_pool + pool_base + (size_t)j * conv_dim + ch0, xw[j]);
    for (int i = 0; i < win_len; ++i) {
        const int row = (int)((win_path >> (8 * i)) & 0xFF);
        float x0[4];
        ling_load4_bf16((const __nv_bfloat16*)qkv + (size_t)row * conv_dim + ch0, x0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], j < 3 ? xw[j][c] : x0[c], acc[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            xw[0][c] = xw[1][c];
            xw[1][c] = xw[2][c];
            xw[2][c] = x0[c];
        }
        float cc[4];
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
            const float e = expf(-acc[i2]);
            cc[i2] = ling_round_bf16(acc[i2] / (1.0f + e));
        }
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) ss = ss + cc[i2] * cc[i2];
            ss = ling_warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + L2_EPS);
            const float4 out = make_float4(cc[0] * inv, cc[1] * inv, cc[2] * inv, cc[3] * inv);
            *reinterpret_cast<float4*>(k + ((size_t)i * heads + head) * D + lane * 4) = out;
        } else {
            const int lane_col = lane * 4;
            const __nv_bfloat162 a = __floats2bfloat162_rn(cc[0], cc[1]);
            const __nv_bfloat162 b = __floats2bfloat162_rn(cc[2], cc[3]);
            *reinterpret_cast<__nv_bfloat162*>(v + ((size_t)i * heads + head) * D + lane_col) = a;
            *(reinterpret_cast<__nv_bfloat162*>(v + ((size_t)i * heads + head) * D + lane_col) + 1) = b;
        }
    }
}

// Exact winning-path commit, state half: replay steps `0..win_len-1` (the prep kernel's scratch
// `k`/`v` rows indexed by STEP `i`, and `g`/`beta` indexed by winning TREE ROW `win_path[i]`) from
// the OLD committed state `pool[rd]` (sequential T = 1 updates) and write the final state to
// `pool[wr]`.
template <bool SVEC4 = false>
__global__ void __launch_bounds__(256, 2) ling_kda_commit_tree_layer_kernel(
        const float* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta,
        float* S, const int* __restrict__ parity, int slot, int heads,
        uint64_t win_path, int win_len) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y;
    const size_t s_head = (size_t)D * D;
    const int cur = parity[slot] & 1;
    const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * s_head;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * s_head;
    for (int p = 0; p < 2; ++p) {
        const int value0 = warp * 16 + p * 8;
        float s[8][4];
        ling_load_state<8, SVEC4>(s, rd, value0, lane);
        for (int i = 0; i < win_len; ++i) {
            const int row = (int)((win_path >> (8 * i)) & 0xFF);
            const size_t kkey = ((size_t)i * heads + head) * D + lane * 4;
            const size_t gkey = ((size_t)row * heads + head) * D + lane * 4;
            const float4 kk = __ldg(reinterpret_cast<const float4*>(k + kkey));
            const float4 gg = __ldg(reinterpret_cast<const float4*>(g + gkey));
            float kq[4] = {kk.x, kk.y, kk.z, kk.w};
            float gq[4] = {gg.x, gg.y, gg.z, gg.w};
            const float vv = __bfloat162float(
                v[((size_t)i * heads + head) * D + value0 + ling_row_of_lane<8>(lane)]);
            const float bb = beta[(size_t)row * heads + head];
            ling_update<8>(s, kq, gq, vv, bb, lane);
        }
        ling_store_state<8, SVEC4>(wr, s, value0, lane);
    }
}

// Exact winning-path commit, conv/parity half: shift `conv_pool[slot]` by the last min(3, win_len)
// winning rows' raw qkv rows and flip `parity[slot]` (this launch is ordered after the state kernel).
__global__ void __launch_bounds__(256) ling_kda_commit_tree_conv_kernel(
        const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool,
        int* __restrict__ parity, int slot, int conv_dim, uint64_t win_path, int win_len) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch < conv_dim) {
        __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim + ch;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = win_len + i;
            if (e < KEEP) {
                nw[i] = pool[(size_t)e * conv_dim];
            } else {
                const int row = (int)((win_path >> (8 * (e - KEEP))) & 0xFF);
                nw[i] = raw[(size_t)row * conv_dim + ch];
            }
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim] = nw[i];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) parity[slot] ^= 1;
}

GB_EXPORT int gb_ling_kda_prep_beta_fgg_window_norm_tree(
        const void* qkv, const void* x, const void* b_weight, const void* conv_w, const void* conv_pool,
        const int* seq_start, const int* slot, const int* keep, const void* f_out, const void* g_out,
        const float* a_log, const float* dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, void* raw_out, float* q, float* k, void* v, float* g_decay,
        float* z_gate, float* beta, float* S, const int* parity, int rz, int r_step, void* y,
        int* head_cnt, float eps, float* z, const void* norm_w, void* out, const void* o_suh,
        void* o_xh, uint64_t tree_parents, void* stream) {
    (void)seq_start;
    (void)keep;
    (void)skip_full;
    (void)head_cnt;
    if (rows < 1 || rows > 8 || n_seq != 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0)
        return (int)cudaErrorInvalidValue;
    if (r_step != 8) return (int)cudaErrorInvalidValue;
    if (((tree_parents & 0xFFull) != 0xFFull)) return (int)cudaErrorInvalidValue;
    for (int r = 1; r < rows; ++r) {
        const int p = (int)((tree_parents >> (8 * r)) & 0xFF);
        if (p < 0 || p >= r) return (int)cudaErrorInvalidValue;
    }
    if ((o_suh == nullptr) != (o_xh == nullptr)) return (int)cudaErrorInvalidValue;
    const dim3 grid(1, heads, 1);
    cudaStream_t st = gb_stream(stream);
    const bool s_vec4 = ling_kda_s_vec4();
    // Exact IEEE `expf` path (`FAST = false`) for the tree verify.
#define LING_KDA_TREE_1CTA_LAUNCH(RZ_, VEC4_)                                                                    \
    ling_kda_prep_beta_fgg_window_norm_tree_1cta_kernel<RZ_, false, VEC4_><<<grid, dim3(256), 0, st>>>(           \
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,    \
        slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, rows, heads, hidden, emit_q,         \
        (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta, S, parity, eps,                  \
        (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh,        \
        tree_parents, (const uint64_t*)nullptr)
    if (rz) {
        if (s_vec4) LING_KDA_TREE_1CTA_LAUNCH(true, true);
        else        LING_KDA_TREE_1CTA_LAUNCH(true, false);
    } else {
        if (s_vec4) LING_KDA_TREE_1CTA_LAUNCH(false, true);
        else        LING_KDA_TREE_1CTA_LAUNCH(false, false);
    }
#undef LING_KDA_TREE_1CTA_LAUNCH
    return GB_CHECK_LAUNCH();
}

// CUDA-graph-safe twin of `gb_ling_kda_prep_beta_fgg_window_norm_tree`: the per-round tree topology
// (`tree_parents`) is read on device from `tree_meta[0]` (the 64-byte `tree_meta` buffer), so there is
// NO per-round host scalar dependency and the launch is 100% capturable inside a CUDA graph. `rows`
// stays a host scalar (fixed graph-key dimensions), matching the invariant tree row budget. Arithmetic
// and launch geometry are bit-identical to the scalar-topology version.
GB_EXPORT int gb_ling_kda_prep_beta_fgg_window_norm_tree_dev(
        const void* qkv, const void* x, const void* b_weight, const void* conv_w, const void* conv_pool,
        const int* seq_start, const int* slot, const int* keep, const void* f_out, const void* g_out,
        const float* a_log, const float* dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, void* raw_out, float* q, float* k, void* v, float* g_decay,
        float* z_gate, float* beta, float* S, const int* parity, int rz, int r_step, void* y,
        int* head_cnt, float eps, float* z, const void* norm_w, void* out, const void* o_suh,
        void* o_xh, const uint64_t* tree_meta, void* stream) {
    (void)seq_start;
    (void)keep;
    (void)skip_full;
    (void)head_cnt;
    if (tree_meta == nullptr) return (int)cudaErrorInvalidValue;
    if (rows < 1 || rows > 8 || n_seq != 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0)
        return (int)cudaErrorInvalidValue;
    if (r_step != 8) return (int)cudaErrorInvalidValue;
    if ((o_suh == nullptr) != (o_xh == nullptr)) return (int)cudaErrorInvalidValue;
    const dim3 grid(1, heads, 1);
    cudaStream_t st = gb_stream(stream);
    const bool s_vec4 = ling_kda_s_vec4();
    // Exact IEEE `expf` path (`FAST = false`) for the tree verify; META_DEV = true reads tree_meta[0].
#define LING_KDA_TREE_DEV_1CTA_LAUNCH(RZ_, VEC4_)                                                                 \
    ling_kda_prep_beta_fgg_window_norm_tree_1cta_kernel<RZ_, false, VEC4_, true><<<grid, dim3(256), 0, st>>>(     \
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,    \
        slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, rows, heads, hidden, emit_q,         \
        (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta, S, parity, eps,                  \
        (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh,        \
        (uint64_t)0, tree_meta)
    if (rz) {
        if (s_vec4) LING_KDA_TREE_DEV_1CTA_LAUNCH(true, true);
        else        LING_KDA_TREE_DEV_1CTA_LAUNCH(true, false);
    } else {
        if (s_vec4) LING_KDA_TREE_DEV_1CTA_LAUNCH(false, true);
        else        LING_KDA_TREE_DEV_1CTA_LAUNCH(false, false);
    }
#undef LING_KDA_TREE_DEV_1CTA_LAUNCH
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_kda_commit_tree_layer(
        const float* k, const void* v, const float* g, const float* beta,
        float* S, int* parity, const void* raw, void* conv_pool, const void* conv_w,
        int slot, int heads, int conv_dim, uint64_t win_path, int win_len, void* stream) {
    if (heads < 1 || heads % 4 != 0 || conv_dim < 1 || conv_dim % 256 != 0 || win_len < 1 || win_len > 8)
        return (int)cudaErrorInvalidValue;
    for (int i = 0; i < win_len; ++i) {
        const int row = (int)((win_path >> (8 * i)) & 0xFF);
        if (row < 0 || row >= 8) return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = gb_stream(stream);
    // Recompute this layer's winning-path k/v into scratch (never trust the shared decode ws).
    ling_kda_commit_tree_prep_kernel<<<dim3(1, heads, 1), dim3(64), 0, st>>>(
        raw, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool, slot, heads, conv_dim,
        win_path, win_len, const_cast<float*>(k), (__nv_bfloat16*)v);
    int err = GB_CHECK_LAUNCH();
    if (err) return err;
    ling_kda_commit_tree_layer_kernel<false><<<dim3(1, heads, 1), dim3(256), 0, st>>>(
        k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, heads, win_path, win_len);
    err = GB_CHECK_LAUNCH();
    if (err) return err;
    const dim3 gconv((unsigned)((conv_dim + 255) / 256));
    ling_kda_commit_tree_conv_kernel<<<gconv, dim3(256), 0, st>>>(
        (const __nv_bfloat16*)raw, (__nv_bfloat16*)conv_pool, parity, slot, conv_dim, win_path, win_len);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Batched winning-path commit for the speculative tree (`gb_ling_kda_commit_tree_all`):
// ONE launch replaces the `ling_kda_commit_tree_prep_kernel` + `ling_kda_commit_tree_layer_kernel`
// pair of every KDA layer (the callers' 189 commits become 63 CTAs x 32 heads = one launch),
// followed by a 1-block parity-flip kernel. Grid `(heads, n_layers)`, block 128 (4 warps,
// `__launch_bounds__(128, 2)`): each CTA owns one (head, layer).
//   * Step 1: warps 0/1 recompute the exact winning-path `k` (conv1d + silu + l2norm, K unit =
//     `heads + head`) and `v` (conv1d + silu, V unit = `2 * heads + head`) for steps
//     `0..win_len-1`, bit-identical to `ling_kda_commit_tree_prep_kernel` (same `ling_load4_bf16`
//     reads, weight order, rounding and warp-tree l2norm), into `sk`/`sv` shared memory
//     (`2 x 4 KiB = 8 KiB`, no global scratch round trip, zero extra VRAM).
//   * Step 2: after `__syncthreads()` every warp replays `win_len` sequential updates of its
//     32 value rows (4 passes of R = 8 rows, the 8-warp 2-pass 256-thread kernel's exact
//     per-element math) from the OLD committed half `parity[slot] & 1` to `parity[slot] ^ 1`.
//     Every head CTA reads `parity[slot]` and the flip happens only in the follow-up kernel, so
//     there is no race across heads or layers.
//   * Step 3: each CTA shifts `conv_pool[slot]` of its own head's Q, K and V channels by the last
//     `min(3, win_len)` winning raw rows (disjoint per head, the exact `ling_kda_commit_tree_conv_kernel`
//     channel expression). Step 1 has finished reading `conv_pool` before the barrier.
// The follow-up `ling_kda_flip_parity_all_kernel` flips `layers[l].parity[slot] ^= 1` for every
// layer, ordered after the compute grid in the same stream. 100% bit-identical to 63 independent
// `gb_ling_kda_commit_tree_layer` calls.
struct LingKdaTreeCommitLayer {
    const void* qkv;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_pool;
    const float* g;
    const float* beta;
    float* state;
    int* parity;
    uint64_t _pad;
};
static_assert(sizeof(LingKdaTreeCommitLayer) == 64, "LingKdaTreeCommitLayer must stay 64 bytes");

__global__ void __launch_bounds__(128, 2) ling_kda_commit_tree_all_kernel(
        const LingKdaTreeCommitLayer* __restrict__ layers, int slot, int heads, int conv_dim,
        uint64_t win_path, int win_len) {
    __shared__ float sk[8][128];
    __shared__ float sv[8][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    const LingKdaTreeCommitLayer L = layers[blockIdx.y];

    // Step 1: winning-path conv1d + silu + l2norm (k) / silu (v) into shared memory.
    if (warp < 2) {
        const __nv_bfloat16* __restrict__ conv_w = L.conv_w;
        const __nv_bfloat16* __restrict__ conv_pool = L.conv_pool;
        const int unit = (warp == 0) ? (heads + head) : (2 * heads + head);
        const int ch0 = unit * D + lane * 4;
        const __nv_bfloat162* w02 = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)ch0 * 4);
        const __nv_bfloat162 wa0 = __ldg(w02), wa1 = __ldg(w02 + 1), wa2 = __ldg(w02 + 2), wa3 = __ldg(w02 + 3);
        const __nv_bfloat162* w12 = w02 + 4;
        const __nv_bfloat162 wb0 = __ldg(w12), wb1 = __ldg(w12 + 1), wb2 = __ldg(w12 + 2), wb3 = __ldg(w12 + 3);
        float wt[16];
        wt[0] = __low2float(wa0); wt[1] = __high2float(wa0);
        wt[2] = __low2float(wa1); wt[3] = __high2float(wa1);
        wt[4] = __low2float(wa2); wt[5] = __high2float(wa2);
        wt[6] = __low2float(wa3); wt[7] = __high2float(wa3);
        wt[8] = __low2float(wb0); wt[9] = __high2float(wb0);
        wt[10] = __low2float(wb1); wt[11] = __high2float(wb1);
        wt[12] = __low2float(wb2); wt[13] = __high2float(wb2);
        wt[14] = __low2float(wb3); wt[15] = __high2float(wb3);
        const size_t pool_base = (size_t)slot * KEEP * (size_t)conv_dim;
        float xw[3][4];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            ling_load4_bf16(conv_pool + pool_base + (size_t)j * conv_dim + ch0, xw[j]);
        for (int i = 0; i < win_len; ++i) {
            const int row = (int)((win_path >> (8 * i)) & 0xFF);
            float x0[4];
            ling_load4_bf16((const __nv_bfloat16*)L.qkv + (size_t)row * conv_dim + ch0, x0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], j < 3 ? xw[j][c] : x0[c], acc[c]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                xw[0][c] = xw[1][c];
                xw[1][c] = xw[2][c];
                xw[2][c] = x0[c];
            }
            float cc[4];
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) {
                const float e = expf(-acc[i2]);
                cc[i2] = ling_round_bf16(acc[i2] / (1.0f + e));
            }
            if (warp == 0) {
                float ss = 0.0f;
#pragma unroll
                for (int i2 = 0; i2 < 4; ++i2) ss = ss + cc[i2] * cc[i2];
                ss = ling_warp_sum(ss);
                const float inv = 1.0f / sqrtf(ss + L2_EPS);
                sk[i][lane * 4 + 0] = cc[0] * inv;
                sk[i][lane * 4 + 1] = cc[1] * inv;
                sk[i][lane * 4 + 2] = cc[2] * inv;
                sk[i][lane * 4 + 3] = cc[3] * inv;
            } else {
                sv[i][lane * 4 + 0] = cc[0];
                sv[i][lane * 4 + 1] = cc[1];
                sv[i][lane * 4 + 2] = cc[2];
                sv[i][lane * 4 + 3] = cc[3];
            }
        }
    }
    __syncthreads();

    // Step 2: replay the winning path in the OLD state half -> the other half.
    const int cur = L.parity[slot] & 1;
    const size_t s_head = (size_t)D * D;
    const float* rd = L.state + (((size_t)slot * 2 + cur) * heads + head) * s_head;
    float* wr = L.state + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * s_head;
    const float* __restrict__ g = L.g;
    const float* __restrict__ beta = L.beta;
    for (int p = 0; p < 4; ++p) {
        const int value0 = warp * 32 + p * 8;
        float s[8][4];
        ling_load_state<8, false>(s, rd, value0, lane);
        for (int i = 0; i < win_len; ++i) {
            const int row = (int)((win_path >> (8 * i)) & 0xFF);
            float kq[4];
            kq[0] = sk[i][lane * 4 + 0];
            kq[1] = sk[i][lane * 4 + 1];
            kq[2] = sk[i][lane * 4 + 2];
            kq[3] = sk[i][lane * 4 + 3];
            const size_t gkey = ((size_t)row * heads + head) * D + lane * 4;
            const float4 gg = __ldg(reinterpret_cast<const float4*>(g + gkey));
            float gq[4] = {gg.x, gg.y, gg.z, gg.w};
            const float vv = sv[i][value0 + ling_row_of_lane<8>(lane)];
            const float bb = beta[(size_t)row * heads + head];
            ling_update<8>(s, kq, gq, vv, bb, lane);
        }
        ling_store_state<8, false>(wr, s, value0, lane);
    }

    // Step 3: this head's Q/K/V conv shift (disjoint per head; step 1's reads are behind the barrier).
    __nv_bfloat16* conv_pool = L.conv_pool;
    const __nv_bfloat16* raw = (const __nv_bfloat16*)L.qkv;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int unit = (u == 0) ? head : (u == 1 ? (heads + head) : (2 * heads + head));
        const int ch = unit * D + tid;
        __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim + ch;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = win_len + i;
            if (e < KEEP) {
                nw[i] = pool[(size_t)e * conv_dim];
            } else {
                const int row = (int)((win_path >> (8 * (e - KEEP))) & 0xFF);
                nw[i] = raw[(size_t)row * conv_dim + ch];
            }
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim] = nw[i];
    }
}

// Race-free parity flip for every layer after the fused commit grid.
__global__ void __launch_bounds__(64) ling_kda_flip_parity_all_kernel(
        const LingKdaTreeCommitLayer* __restrict__ layers, int n_layers, int slot) {
    const int l = blockIdx.x * 64 + threadIdx.x;
    if (l < n_layers) layers[l].parity[slot] ^= 1;
}

GB_EXPORT int gb_ling_kda_commit_tree_all(
        const void* layers, int n_layers, int slot, int heads, int conv_dim,
        uint64_t win_path, int win_len, void* stream) {
    if (n_layers < 1 || heads < 1 || heads % 4 != 0 || conv_dim != 3 * heads * D ||
        win_len < 1 || win_len > 8)
        return (int)cudaErrorInvalidValue;
    for (int i = 0; i < win_len; ++i) {
        const int row = (int)((win_path >> (8 * i)) & 0xFF);
        if (row < 0 || row >= 8) return (int)cudaErrorInvalidValue;
    }
    cudaStream_t st = gb_stream(stream);
    const dim3 grid((unsigned)heads, (unsigned)n_layers, 1);
    ling_kda_commit_tree_all_kernel<<<grid, dim3(128), 0, st>>>(
        (const LingKdaTreeCommitLayer*)layers, slot, heads, conv_dim, win_path, win_len);
    int err = GB_CHECK_LAUNCH();
    if (err) return err;
    const int flip_blocks = (n_layers + 63) / 64;
    ling_kda_flip_parity_all_kernel<<<dim3((unsigned)flip_blocks), dim3(64), 0, st>>>(
        (const LingKdaTreeCommitLayer*)layers, n_layers, slot);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// 2-CTA-per-head V-split decode/verify stage (opt-in; `REXL3_LING_KDA_2CTA=1`
// runs it, otherwise `ling_kda_prep_beta_fgg_window_norm_1cta_kernel`).
//   * Grid `(2, heads, n_seq)`, 256 threads (8 warps): `blockIdx.x = v_half` owns 64 of the head's 128 value rows,
//     so 64 heads x 2 halves = 128 CTAs at n_seq = 1 and 256 at n_seq = 2 (one wave on 48 SMs at 4+ CTAs/SM, no
//     2x SM imbalance). Each warp runs ONE R = 8 pass over its 8 value rows (value0_loc = warp * 8): 32 state
//     floats/thread (8 value rows x 4 keys), fully coalesced float4 row loads, half the block-128 version's work.
//   * Static shared memory is 13,600 B: s_q/s_k/s_g[8][128] f32 + s_v[8][64] bf16 (this half's V columns only) +
//     s_beta[8] + sm_beta[8][8]. The gated RMSNorm + o_xh rotation runs in the tiny follow-up
//     `ling_kda_onorm_silu_kernel` off the y/z buffers this stage already writes (no s_z/s_y staging here).
//   * Step 1 (warps 0..2 prep q/k/v, warp 3 fgg) and Step 2 (warps 4..7 beta) run concurrently before one sync,
//     exactly like the 1-CTA kernel (the beta mapping is the 4-CTA kernel's 256 logical threads on warps 4..7).
//   * Same 8-row tiling as the 1-CTA kernel (rows > 8 sequences carry state through `wr` across tiles).
//   * Zero data race: only `v_half == 0` writes raw_out, q, k, g_decay, z and beta; `v` is split by half
//     (`v_half == 0` writes columns 0..63, `v_half == 1` writes 64..127); S read/write slices are disjoint per half;
//     y is written once per (row, head, value row) by the half that owns that value row.
//   * Same expressions/order per element as the 1-CTA kernel (and same FAST exp), so S/conv-visible outputs/y/out
//     are bit-identical.
//   * Register audit (rows = 8192 safe: prefill grids are runtime-sized; decode/verify rows <= 32): the state is 32 floats
//     (`float s[8][4]`, scoped in its own block after the prep/beta stage), the conv1d/q/k prep temporaries live only
//     inside `ling_prep_block` / the `warp < 3` block before that scope, and the beta temporaries inside the
//     `warp >= 4` block. `__launch_bounds__(256, 2)` (REG 113, STACK 0) is kept deliberately: forcing (256, 3) would
//     cap the kernel at <= 85 regs and has not been shown to compile at STACK: 0; re-check with ptxas on the GB10 box
//     before promoting it. `REXL3_LING_KDA_2CTA` stays opt-in (default false).
// ---------------------------------------------------------------------------
template <bool RZ, bool FAST>
__global__ void __launch_bounds__(256, 2) ling_kda_prep_beta_fgg_window_norm_2cta_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x,
        const __nv_bfloat16* __restrict__ b_weight, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const int* __restrict__ keep, const half* __restrict__ f_out,
        const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta, float* S,
        const int* __restrict__ parity, float eps,
        __nv_bfloat16* __restrict__ y, float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh) {
    __shared__ float s_q[8][128];
    __shared__ float s_k[8][128];
    __shared__ float s_g[8][128];
    __shared__ __nv_bfloat16 s_v[8][64];
    __shared__ float s_beta[8];
    __shared__ float sm_beta[8][8];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int vh = blockIdx.x;  // 0 or 1: which 64-row V half of the head this CTA owns
    const int head = blockIdx.y, seq = blockIdx.z;
    const int begin = seq_start[seq], len = seq_start[seq + 1] - begin;
    if (len <= 0) return;
    const bool w0 = vh == 0;  // writer of the shared-across-halves outputs

    const size_t s_head = (size_t)D * D;
    const int sl = slot[seq], cur = parity[sl] & 1;
    const float* rd = S + (((size_t)sl * 2 + cur) * heads + head) * s_head;
    float* wr = S + (((size_t)sl * 2 + (cur ^ 1)) * heads + head) * s_head;
    {
        // Prefetch this CTA's 32 KiB state half (64 rows x 128 floats = 256 128-byte lines = 1 per thread).
        const float* pfx = rd + (size_t)(vh * 64) * D + (size_t)threadIdx.x * 32;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pfx));
    }

    for (int t0 = 0; t0 < len; t0 += 8) {
        const int r0 = begin + t0;
        const int tn = min(8, len - t0);
        // Step 1 (warps 0..2 prep q/k/v of `head`, warp 3 fgg) + Step 2 (warps 4..7 beta) concurrently, exactly the
        // 1-CTA kernel's split; one sync after both. `q/k/g` are staged in both halves, `v` only this half's 64 cols.
        if (warp < 3) {
            const int unit = warp * heads + head;
            ling_prep_block<FAST>(qkv, conv_w, conv_pool, seq_start, slot, keep, n_seq, rows, heads,
                            emit_q != 0, skip_full != 0, w0 ? raw_out : nullptr, w0 ? q : nullptr,
                            w0 ? k : nullptr, v, (float*)s_q, (float*)s_k, (__nv_bfloat16*)s_v, unit, r0,
                            r0 + tn, 0, vh * 64, vh * 64 + 64, 64);
        } else if (warp == 3) {
            const int C = heads * 128;
            const int ch0 = head * 128 + lane * 4;
            const float decay = ling_exp_t<FAST>(__ldg(a_log + head));
            const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + ch0));
            for (int j = 0; j < tn; ++j) {
                const size_t off = (size_t)(r0 + j) * C + ch0;
                const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f_out + off));
                const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g_out + off));
                const half2* hf = reinterpret_cast<const half2*>(&uf);
                const half2* hg = reinterpret_cast<const half2*>(&ug);
                const float2 fa = __half22float2(hf[0]);
                const float2 fb = __half22float2(hf[1]);
                const float2 za = __half22float2(hg[0]);
                const float2 zb = __half22float2(hg[1]);
                const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
                const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
                const float4 d = make_float4(
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.x + dtb.x))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.y + dtb.y))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.z + dtb.z))),
                    ling_exp_t<FAST>(lower * ling_sigmoid_t<FAST>(decay * (fv.w + dtb.w))));
                *reinterpret_cast<float4*>(&s_g[j][lane * 4]) = d;
                if (w0) {
                    *reinterpret_cast<float4*>(g_decay + off) = d;
                    *reinterpret_cast<float4*>(z + off) = zv;
                }
            }
        } else {
            const int nvec = hidden / 8;
            const __nv_bfloat16* wrow = b_weight + (size_t)head * hidden;
            const int tid_b = threadIdx.x - 128;  // 0..127, the 4-CTA kernel's threadIdx.x
#pragma unroll
            for (int half_w = 0; half_w < 2; ++half_w) {
                const int vt = tid_b + half_w * 128;
                const int wid = vt >> 5;
                const int vlane = vt & 31;
                float acc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
                for (int v = vt; v < nvec; v += 256) {
                    float wf[8];
                    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow) + v);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 t = __bfloat1622float2(b2[i]);
                        wf[2 * i] = t.x;
                        wf[2 * i + 1] = t.y;
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < tn) {
                            float xf[8];
                            ling_load_x8_bf16(x, (size_t)(r0 + r) * nvec + v, xf);
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                        }
                    }
                }
                float flat[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) flat[r] = acc[r];
                const float part = ling_halve_reduce<8>(flat, vlane);
                const int idx = ling_owned_index<8>(vlane);
                if ((vlane & 3) == 0) sm_beta[idx % 8][wid] = part;
            }
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            const int rr = threadIdx.x;
            if (rr < tn) {
                float s = sm_beta[rr][0];
                for (int wv = 1; wv < 8; ++wv) s = s + sm_beta[rr][wv];
                const float bv = ling_round_bf16(ling_sigmoid_t<FAST>(s));
                s_beta[rr] = bv;
                if (w0) beta[(size_t)(r0 + rr) * heads + head] = bv;
            }
        }
        __syncthreads();

        // Step 3: 8 warps x ONE R = 8 pass = this CTA's 64 value rows (`value0 = vh * 64 + warp * 8`).
        {
            const int value0_loc = warp * 8;
            const int value0 = vh * 64 + value0_loc;
            float s[8][4];
            if (t0 == 0) ling_load_state<8>(s, rd, value0, lane);
            else ling_load_state<8>(s, wr, value0, lane);
            for (int j = 0; j < tn; ++j) {
                float qq[4], kk[4], gg[4], vv, bb;
                ling_row_in_shared_v64<8, 8>(s_q, s_k, s_v, s_g, s_beta, j, value0_loc, lane, qq, kk, gg, vv, bb);
                ling_update<8>(s, kk, gg, vv, bb, lane);
                const float yv = ling_readout<8>(s, qq, lane);
                if ((lane & 3) == 0) {
                    const __nv_bfloat16 bv = RZ ? __float2bfloat16_rz(yv) : __float2bfloat16_rn(yv);
                    y[((size_t)(r0 + j) * heads + head) * D + value0 + ling_row_of_lane<8>(lane)] = bv;
                }
            }
            ling_store_state<8>(wr, s, value0, lane);
        }
        if (t0 + 8 < len) __syncthreads();
    }
}

// Epilogue of the 2-CTA path: gated RMSNorm + o_xh rotation, one warp per (row, head), reading the bf16 `y` and
// the f32 `z` the state stage wrote. Same expressions/order as the 1-CTA kernel's Step 4, so out/o_xh match it bit
// for bit. Grid `(rows, heads)`, 32 threads (one warp: the 32-lane x 4-column mapping the `fwht128` rotation and
// the warp RMS reduction need, with zero idle warps).
template <bool FAST>
__global__ void __launch_bounds__(32) ling_kda_onorm_silu_kernel(
        const __nv_bfloat16* __restrict__ y, const float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, __half* __restrict__ out,
        const half* __restrict__ o_suh, half* __restrict__ o_xh, float eps, int rows, int heads) {
    const int row = blockIdx.x, head = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const size_t off = ((size_t)row * heads + head) * D + lane * 4;
    float xv[4];
    ling_load4_bf16(y + off, xv);
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z + off));
    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = ss + xv[i] * xv[i];
    ss = ling_warp_sum(ss);
    const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
    const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
    __half2 h[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float o[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int c = 2 * i + e;
            o[e] = ((xv[c] * wt[c]) * rmf) * ling_sigmoid_t<FAST>(zz[c]);
        }
        h[i] = __floats2half2_rn(o[0], o[1]);
    }
    uint2 u;
    u.x = *reinterpret_cast<const unsigned*>(&h[0]);
    u.y = *reinterpret_cast<const unsigned*>(&h[1]);
    *reinterpret_cast<uint2*>(out + off) = u;
    if (o_suh) {
        float v[4];
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        const uint2 us = __ldg(reinterpret_cast<const uint2*>(o_suh + (size_t)head * D + lane * 4));
        const half2* hs = reinterpret_cast<const half2*>(&us);
        const float2 sa = __half22float2(hs[0]);
        const float2 sb = __half22float2(hs[1]);
        float ssuh[4] = {sa.x, sa.y, sb.x, sb.y};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) v[jj] *= ssuh[jj];
        gbx::fwht128(v, lane);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) v[jj] *= gbx::HAD_SCALE;
        __half2 oh[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
        uint2 ou;
        ou.x = *reinterpret_cast<const unsigned*>(&oh[0]);
        ou.y = *reinterpret_cast<const unsigned*>(&oh[1]);
        *reinterpret_cast<uint2*>(o_xh + off) = ou;
    }
}

GB_EXPORT int gb_ling_kda_prep_beta_fgg_window_norm(
        const void* qkv, const void* x, const void* b_weight, const void* conv_w, const void* conv_pool,
        const int* seq_start, const int* slot, const int* keep, const void* f_out, const void* g_out,
        const float* a_log, const float* dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        int emit_q, int skip_full, void* raw_out, float* q, float* k, void* v, float* g_decay,
        float* z_gate, float* beta, float* S, const int* parity, int rz, int r_step, void* y,
        int* head_cnt, float eps, float* z, const void* norm_w, void* out, const void* o_suh,
        void* o_xh, void* stream) {
    // rows <= 32 so a C = 4 verify window (4 slots x up to 8 tokens = 24..32 rows) stays on the fused kernel. The
    // 1-CTA / 2-CTA kernels tile each sequence in 8-row shared-memory tiles (`s_q[8][128]` ...), so any per-sequence
    // length and any global `rows` up to 32 are safe; the 4-CTA fallback is additionally guarded to rows <= 16 below.
    if (rows < 1 || rows > 32 || n_seq < 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0)
        return (int)cudaErrorInvalidValue;
    if (r_step != 4 && r_step != 8) return (int)cudaErrorInvalidValue;
    if ((o_suh == nullptr) != (o_xh == nullptr)) return (int)cudaErrorInvalidValue;
    const int gx = D / (r_step * W_STEP);
    cudaStream_t st = gb_stream(stream);
    const dim3 grid(gx, heads, n_seq);
    const bool opt = ling_kda_fused_opt();
    const bool fast = ling_kda_decode_fast_exp();
    // 2-CTA-per-head V-split path (opt-in; `REXL3_LING_KDA_2CTA=1` opts in, default OFF): grid
    // `(2, heads, n_seq)` = 128 CTAs at n_seq = 1 / 256 at n_seq = 2, 256 threads, 13,600 B static smem, 64 V-rows per
    // CTA, followed by the tiny `(rows, heads)` one-warp norm + o_xh rotation epilogue off the y/z buffers. `y` is
    // required (the epilogue reads it); the caller always passes the `ws.y()` buffer. The R = 4 profile and
    // `DEC_1CTA=0` keep the 4-CTA kernel.
    if (ling_kda_dec_1cta() && ling_kda_dec_2cta() && r_step == 8 && y != nullptr) {
        const dim3 grid2(2, heads, n_seq);
        const dim3 gep(rows, heads);
#define LING_KDA_PBN_2CTA_LAUNCH(RZ_, FAST_)                                                                     \
    ling_kda_prep_beta_fgg_window_norm_2cta_kernel<RZ_, FAST_><<<grid2, dim3(256), 0, st>>>(                     \
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,    \
        seq_start, slot, keep, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower,                     \
        n_seq, rows, heads, hidden, emit_q, skip_full, (__nv_bfloat16*)raw_out, q, k,                             \
        (__nv_bfloat16*)v, g_decay, z_gate, beta, S, parity, eps, (__nv_bfloat16*)y,                              \
        z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh)
#define LING_KDA_ONORM_LAUNCH(FAST_)                                                                             \
    ling_kda_onorm_silu_kernel<FAST_><<<gep, dim3(32), 0, st>>>(                                                 \
        (const __nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, (__half*)out,                                   \
        (const half*)o_suh, (half*)o_xh, eps, rows, heads)
        if (rz) {
            if (fast) LING_KDA_PBN_2CTA_LAUNCH(true, true);
            else      LING_KDA_PBN_2CTA_LAUNCH(true, false);
        } else {
            if (fast) LING_KDA_PBN_2CTA_LAUNCH(false, true);
            else      LING_KDA_PBN_2CTA_LAUNCH(false, false);
        }
        int err = GB_CHECK_LAUNCH();
        if (err) return err;
        if (fast) LING_KDA_ONORM_LAUNCH(true);
        else      LING_KDA_ONORM_LAUNCH(false);
#undef LING_KDA_PBN_2CTA_LAUNCH
#undef LING_KDA_ONORM_LAUNCH
        return GB_CHECK_LAUNCH();
    }
    // 1-CTA-per-head path (default ON; `REXL3_LING_KDA_DEC_1CTA=0` reverts): the 8-warp kernel covers all 128 value
    // rows of a head with two R = 8 passes each, which is the R = 8 (`r_step == 8`) profile. The R = 4 profile keeps
    // the 4-CTA kernel. Fixed 8-row shared tile, so static smem is 20,768 B for every n_seq / rows.
    if (ling_kda_dec_1cta() && r_step == 8) {
        const dim3 grid1(1, heads, n_seq);
        const bool s_vec4 = ling_kda_s_vec4();
#define LING_KDA_PBN_1CTA_LAUNCH(RZ_, FAST_, VEC4_)                                                              \
    ling_kda_prep_beta_fgg_window_norm_1cta_kernel<RZ_, FAST_, VEC4_><<<grid1, dim3(256), 0, st>>>(              \
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,    \
        seq_start, slot, keep, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower,                     \
        n_seq, rows, heads, hidden, emit_q, skip_full, (__nv_bfloat16*)raw_out, q, k,                             \
        (__nv_bfloat16*)v, g_decay, z_gate, beta, S, parity, eps, (__nv_bfloat16*)y,                              \
        z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh)
        // `REXL3_LING_KDA_S_VEC4` (default OFF): scalar elementwise state load/store vs the float4 opt-in.
#define LING_KDA_PBN_1CTA_DISPATCH(RZ_, FAST_)                                                                  \
    do {                                                                                                        \
        if (s_vec4) LING_KDA_PBN_1CTA_LAUNCH(RZ_, FAST_, true);                                                 \
        else        LING_KDA_PBN_1CTA_LAUNCH(RZ_, FAST_, false);                                                \
    } while (0)
        if (rz) {
            if (fast) LING_KDA_PBN_1CTA_DISPATCH(true, true);
            else      LING_KDA_PBN_1CTA_DISPATCH(true, false);
        } else {
            if (fast) LING_KDA_PBN_1CTA_DISPATCH(false, true);
            else      LING_KDA_PBN_1CTA_DISPATCH(false, false);
        }
#undef LING_KDA_PBN_1CTA_DISPATCH
#undef LING_KDA_PBN_1CTA_LAUNCH
        return GB_CHECK_LAUNCH();
    }
    // 4-CTA fallback: stages the WHOLE sequence (`len` rows, no tiling: `s_q[j]`/`s_beta[begin + j]`) AND all global
    // rows of the beta stage in `MR`-row shared arrays (`rows <= MR`). MR is 8 for rows <= 8 and 16 otherwise, so a
    // well-formed batch (every `len <= rows`) only fits when rows <= 16; reject wider windows instead of overflowing
    // the 16-row buffers. The 1-CTA / 2-CTA arms above already returned for their shapes.
    if (rows > 16) return (int)cudaErrorInvalidValue;
#define LING_KDA_PBN_LAUNCH(R_, RZ_, OPT_, MR_)                                                                \
    ling_kda_prep_beta_fgg_window_norm_kernel<R_, RZ_, OPT_, MR_><<<grid, dim3(128), 0, st>>>(                 \
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool, \
        seq_start, slot, keep, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower,                  \
        n_seq, rows, heads, hidden, emit_q, skip_full, (__nv_bfloat16*)raw_out, q, k,                          \
        (__nv_bfloat16*)v, g_decay, z_gate, beta, S, parity, head_cnt, eps, (__nv_bfloat16*)y,                 \
        z, (const __nv_bfloat16*)norm_w, (__half*)out, (const half*)o_suh, (half*)o_xh)
    if (rows <= 8) {
        if (r_step == 8) {
            if (rz) {
                if (opt) LING_KDA_PBN_LAUNCH(8, true, true, 8);
                else     LING_KDA_PBN_LAUNCH(8, true, false, 8);
            } else {
                if (opt) LING_KDA_PBN_LAUNCH(8, false, true, 8);
                else     LING_KDA_PBN_LAUNCH(8, false, false, 8);
            }
        } else {
            if (rz) {
                if (opt) LING_KDA_PBN_LAUNCH(4, true, true, 8);
                else     LING_KDA_PBN_LAUNCH(4, true, false, 8);
            } else {
                if (opt) LING_KDA_PBN_LAUNCH(4, false, true, 8);
                else     LING_KDA_PBN_LAUNCH(4, false, false, 8);
            }
        }
    } else {
        if (r_step == 8) {
            if (rz) {
                if (opt) LING_KDA_PBN_LAUNCH(8, true, true, 16);
                else     LING_KDA_PBN_LAUNCH(8, true, false, 16);
            } else {
                if (opt) LING_KDA_PBN_LAUNCH(8, false, true, 16);
                else     LING_KDA_PBN_LAUNCH(8, false, false, 16);
            }
        } else {
            if (rz) {
                if (opt) LING_KDA_PBN_LAUNCH(4, true, true, 16);
                else     LING_KDA_PBN_LAUNCH(4, true, false, 16);
            } else {
                if (opt) LING_KDA_PBN_LAUNCH(4, false, true, 16);
                else     LING_KDA_PBN_LAUNCH(4, false, false, 16);
            }
        }
    }
#undef LING_KDA_PBN_LAUNCH
    return GB_CHECK_LAUNCH();
}

// launches `kda::gate_from_full_fg` (beta_from_b_kernel<X_BF16, 4> +
// full_fg_gate_kernel<8>) and `kda::prep_prefill_bf16` (prep_kernel<false>) run as
// ONE launch of one 256-thread kernel. Each block runs the exact body of its source
// kernel for the same (unit / head-group / row-block), just dispatched across
// blockIdx.y instead of separate grids, so every output bit is the separate
// launches'. blockIdx.y < P runs the prep tile (tile_rows = 64, a speed choice that
// moves no bit: each row computes the source's expressions from the same raw rows),
// P <= blockIdx.y < P + B the beta head-group blocks, the rest the full_fg row
// blocks (RZ = 8 rows each).
// ---------------------------------------------------------------------------
template <bool BF16>
__device__ __forceinline__ void ling_prefill_prep_block(
        const void* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, int n_seq, int rows, int heads,
        __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, int unit, int row0, int tile_rows) {
    const int lane = threadIdx.x & 31;
    if (unit >= 3 * heads) return;
    const int row_end = min(row0 + tile_rows, rows);
    const size_t conv_dim = (size_t)3 * heads * D;
    const int ch0 = unit * D + lane * 4;

    const __nv_bfloat162* w02 = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)ch0 * 4);
    const __nv_bfloat162 wa0 = __ldg(w02), wa1 = __ldg(w02 + 1), wa2 = __ldg(w02 + 2), wa3 = __ldg(w02 + 3);
    const __nv_bfloat162* w12 = w02 + 4;
    const __nv_bfloat162 wb0 = __ldg(w12), wb1 = __ldg(w12 + 1), wb2 = __ldg(w12 + 2), wb3 = __ldg(w12 + 3);
    float wt[16];
    wt[0] = __low2float(wa0); wt[1] = __high2float(wa0);
    wt[2] = __low2float(wa1); wt[3] = __high2float(wa1);
    wt[4] = __low2float(wa2); wt[5] = __high2float(wa2);
    wt[6] = __low2float(wa3); wt[7] = __high2float(wa3);
    wt[8] = __low2float(wb0); wt[9] = __high2float(wb0);
    wt[10] = __low2float(wb1); wt[11] = __high2float(wb1);
    wt[12] = __low2float(wb2); wt[13] = __high2float(wb2);
    wt[14] = __low2float(wb3); wt[15] = __high2float(wb3);
    int seq = 0, start = 0, send = 0, n_lim = 0;
    size_t pool = 0;
    bool have = false;
    float xw[3][4];
    for (int row = row0; row < row_end; ++row) {
        if (row >= send) {
            seq = ling_find_seq(seq_start, n_seq, row);
            start = seq_start[seq];
            send = seq_start[seq + 1];
            pool = (size_t)slot[seq] * KEEP;
            n_lim = send - start;
            have = false;
        }
        const int lt = row - start;
        if (lt >= n_lim) continue;
        if (!have) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = lt - 3 + j;
                if (idx >= 0) ling_load4_bf16((const __nv_bfloat16*)qkv + (size_t)(start + idx) * conv_dim + ch0, xw[j]);
                else ling_load4_bf16(conv_pool + (pool + 3 + idx) * conv_dim + ch0, xw[j]);
            }
            have = true;
        }
        float x0[4];
        ling_load4_bf16((const __nv_bfloat16*)qkv + (size_t)row * conv_dim + ch0, x0);
        if (raw_out) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(x0[0], x0[1]), b = __floats2bfloat162_rn(x0[2], x0[3]);
            *reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) = a;
            *(reinterpret_cast<__nv_bfloat162*>(raw_out + (size_t)row * conv_dim + ch0) + 1) = b;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], j < 3 ? xw[j][c] : x0[c], acc[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            xw[0][c] = xw[1][c];
            xw[1][c] = xw[2][c];
            xw[2][c] = x0[c];
        }
        float c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = ling_round_bf16(acc[i] / (1.0f + expf(-acc[i])));

        if (unit < 2 * heads) {
            const bool is_q = unit < heads;
            {
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = ss + c[i] * c[i];
                ss = ling_warp_sum(ss);
                const float inv = 1.0f / sqrtf(ss + L2_EPS);
                const float t0 = c[0] * inv, t1 = c[1] * inv, t2 = c[2] * inv, t3 = c[3] * inv;
                const float4 out = is_q ? make_float4(t0 * Q_SCALE, t1 * Q_SCALE, t2 * Q_SCALE, t3 * Q_SCALE)
                                        : make_float4(t0, t1, t2, t3);
                const size_t dsti = ((size_t)row * heads + (is_q ? unit : unit - heads)) * D + lane * 4;
                if constexpr (BF16) {
                    const __nv_bfloat162 a = __floats2bfloat162_rn(out.x, out.y);
                    const __nv_bfloat162 b = __floats2bfloat162_rn(out.z, out.w);
                    uint2 u;
                    u.x = *reinterpret_cast<const uint32_t*>(&a);
                    u.y = *reinterpret_cast<const uint32_t*>(&b);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(is_q ? q : k) + dsti) = u;
                } else {
                    *reinterpret_cast<float4*>((is_q ? q : k) + dsti) = out;
                }
            }
        } else {
            const int hv = unit - 2 * heads;
            const __nv_bfloat162 a = __floats2bfloat162_rn(c[0], c[1]), b = __floats2bfloat162_rn(c[2], c[3]);
            *reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane * 4) = a;
            *(reinterpret_cast<__nv_bfloat162*>(v + ((size_t)row * heads + hv) * D + lane * 4) + 1) = b;
        }
    }
}

// Pack 8 floats to 8 bf16 (one uint4 = 16 B store).
__device__ __forceinline__ uint4 ling_pack_x8_bf16(const float (&f)[8]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(f[2], f[3]);
    const __nv_bfloat162 c = __floats2bfloat162_rn(f[4], f[5]);
    const __nv_bfloat162 d = __floats2bfloat162_rn(f[6], f[7]);
    uint4 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    u.z = *reinterpret_cast<const uint32_t*>(&c);
    u.w = *reinterpret_cast<const uint32_t*>(&d);
    return u;
}

// Load 8 fp16 (one uint4 = 16 B) into floats.
__device__ __forceinline__ void ling_load_x8_half(const half* p, float (&f)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    f[0] = __half2float(__ushort_as_half((unsigned short)(u.x & 0xffffu)));
    f[1] = __half2float(__ushort_as_half((unsigned short)(u.x >> 16)));
    f[2] = __half2float(__ushort_as_half((unsigned short)(u.y & 0xffffu)));
    f[3] = __half2float(__ushort_as_half((unsigned short)(u.y >> 16)));
    f[4] = __half2float(__ushort_as_half((unsigned short)(u.z & 0xffffu)));
    f[5] = __half2float(__ushort_as_half((unsigned short)(u.z >> 16)));
    f[6] = __half2float(__ushort_as_half((unsigned short)(u.w & 0xffffu)));
    f[7] = __half2float(__ushort_as_half((unsigned short)(u.w >> 16)));
}

// Vectorized opt-kernel prep tile: one warp covers two units x 64 rows, 16 lanes a unit, 8 channels a lane (uint4
// 16 B global load/store of qkv, conv weights and q/k/v). Each 64-row tile keeps the conv1d 4-tap sliding window in
// registers (`xw[3][8]`), so every input row is read from global exactly ONCE (the old per-lane 4-channel mapping is
// the same number of bytes but 2x the 4-byte load/store instructions). The L2 norm reproduces the old 32-lane
// `ling_warp_sum` tree bit-for-bit through two 4-channel partials per lane (virtual lane pair 2l / 2l+1): xor masks
// 16,8,4,2,1 map to physical masks 8,4,2,1 plus the final A+B (IEEE add is commutative), so every bit matches
// `ling_prefill_prep_block`.
template <bool BF16>
__device__ __forceinline__ void ling_prefill_prep_block8(
        const void* __restrict__ qkv, const __nv_bfloat16* __restrict__ conv_w,
        const __nv_bfloat16* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, int n_seq, int rows, int heads,
        __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, int unit, int row0, int tile_rows) {
    const int lane16 = threadIdx.x & 15;
    if (unit >= 3 * heads) return;
    const int row_end = min(row0 + tile_rows, rows);
    const size_t conv_dim = (size_t)3 * heads * D;
    const int ch_base = unit * D + lane16 * 8;

    float wt[32];
    {
        const uint4* wv = reinterpret_cast<const uint4*>(conv_w + (size_t)ch_base * 4);
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const uint4 u = __ldg(wv + qq);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(b2[i]);
                wt[8 * qq + 2 * i] = t.x;
                wt[8 * qq + 2 * i + 1] = t.y;
            }
        }
    }
    int seq = 0, start = 0, send = 0, n_lim = 0;
    size_t pool = 0;
    bool have = false;
    uint4 xw[3];                          // raw bf16 words of the 3 previous conv taps (12 regs vs 24 floats)
    for (int row = row0; row < row_end; ++row) {
        if (row >= send) {
            seq = ling_find_seq(seq_start, n_seq, row);
            start = seq_start[seq];
            send = seq_start[seq + 1];
            pool = (size_t)slot[seq] * KEEP;
            n_lim = send - start;
            have = false;
        }
        const int lt = row - start;
        if (lt >= n_lim) continue;
        if (!have) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = lt - 3 + j;
                if (idx >= 0)
                    xw[j] = ling_load_x8_u4(qkv, (((size_t)(start + idx) * conv_dim + ch_base) >> 3));
                else
                    xw[j] = ling_load_x8_u4(conv_pool, (((pool + 3 + idx) * conv_dim + ch_base) >> 3));
            }
            have = true;
        }
        const uint4 x0u = ling_load_x8_u4(qkv, (((size_t)row * conv_dim + ch_base) >> 3));
        if (raw_out) {
            *reinterpret_cast<uint4*>(raw_out + (size_t)row * conv_dim + ch_base) = x0u;
        }
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
        {
            // The exact same FMA sequence as before: tap j outer, channel c inner, each tap unpacked from its
            // packed bf16 words right before use (bf16 -> fp32 is exact, so the bits are unchanged).
            float t[8];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                ling_unpack_x8_bf16_u4(xw[j], t);
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[c] = __fmaf_rn(wt[4 * c + j], t[c], acc[c]);
            }
            ling_unpack_x8_bf16_u4(x0u, t);
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = __fmaf_rn(wt[4 * c + 3], t[c], acc[c]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) xw[j] = xw[j + 1];
        xw[2] = x0u;
        float c[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = ling_round_bf16(acc[i] / (1.0f + expf(-acc[i])));

        if (unit < 2 * heads) {
            const bool is_q = unit < heads;
            float sA = 0.0f, sB = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sA = sA + c[i] * c[i];
#pragma unroll
            for (int i = 4; i < 8; ++i) sB = sB + c[i] * c[i];
            // old 32-lane tree: xor 16,8,4,2,1 == physical xor 8,4,2,1 on both partials, then A+B
#pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
                sA += __shfl_xor_sync(0xffffffffu, sA, m);
                sB += __shfl_xor_sync(0xffffffffu, sB, m);
            }
            const float ss = sA + sB;
            const float inv = 1.0f / sqrtf(ss + L2_EPS);
            float out[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float t = c[i] * inv;
                out[i] = is_q ? t * Q_SCALE : t;
            }
            const size_t dsti = ((size_t)row * heads + (is_q ? unit : unit - heads)) * D + lane16 * 8;
            if constexpr (BF16) {
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(is_q ? q : k) + dsti) =
                    ling_pack_x8_bf16(out);
            } else {
                *reinterpret_cast<float4*>((is_q ? q : k) + dsti) = make_float4(out[0], out[1], out[2], out[3]);
                *reinterpret_cast<float4*>((is_q ? q : k) + dsti + 4) = make_float4(out[4], out[5], out[6], out[7]);
            }
        } else {
            const int hv = unit - 2 * heads;
            *reinterpret_cast<uint4*>(v + ((size_t)row * heads + hv) * D + lane16 * 8) = ling_pack_x8_bf16(c);
        }
    }
}

// beta_from_b_kernel<X_BF16, 4> verbatim: NH = 4 heads per block.
__device__ __forceinline__ void ling_prefill_beta4_block(
        const void* x, const __nv_bfloat16* w_b, int rows, int hidden, int heads, float* beta, int h0, int r0) {
    __shared__ float sm[4][8][8];
    const int nvec = hidden / 8;
    const __nv_bfloat16* wrow = w_b + (size_t)h0 * hidden;
    float acc[4][8];
#pragma unroll
    for (int hh = 0; hh < 4; ++hh)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[hh][r] = 0.0f;
    for (int v = threadIdx.x; v < nvec; v += 256) {
        float wf[4][8];
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)hh * hidden) + v);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = __bfloat1622float2(b2[i]);
                wf[hh][2 * i] = t.x;
                wf[hh][2 * i + 1] = t.y;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r0 + r < rows) {
                float xf[8];
                ling_load_x8_bf16(x, (size_t)(r0 + r) * nvec + v, xf);
#pragma unroll
                for (int hh = 0; hh < 4; ++hh)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[hh][r] = __fmaf_rn(xf[i], wf[hh][i], acc[hh][r]);
            }
        }
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        constexpr int N = 8;
        float flat[N];
#pragma unroll
        for (int r = 0; r < N; ++r) flat[r] = acc[hh][r];
        const float part = ling_halve_reduce<N>(flat, lane);
        const int idx = ling_owned_index<N>(lane);
        if ((lane & ((1 << (5 - ling_log2c<N>())) - 1)) == 0) sm[hh][idx % 8][wid] = part;
    }
    __syncthreads();
    if (threadIdx.x < 4 * 8) {
        const int hh = threadIdx.x / 8, rr = threadIdx.x % 8;
        if (r0 + rr < rows) {
            float s = sm[hh][rr][0];
            for (int wv = 1; wv < 8; ++wv) s = s + sm[hh][rr][wv];
            beta[(size_t)(r0 + rr) * heads + h0 + hh] = ling_round_bf16(ling_sigmoid_ieee(s));
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill `beta` as one bf16 tensor-core GEMM: beta[rows, heads] =
// round_bf16(sigmoid_ieee(x[rows, hidden] @ b_weight[heads, hidden]^T)).
// The scalar beta4_block grid (`(rows / 8) * (heads / 4)` blocks: 8,192 of the 9,984 opt-kernel CTAs at rows = 4096,
// heads = 64) re-reads the whole [rows, hidden] bf16 `x` once per 4-head group (16x redundant DRAM traffic: 537 MB a
// layer, 33.8 GB over 63 layers) and runs scalar fp32 FMAs. This kernel owns 32 rows x all 64 heads per CTA (128 CTAs
// at 4K rows, 128x fewer CTAs than beta4), reads `x` once (`x` staged with 16-byte cp.async, BK = 64 double
// buffered) while the 512 KiB b_weight stays L2-resident, and contracts with bf16 `mma.sync.aligned.m16n8k16` (fp32
// accumulators, 8 warps: warp w owns 16 rows (r_tile = w >> 2) x 16 heads (h_tile = w & 3, two n8 tiles)). Same bf16
// inputs and same epilogue as beta4 (only the fp32 summation order of the dot products differs). Host gates this path
// on rows >= 32, heads == 64, hidden % 64 == 0; tiny / other-head shapes keep the scalar beta4_block fallback.
// ---------------------------------------------------------------------------
constexpr int BETA_R = 32;     // rows per CTA
constexpr int BETA_H = 64;     // heads per CTA (whole head dim; host gates heads == 64)
constexpr int BETA_BK = 64;    // k elements per pipeline stage (host gates hidden % 64 == 0)

struct BetaMmaSmem {
    // 16-byte-chunk XOR swizzle (chunk ^ (row & 7)) makes the direct 32-bit fragment loads conflict-free with no row
    // padding: sX 2 x 32 x 64 bf16 + sW 2 x 64 x 64 bf16 = 24,576 B (24 KiB static, 4 CTAs' worth of the 99 KiB/SM).
    __nv_bfloat16 x[2][BETA_R][BETA_BK];
    __nv_bfloat16 w[2][BETA_H][BETA_BK];
};
static_assert(sizeof(BetaMmaSmem) == 24576, "expected 24 KiB double-buffered beta MMA shared memory layout");

__device__ __forceinline__ uint32_t beta_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Asynchronous 16-byte global -> shared copy (`src_bytes` = 0 zero-fills the destination in hardware).
__device__ __forceinline__ void beta_cp_async_16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(beta_smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void beta_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void beta_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
// d[16x8 f32] += a[16x16 bf16 row] * b[16x8 bf16 col]
__device__ __forceinline__ void beta_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 32-bit word pointer of the bf16 pair at k offset `k2` in `row` of a [..][BETA_BK] swizzled tile.
__device__ __forceinline__ const uint32_t* beta_tile_word(const __nv_bfloat16 (*tile)[BETA_BK], int row, int k2) {
    const int chunk = (k2 >> 3) ^ (row & 7);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(&tile[row][0]);
    return base + ((chunk << 2) | ((k2 & 7) >> 1));
}

__global__ void __launch_bounds__(256, 3) ling_kda_prefill_beta_mma_kernel(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_b,
        int rows, int hidden, int heads, float* __restrict__ beta) {
    __shared__ __align__(16) BetaMmaSmem sm;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int r_tile = warp >> 2;              // 0 or 1: rows 0..15 / 16..31
    const int h_tile = warp & 3;               // 0..3: heads 16*h_tile .. +15 (two n8 tiles)
    const int r0 = blockIdx.x * BETA_R;
    const int nkt = hidden / BETA_BK;

    // Stage one BK = 64 k-chunk into buffer `buf`: x tile = 32 rows x 8 chunks = 256 chunks (one a thread),
    // w tile = 64 rows x 8 chunks = 512 chunks (two a thread). Out-of-range x rows are zero-filled (cp.async size 0).
    auto stage = [&](int buf, int k0) {
        const int rx = tid >> 3, cx = tid & 7;
        const int row = r0 + rx;
        const __nv_bfloat16* srcx = x + (size_t)(row < rows ? row : rows - 1) * hidden + k0 + cx * 8;
        beta_cp_async_16(&sm.x[buf][rx][(cx ^ (rx & 7)) * 8], srcx, row < rows ? 16 : 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = tid + 256 * j;
            const int rw = e >> 3, cw = e & 7;
            beta_cp_async_16(&sm.w[buf][rw][(cw ^ (rw & 7)) * 8],
                             w_b + (size_t)rw * hidden + k0 + cw * 8, 16);
        }
    };

    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    stage(0, 0);
    beta_cp_async_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nkt) {
            stage(buf ^ 1, (kt + 1) * BETA_BK);
            beta_cp_async_commit();
            beta_cp_async_wait<1>();
        } else {
            beta_cp_async_wait<0>();
        }
        __syncthreads();
        const int a_row0 = r_tile * 16 + g, a_row1 = a_row0 + 8;
        const int w_row0 = h_tile * 16 + g;
#pragma unroll
        for (int kk = 0; kk < BETA_BK; kk += 16) {
            uint32_t a[4];
            a[0] = *beta_tile_word(sm.x[buf], a_row0, kk + 2 * tl);
            a[1] = *beta_tile_word(sm.x[buf], a_row1, kk + 2 * tl);
            a[2] = *beta_tile_word(sm.x[buf], a_row0, kk + 2 * tl + 8);
            a[3] = *beta_tile_word(sm.x[buf], a_row1, kk + 2 * tl + 8);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = w_row0 + nt * 8;
                const uint32_t b0 = *beta_tile_word(sm.w[buf], wr, kk + 2 * tl);
                const uint32_t b1 = *beta_tile_word(sm.w[buf], wr, kk + 2 * tl + 8);
                beta_mma_bf16(acc[nt], a, b0, b1);
            }
        }
        __syncthreads();
    }

    const int r_a = r0 + r_tile * 16 + g, r_b = r_a + 8;
    const int h0 = h_tile * 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = h0 + nt * 8 + 2 * tl, c1 = c0 + 1;
        if (r_a < rows) {
            beta[(size_t)r_a * heads + c0] = ling_round_bf16(ling_sigmoid_ieee(acc[nt][0]));
            beta[(size_t)r_a * heads + c1] = ling_round_bf16(ling_sigmoid_ieee(acc[nt][1]));
        }
        if (r_b < rows) {
            beta[(size_t)r_b * heads + c0] = ling_round_bf16(ling_sigmoid_ieee(acc[nt][2]));
            beta[(size_t)r_b * heads + c1] = ling_round_bf16(ling_sigmoid_ieee(acc[nt][3]));
        }
    }
}

// full_fg_gate_kernel<8> verbatim.
__device__ __forceinline__ void ling_prefill_fgg8_block(
        const half* f, const half* g, const float* a_log, const float* dt_bias, float lower, int rows, int heads,
        float* g_decay, float* z, int cblock, int r0) {
    const int C = heads * 128;
    const int idx = (cblock * 256 + threadIdx.x) * 4;
    if (idx >= C || r0 >= rows) return;
    const float decay = expf(__ldg(a_log + (idx >> 7)));
    const float4 dtb = __ldg(reinterpret_cast<const float4*>(dt_bias + idx));
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int r = r0 + rr;
        if (r < rows) {
            const size_t off = (size_t)r * C + idx;
            const uint2 uf = __ldg(reinterpret_cast<const uint2*>(f + off));
            const uint2 ug = __ldg(reinterpret_cast<const uint2*>(g + off));
            const half2* hf = reinterpret_cast<const half2*>(&uf);
            const half2* hg = reinterpret_cast<const half2*>(&ug);
            const float2 fa = __half22float2(hf[0]);
            const float2 fb = __half22float2(hf[1]);
            const float2 za = __half22float2(hg[0]);
            const float2 zb = __half22float2(hg[1]);
            const float4 fv = make_float4(fa.x, fa.y, fb.x, fb.y);
            const float4 zv = make_float4(za.x, za.y, zb.x, zb.y);
            const float4 d = make_float4(
                expf(lower * ling_sigmoid_ieee(decay * (fv.x + dtb.x))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.y + dtb.y))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.z + dtb.z))),
                expf(lower * ling_sigmoid_ieee(decay * (fv.w + dtb.w))));
            *reinterpret_cast<float4*>(g_decay + off) = d;
            *reinterpret_cast<float4*>(z + off) = zv;
        }
    }
}

// 16 rows per full_fg column block (opt kernel): the same per-element expressions as `ling_prefill_fgg8_block`,
// just 16 rows sharing the per-column a_log/dt_bias loads and `decay` expf.
constexpr int FGG_RT = 16;

template <bool BF16>
__device__ __forceinline__ void ling_prefill_fgg_block(
        const half* f, const half* g, const float* a_log, const float* dt_bias, float lower, int rows, int heads,
        float* g_decay, float* z, int cblock, int r0) {
    const int C = heads * 128;
    const int idx = (cblock * 256 + threadIdx.x) * 8;   // 8 channels a lane: one uint4 (16 B) load/store
    if (idx >= C || r0 >= rows) return;
    const float decay = expf(__ldg(a_log + (idx >> 7)));
    const float4 db0 = __ldg(reinterpret_cast<const float4*>(dt_bias + idx));
    const float4 db1 = __ldg(reinterpret_cast<const float4*>(dt_bias + idx + 4));
    const float dtb[8] = {db0.x, db0.y, db0.z, db0.w, db1.x, db1.y, db1.z, db1.w};
#pragma unroll
    for (int rr = 0; rr < FGG_RT; ++rr) {
        const int r = r0 + rr;
        if (r < rows) {
            const size_t off = (size_t)r * C + idx;
            float fv[8], zv[8];
            ling_load_x8_half(f + off, fv);
            ling_load_x8_half(g + off, zv);
            float dv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // Same expression as `ling_prefill_fgg8_block`'s
                // expf(lower * ling_sigmoid_ieee(decay * (fv[i] + dtb[i]))), but both per-element software expf()
                // expansions (the sigmoid's and the outer decay) become single hardware SFU instructions
                // (EX2.APPROX); cos >= 0.9999999 against the IEEE path, and the bf16 store rounds the ~1e-7
                // relative error away completely.
                const float x = decay * (fv[i] + dtb[i]);
                const float sig = 1.0f / (1.0f + __expf(-x));
                dv[i] = __expf(lower * sig);
            }
            if constexpr (BF16) {
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(g_decay) + off) = ling_pack_x8_bf16(dv);
                *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(z) + off) = ling_pack_x8_bf16(zv);
            } else {
                *reinterpret_cast<float4*>(g_decay + off) = make_float4(dv[0], dv[1], dv[2], dv[3]);
                *reinterpret_cast<float4*>(g_decay + off + 4) = make_float4(dv[4], dv[5], dv[6], dv[7]);
                *reinterpret_cast<float4*>(z + off) = make_float4(zv[0], zv[1], zv[2], zv[3]);
                *reinterpret_cast<float4*>(z + off + 4) = make_float4(zv[4], zv[5], zv[6], zv[7]);
            }
        }
    }
}

// Opt prefill launch: a 1D grid holding ONLY active blocks. Prep has 16 lanes a unit (8 channels a lane, uint4
// 16 B loads/stores) and a 256-thread CTA covers 4 units x 4 rows-tiles of 64 (256 rows, 8 warps: warp = (tile, pair)).
// beta is unchanged; fgg tiles 16 rows across the NCB = ceil(C / 2048) column blocks with 8 channels a thread. Every
// element runs the same expressions in the same order (row-invariant per row), so all outputs are bit-identical to
// the old grid. Under BETA_MMA = true the beta4 blocks are omitted (the host launches `ling_kda_prefill_beta_mma_kernel`
// right before this grid and shifts the fgg blocks down); the scalar beta4 fallback stays for other shapes.
template <bool BF16, bool BETA_MMA>
__global__ void __launch_bounds__(256) ling_kda_prefill_prep_gate_fgg_opt_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x, const __nv_bfloat16* __restrict__ b_weight,
        const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_pool,
        const int* __restrict__ seq_start, const int* __restrict__ slot,
        const half* __restrict__ f_out, const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta) {
    const int P = 3 * heads / 4;
    const int B = heads / 4;
    const int C = heads * 128;
    const int ncb = (C / 8 + 255) / 256;
    const int nx_prep = (rows + 255) / 256;
    const int beta_blocks = BETA_MMA ? 0 : ((rows + 7) / 8) * B;
    const int prep_blocks = nx_prep * P;
    const int b = blockIdx.x;
    if (b < prep_blocks) {
        const int y = b / nx_prep;
        const int xi = b - y * nx_prep;
        const int warp = threadIdx.x >> 5;
        const int tile = warp >> 1;                 // 4 row tiles of 64 rows per CTA
        const int pair = warp & 1;                  // 2 units a warp (16 lanes each)
        const int row0 = xi * 256 + tile * 64;
        if (row0 >= rows) return;
        const int unit = y * 4 + pair * 2 + ((threadIdx.x >> 4) & 1);
        ling_prefill_prep_block8<BF16>(qkv, conv_w, conv_pool, seq_start, slot, n_seq, rows, heads, raw_out, q, k, v,
                                       unit, row0, 64);
        return;
    }
    if constexpr (!BETA_MMA) {
        if (b < prep_blocks + beta_blocks) {
            const int bb = b - prep_blocks;
            const int h0 = (bb % B) * 4;
            const int r0 = (bb / B) * 8;
            ling_prefill_beta4_block(x, b_weight, rows, hidden, heads, beta, h0, r0);
            return;
        }
    }
    const int fb = b - prep_blocks - beta_blocks;
    const int cblock = fb % ncb;
    const int r0 = (fb / ncb) * FGG_RT;
    ling_prefill_fgg_block<BF16>(f_out, g_out, a_log, dt_bias, lower, rows, heads, g_decay, z_gate, cblock, r0);
}

__global__ void __launch_bounds__(256) ling_kda_prefill_prep_gate_fgg_kernel(
        const void* __restrict__ qkv, const void* __restrict__ x, const __nv_bfloat16* __restrict__ b_weight,
        const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ conv_pool,
        const int* __restrict__ seq_start, const int* __restrict__ slot,
        const half* __restrict__ f_out, const half* __restrict__ g_out, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float lower, int n_seq, int rows, int heads, int hidden,
        __nv_bfloat16* __restrict__ raw_out, float* __restrict__ q,
        float* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ g_decay,
        float* __restrict__ z_gate, float* __restrict__ beta) {
    const int P = 3 * heads / 4;      // prep unit rows (tile_rows = 64)
    const int B = heads / 4;          // beta head-group rows
    const int y = blockIdx.y;
    if (y < P) {
        if (threadIdx.x >= 128) return;
        const int row0 = blockIdx.x * 64;
        if (row0 >= rows) return;
        const int unit = y * 4 + (threadIdx.x >> 5);
        ling_prefill_prep_block<false>(qkv, conv_w, conv_pool, seq_start, slot, n_seq, rows, heads, raw_out, q, k, v,
                                       unit, row0, 64);
    } else if (y < P + B) {
        const int h0 = (y - P) * 4;
        const int r0 = blockIdx.x * 8;
        if (r0 >= rows) return;
        ling_prefill_beta4_block(x, b_weight, rows, hidden, heads, beta, h0, r0);
    } else {
        const int head = y - P - B;
        const int r0 = blockIdx.x * 8;
        if (r0 >= rows) return;
        ling_prefill_fgg8_block(f_out, g_out, a_log, dt_bias, lower, rows, heads, g_decay, z_gate, head, r0);
    }
}

GB_EXPORT int gb_ling_kda_prefill_prep_gate_fgg(const void* qkv, const void* x, const void* b_weight, const void* conv_w,
                                                const void* conv_pool, const int* seq_start, const int* slot,
                                                const void* f_out, const void* g_out, const float* a_log, const float* dt_bias,
                                                float lower, int n_seq, int rows, int heads, int hidden,
                                                void* raw_out, float* q, float* k, void* v, float* g_decay,
                                                float* z_gate, float* beta, void* stream) {
    if (rows < 1 || n_seq < 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0)
        return (int)cudaErrorInvalidValue;
    const int P = 3 * heads / 4;
    const int B = heads / 4;
    const int F = heads;
    cudaStream_t st = gb_stream(stream);
    if (ling_kda_prefill_opt()) {
        const int C = heads * 128;
        const int ncb = (C / 8 + 255) / 256;
        const int prep_blocks = ((rows + 255) / 256) * P;
        const int fgg_blocks = ((rows + FGG_RT - 1) / FGG_RT) * ncb;
        if (rows >= 32 && heads == 64 && hidden % 64 == 0) {
            // Tensor-core beta GEMM (32 rows x all 64 heads a CTA) launched before the prep/fgg grid (beta_blocks = 0
            // inside it): x is read once instead of once per 4-head group, b_weight stays L2-resident.
            const int beta_ctas = (rows + 31) / 32;
            ling_kda_prefill_beta_mma_kernel<<<(unsigned)beta_ctas, 256, 0, st>>>(
                (const __nv_bfloat16*)x, (const __nv_bfloat16*)b_weight, rows, hidden, heads, beta);
            const int rc = GB_CHECK_LAUNCH();
            if (rc != 0) return rc;
            const int total = prep_blocks + fgg_blocks;
            if (ling_kda_prefill_bf16()) {
                ling_kda_prefill_prep_gate_fgg_opt_kernel<true, true><<<(unsigned)total, 256, 0, st>>>(
                    qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
                    seq_start, slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads,
                    hidden, (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
            } else {
                ling_kda_prefill_prep_gate_fgg_opt_kernel<false, true><<<(unsigned)total, 256, 0, st>>>(
                    qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
                    seq_start, slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads,
                    hidden, (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
            }
        } else {
            const int total = prep_blocks + ((rows + 7) / 8) * B + fgg_blocks;
            if (ling_kda_prefill_bf16()) {
                ling_kda_prefill_prep_gate_fgg_opt_kernel<true, false><<<(unsigned)total, 256, 0, st>>>(
                    qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
                    seq_start, slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads,
                    hidden, (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
            } else {
                ling_kda_prefill_prep_gate_fgg_opt_kernel<false, false><<<(unsigned)total, 256, 0, st>>>(
                    qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
                    seq_start, slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads,
                    hidden, (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
            }
        }
        return GB_CHECK_LAUNCH();
    }
    const dim3 grid((unsigned)((rows + 7) / 8), (unsigned)(P + B + F));
    ling_kda_prefill_prep_gate_fgg_kernel<<<grid, 256, 0, st>>>(
        qkv, x, (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_pool,
        seq_start, slot, (const half*)f_out, (const half*)g_out, a_log, dt_bias, lower, n_seq, rows, heads, hidden,
        (__nv_bfloat16*)raw_out, q, k, (__nv_bfloat16*)v, g_decay, z_gate, beta);
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// Fused rot_out + KDA prefill prep/gate/fgg (`gb_ling_kda_prefill_prep_gate_fgg_rot`)
//
// The prefill chain runs one `rot_out_wide_kernel` per projection (qkv, f, g): it reads the projection GEMM's raw
// [rows, n] BF16 output, computes `had128(raw) * HAD_SCALE * svh`, and stores it to DRAM, which this kernel's
// predecessor `prep_gate_fgg` then reads back. The KDA head dim is 128 and EXL3's output Hadamard block is 128, so a
// warp owning one 128-column head (32 lanes x 4 contiguous values) reproduces rot_out_wide's rotation in registers as
// part of the consumer and the three rot_out DRAM passes disappear.
//
// Bit order: `ling_fwht128_warp4` runs the Hadamard stages for element-index bits 0..6 in order (`lo' = lo + hi`,
// `hi' = lo - hi`), bits 0..1 local to the lane and bits 2..6 the lane's bits through xor masks 1, 2, 4, 8, 16 --
// the same stage order as `rot_out_wide_kernel`'s `fwht128_x8` (bits 0..2 local, bits 3..6 the half-warp's bits), so
// every output value matches rot_out_wide's bits. `ling_rot_out_warp4` multiplies by Q_SCALE (= HAD_SCALE =
// 1/sqrt(128)) then svh, the same left-to-right expression order as rot_out_wide's `v[j] * HAD_SCALE * svcol[j]`.
// The rotation result is rounded to the dtype the unfused rot_out stored before the consumer read it: BF16 for qkv
// (the model's qkv projection output) and FP16 for f/g (the f/g projections' y dtype), so conv/silu/l2norm and the
// f/g gate see the same values the unfused chain fed them.
//
// `rms_eps` (the new ABI's scalar, in the slot where the unfused launcher passes its gate lower bound) is accepted
// for the FFI and unused: this kernel has no rmsnorm, the l2norm epsilon stays `L2_EPS` (the prep kernel's constant)
// and the gate lower bound stays the model constant -5.0, so the outputs are bit-equivalent to `prep_gate_fgg` for
// whatever scalar the caller passes.
// ---------------------------------------------------------------------------
constexpr float LING_KDA_LOWER = -5.0f;
constexpr int FGG_ROT_RT = 16;   // rows a warp-tile of `ling_prefill_fgg_rot_block` covers

__device__ __forceinline__ void ling_bfly2f(float& a, float& b) {
    const float lo = a + b, hi = a - b;
    a = lo;
    b = hi;
}

// Unscaled 128-point Walsh-Hadamard, 4 contiguous values a lane over a warp: element index 4 * lane + j, stages in
// bit order 0..6 (bits 0..1 local, bits 2..6 lane xor 1, 2, 4, 8, 16). Same bits as gbx::fwht128 / fwht128_x8.
__device__ __forceinline__ void ling_fwht128_warp4(float (&v)[4], int lane) {
    ling_bfly2f(v[0], v[1]);
    ling_bfly2f(v[2], v[3]);
    ling_bfly2f(v[0], v[2]);
    ling_bfly2f(v[1], v[3]);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = hi ? o - v[j] : v[j] + o;
        }
    }
}

// rot_out_wide_kernel's finish for rs == null: v = v * HAD_SCALE * svh (same order, HAD_SCALE == Q_SCALE).
__device__ __forceinline__ void ling_rot_out_warp4(float (&v)[4], const float (&sv)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * Q_SCALE * sv[j];
}

__device__ __forceinline__ void ling_load4_half(const half* p, float (&x)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const half2* h2 = reinterpret_cast<const half2*>(&u);
    const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
    x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}

__device__ __forceinline__ void ling_store4_bf16(void* p, size_t idx, const float (&v)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + idx) = u;
}

// Unpack 4 bf16 stored in a uint2 into floats (bit-exact: bf16 -> fp32 is exact).
__device__ __forceinline__ void ling_unpack4_bf16_u2(const uint2& u, float (&x)[4]) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 a = __bfloat1622float2(p2[0]), b = __bfloat1622float2(p2[1]);
    x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}

// rot_out of one raw bf16 row, returned as the bf16-rounded packed words the unfused chain stored (one 64-bit
// uint2 instead of 4 scalar conversions): had128(raw) * HAD_SCALE * svh, rounded to BF16 (rot_out_wide's store).
__device__ __forceinline__ void ling_rot_raw_row4_pack(const __nv_bfloat16* src, int lane, const float (&sv)[4],
                                                      uint2& out) {
    float v[4];
    ling_load4_bf16(src, v);
    ling_fwht128_warp4(v, lane);
    ling_rot_out_warp4(v, sv);
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
}

// full_fg gate (ling_prefill_fgg_block's body) over raw f/g rows: one warp a 128-column head, 4 values a lane,
// FGG_ROT_RT rows. Rotates f_raw / g_raw in registers, rounds to FP16 (rot_out_wide stored f/g as FP16), runs the
// same __expf sigmoid / decay expression as `ling_prefill_fgg_block`, writes g_decay and z_out (BF16-packed or F32).
template <bool BF16>
__device__ __forceinline__ void ling_prefill_fgg_rot_block(
        const void* __restrict__ f_raw, const void* __restrict__ g_raw, const half* __restrict__ f_svh,
        const half* __restrict__ g_svh, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, int rows, int heads, void* __restrict__ g_decay, void* __restrict__ z_out, int head, int r0) {
    const int lane = threadIdx.x & 31;
    if (head >= heads || r0 >= rows) return;
    const int C = heads * 128;
    const int col = head * 128 + 4 * lane;
    const float decay = expf(__ldg(a_log + head));
    const float4 dtb4 = __ldg(reinterpret_cast<const float4*>(dt_bias + col));
    const float dtb[4] = {dtb4.x, dtb4.y, dtb4.z, dtb4.w};
    float fsv[4], gsv[4];
    ling_load4_half(f_svh + col, fsv);
    ling_load4_half(g_svh + col, gsv);
    const int r_end = min(r0 + FGG_ROT_RT, rows);
    for (int r = r0; r < r_end; ++r) {
        const size_t off = (size_t)r * C + col;
        float fv[4], zv[4];
        ling_load4_bf16(reinterpret_cast<const __nv_bfloat16*>(f_raw) + off, fv);
        ling_load4_bf16(reinterpret_cast<const __nv_bfloat16*>(g_raw) + off, zv);
        ling_fwht128_warp4(fv, lane);
        ling_rot_out_warp4(fv, fsv);
        ling_fwht128_warp4(zv, lane);
        ling_rot_out_warp4(zv, gsv);
        {
            // Pack the FP16 round-trip pair-wise (same RN rounding per element as the scalar __float2half_rn +
            // __half2float sequence, half the conversion instructions).
            const half2 fa = __floats2half2_rn(fv[0], fv[1]), fb = __floats2half2_rn(fv[2], fv[3]);
            const half2 za = __floats2half2_rn(zv[0], zv[1]), zb = __floats2half2_rn(zv[2], zv[3]);
            const float2 t0 = __half22float2(fa), t1 = __half22float2(fb);
            const float2 u0 = __half22float2(za), u1 = __half22float2(zb);
            fv[0] = t0.x; fv[1] = t0.y; fv[2] = t1.x; fv[3] = t1.y;
            zv[0] = u0.x; zv[1] = u0.y; zv[2] = u1.x; zv[3] = u1.y;
        }
        float dv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = decay * (fv[j] + dtb[j]);
            const float sig = 1.0f / (1.0f + __expf(-x));
            dv[j] = __expf(lower * sig);
        }
        if constexpr (BF16) {
            ling_store4_bf16(g_decay, off, dv);
            ling_store4_bf16(z_out, off, zv);
        } else {
            *reinterpret_cast<float4*>(static_cast<float*>(g_decay) + off) = make_float4(dv[0], dv[1], dv[2], dv[3]);
            *reinterpret_cast<float4*>(static_cast<float*>(z_out) + off) = make_float4(zv[0], zv[1], zv[2], zv[3]);
        }
    }
}

// Prep (conv1d + silu + l2norm + Q scale) over raw qkv rows: one warp a 128-channel unit, 4 values a lane, 64 rows.
// The 4-tap conv shift window lives in registers (`xw[3]` prior rotated rows, packed bf16 uint2), each qkv_raw row is
// read once and rotated in registers; the l2norm reduction is the warp butterfly sum over the 32 lanes that hold the
// same head. Register state is packed (conv weights bf16 in four uint2 + byte-perm transpose at setup, the conv window
// in three uint2, and one selected output base instead of three pointers) to cut the CTA's live registers toward the
// 64-reg (4 CTAs/SM) target from the prior 80 (3 CTAs/SM). Every load / store is one 64-bit coalesced uint2 (qkv_raw,
// conv_pool, raw_out, q/k/v). All arithmetic is the same per-element expression and order as before, so every output
// bit matches. Also writes
// `raw_out` (the rotated rows, BF16) and, at each sequence's last row, applies the commit-tail conv_pool shift for this
// unit's 128 channels (the same KEEP-row rule as `ling_kda_commit_tail_all_kernel`).
template <bool BF16>
__device__ __forceinline__ void ling_prefill_prep_rot_block(
        const void* __restrict__ qkv_raw, const half* __restrict__ qkv_svh, const __nv_bfloat16* __restrict__ conv_w,
        void* __restrict__ conv_pool, const int* __restrict__ seq_start, const int* __restrict__ slot, int n_seq,
        int rows, int heads, int unit, int row0, float eps, __nv_bfloat16* __restrict__ raw_out,
        void* __restrict__ q_out, void* __restrict__ k_out, void* __restrict__ v_out, int prep_tail_only) {
    const int lane = threadIdx.x & 31;
    if (unit >= 3 * heads || row0 >= rows) return;
    const int row_end = min(row0 + 64, rows);
    const size_t conv_dim = (size_t)3 * heads * D;
    const int ch = unit * D + lane * 4;
    const __nv_bfloat16* rawp = reinterpret_cast<const __nv_bfloat16*>(qkv_raw);

    // conv weights: packed bf16, wtp[j] = the 4 channels of tap j (channels 0,1 in .x, 2,3 in .y). conv_w rows are
    // [channel][tap] contiguous, so two uint4 loads and four byte perms transpose them once for the whole row loop.
    uint2 wtp[4];
    {
        const uint4* wv = reinterpret_cast<const uint4*>(conv_w + (size_t)ch * 4);
        const uint4 u0 = __ldg(wv), u1 = __ldg(wv + 1);
        wtp[0].x = __byte_perm(u0.x, u0.z, 0x5410);
        wtp[1].x = __byte_perm(u0.x, u0.z, 0x7632);
        wtp[2].x = __byte_perm(u0.y, u0.w, 0x5410);
        wtp[3].x = __byte_perm(u0.y, u0.w, 0x7632);
        wtp[0].y = __byte_perm(u1.x, u1.z, 0x5410);
        wtp[1].y = __byte_perm(u1.x, u1.z, 0x7632);
        wtp[2].y = __byte_perm(u1.y, u1.w, 0x5410);
        wtp[3].y = __byte_perm(u1.y, u1.w, 0x7632);
    }
    float sv[4];
    ling_load4_half(qkv_svh + ch, sv);

    // One selected output base: q_out / k_out / v_out all share the ((row * heads) + head_local) * D + lane*4 layout.
    const bool is_v = unit >= 2 * heads;
    const bool is_q = unit < heads;
    const int head_local = is_v ? unit - 2 * heads : (is_q ? unit : unit - heads);
    void* out_ptr = is_v ? v_out : (is_q ? q_out : k_out);
    const size_t out_off = (size_t)head_local * D + lane * 4;

    // Tail-only raw_out (REXL3_LING_KDA_PREP_TAIL_ONLY, default ON): the only reader of `raw_out` is the commit-tail
    // conv shift in `chunk_norm_commit_fused`, which reads only the last KEEP rows of each sequence. Store those rows
    // and skip the dead earlier rows; `raw_out == nullptr` still skips every store. q/k/v and conv_pool are unchanged.
    const bool has_raw = raw_out != nullptr;
    int seq = 0, start = 0, send = 0, n_lim = 0;
    size_t pool = 0;
    bool have = false;
    uint2 xw[3];                             // 3 prior rotated conv taps (BF16-rounded packed)
    for (int row = row0; row < row_end; ++row) {
        if (row >= send) {
            seq = ling_find_seq(seq_start, n_seq, row);
            start = seq_start[seq];
            send = seq_start[seq + 1];
            pool = (size_t)slot[seq] * KEEP;
            n_lim = send - start;
            have = false;
        }
        const int lt = row - start;
        if (lt >= n_lim) continue;
        if (!have) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = lt - 3 + j;
                if (idx >= 0)
                    ling_rot_raw_row4_pack(rawp + (size_t)(start + idx) * conv_dim + ch, lane, sv, xw[j]);
                else
                    xw[j] = __ldg(reinterpret_cast<const uint2*>(
                        reinterpret_cast<const __nv_bfloat16*>(conv_pool) + (pool + (size_t)(3 + idx)) * conv_dim + ch));
            }
            have = true;
        }
        uint2 x0p;
        ling_rot_raw_row4_pack(rawp + (size_t)row * conv_dim + ch, lane, sv, x0p);
        if (has_raw && (!prep_tail_only || row >= send - KEEP)) {
            *reinterpret_cast<uint2*>(raw_out + (size_t)row * conv_dim + ch) = x0p;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float tap[4], wf[4];
            ling_unpack4_bf16_u2(xw[j], tap);
            ling_unpack4_bf16_u2(wtp[j], wf);
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wf[c], tap[c], acc[c]);
        }
        {
            float x0[4], wf[4];
            ling_unpack4_bf16_u2(x0p, x0);
            ling_unpack4_bf16_u2(wtp[3], wf);
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[c] = __fmaf_rn(wf[c], x0[c], acc[c]);
        }
        xw[0] = xw[1];
        xw[1] = xw[2];
        xw[2] = x0p;
        float c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = ling_round_bf16(acc[i] / (1.0f + expf(-acc[i])));

        const size_t dsti = (size_t)row * ((size_t)heads * D) + out_off;
        if (!is_v) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + c[i] * c[i];
            ss = ling_warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + eps);
            if constexpr (BF16) {
                const float t0 = c[0] * inv * Q_SCALE, t1 = c[1] * inv * Q_SCALE;
                const float t2 = c[2] * inv * Q_SCALE, t3 = c[3] * inv * Q_SCALE;
                const float o0 = is_q ? t0 : c[0] * inv, o1 = is_q ? t1 : c[1] * inv;
                const float o2 = is_q ? t2 : c[2] * inv, o3 = is_q ? t3 : c[3] * inv;
                const __nv_bfloat162 a = __floats2bfloat162_rn(o0, o1);
                const __nv_bfloat162 b = __floats2bfloat162_rn(o2, o3);
                uint2 u;
                u.x = *reinterpret_cast<const uint32_t*>(&a);
                u.y = *reinterpret_cast<const uint32_t*>(&b);
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out_ptr) + dsti) = u;
            } else {
                float o[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float t = c[i] * inv;
                    o[i] = is_q ? t * Q_SCALE : t;
                }
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + dsti) =
                    make_float4(o[0], o[1], o[2], o[3]);
            }
        } else {
            ling_store4_bf16(out_ptr, dsti, c);
        }

        if (row == send - 1) {
            // commit-tail conv shift for this sequence's slot and this unit's 128 channels (KEEP old rows kept when
            // the sequence is shorter than KEEP, the last KEEP raw rows otherwise).
            __nv_bfloat16* poolp =
                reinterpret_cast<__nv_bfloat16*>(conv_pool) + pool * conv_dim + ch;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                uint2 nwp;
                if (n_lim + i < KEEP)
                    nwp = __ldg(reinterpret_cast<const uint2*>(poolp + (size_t)(n_lim + i) * conv_dim));
                else
                    ling_rot_raw_row4_pack(rawp + (size_t)(start + n_lim + i - KEEP) * conv_dim + ch, lane, sv, nwp);
                *reinterpret_cast<uint2*>(poolp + (size_t)i * conv_dim) = nwp;
            }
        }
    }
}

template <bool BF16, bool BETA_MMA>
__global__ void __launch_bounds__(256) ling_kda_prefill_prep_gate_fgg_rot_kernel(
        const void* __restrict__ qkv_raw, const void* __restrict__ f_raw, const void* __restrict__ g_raw,
        const half* __restrict__ qkv_svh, const half* __restrict__ f_svh, const half* __restrict__ g_svh,
        const void* __restrict__ x, const __nv_bfloat16* __restrict__ b_weight,
        const __nv_bfloat16* __restrict__ conv_w, void* __restrict__ conv_pool, const int* __restrict__ seq_start,
        const int* __restrict__ slot, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, float eps, int n_seq, int rows, int heads, int hidden, void* __restrict__ q_out,
        void* __restrict__ k_out, void* __restrict__ v_out, void* __restrict__ g_decay, void* __restrict__ z_out,
        float* __restrict__ beta, __nv_bfloat16* __restrict__ raw_out, int prep_swizzle, int prep_tail_only) {
    const int U = 3 * heads;
    const int ngroups = (U + 7) / 8;
    const int prep_rt_blocks = (rows + 63) / 64;
    const int prep_blocks = ngroups * prep_rt_blocks;
    const int beta_blocks = BETA_MMA ? 0 : ((rows + 7) / 8) * (heads / 4);
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    if (b < prep_blocks) {
        // Row-block-major (all unit groups of one 64-row window together: full-row DRAM coalescing) when prep_swizzle,
        // else the original head-major order. Same CTA set, same per-CTA indices -> bit-identical.
        int ug, rt;
        if (prep_swizzle) {
            rt = b / ngroups;
            ug = b - rt * ngroups;
        } else {
            ug = b / prep_rt_blocks;
            rt = b - ug * prep_rt_blocks;
        }
        const int unit = ug * 8 + warp;
        const int row0 = rt * 64;
        ling_prefill_prep_rot_block<BF16>(qkv_raw, qkv_svh, conv_w, conv_pool, seq_start, slot, n_seq, rows, heads,
                                          unit, row0, eps, raw_out, q_out, k_out, v_out, prep_tail_only);
        return;
    }
    if constexpr (!BETA_MMA) {
        if (b < prep_blocks + beta_blocks) {
            const int bb = b - prep_blocks;
            const int h0 = (bb % (heads / 4)) * 4;
            const int r0 = (bb / (heads / 4)) * 8;
            ling_prefill_beta4_block(x, b_weight, rows, hidden, heads, beta, h0, r0);
            return;
        }
    }
    const int fb = b - prep_blocks - beta_blocks;
    const int fgg_hg = (heads + 7) / 8;
    const int hg = fb % fgg_hg;
    const int rb = fb / fgg_hg;
    const int head = hg * 8 + warp;
    ling_prefill_fgg_rot_block<BF16>(f_raw, g_raw, f_svh, g_svh, a_log, dt_bias, lower, rows, heads, g_decay, z_out,
                                     head, rb * FGG_ROT_RT);
}

// y / prep / gate fused over raw projection outputs: `qkv_raw` [rows, 3*heads*128] BF16, `f_raw` / `g_raw`
// [rows, heads*128] BF16 (unrotated GEMM results, gb_exl3_linear_fp8_raw_out), with their `*_svh` half vectors.
// Everything the unfused `rot_out_wide` + `prep_gate_fgg` pair writes is produced here in one launch: `q_out`, `k_out`,
// `g_decay` and `z_out` are BF16-packed when `bf16_io != 0` (F32 otherwise), `v_out` is always BF16, `beta_out` is
// F32. Also updates `conv_pool` (the commit-tail shift of each sequence's slot) and writes `raw_out` when non-null.
GB_EXPORT int gb_ling_kda_prefill_prep_gate_fgg_rot(
    const void* qkv_raw, const void* f_raw, const void* g_raw, const void* qkv_svh, const void* f_svh, const void* g_svh,
    const void* x, const void* b_weight, const int* seq_start, const int* slot, const void* conv_w, void* conv_pool,
    const float* a_log, const float* dt_bias, float rms_eps, int rows, int n_seq, int heads, int hidden, void* q_out,
    void* k_out, void* v_out, void* g_decay, void* z_out, void* beta_out, void* raw_out, int bf16_io, void* stream) {
    if (rows < 1 || n_seq < 1 || heads < 1 || heads % 4 != 0 || hidden <= 0 || hidden % 8 != 0 || !qkv_raw ||
        !f_raw || !g_raw || !qkv_svh || !f_svh || !g_svh || !x || !b_weight || !seq_start || !slot || !conv_w ||
        !conv_pool || !a_log || !dt_bias || !q_out || !k_out || !v_out || !g_decay || !z_out || !beta_out)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const float eps = L2_EPS;
    (void)rms_eps;
    const int U = 3 * heads;
    const int prep_blocks = ((U + 7) / 8) * ((rows + 63) / 64);
    const int fgg_blocks = ((heads + 7) / 8) * ((rows + FGG_ROT_RT - 1) / FGG_ROT_RT);
    const bool beta_mma = rows >= 32 && heads == 64 && hidden % 64 == 0;
    const int beta_blocks = beta_mma ? 0 : ((rows + 7) / 8) * (heads / 4);
    if (beta_mma) {
        const int beta_ctas = (rows + 31) / 32;
        ling_kda_prefill_beta_mma_kernel<<<(unsigned)beta_ctas, 256, 0, st>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)b_weight, rows, hidden, heads, (float*)beta_out);
        const int rc = GB_CHECK_LAUNCH();
        if (rc != 0) return rc;
    }
    const unsigned total = (unsigned)(prep_blocks + beta_blocks + fgg_blocks);
    const int prep_swz = ling_kda_prep_fast() ? 1 : 0;
    const int prep_tail = ling_kda_prep_tail_only() ? 1 : 0;
    if (bf16_io) {
        if (beta_mma)
            ling_kda_prefill_prep_gate_fgg_rot_kernel<true, true><<<total, 256, 0, st>>>(
                qkv_raw, f_raw, g_raw, (const half*)qkv_svh, (const half*)f_svh, (const half*)g_svh, x,
                (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, conv_pool, seq_start, slot, a_log,
                dt_bias, LING_KDA_LOWER, eps, n_seq, rows, heads, hidden, q_out, k_out, v_out, g_decay, z_out,
                (float*)beta_out, (__nv_bfloat16*)raw_out, prep_swz, prep_tail);
        else
            ling_kda_prefill_prep_gate_fgg_rot_kernel<true, false><<<total, 256, 0, st>>>(
                qkv_raw, f_raw, g_raw, (const half*)qkv_svh, (const half*)f_svh, (const half*)g_svh, x,
                (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, conv_pool, seq_start, slot, a_log,
                dt_bias, LING_KDA_LOWER, eps, n_seq, rows, heads, hidden, q_out, k_out, v_out, g_decay, z_out,
                (float*)beta_out, (__nv_bfloat16*)raw_out, prep_swz, prep_tail);
    } else {
        if (beta_mma)
            ling_kda_prefill_prep_gate_fgg_rot_kernel<false, true><<<total, 256, 0, st>>>(
                qkv_raw, f_raw, g_raw, (const half*)qkv_svh, (const half*)f_svh, (const half*)g_svh, x,
                (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, conv_pool, seq_start, slot, a_log,
                dt_bias, LING_KDA_LOWER, eps, n_seq, rows, heads, hidden, q_out, k_out, v_out, g_decay, z_out,
                (float*)beta_out, (__nv_bfloat16*)raw_out, prep_swz, prep_tail);
        else
            ling_kda_prefill_prep_gate_fgg_rot_kernel<false, false><<<total, 256, 0, st>>>(
                qkv_raw, f_raw, g_raw, (const half*)qkv_svh, (const half*)f_svh, (const half*)g_svh, x,
                (const __nv_bfloat16*)b_weight, (const __nv_bfloat16*)conv_w, conv_pool, seq_start, slot, a_log,
                dt_bias, LING_KDA_LOWER, eps, n_seq, rows, heads, hidden, q_out, k_out, v_out, g_decay, z_out,
                (float*)beta_out, (__nv_bfloat16*)raw_out, prep_swz, prep_tail);
    }
    return GB_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------------
// P2 prefill fused chunk + gated norm + commit tail
// (`gb_ling_kda_prefill_chunk_norm_commit`, `window_chunked` + `kda::norm` +
// `kda::commit_from` on `prefill && !p1_dense`): one launch of `chunk_kernel<64>`
// (glm_p2_kda.cu, verbatim) whose LAST CTA per head (gridDim.x = 2, a
// per-head self-resetting atomic counter) additionally runs the exact
// `norm_kernel<4>` math for that head over every row and the exact
// `commit_tail_kernel` body for the head's channels (whole-chunk prefill: keep =
// null, seq 0, rows accepted, conv shift off the bf16 projection buffer + parity
// flip). Every element computes the source kernels' expressions, so all outputs
// are bit-identical; only the launch count changes.
//
// The parity flip waits for the whole grid. Every CTA reads `parity[slot]` when it starts, to pick the state half it
// reads (`rd`) and the half it writes (`wr`). The flip used to be made by head 0's last CTA as soon as head 0 was done.
// A CTA of a later head that the GPU had not started by then read the flipped parity: it ran its head's recurrence
// from the half being written and wrote the half the next chunk reads. That left one head of one KDA layer with another
// state now and then (X141). Small chunks made it likely: head 0 finishes in microseconds, before the last CTAs of a
// 2 x heads grid are dispatched. Now each head's last CTA posts to a grid-wide self-resetting counter, `head_cnt[heads]`,
// after that head's epilogue. The `heads`-th arrival flips the parity. Every CTA of the grid has then started and read
// the parity, because a head's last CTA arrives only after both CTAs of its head have.
// ---------------------------------------------------------------------------
constexpr int P2_C = 16;    // rows a chunk
constexpr int P2_LD = 140;
__device__ __forceinline__ int p2_kof(int i) { return i + ((i >> 5) << 2); }
__device__ __forceinline__ float4 p2_ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }

template <int VS>
struct P2Smem {
    float xk[P2_C][P2_LD];
    float xq[P2_C][P2_LD];
    float ks[P2_C][P2_LD];
    float akk[P2_C][P2_C];
    float aqk[P2_C][P2_C];
    float dl[P2_C][VS];
    float vv[P2_C][VS];
    float beta[P2_C];
    float pend[D];
};

__device__ __forceinline__ float p2_tree16(const float (&c)[16]) {
    float t[8], u[4];
#pragma unroll
    for (int g = 0; g < 8; ++g) t[g] = c[g] + c[g + 8];
#pragma unroll
    for (int g = 0; g < 4; ++g) u[g] = t[g] + t[g + 4];
    const float w0 = u[0] + u[2], w1 = u[1] + u[3];
    return w0 + w1;
}

__device__ __forceinline__ float p2_dot128(const float* a, const float* b) {
    float c[16];
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const float4 a0 = p2_ld4(a + p2_kof(8 * g)), a1 = p2_ld4(a + p2_kof(8 * g) + 4);
        const float4 b0 = p2_ld4(b + p2_kof(8 * g)), b1 = p2_ld4(b + p2_kof(8 * g) + 4);
        float x = 0.0f;
        x = __fmaf_rn(a0.x, b0.x, x);
        x = __fmaf_rn(a0.y, b0.y, x);
        x = __fmaf_rn(a0.z, b0.z, x);
        x = __fmaf_rn(a0.w, b0.w, x);
        x = __fmaf_rn(a1.x, b1.x, x);
        x = __fmaf_rn(a1.y, b1.y, x);
        x = __fmaf_rn(a1.z, b1.z, x);
        x = __fmaf_rn(a1.w, b1.w, x);
        c[g] = x;
    }
    return p2_tree16(c);
}

__device__ __forceinline__ void p2_dot128x2(const float* a1, const float* a2, const float* b, float& o1, float& o2) {
    float c1[16], c2[16];
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const float4 b0 = p2_ld4(b + p2_kof(8 * g)), b1 = p2_ld4(b + p2_kof(8 * g) + 4);
        const float4 x0 = p2_ld4(a1 + p2_kof(8 * g)), x1 = p2_ld4(a1 + p2_kof(8 * g) + 4);
        const float4 y0 = p2_ld4(a2 + p2_kof(8 * g)), y1 = p2_ld4(a2 + p2_kof(8 * g) + 4);
        float x = 0.0f, y = 0.0f;
        x = __fmaf_rn(x0.x, b0.x, x);
        x = __fmaf_rn(x0.y, b0.y, x);
        x = __fmaf_rn(x0.z, b0.z, x);
        x = __fmaf_rn(x0.w, b0.w, x);
        x = __fmaf_rn(x1.x, b1.x, x);
        x = __fmaf_rn(x1.y, b1.y, x);
        x = __fmaf_rn(x1.z, b1.z, x);
        x = __fmaf_rn(x1.w, b1.w, x);
        y = __fmaf_rn(y0.x, b0.x, y);
        y = __fmaf_rn(y0.y, b0.y, y);
        y = __fmaf_rn(y0.z, b0.z, y);
        y = __fmaf_rn(y0.w, b0.w, y);
        y = __fmaf_rn(y1.x, b1.x, y);
        y = __fmaf_rn(y1.y, b1.y, y);
        y = __fmaf_rn(y1.z, b1.z, y);
        y = __fmaf_rn(y1.w, b1.w, y);
        c1[g] = x;
        c2[g] = y;
    }
    o1 = p2_tree16(c1);
    o2 = p2_tree16(c2);
}

__device__ __forceinline__ int p2_owned(int lane) { return ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1); }

__device__ __forceinline__ float p2_reduce8(float (&v)[8], int lane) {
    {
        const bool hi = lane & 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float keep = hi ? v[4 + j] : v[j], send = hi ? v[j] : v[4 + j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
    }
    {
        const bool hi = lane & 4;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float keep = hi ? v[2 + j] : v[j], send = hi ? v[j] : v[2 + j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
    }
    {
        const bool hi = lane & 2;
        const float keep = hi ? v[1] : v[0], send = hi ? v[0] : v[1];
        v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
    }
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}

template <int VS, bool RZ>
__global__ void __launch_bounds__(VS * 2) ling_kda_prefill_chunk_norm_commit_kernel(
        const float* __restrict__ q, const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
        const float* __restrict__ beta, float* S, int* __restrict__ parity, int slot,
        int rows, int heads, __nv_bfloat16* __restrict__ y,
        const float* __restrict__ z, const __nv_bfloat16* __restrict__ norm_w, float eps, __half* __restrict__ out,
        const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool, int* __restrict__ head_cnt,
        const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh) {
    constexpr int NT = VS * 2;
    __shared__ __align__(16) P2Smem<VS> sm;
    const int head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = lane & 15;
    const int jl0 = warp * 16 + (lane >> 4) * 8;
    const int jown = jl0 + p2_owned(lane);
    const int j0 = blockIdx.x * VS;
    const int cur = parity[slot] & 1;
    const size_t sh = (size_t)D * D;
    const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * sh;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * sh;
    float s[8][8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float* p = rd + (size_t)(j0 + jl0 + m) * D + 8 * c;
        const float4 a = p2_ld4(p), b = p2_ld4(p + 4);
        s[m][0] = a.x, s[m][1] = a.y, s[m][2] = a.z, s[m][3] = a.w;
        s[m][4] = b.x, s[m][5] = b.y, s[m][6] = b.z, s[m][7] = b.w;
    }
    const int n_chunks = (rows + P2_C - 1) / P2_C;
    constexpr int VPT = (P2_C * VS) / (NT >= 2 * D ? NT - D : NT);
    const bool chan = tid < D;
    const bool vload = NT >= 2 * D ? tid >= D : true;
    const int vt = NT >= 2 * D ? tid - D : tid;
    float pg[P2_C], pk[P2_C], pq[P2_C], pb = 0.0f;
    unsigned short pv[VPT];
    auto fetch = [&](int r0, int n) {
        if (chan) {
#pragma unroll
            for (int r = 0; r < P2_C; ++r) {
                const bool ok = r < n;
                const size_t o = ((size_t)(r0 + r) * heads + head) * D + tid;
                pg[r] = ok ? __ldg(g + o) : 1.0f;
                pk[r] = ok ? __ldg(k + o) : 0.0f;
                pq[r] = ok ? __ldg(q + o) : 0.0f;
            }
        }
        if (vload) {
#pragma unroll
            for (int e = 0; e < VPT; ++e) {
                const int idx = vt * VPT + e, r = idx / VS, jj = idx % VS;
                pv[e] = r < n ? __ldg(&reinterpret_cast<const unsigned short*>(v)[((size_t)(r0 + r) * heads + head) * D + j0 + jj]) : (unsigned short)0;
            }
            if (vt < P2_C) pb = vt < n ? __ldg(&beta[(size_t)(r0 + vt) * heads + head]) : 0.0f;
        }
    };
    fetch(0, min(P2_C, rows));
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int r0 = ci * P2_C;
        const int n = min(P2_C, rows - r0);
        if (chan) {
            float P = 1.0f;
#pragma unroll
            for (int r = 0; r < P2_C; ++r) {
                P = P * pg[r];
                sm.xk[r][p2_kof(tid)] = pk[r] * P;
                sm.xq[r][p2_kof(tid)] = pq[r] * P;
                sm.ks[r][p2_kof(tid)] = __fdiv_rn(pk[r], P);
            }
            sm.pend[tid] = P;
        }
        if (vload) {
#pragma unroll
            for (int e = 0; e < VPT; ++e) {
                const int idx = vt * VPT + e;
                sm.vv[idx / VS][idx % VS] = __uint_as_float((unsigned)pv[e] << 16);
            }
            if (vt < P2_C) sm.beta[vt] = pb;
        }
        __syncthreads();
        for (int e = tid; e < 136; e += NT) {
            if (e < 120) {
                int r = 1;
                while (r * (r + 1) / 2 <= e) ++r;
                const int t = e - r * (r - 1) / 2;
                float a, b;
                p2_dot128x2(sm.xk[r], sm.xq[r], sm.ks[t], a, b);
                sm.akk[r][t] = a;
                sm.aqk[r][t] = b;
            } else {
                const int r = e - 120;
                sm.aqk[r][r] = p2_dot128(sm.xq[r], sm.ks[r]);
            }
        }
        __syncthreads();
        for (int e = tid; e < P2_C * D; e += NT) {
            const int r = e / D, ch = e % D;
            sm.ks[r][p2_kof(ch)] = sm.ks[r][p2_kof(ch)] * sm.pend[ch];
        }
        float x[P2_C], yq[P2_C];
#pragma unroll
        for (int r = 0; r < P2_C; r += 2) {
            float part[4][8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* a = u & 1 ? &sm.xq[r + (u >> 1)][p2_kof(8 * c)] : &sm.xk[r + (u >> 1)][p2_kof(8 * c)];
                const float4 a0 = p2_ld4(a), a1 = p2_ld4(a + 4);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = __fmaf_rn(av[e], s[m][e], acc);
                    part[u][m] = acc;
                }
            }
            x[r] = p2_reduce8(part[0], lane);
            yq[r] = p2_reduce8(part[1], lane);
            x[r + 1] = p2_reduce8(part[2], lane);
            yq[r + 1] = p2_reduce8(part[3], lane);
        }
        float d[P2_C];
#pragma unroll
        for (int r = 0; r < P2_C; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < r; ++t) acc = __fmaf_rn(sm.akk[r][t], d[t], acc);
            d[r] = (sm.vv[r][jown] - (x[r] + acc)) * sm.beta[r];
        }
        const bool writer = (lane & 1) == 0;
#pragma unroll
        for (int r = 0; r < P2_C; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t <= r; ++t) acc = __fmaf_rn(sm.aqk[r][t], d[t], acc);
            if (writer) {
                if (r < n) {
                    const float yr = yq[r] + acc;
                    y[((size_t)(r0 + r) * heads + head) * D + j0 + jown] = RZ ? __float2bfloat16_rz(yr) : __float2bfloat16_rn(yr);
                }
                sm.dl[r][jown] = d[r];
            }
        }
        if (ci + 1 < n_chunks) fetch(r0 + P2_C, min(P2_C, rows - r0 - P2_C));
        __syncthreads();
        {
            const float4 p0 = p2_ld4(&sm.pend[8 * c]), p1 = p2_ld4(&sm.pend[8 * c + 4]);
            const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[m][e] = s[m][e] * pv[e];
        }
#pragma unroll
        for (int t = 0; t < P2_C; ++t) {
            const float* kh = &sm.ks[t][p2_kof(8 * c)];
            const float4 h0 = p2_ld4(kh), h1 = p2_ld4(kh + 4);
            const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            const float4 d0 = p2_ld4(&sm.dl[t][jl0]), d1 = p2_ld4(&sm.dl[t][jl0 + 4]);
            const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[m][e] = __fmaf_rn(dv[m], hv[e], s[m][e]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float* p = wr + (size_t)(j0 + jl0 + m) * D + 8 * c;
        *reinterpret_cast<float4*>(p) = make_float4(s[m][0], s[m][1], s[m][2], s[m][3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(s[m][4], s[m][5], s[m][6], s[m][7]);
    }

    // ---- epilogue: the last CTA of head `head` (gridDim.x = 2) runs the gated norm of that head over every row,
    // then the commit tail of the head's channels (conv shift off `raw` + parity flip).
    __syncthreads();
    __threadfence();
    __shared__ int s_last;
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + head, 1);
        if (prev == (int)gridDim.x - 1) {
            head_cnt[head] = 0;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    for (int rb = warp; rb * 4 < rows; rb += 4) {
        const int r0 = rb * 4;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = r0 + rr;
            if (row >= rows) break;
            const size_t off = ((size_t)row * heads + head) * D + lane * 4;
            float x[4];
            ling_load4_bf16(y + off, x);
            const float4 zv = __ldg(reinterpret_cast<const float4*>(z + off));
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
            ss = ling_warp_sum(ss);
            const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
            const float zz[4] = {zv.x, zv.y, zv.z, zv.w};
            __half2 h[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float o[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * i + e;
                    o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_ieee(zz[c]);
                }
                h[i] = __floats2half2_rn(o[0], o[1]);
            }
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&h[0]);
            u.y = *reinterpret_cast<const unsigned*>(&h[1]);
            *reinterpret_cast<uint2*>(out + off) = u;
            // Fused k.o input rotation: rotate the rounded fp16 gated row by ko_suh into ko_xh (the exact
            // gb_glm_p2_rotate math on the bytes `out` carries: fp16 values converted back to fp32, the suh
            // scale, the 128-point Walsh-Hadamard butterfly, HAD_SCALE, fp16 stores), so the P2 k.o GEMM
            // below skips its rotate launch.
            if (ko_suh && ko_xh) {
                float v[4];
                v[0] = __half2float(h[0].x);
                v[1] = __half2float(h[0].y);
                v[2] = __half2float(h[1].x);
                v[3] = __half2float(h[1].y);
                const int col = lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= __half2float(__ldg(ko_suh + head * 128 + col + j));
                gbx::fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
                __half2 q0 = __floats2half2_rn(v[0], v[1]), q1 = __floats2half2_rn(v[2], v[3]);
                uint2 qu;
                qu.x = *reinterpret_cast<const unsigned*>(&q0);
                qu.y = *reinterpret_cast<const unsigned*>(&q1);
                *reinterpret_cast<uint2*>(ko_xh + ((size_t)row * heads + head) * 128 + col) = qu;
            }
        }
    }

    const int conv_dim = 3 * heads * D;
    const int ch_base = head * (conv_dim / heads);
    __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int ch = ch_base + threadIdx.x + 128 * k;
        if (ch >= conv_dim) continue;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = rows + i;
            nw[i] = e < KEEP ? pool[(size_t)e * conv_dim + ch] : raw[(size_t)(e - KEEP) * conv_dim + ch];
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim + ch] = nw[i];
    }
    // the parity flip, once every head's last CTA is here (so every CTA of the grid has read `parity[slot]`)
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + heads, 1);
        if (prev == heads - 1) {
            head_cnt[heads] = 0;
            parity[slot] ^= 1;
        }
    }
}

// Bit-exact lower-register restructure of `ling_kda_prefill_chunk_norm_commit_kernel`: the x (k_r o P_r . S) dots are
// computed in their own pass before the delta loop and the yq (q_r o P_r . S) dots after it (inside the y pass), so
// the x[16] and yq[16] arrays never overlap in live range and the kernel spills 32 B instead of 64 B while computing
// every element with the same FMA chains and butterfly orders. `REXL3_LING_KDA_PREFILL_OPT=0` reverts to the source kernel.
// BF16_IO: when true the q, k, g_in buffers and the z buffer are read as the bf16-packed layout `prep_gate_fgg<true>`
// wrote (REXL3_LING_KDA_PREFILL_BF16, default ON) instead of f32 (half the DRAM reads); the FP32 chunk recurrence and
// every output write are unchanged, and the two paths match to cos >= 0.99999 on bf16-representable inputs (bit-equal).
template <int VS, bool RZ, bool BF16_IO>
__global__ void __launch_bounds__(VS * 2) ling_kda_prefill_chunk_norm_commit_opt_kernel(
        const float* __restrict__ q, const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
        const float* __restrict__ beta, float* S, int* __restrict__ parity, int slot,
        int rows, int heads, __nv_bfloat16* __restrict__ y,
        const float* __restrict__ z, const __nv_bfloat16* __restrict__ norm_w, float eps, __half* __restrict__ out,
        const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool, int* __restrict__ head_cnt,
        const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh) {
    constexpr int NT = VS * 2;
    __shared__ __align__(16) P2Smem<VS> sm;
    const int head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = lane & 15;
    const int jl0 = warp * 16 + (lane >> 4) * 8;
    const int jown = jl0 + p2_owned(lane);
    const int j0 = blockIdx.x * VS;
    const int cur = parity[slot] & 1;
    const size_t sh = (size_t)D * D;
    const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * sh;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * sh;
    float s[8][8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float* p = rd + (size_t)(j0 + jl0 + m) * D + 8 * c;
        const float4 a = p2_ld4(p), b = p2_ld4(p + 4);
        s[m][0] = a.x, s[m][1] = a.y, s[m][2] = a.z, s[m][3] = a.w;
        s[m][4] = b.x, s[m][5] = b.y, s[m][6] = b.z, s[m][7] = b.w;
    }
    const int n_chunks = (rows + P2_C - 1) / P2_C;
    constexpr int VPT = (P2_C * VS) / (NT >= 2 * D ? NT - D : NT);
    const bool chan = tid < D;
    const bool vload = NT >= 2 * D ? tid >= D : true;
    const int vt = NT >= 2 * D ? tid - D : tid;
    float pg[P2_C], pk[P2_C], pq[P2_C], pb = 0.0f;
    unsigned short pv[VPT];
    auto fetch = [&](int r0, int n) {
        if (chan) {
#pragma unroll
            for (int r = 0; r < P2_C; ++r) {
                const bool ok = r < n;
                const size_t o = ((size_t)(r0 + r) * heads + head) * D + tid;
                if constexpr (BF16_IO) {
                    pg[r] = ok ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(g) + o)) : 1.0f;
                    pk[r] = ok ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(k) + o)) : 0.0f;
                    pq[r] = ok ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(q) + o)) : 0.0f;
                } else {
                    pg[r] = ok ? __ldg(g + o) : 1.0f;
                    pk[r] = ok ? __ldg(k + o) : 0.0f;
                    pq[r] = ok ? __ldg(q + o) : 0.0f;
                }
            }
        }
        if (vload) {
#pragma unroll
            for (int e = 0; e < VPT; ++e) {
                const int idx = vt * VPT + e, r = idx / VS, jj = idx % VS;
                pv[e] = r < n ? __ldg(&reinterpret_cast<const unsigned short*>(v)[((size_t)(r0 + r) * heads + head) * D + j0 + jj]) : (unsigned short)0;
            }
            if (vt < P2_C) pb = vt < n ? __ldg(&beta[(size_t)(r0 + vt) * heads + head]) : 0.0f;
        }
    };
    fetch(0, min(P2_C, rows));
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int r0 = ci * P2_C;
        const int n = min(P2_C, rows - r0);
        if (chan) {
            float P = 1.0f;
#pragma unroll
            for (int r = 0; r < P2_C; ++r) {
                P = P * pg[r];
                sm.xk[r][p2_kof(tid)] = pk[r] * P;
                sm.xq[r][p2_kof(tid)] = pq[r] * P;
                sm.ks[r][p2_kof(tid)] = __fdiv_rn(pk[r], P);
            }
            sm.pend[tid] = P;
        }
        if (vload) {
#pragma unroll
            for (int e = 0; e < VPT; ++e) {
                const int idx = vt * VPT + e;
                sm.vv[idx / VS][idx % VS] = __uint_as_float((unsigned)pv[e] << 16);
            }
            if (vt < P2_C) sm.beta[vt] = pb;
        }
        __syncthreads();
        for (int e = tid; e < 136; e += NT) {
            if (e < 120) {
                int r = 1;
                while (r * (r + 1) / 2 <= e) ++r;
                const int t = e - r * (r - 1) / 2;
                float a, b;
                p2_dot128x2(sm.xk[r], sm.xq[r], sm.ks[t], a, b);
                sm.akk[r][t] = a;
                sm.aqk[r][t] = b;
            } else {
                const int r = e - 120;
                sm.aqk[r][r] = p2_dot128(sm.xq[r], sm.ks[r]);
            }
        }
        __syncthreads();
        for (int e = tid; e < P2_C * D; e += NT) {
            const int r = e / D, ch = e % D;
            sm.ks[r][p2_kof(ch)] = sm.ks[r][p2_kof(ch)] * sm.pend[ch];
        }
        float x[P2_C];
#pragma unroll
        for (int r = 0; r < P2_C; r += 2) {
            float part[2][8];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float* a = &sm.xk[r + u][p2_kof(8 * c)];
                const float4 a0 = p2_ld4(a), a1 = p2_ld4(a + 4);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = __fmaf_rn(av[e], s[m][e], acc);
                    part[u][m] = acc;
                }
            }
            x[r] = p2_reduce8(part[0], lane);
            x[r + 1] = p2_reduce8(part[1], lane);
        }
        float d[P2_C];
#pragma unroll
        for (int r = 0; r < P2_C; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < r; ++t) acc = __fmaf_rn(sm.akk[r][t], d[t], acc);
            d[r] = (sm.vv[r][jown] - (x[r] + acc)) * sm.beta[r];
        }
        float yq[P2_C];
#pragma unroll
        for (int r = 0; r < P2_C; r += 2) {
            float part[2][8];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float* a = &sm.xq[r + u][p2_kof(8 * c)];
                const float4 a0 = p2_ld4(a), a1 = p2_ld4(a + 4);
                const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = __fmaf_rn(av[e], s[m][e], acc);
                    part[u][m] = acc;
                }
            }
            yq[r] = p2_reduce8(part[0], lane);
            yq[r + 1] = p2_reduce8(part[1], lane);
        }
        const bool writer = (lane & 1) == 0;
#pragma unroll
        for (int r = 0; r < P2_C; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t <= r; ++t) acc = __fmaf_rn(sm.aqk[r][t], d[t], acc);
            if (writer) {
                if (r < n) {
                    const float yr = yq[r] + acc;
                    y[((size_t)(r0 + r) * heads + head) * D + j0 + jown] = RZ ? __float2bfloat16_rz(yr) : __float2bfloat16_rn(yr);
                }
                sm.dl[r][jown] = d[r];
            }
        }
        if (ci + 1 < n_chunks) fetch(r0 + P2_C, min(P2_C, rows - r0 - P2_C));
        __syncthreads();
        {
            const float4 p0 = p2_ld4(&sm.pend[8 * c]), p1 = p2_ld4(&sm.pend[8 * c + 4]);
            const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[m][e] = s[m][e] * pv[e];
        }
#pragma unroll
        for (int t = 0; t < P2_C; ++t) {
            const float* kh = &sm.ks[t][p2_kof(8 * c)];
            const float4 h0 = p2_ld4(kh), h1 = p2_ld4(kh + 4);
            const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            const float4 d0 = p2_ld4(&sm.dl[t][jl0]), d1 = p2_ld4(&sm.dl[t][jl0 + 4]);
            const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[m][e] = __fmaf_rn(dv[m], hv[e], s[m][e]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float* p = wr + (size_t)(j0 + jl0 + m) * D + 8 * c;
        *reinterpret_cast<float4*>(p) = make_float4(s[m][0], s[m][1], s[m][2], s[m][3]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(s[m][4], s[m][5], s[m][6], s[m][7]);
    }

    // ---- epilogue: the last CTA of head `head` (gridDim.x = 2) runs the gated norm of that head over every row,
    // then the commit tail of the head's channels (conv shift off `raw` + parity flip).
    __syncthreads();
    __threadfence();
    __shared__ int s_last;
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + head, 1);
        if (prev == (int)gridDim.x - 1) {
            head_cnt[head] = 0;
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    for (int rb = warp; rb * 4 < rows; rb += 4) {
        const int r0 = rb * 4;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = r0 + rr;
            if (row >= rows) break;
            const size_t off = ((size_t)row * heads + head) * D + lane * 4;
            float x[4];
            ling_load4_bf16(y + off, x);
            float zz[4];
            if constexpr (BF16_IO) {
                ling_load4_bf16(reinterpret_cast<const __nv_bfloat16*>(z) + off, zz);
            } else {
                const float4 zv = __ldg(reinterpret_cast<const float4*>(z + off));
                zz[0] = zv.x; zz[1] = zv.y; zz[2] = zv.z; zz[3] = zv.w;
            }
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
            ss = ling_warp_sum(ss);
            const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
            __half2 h[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float o[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * i + e;
                    o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_ieee(zz[c]);
                }
                h[i] = __floats2half2_rn(o[0], o[1]);
            }
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&h[0]);
            u.y = *reinterpret_cast<const unsigned*>(&h[1]);
            *reinterpret_cast<uint2*>(out + off) = u;
            // Fused k.o input rotation: rotate the rounded fp16 gated row by ko_suh into ko_xh (the exact
            // gb_glm_p2_rotate math on the bytes `out` carries: fp16 values converted back to fp32, the suh
            // scale, the 128-point Walsh-Hadamard butterfly, HAD_SCALE, fp16 stores), so the P2 k.o GEMM
            // below skips its rotate launch.
            if (ko_suh && ko_xh) {
                float v[4];
                v[0] = __half2float(h[0].x);
                v[1] = __half2float(h[0].y);
                v[2] = __half2float(h[1].x);
                v[3] = __half2float(h[1].y);
                const int col = lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= __half2float(__ldg(ko_suh + head * 128 + col + j));
                gbx::fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= gbx::HAD_SCALE;
                __half2 q0 = __floats2half2_rn(v[0], v[1]), q1 = __floats2half2_rn(v[2], v[3]);
                uint2 qu;
                qu.x = *reinterpret_cast<const unsigned*>(&q0);
                qu.y = *reinterpret_cast<const unsigned*>(&q1);
                *reinterpret_cast<uint2*>(ko_xh + ((size_t)row * heads + head) * 128 + col) = qu;
            }
        }
    }

    const int conv_dim = 3 * heads * D;
    const int ch_base = head * (conv_dim / heads);
    __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int ch = ch_base + threadIdx.x + 128 * k;
        if (ch >= conv_dim) continue;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = rows + i;
            nw[i] = e < KEEP ? pool[(size_t)e * conv_dim + ch] : raw[(size_t)(e - KEEP) * conv_dim + ch];
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim + ch] = nw[i];
    }
    // the parity flip, once every head's last CTA is here (so every CTA of the grid has read `parity[slot]`)
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + heads, 1);
        if (prev == heads - 1) {
            head_cnt[heads] = 0;
            parity[slot] ^= 1;
        }
    }
}


// ---------------------------------------------------------------------------
// BF16-IO + tensor-core prefill chunk + gated norm + commit tail, one CTA per head
// (`ling_kda_prefill_chunk_norm_commit_mma_kernel`). Reads the bf16-packed q, k, g, z that the paired
// `prep_gate_fgg` wrote (REXL3_LING_KDA_PREFILL_BF16, default ON). grid (1, heads), 256 threads (8 warps),
// VS = 128 value rows per CTA: every head runs the 16-row chunked recurrence in one CTA, so q/k/g are read from
// DRAM once (no cross-CTA redundancy), akk/aqk are computed once, all 128 value columns of the triangular solve
// run in parallel (threads 0..127), and the gated RMSNorm + k.o rotation epilogue is fused inside the chunk loop on
// the shared-memory bf16 `y` slice (`y` never round-trips through global memory; the workspace `y` argument stays
// in the signature but is not written). The FP32 recurrent state lives in registers in MMA accumulator layout (64
// floats a lane: 8 value tiles x 2 key tiles), and the bf16 state copy for the X/Y tensor-core passes is staged one
// 64-value half at a time (Ss[64][136] bf16, 17 KiB) so shared memory stays under 48 KiB (47.3 KiB, 2 CTAs/SM).
// P2_C stays 16: P = prod g_r >= e^-80 is normal FP32; a 32-row chunk would underflow P to 0 and divide by it.
// ---------------------------------------------------------------------------
constexpr int P2_MVS = 128;    // value rows a CTA (whole head in one CTA)
constexpr int P2_MROW = 136;   // padded key row halves (stride 68 words: 4g+t lane bank pattern conflict-free)
constexpr int P2_MT = 16;      // dl row stride in bf16 (16 t columns, 32 B -> 32-bit aligned, conflict-free)
constexpr int P2_NT = 2;       // 8-key MMA tiles per warp (128 keys / 8 warps / 8)
constexpr int P2_M = 8;        // 16-value MMA tiles in the state (128 values / 16)

struct P2MmaSmemFull {
    // xk/xq (bf16 A operands of the X/Y and akk/aqk passes) are dead once the two X/Y passes finish; the solve then
    // writes the epilogue's bf16 y slice and the bf16 delta matrix into the same storage (8.0 KiB <= 8.5 KiB).
    union {
        struct {
            __nv_bfloat16 xk[P2_C][P2_MROW];
            __nv_bfloat16 xq[P2_C][P2_MROW];
        } x;
        struct {
            __nv_bfloat16 ysm[P2_C][D];
            __nv_bfloat16 dl[D][P2_MT];
        } e;
    } u;
    __nv_bfloat16 ks[P2_C][P2_MROW];
    // packed lower triangles: akk[r][t] (t<r) at r*(r-1)/2+t (120 floats), then aqk[r][t] (t<=r) at
    // 120 + r*(r+1)/2 + t (136 floats) -> 256 floats total instead of two 16x16 matrices.
    float ac[256];
    // Ss: bf16 state copy for one 64-value half of the X/Y tensor-core pass; dead after the X/Y passes, then the
    // solve uses the same storage for its fp32 delta matrix [16 chunk rows][128 values].
    union {
        __nv_bfloat16 Ss[64][P2_MROW];
        float del[P2_C][D];
    } sc;
    float xr[P2_C][D];    // S0 (k_r o P_r)
    float yq[P2_C][D];    // S0 (q_r o P_r)
    float beta[P2_C];
    float pend[D];        // P_15
};
static_assert(P2_MVS == D, "one CTA owns the whole head's value rows");
static_assert(sizeof(P2MmaSmemFull) <= 48 * 1024, "shared memory must stay under the 48 KiB static limit");
static_assert(sizeof(P2MmaSmemFull) == 48448, "expected 47.3125 KiB shared memory layout");

__device__ __forceinline__ uint32_t p2_load32(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
__device__ __forceinline__ uint32_t p2_pack_bf16(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t p2_pack_f2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// d[16x8 f32] += a[16x16 bf16 row] * b[16x8 bf16 col]
__device__ __forceinline__ void p2_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 bf16 from shared memory (not __ldg: the pointer is a shared address).
__device__ __forceinline__ void p2_load4_bf16_smem(const __nv_bfloat16* p, float (&x)[4]) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(p);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(p + 2);
    x[0] = __low2float(a); x[1] = __high2float(a);
    x[2] = __low2float(b); x[3] = __high2float(b);
}

template <bool RZ>
__global__ void __launch_bounds__(256) ling_kda_prefill_chunk_norm_commit_mma_kernel(
        const float* __restrict__ q, const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v, const float* __restrict__ g_in,
        const float* __restrict__ beta, float* S, int* __restrict__ parity, int slot,
        int rows, int heads, __nv_bfloat16* __restrict__ y,
        const float* __restrict__ z, const __nv_bfloat16* __restrict__ norm_w, float eps,
        __half* __restrict__ out, const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool,
        int* __restrict__ head_cnt, const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh) {
    __shared__ __align__(16) P2MmaSmemFull sm;
    const int head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int cur = parity[slot] & 1;
    const size_t sh = (size_t)D * D;
    const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * sh;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * sh;
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(q);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(k);
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(g_in);
    (void)y;  // scratch in the workspace; the fused epilogue stages y in shared memory and never writes global y

    // FP32 recurrent state in MMA accumulator layout: warp owns key slice warp*16..+15 (2 n tiles of 8 keys),
    // lane g owns value rows m*16+g and m*16+g+8 for all 8 value tiles, lane t owns the key pair 2t,2t+1.
    float st[P2_M][P2_NT][4];
#pragma unroll
    for (int m = 0; m < P2_M; ++m) {
        const int vr0 = m * 16 + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nt = 0; nt < P2_NT; ++nt) {
            const int key = warp * 16 + nt * 8 + 2 * t;
            const float* p0 = rd + (size_t)vr0 * D + key;
            const float* p1 = rd + (size_t)vr1 * D + key;
            st[m][nt][0] = p0[0]; st[m][nt][1] = p0[1];
            st[m][nt][2] = p1[0]; st[m][nt][3] = p1[1];
        }
    }

    // Stage the bf16 state copy for 64-value half `h` (values h*64..h*64+63 -> Ss local rows 0..63).
    auto stage_s = [&](int h) {
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
#pragma unroll
            for (int nt = 0; nt < P2_NT; ++nt) {
                const int ms = h * 4 + mm;
                const int key = warp * 16 + nt * 8 + 2 * t;
                const int r0s = mm * 16 + g, r1s = r0s + 8;
                *reinterpret_cast<uint32_t*>(&sm.sc.Ss[r0s][key]) = p2_pack_f2(st[ms][nt][0], st[ms][nt][1]);
                *reinterpret_cast<uint32_t*>(&sm.sc.Ss[r1s][key]) = p2_pack_f2(st[ms][nt][2], st[ms][nt][3]);
            }
        }
    };

    // X/Y tensor-core pass over the 64 values of half `h`: warp w owns values h*64 + w*8 .. +7.
    auto xy_pass = [&](int h) {
        const int vbase = h * 64 + warp * 8;
        const __nv_bfloat16* SB = &sm.sc.Ss[warp * 8 + g][0];
        float accx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float accy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            const uint32_t b0 = p2_load32(SB + kk + 2 * t);
            const uint32_t b1 = p2_load32(SB + kk + 2 * t + 8);
            uint32_t afk[4], afq[4];
            afk[0] = p2_load32(&sm.u.x.xk[0][0] + g * P2_MROW + kk + 2 * t);
            afk[1] = p2_load32(&sm.u.x.xk[0][0] + (g + 8) * P2_MROW + kk + 2 * t);
            afk[2] = p2_load32(&sm.u.x.xk[0][0] + g * P2_MROW + kk + 2 * t + 8);
            afk[3] = p2_load32(&sm.u.x.xk[0][0] + (g + 8) * P2_MROW + kk + 2 * t + 8);
            afq[0] = p2_load32(&sm.u.x.xq[0][0] + g * P2_MROW + kk + 2 * t);
            afq[1] = p2_load32(&sm.u.x.xq[0][0] + (g + 8) * P2_MROW + kk + 2 * t);
            afq[2] = p2_load32(&sm.u.x.xq[0][0] + g * P2_MROW + kk + 2 * t + 8);
            afq[3] = p2_load32(&sm.u.x.xq[0][0] + (g + 8) * P2_MROW + kk + 2 * t + 8);
            p2_mma_bf16(accx, afk, b0, b1);
            p2_mma_bf16(accy, afq, b0, b1);
        }
        const int vc = vbase + 2 * t;
        sm.xr[g][vc] = accx[0]; sm.xr[g][vc + 1] = accx[1];
        sm.xr[g + 8][vc] = accx[2]; sm.xr[g + 8][vc + 1] = accx[3];
        sm.yq[g][vc] = accy[0]; sm.yq[g][vc + 1] = accy[1];
        sm.yq[g + 8][vc] = accy[2]; sm.yq[g + 8][vc + 1] = accy[3];
    };

    // akk/aqk tiles on warps 0..3: C row = chunk row, C col = ks row t; only the triangles the solve reads are
    // written into the packed `ac` array.
    auto akk_aqk_pass = [&]() {
        const int mQ = warp >> 1;          // 0: xk -> akk, 1: xq -> aqk
        const int tOff = (warp & 1) * 8;   // t rows of the B operand
        const __nv_bfloat16* A = mQ ? &sm.u.x.xq[0][0] : &sm.u.x.xk[0][0];
        const __nv_bfloat16* B = &sm.ks[tOff + g][0];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            uint32_t af[4];
            af[0] = p2_load32(A + g * P2_MROW + kk + 2 * t);
            af[1] = p2_load32(A + (g + 8) * P2_MROW + kk + 2 * t);
            af[2] = p2_load32(A + g * P2_MROW + kk + 2 * t + 8);
            af[3] = p2_load32(A + (g + 8) * P2_MROW + kk + 2 * t + 8);
            const uint32_t b0 = p2_load32(B + kk + 2 * t);
            const uint32_t b1 = p2_load32(B + kk + 2 * t + 8);
            p2_mma_bf16(acc, af, b0, b1);
        }
        const int col0 = tOff + 2 * t, col1 = col0 + 1;
        const int row0 = g, row1 = g + 8;
        if (mQ == 0) {
            if (col0 < row0) sm.ac[row0 * (row0 - 1) / 2 + col0] = acc[0];
            if (col1 < row0) sm.ac[row0 * (row0 - 1) / 2 + col1] = acc[1];
            if (col0 < row1) sm.ac[row1 * (row1 - 1) / 2 + col0] = acc[2];
            if (col1 < row1) sm.ac[row1 * (row1 - 1) / 2 + col1] = acc[3];
        } else {
            if (col0 <= row0) sm.ac[120 + row0 * (row0 + 1) / 2 + col0] = acc[0];
            if (col1 <= row0) sm.ac[120 + row0 * (row0 + 1) / 2 + col1] = acc[1];
            if (col0 <= row1) sm.ac[120 + row1 * (row1 + 1) / 2 + col0] = acc[2];
            if (col1 <= row1) sm.ac[120 + row1 * (row1 + 1) / 2 + col1] = acc[3];
        }
    };

    // Triangular solve for all 128 value columns in parallel (threads 0..127, column j = tid). Reads the fp32
    // delta matrix from the shared overlay `sm.sc.del`, writes the bf16 delta matrix `dl` and the bf16 y slice `ysm`.
    auto solve_chunk = [&](int r0, int n) {
        const int j = tid;
        float* del = &sm.sc.del[0][0];
        __nv_bfloat16* ysm = &sm.u.e.ysm[0][0];
        __nv_bfloat16* dl = &sm.u.e.dl[0][0];
#pragma unroll
        for (int r = 0; r < P2_C; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int tt = 0; tt < r; ++tt)
                acc = __fmaf_rn(sm.ac[r * (r - 1) / 2 + tt], del[tt * D + j], acc);
            float vv = 0.0f;
            if (r < n) {
                const size_t vo = ((size_t)(r0 + r) * heads + head) * D + j;
                const unsigned short vbits = __ldg(reinterpret_cast<const unsigned short*>(v) + vo);
                vv = __uint_as_float((uint32_t)vbits << 16);
            }
            const float d = (vv - (sm.xr[r][j] + acc)) * sm.beta[r];
            del[r * D + j] = d;
            dl[j * P2_MT + r] = __float2bfloat16_rn(d);
            float racc = 0.0f;
#pragma unroll
            for (int tt = 0; tt <= r; ++tt)
                racc = __fmaf_rn(sm.ac[120 + r * (r + 1) / 2 + tt], del[tt * D + j], racc);
            if (r < n) {
                const float yr = sm.yq[r][j] + racc;
                ysm[r * D + j] = RZ ? __float2bfloat16_rz(yr) : __float2bfloat16_rn(yr);
            }
        }
    };

    // k^_t = (k_t / P_t) * P_15 in place, run on threads 128..255 while threads 0..127 solve.
    auto scale_ks = [&](int ch) {
#pragma unroll
        for (int r = 0; r < P2_C; ++r)
            sm.ks[r][ch] = __float2bfloat16_rn(__bfloat162float(sm.ks[r][ch]) * sm.pend[ch]);
    };

    // S = S * P_15 + sum_t delta_t k^_t (16 m16n8k16 per warp: 8 value tiles x 2 key tiles).
    auto state_update = [&]() {
#pragma unroll
        for (int m = 0; m < P2_M; ++m) {
#pragma unroll
            for (int nt = 0; nt < P2_NT; ++nt) {
                const int kc = warp * 16 + nt * 8 + 2 * t;
                const float p0 = sm.pend[kc], p1 = sm.pend[kc + 1];
                st[m][nt][0] *= p0; st[m][nt][1] *= p1;
                st[m][nt][2] *= p0; st[m][nt][3] *= p1;
            }
        }
        const __nv_bfloat16* dl = &sm.u.e.dl[0][0];
#pragma unroll
        for (int m = 0; m < P2_M; ++m) {
            const int vb = m * 16 + g;
            uint32_t adl[4];
            adl[0] = p2_load32(dl + vb * P2_MT + 2 * t);
            adl[1] = p2_load32(dl + (vb + 8) * P2_MT + 2 * t);
            adl[2] = p2_load32(dl + vb * P2_MT + 2 * t + 8);
            adl[3] = p2_load32(dl + (vb + 8) * P2_MT + 2 * t + 8);
#pragma unroll
            for (int nt = 0; nt < P2_NT; ++nt) {
                const int kc = warp * 16 + nt * 8 + g;
                const uint32_t b0 = p2_pack_bf16(__bfloat16_as_ushort(sm.ks[2 * t][kc]),
                                                 __bfloat16_as_ushort(sm.ks[2 * t + 1][kc]));
                const uint32_t b1 = p2_pack_bf16(__bfloat16_as_ushort(sm.ks[2 * t + 8][kc]),
                                                 __bfloat16_as_ushort(sm.ks[2 * t + 9][kc]));
                p2_mma_bf16(st[m][nt], adl, b0, b1);
            }
        }
    };

    // Fused gated RMSNorm + k.o rotation for the 16 rows of this chunk: 8 warps, 2 rows a warp, reading the bf16
    // y slice from shared (`ysm`) and z from the bf16-packed global buffer; writes `out` and `ko_xh`.
    auto epilogue_chunk = [&](int r0, int n) {
        const __nv_bfloat16* ysm = &sm.u.e.ysm[0][0];
        float wt[4];
        ling_load4_bf16(norm_w + lane * 4, wt);
        float ssuh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ko_suh) {
            const uint2 us = __ldg(reinterpret_cast<const uint2*>(ko_suh + (size_t)head * D + lane * 4));
            const half2* hs = reinterpret_cast<const half2*>(&us);
            const float2 sa = __half22float2(hs[0]);
            const float2 sb = __half22float2(hs[1]);
            ssuh[0] = sa.x; ssuh[1] = sa.y; ssuh[2] = sb.x; ssuh[3] = sb.y;
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp + rr * 8;
            if (r >= n) continue;
            const int row = r0 + r;
            const size_t off = ((size_t)row * heads + head) * D + lane * 4;
            float x[4];
            p2_load4_bf16_smem(ysm + r * D + lane * 4, x);
            float zf[4];
            ling_load4_bf16(reinterpret_cast<const __nv_bfloat16*>(z) + off, zf);
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
            ss = ling_warp_sum(ss);
            const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
            __half2 h[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float o[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * i + e;
                    o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_ieee(zf[c]);
                }
                h[i] = __floats2half2_rn(o[0], o[1]);
            }
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&h[0]);
            u.y = *reinterpret_cast<const unsigned*>(&h[1]);
            *reinterpret_cast<uint2*>(out + off) = u;
            // Fused k.o input rotation: rotate the rounded fp16 gated row by ko_suh into ko_xh (the exact
            // gb_glm_p2_rotate math on the bytes `out` carries: fp16 values converted back to fp32, the suh
            // scale, the 128-point Walsh-Hadamard butterfly, HAD_SCALE, fp16 stores), so the P2 k.o GEMM
            // below skips its rotate launch.
            if (ko_suh && ko_xh) {
                float vv4[4];
                vv4[0] = __half2float(h[0].x);
                vv4[1] = __half2float(h[0].y);
                vv4[2] = __half2float(h[1].x);
                vv4[3] = __half2float(h[1].y);
                const int col = lane * 4;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) vv4[jj] *= ssuh[jj];
                gbx::fwht128(vv4, lane);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) vv4[jj] *= gbx::HAD_SCALE;
                __half2 q0 = __floats2half2_rn(vv4[0], vv4[1]), q1 = __floats2half2_rn(vv4[2], vv4[3]);
                uint2 qu;
                qu.x = *reinterpret_cast<const unsigned*>(&q0);
                qu.y = *reinterpret_cast<const unsigned*>(&q1);
                *reinterpret_cast<uint2*>(ko_xh + ((size_t)row * heads + head) * 128 + col) = qu;
            }
        }
    };

    const int n_chunks = (rows + P2_C - 1) / P2_C;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int r0 = ci * P2_C;
        const int n = min(P2_C, rows - r0);
        // Stage the chunk's bf16 q/k/g into the scaled vectors and the state half 0 (bf16 Ss).
        stage_s(0);
        if (tid < D) {
            float P = 1.0f;
#pragma unroll
            for (int r = 0; r < P2_C; ++r) {
                const bool ok = r < n;
                const size_t o = ((size_t)(r0 + r) * heads + head) * D + tid;
                const float gv = ok ? __bfloat162float(__ldg(gb + o)) : 1.0f;
                const float kv = ok ? __bfloat162float(__ldg(kb + o)) : 0.0f;
                const float qv = ok ? __bfloat162float(__ldg(qb + o)) : 0.0f;
                P = P * gv;
                sm.u.x.xk[r][tid] = __float2bfloat16_rn(kv * P);
                sm.u.x.xq[r][tid] = __float2bfloat16_rn(qv * P);
                sm.ks[r][tid] = __float2bfloat16_rn(__fdiv_rn(kv, P));
            }
            sm.pend[tid] = P;
        }
        if (tid < P2_C)
            sm.beta[tid] = tid < n ? __ldg(&beta[(size_t)(r0 + tid) * heads + head]) : 0.0f;
        __syncthreads();
        if (warp < 4) akk_aqk_pass();
        xy_pass(0);
        __syncthreads();
        stage_s(1);
        __syncthreads();
        xy_pass(1);
        __syncthreads();
        if (tid < D) solve_chunk(r0, n);
        else scale_ks(tid - D);
        __syncthreads();
        state_update();
        epilogue_chunk(r0, n);
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < P2_M; ++m) {
        const int vr0 = m * 16 + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nt = 0; nt < P2_NT; ++nt) {
            const int key = warp * 16 + nt * 8 + 2 * t;
            float* p0 = wr + (size_t)vr0 * D + key;
            float* p1 = wr + (size_t)vr1 * D + key;
            p0[0] = st[m][nt][0]; p0[1] = st[m][nt][1];
            p1[0] = st[m][nt][2]; p1[1] = st[m][nt][3];
        }
    }

    // ---- commit tail: the conv shift of this head's channels off `raw`, then the grid-wide parity flip (one CTA
    // per head: the self-resetting counter at head_cnt[heads] flips the parity only after every head CTA arrived, so
    // every CTA of the grid has read `parity[slot]`).
    const int conv_dim = 3 * heads * D;
    const int ch_base = head * (conv_dim / heads);
    __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int off_ch = threadIdx.x + 256 * k;
        if (off_ch >= 3 * D) continue;
        const int ch = ch_base + off_ch;
        if (ch >= conv_dim) continue;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = rows + i;
            nw[i] = e < KEEP ? pool[(size_t)e * conv_dim + ch] : raw[(size_t)(e - KEEP) * conv_dim + ch];
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim + ch] = nw[i];
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + heads, 1);
        if (prev == heads - 1) {
            head_cnt[heads] = 0;
            parity[slot] ^= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// C = 32 two-stage WY/UT BF16-MMA KDA prefill (`REXL3_LING_KDA_PREFILL_WY`, default ON).
//
// Stage 1 (grid = (heads, n_chunks), 256 threads, 32,384 B static smem + 1 KiB reserved = 33,408 B,
// `__launch_bounds__(256, 3)` -> 3 CTAs/SM with the `MaxShared` 100 KiB carveout opt-in; the default 48 KiB carveout
// only fits 1 CTA/SM)
// runs the chunk-parallel intra-chunk math with ZERO overflow for any g in [0, 1]: every decay factor is the cumulative
// product of the row gates g_i (all <= 1), and no division or log/exp appears anywhere; a steep g = 1e-4 for 32
// straight rows underflows a product to 0 but never overflows or divides by zero. Stage 1 computes
//   akk[r][t] = sum_d k_r k_t prod_{i=t+1..r} g_i  (t < r),   aqk[r][t] = sum_d q_r k_t prod_{i=t+1..r} g_i  (t <= r)
// via exact row-anchored factor splits: a block [a, a+2h) splits rows [a+h, a+2h) x cols [a, a+h) with anchor a+h-1,
// scaling the upper rows by prod_{i=a+h..r} g_i and the lower cols by prod_{i=t+1..a+h-1} g_i (both in (0, 1]) and
// contracting with bf16 mma.sync.m16n8k16 (K = 128): L1 (16x16, anchor 15) -> akk then aqk, L2 (two 8x8, anchors 7/23),
// L3 (four 4x4), L4 (eight 2x2), L5 (sixteen 1x1), with the aqk diagonal q_r . k_r by warp-cooperative dots.
// It forms X = k * prod_{i<=r} g_i, Yq = q * prod_{i<=r} g_i, Kt[t] = k_t * prod_{i=t+1..31} g_i, P_end = prod g_i,
// solves the lower-triangular system ONCE for Mb = (I + diag(beta) akk)^-1 diag(beta) in FP32 (warp 0, in place over
// the akk array), and runs the four [32 x 128] products as bf16 mma.sync.m16n8k16 (half-tiled 64 columns a pass, with
// the transposed B operand staged in sm.a.bt):
//   U = Mb V,   O_intra = aqk U,   W_k = Mb X,   Q_eff = Yq - aqk W_k
// and writes the five bf16 planes the scan consumes:
//   U      (chunk 0 RHS)        O_intra = aqk U          W_k (state read-out)      Q_eff = Yq - aqk W_k
//   K_tail (state write)        P_end   (per-key chunk decay, FP32)
// Scratch homes (no allocation, no ABI change): under BF16-IO the bf16-packed q, k, g and z each occupy the first half
// of their f32-sized buffers, so their second halves are free (2 M bytes each) and `y` (never written by this path) is
// free too; `v` is dead after Stage 1 and is overwritten in place by K_tail (chunk rows are disjoint across CTAs, and
// each CTA reads its chunk's v before the sync that precedes the K_tail stores).
//   W_k -> q + M,  U -> k + M,  Q_eff -> g + M,  O_intra -> z + M,  K_tail -> v,  P_end -> (float*)y [n_chunks][heads][D]
//
// Stage 2 (grid = (heads), 256 threads, 44,544 B dynamic smem, `__launch_bounds__(256, 2)` -> 128 regs, 0 stack,
// 2 CTAs/SM -> 96 slots on 48 SMs so all 64 head CTAs run in ONE wave) is the sequential state scan over chunks: per chunk
//   d = U - W_k S^T,   y = O_intra + Q_eff S^T,   S = S * diag(P_end) + d^T K_tail
// all as bf16 `mma.sync.m16n8k16` with FP32 accumulators, then the fused gated RMSNorm + k.o rotation epilogue on the
// shared-memory y slice, exactly the epilogue of `opt_kernel` (same rounding, same fwht128 rotation), the conv shift and
// the grid-wide parity flip (function-local static for the dynamic-smem opt-in so a CUDA graph capture never calls
// `cudaFuncSetAttribute`).
// ---------------------------------------------------------------------------
constexpr int WY_C = 32;     // chunk rows
constexpr int WY_LD = 136;   // bf16 row stride over the 128 channel dim: 4 mod 32 words -> conflict-free mma loads
constexpr int WY_TD = 40;    // bf16 row stride over the 32 chunk-row dim (transposed DT / KT): 20 mod 32 words

constexpr int WY_HALF = 64;   // value/key columns per half-tiled GEMM pass (bt holds 64 transposed cols)

struct WyS1Smem {
    // Wave 25: 32,384 B (was 43,136 B) -> 3 CTAs/SM on GB10's 100 KiB MaxShared carveout (3 x (32,384 + 1,024 reserved)
    // = 100,224 B <= 102,400 B; the kernel uses <= 80 registers, so shared memory alone was capping it at 2 CTAs/SM).
    // Two changes get there without adding a DRAM byte:
    //  - the `q` tile (8,704 B) is not kept for the whole kernel: it is staged coalesced into the `u` arena (which the
    //    L-stage scaling A/B tiles only use later), read once into per-thread registers (thread d < 128 holds its
    //    32-row bf16 column of q as 16 packed uint32) and the small `aqk[r][r]` diagonal reads it there too.
    //    `wy_scale_qu` and the chain-2 Yq fill consume the register column through compile-time-row accessors
    //    (`wy_qr<R>`); Yq = q * prefix(g) is materialised per 64-column half into the dead `a.bt` tile after the aqk
    //    GEMM instead of overwriting a full-width q tile.
    //  - `aqk` is stored as bf16 (its only consumer is the bf16 mma A operand `u.m.aqb = __float2bfloat16_rn(aqk)`), so
    //    it is rounded once at write time — identical bits, 2,048 B instead of 4,096 B.
    // `bt` is dead before chain 1 and `akk`/`aqk` are dead after the Mb pack, so it aliases the triangle buffers
    // (`__syncthreads()` separates the last tri read from the first bt write); the per-half Yq tile aliases bt after
    // the aqk GEMM's read of it.
    union {
        struct {
            float akk[WY_C][WY_C];        // strict-lower akk -> overwritten in place by Mb = (I + diag(beta) akk)^-1 diag(beta)
            __nv_bfloat16 aqk[WY_C][WY_C]; // lower triangle incl. diagonal, bf16
        } tri;
        __nv_bfloat16 bt[WY_HALF][WY_TD];  // transposed B operand (V^T / U^T / X^T / W_k^T), 64 cols a half
        __nv_bfloat16 yq[WY_C][72];        // chain-2 Yq for the current 64-column half (stride 72 = conflict-free)
    } a;
    __nv_bfloat16 g[WY_C][WY_LD];    // per-row gates (1 past `n`)
    __nv_bfloat16 k[WY_C][WY_LD];    // keys (0 past `n`)
    union {
        __nv_bfloat16 qt[WY_C][128];      // transient q staging (coalesced load -> registers), before A/B overwrite it
        struct {
            __nv_bfloat16 A[16][WY_LD];   // scaled upper-half rows [k; q] of the recursive akk/aqk factor split
            __nv_bfloat16 B[16][WY_LD];   // scaled lower-half key rows of the split
        } s;
        struct {
            __nv_bfloat16 mb[WY_C][WY_TD];    // bf16 A operand Mb [(I+diag(beta) akk)^-1 diag(beta)]
            __nv_bfloat16 aqb[WY_C][WY_TD];   // bf16 A operand aqk
        } m;
    } u;
    float beta[WY_C];
};
static_assert(sizeof(WyS1Smem) <= 32768, "stage 1 shared memory must fit 3 CTAs/SM inside GB10's 100 KiB MaxShared");
static_assert(sizeof(WyS1Smem) == 32384, "expected 31.625 KiB stage 1 shared memory layout");

// ---- register-resident q column (thread d owns channel d; 32 bf16 packed into 16 uint32) ----
template <int R>
__device__ __forceinline__ float wy_qr(const uint32_t (&qr)[16]) {
    const uint32_t w = qr[R >> 1];
    const uint16_t bits = (R & 1) ? (uint16_t)(w >> 16) : (uint16_t)(w & 0xffffu);
    return __bfloat162float(__ushort_as_bfloat16(bits));
}
// Read the 32-row bf16 q column at channel d from the transient shared staging tile into packed registers.
template <int I = 0>
__device__ __forceinline__ void wy_read_q(uint32_t (&qr)[16], const __nv_bfloat16 (*qt)[128], int d) {
    if constexpr (I < 16) {
        const uint16_t lo = __bfloat16_as_ushort(qt[2 * I][d]);
        const uint16_t hi = __bfloat16_as_ushort(qt[2 * I + 1][d]);
        qr[I] = (uint32_t)lo | ((uint32_t)hi << 16);
        wy_read_q<I + 1>(qr, qt, d);
    }
}

// Zero-overflow decay factors as cumulative products of row gates g in (0, 1]: every factor is a plain product, so no
// log/exp/division exists and nothing can overflow (steep g = 1e-4 only underflows the product to 0).
// Upper-half row scale for block [a, a+2h): dst[row_base + i] = src[a+h+i] * prod_{j=a+h..a+h+i} g[j] (channel d).
__device__ __forceinline__ void wy_scale_ku(__nv_bfloat16 (*dst)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                            const __nv_bfloat16 (*g)[WY_LD], int row_base, int a, int h, int d) {
    float p = 1.0f;
    for (int i = 0; i < h; ++i) {
        const int r = a + h + i;
        p *= __bfloat162float(g[r][d]);
        dst[row_base + i][d] = __float2bfloat16_rn(__bfloat162float(k[r][d]) * p);
    }
}
// q twin of wy_scale_ku: q comes from the thread's register column, so the compile-time (A, H, I) row selects a
// register word (no local memory); g stays in the shared tile and every arithmetic op is in the original order.
template <int A, int H, int I = 0>
__device__ __forceinline__ void wy_scale_qu(__nv_bfloat16 (*dst)[WY_LD], const uint32_t (&qr)[16],
                                            const __nv_bfloat16 (*g)[WY_LD], int row_base, int d, float p = 1.0f) {
    if constexpr (I < H) {
        constexpr int R = A + H + I;
        p *= __bfloat162float(g[R][d]);
        dst[row_base + I][d] = __float2bfloat16_rn(wy_qr<R>(qr) * p);
        wy_scale_qu<A, H, I + 1>(dst, qr, g, row_base, d, p);
    }
}
// Lower-half col scale: dst[row_base + i] = k[a+i] * prod_{j=a+i+1..a+h-1} g[j] (channel d).
__device__ __forceinline__ void wy_scale_kl(__nv_bfloat16 (*dst)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                            const __nv_bfloat16 (*g)[WY_LD], int row_base, int a, int h, int d) {
    float p = 1.0f;
    for (int i = h - 1; i >= 0; --i) {
        const int t = a + i;
        dst[row_base + i][d] = __float2bfloat16_rn(__bfloat162float(k[t][d]) * p);
        p *= __bfloat162float(g[t][d]);
    }
}
// Packed bf16x2 twins of the factor-split scalings (Wave 32, `ling_kda_wy1_opt`): one thread handles the channel pair
// (2i, 2i+1) with two independent float accumulators, so each shared access is one conflict-free 4 B word instead of
// two 2-byte bank-conflicting half-words. The per-column operations are the same sequence (`p *= g` then
// `bf16(k * p)` for ku; `bf16(k * p)` then `p *= g` for kl), so the stored bits are identical to the scalar helpers.
__device__ __forceinline__ void wy_unpack2(uint32_t u, float& lo, float& hi) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&u);
    lo = __low2float(v);
    hi = __high2float(v);
}
__device__ __forceinline__ uint32_t wy_pack2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Upper-half row scale, packed pair i -> channels 2i, 2i+1.
__device__ __forceinline__ void wy_scale_ku_pk(__nv_bfloat16 (*dst)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                               const __nv_bfloat16 (*g)[WY_LD], int row_base, int a, int h, int i) {
    const int d2 = 2 * i;
    float p0 = 1.0f, p1 = 1.0f;
    for (int j = 0; j < h; ++j) {
        const int r = a + h + j;
        float g0, g1, k0, k1;
        wy_unpack2(p2_load32(&g[r][d2]), g0, g1);
        wy_unpack2(p2_load32(&k[r][d2]), k0, k1);
        p0 *= g0;
        p1 *= g1;
        *reinterpret_cast<uint32_t*>(&dst[row_base + j][d2]) = wy_pack2(k0 * p0, k1 * p1);
    }
}
// Lower-half col scale, packed pair i -> channels 2i, 2i+1.
__device__ __forceinline__ void wy_scale_kl_pk(__nv_bfloat16 (*dst)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                               const __nv_bfloat16 (*g)[WY_LD], int row_base, int a, int h, int i) {
    const int d2 = 2 * i;
    float p0 = 1.0f, p1 = 1.0f;
    for (int j = h - 1; j >= 0; --j) {
        const int t = a + j;
        float k0, k1, g0, g1;
        wy_unpack2(p2_load32(&k[t][d2]), k0, k1);
        *reinterpret_cast<uint32_t*>(&dst[row_base + j][d2]) = wy_pack2(k0 * p0, k1 * p1);
        wy_unpack2(p2_load32(&g[t][d2]), g0, g1);
        p0 *= g0;
        p1 *= g1;
    }
}
// The factor-split levels' A-side scaling calls (anchors a = base + 8b / 4b / 2b), each writing the same rows of
// u.s.A as the original runtime loops and in the same arithmetic order; only the q side needs compile-time row
// indices (register column). The B-side calls keep the runtime loops below.
template <int BASE>
__device__ __forceinline__ void wy_scale_l3_a(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                              const __nv_bfloat16 (*g)[WY_LD], const uint32_t (&qr)[16], int tid) {
    wy_scale_ku(A, k, g, 0, BASE, 4, tid);
    wy_scale_qu<BASE, 4>(A, qr, g, 4, tid);
    wy_scale_ku(A, k, g, 8, BASE + 8, 4, tid);
    wy_scale_qu<BASE + 8, 4>(A, qr, g, 12, tid);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l4_a(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                              const __nv_bfloat16 (*g)[WY_LD], const uint32_t (&qr)[16], int tid) {
    wy_scale_ku(A, k, g, 0, BASE, 2, tid);
    wy_scale_qu<BASE, 2>(A, qr, g, 2, tid);
    wy_scale_ku(A, k, g, 4, BASE + 4, 2, tid);
    wy_scale_qu<BASE + 4, 2>(A, qr, g, 6, tid);
    wy_scale_ku(A, k, g, 8, BASE + 8, 2, tid);
    wy_scale_qu<BASE + 8, 2>(A, qr, g, 10, tid);
    wy_scale_ku(A, k, g, 12, BASE + 12, 2, tid);
    wy_scale_qu<BASE + 12, 2>(A, qr, g, 14, tid);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l5_a(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                              const __nv_bfloat16 (*g)[WY_LD], const uint32_t (&qr)[16], int tid) {
    wy_scale_ku(A, k, g, 0, BASE, 1, tid);
    wy_scale_qu<BASE, 1>(A, qr, g, 1, tid);
    wy_scale_ku(A, k, g, 2, BASE + 2, 1, tid);
    wy_scale_qu<BASE + 2, 1>(A, qr, g, 3, tid);
    wy_scale_ku(A, k, g, 4, BASE + 4, 1, tid);
    wy_scale_qu<BASE + 4, 1>(A, qr, g, 5, tid);
    wy_scale_ku(A, k, g, 6, BASE + 6, 1, tid);
    wy_scale_qu<BASE + 6, 1>(A, qr, g, 7, tid);
    wy_scale_ku(A, k, g, 8, BASE + 8, 1, tid);
    wy_scale_qu<BASE + 8, 1>(A, qr, g, 9, tid);
    wy_scale_ku(A, k, g, 10, BASE + 10, 1, tid);
    wy_scale_qu<BASE + 10, 1>(A, qr, g, 11, tid);
    wy_scale_ku(A, k, g, 12, BASE + 12, 1, tid);
    wy_scale_qu<BASE + 12, 1>(A, qr, g, 13, tid);
    wy_scale_ku(A, k, g, 14, BASE + 14, 1, tid);
    wy_scale_qu<BASE + 14, 1>(A, qr, g, 15, tid);
}
// Packed ku/kl + scalar q twins of the L3/L4/L5 A/B scalings (Wave 32): the opt path runs qu on threads 0..127,
// ku(packed) on 128..191 and kl(packed) on 192..255, so the three scalings of one factor-split round overlap instead
// of serially running ku + qu on the same 128 threads.
template <int BASE>
__device__ __forceinline__ void wy_scale_l3_ku_pk(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_ku_pk(A, k, g, 0, BASE, 4, t);
    wy_scale_ku_pk(A, k, g, 8, BASE + 8, 4, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l3_kl_pk(__nv_bfloat16 (*B)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_kl_pk(B, k, g, 0, BASE, 4, t);
    wy_scale_kl_pk(B, k, g, 4, BASE + 8, 4, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l3_qu(__nv_bfloat16 (*A)[WY_LD], const uint32_t (&qr)[16],
                                               const __nv_bfloat16 (*g)[WY_LD], int tid) {
    wy_scale_qu<BASE, 4>(A, qr, g, 4, tid);
    wy_scale_qu<BASE + 8, 4>(A, qr, g, 12, tid);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l4_ku_pk(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_ku_pk(A, k, g, 0, BASE, 2, t);
    wy_scale_ku_pk(A, k, g, 4, BASE + 4, 2, t);
    wy_scale_ku_pk(A, k, g, 8, BASE + 8, 2, t);
    wy_scale_ku_pk(A, k, g, 12, BASE + 12, 2, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l4_kl_pk(__nv_bfloat16 (*B)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_kl_pk(B, k, g, 0, BASE, 2, t);
    wy_scale_kl_pk(B, k, g, 2, BASE + 4, 2, t);
    wy_scale_kl_pk(B, k, g, 4, BASE + 8, 2, t);
    wy_scale_kl_pk(B, k, g, 6, BASE + 12, 2, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l4_qu(__nv_bfloat16 (*A)[WY_LD], const uint32_t (&qr)[16],
                                               const __nv_bfloat16 (*g)[WY_LD], int tid) {
    wy_scale_qu<BASE, 2>(A, qr, g, 2, tid);
    wy_scale_qu<BASE + 4, 2>(A, qr, g, 6, tid);
    wy_scale_qu<BASE + 8, 2>(A, qr, g, 10, tid);
    wy_scale_qu<BASE + 12, 2>(A, qr, g, 14, tid);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l5_ku_pk(__nv_bfloat16 (*A)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_ku_pk(A, k, g, 0, BASE, 1, t);
    wy_scale_ku_pk(A, k, g, 2, BASE + 2, 1, t);
    wy_scale_ku_pk(A, k, g, 4, BASE + 4, 1, t);
    wy_scale_ku_pk(A, k, g, 6, BASE + 6, 1, t);
    wy_scale_ku_pk(A, k, g, 8, BASE + 8, 1, t);
    wy_scale_ku_pk(A, k, g, 10, BASE + 10, 1, t);
    wy_scale_ku_pk(A, k, g, 12, BASE + 12, 1, t);
    wy_scale_ku_pk(A, k, g, 14, BASE + 14, 1, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l5_kl_pk(__nv_bfloat16 (*B)[WY_LD], const __nv_bfloat16 (*k)[WY_LD],
                                                  const __nv_bfloat16 (*g)[WY_LD], int t) {
    wy_scale_kl_pk(B, k, g, 0, BASE, 1, t);
    wy_scale_kl_pk(B, k, g, 1, BASE + 2, 1, t);
    wy_scale_kl_pk(B, k, g, 2, BASE + 4, 1, t);
    wy_scale_kl_pk(B, k, g, 3, BASE + 6, 1, t);
    wy_scale_kl_pk(B, k, g, 4, BASE + 8, 1, t);
    wy_scale_kl_pk(B, k, g, 5, BASE + 10, 1, t);
    wy_scale_kl_pk(B, k, g, 6, BASE + 12, 1, t);
    wy_scale_kl_pk(B, k, g, 7, BASE + 14, 1, t);
}
template <int BASE>
__device__ __forceinline__ void wy_scale_l5_qu(__nv_bfloat16 (*A)[WY_LD], const uint32_t (&qr)[16],
                                               const __nv_bfloat16 (*g)[WY_LD], int tid) {
    wy_scale_qu<BASE, 1>(A, qr, g, 1, tid);
    wy_scale_qu<BASE + 2, 1>(A, qr, g, 3, tid);
    wy_scale_qu<BASE + 4, 1>(A, qr, g, 5, tid);
    wy_scale_qu<BASE + 6, 1>(A, qr, g, 7, tid);
    wy_scale_qu<BASE + 8, 1>(A, qr, g, 9, tid);
    wy_scale_qu<BASE + 10, 1>(A, qr, g, 11, tid);
    wy_scale_qu<BASE + 12, 1>(A, qr, g, 13, tid);
    wy_scale_qu<BASE + 14, 1>(A, qr, g, 15, tid);
}
// Chain-2 X^T staging for one channel column d: X[r] = k_r * prod_{i<=r} g_i, rows 0..31 ascending.
template <int R>
__device__ __forceinline__ void wy_chain2_stage(__nv_bfloat16 (*bt)[WY_TD], const __nv_bfloat16 (*k)[WY_LD],
                                                const __nv_bfloat16 (*g)[WY_LD], int dl, int d, float p) {
    if constexpr (R < WY_C) {
        p *= __bfloat162float(g[R][d]);
        bt[dl][R] = __float2bfloat16_rn(__bfloat162float(k[R][d]) * p);
        wy_chain2_stage<R + 1>(bt, k, g, dl, d, p);
    }
}
// Chain-2 Yq for one 64-column half: Yq[r] = q_r * prod_{i<=r} g_i (same arithmetic order as X's staging), q from
// the thread's register column, written into the dead bt/yq tile.
template <int R>
__device__ __forceinline__ void wy_yq_fill(__nv_bfloat16 (*yq)[72], const uint32_t (&qr)[16],
                                           const __nv_bfloat16 (*g)[WY_LD], int dl, int d, float p) {
    if constexpr (R < WY_C) {
        p *= __bfloat162float(g[R][d]);
        yq[R][dl] = __float2bfloat16_rn(wy_qr<R>(qr) * p);
        wy_yq_fill<R + 1>(yq, qr, g, dl, d, p);
    }
}
// d[16x8] = A[m0..m0+15][0..127] @ B[n0..n0+7][0..127]^T (bf16 inputs, fp32 accumulate; K = 128 = 8 x 16)
__device__ __forceinline__ void wy_mma_tile_k128(float (&acc)[4], const __nv_bfloat16 (*A)[WY_LD],
                                                 const __nv_bfloat16 (*B)[WY_LD], int m0, int n0, int g, int tl) {
#pragma unroll
    for (int kk = 0; kk < D; kk += 16) {
        uint32_t a[4];
        a[0] = p2_load32(&A[m0 + g][kk + 2 * tl]);
        a[1] = p2_load32(&A[m0 + g + 8][kk + 2 * tl]);
        a[2] = p2_load32(&A[m0 + g][kk + 2 * tl + 8]);
        a[3] = p2_load32(&A[m0 + g + 8][kk + 2 * tl + 8]);
        const uint32_t b0 = p2_load32(&B[n0 + g][kk + 2 * tl]);
        const uint32_t b1 = p2_load32(&B[n0 + g][kk + 2 * tl + 8]);
        p2_mma_bf16(acc, a, b0, b1);
    }
}
// Half-tiled [32 x 64] GEMM: out[row][col] = A[32][32] @ bt[64][32]^T. Warp w owns the n8 column tile 8w..8w+7 and
// both m16 row tiles; acc[mi][0..3] = out[mi*16+g (+8)][8*warp + 2*tl (+1)].
__device__ __forceinline__ void wy_gemm_half(float (&acc)[2][4], const __nv_bfloat16 (*A)[WY_TD],
                                             const __nv_bfloat16 (*bt)[WY_TD], int warp, int g, int tl) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }
    const int n0 = warp * 8;
#pragma unroll
    for (int kk = 0; kk < WY_C; kk += 16) {
        const uint32_t b0 = p2_load32(&bt[n0 + g][kk + 2 * tl]);
        const uint32_t b1 = p2_load32(&bt[n0 + g][kk + 2 * tl + 8]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = mi * 16 + g;
            uint32_t a[4];
            a[0] = p2_load32(&A[r0][kk + 2 * tl]);
            a[1] = p2_load32(&A[r0 + 8][kk + 2 * tl]);
            a[2] = p2_load32(&A[r0][kk + 2 * tl + 8]);
            a[3] = p2_load32(&A[r0 + 8][kk + 2 * tl + 8]);
            p2_mma_bf16(acc[mi], a, b0, b1);
        }
    }
}

// Stage-2 shared memory (44,544 B = 43.5 KiB, +1 KiB reserved = 45,568 B; 2 CTAs/SM = 91,136 B <= 100 KiB MaxShared
// carveout, opted in below; the default 48 KiB carveout ran 1 CTA/SM): 2 CTAs/SM on GB10 so all 64
// head CTAs of a launch fit in one wave (96 slots on 48 SMs) instead of a 48+16 wave-2 tail. The state is staged as
// two 64-key halves ([value][64], stride 72 = 36 words = 4 mod 32 -> conflict-free mma loads), `DT` is a stride-32
// [value][row] tile with an XOR word swizzle (conflict-free at 8 KiB instead of 40-stride 10 KiB), and K_tail is read
// straight into the 8 B-fragment registers of the state-update mma (no 10 KiB transposed tile).
constexpr int WY_S2K = 72;   // bf16 stride of a half-state tile (64 keys + 8 padding): 4 mod 32 words
struct WyS2Smem {
    __nv_bfloat16 Ss[D][WY_S2K];      // half of the state copy [value][key half], key stride 72
    __nv_bfloat16 A[WY_C][WY_LD];     // W_k then Q_eff: [chunk row][key]
    __nv_bfloat16 ysm[WY_C][WY_LD];   // staged U / O_intra, then the chunk's y rows [chunk row][value]
    __nv_bfloat16 DT[D][WY_C];        // d transposed [value][chunk row], stride 32, XOR-swizzled words (8 KiB)
    float pend[D];                    // per-key chunk decay P_end
};
static_assert(sizeof(WyS2Smem) <= 46080, "stage 2 shared memory must leave room for 2 CTAs/SM incl. the reserved 1 KiB");
static_assert(sizeof(WyS2Smem) == 44544, "expected 43.5 KiB stage 2 shared memory layout");

// One chunk (32 rows x 128 cols bf16) from a [row][head][D] plane into a [32][WY_LD] shared tile, zero-padded past
// `rows` (so the trailing partial chunk scans as zeros: W_k = U = O_intra = K_tail = 0 there).
// `OPT` (REXL3_LING_KDA_WY2_OPT): read the 16 B tile vectors through the read-only cache (`__ldg`). Same addresses,
// same coalesced 16 B requests, same bytes stored to shared; only the ld.global.nc qualifier changes.
template <bool OPT = false>
__device__ __forceinline__ void wy_stage_chunk_tile(__nv_bfloat16 (*dst)[WY_LD], const __nv_bfloat16* __restrict__ src,
                                                    int row0, int head, int heads, int rows, int tid) {
    // 32 * 128 bf16 = 512 uint4; 256 threads x 2
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid * 16 + j * 8;
        const int t = e >> 7, vr = e & 127;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + t < rows) {
            const size_t gidx = ((size_t)(row0 + t) * heads + head) * D + vr;
            if constexpr (OPT)
                u = __ldg(reinterpret_cast<const uint4*>(src + gidx));
            else
                u = *reinterpret_cast<const uint4*>(src + gidx);
        }
        *reinterpret_cast<uint4*>(&dst[t][vr]) = u;
    }
}

// XOR-swizzled word pointer in DT[value][row]: word tword (rows 2*tword, 2*tword+1) lives at column
// phys = (tword & 3) | (((tword >> 2) ^ ((vr >> 1) & 3)) << 2). Rows of one parity spread over the 16 banks of
// their half-bank set; conflict-free for both the d epilogue writes and the state-update A-fragment loads.
__device__ __forceinline__ uint32_t* wy_dt_ptr(__nv_bfloat16 (*dt)[WY_C], int vr, int tword) {
    const int phys = (tword & 3) | (((tword >> 2) ^ ((vr >> 1) & 3)) << 2);
    return reinterpret_cast<uint32_t*>(&dt[vr][phys * 2]);
}

// Stage U [chunk row][value] transposed into the swizzled DT tile as bf16 pairs, zero-padded past `rows`. Each thread
// loads two uint4 (8 values x row 2*tword and 2*tword+1, 16 B coalesced) and writes 8 packed swizzled words. The d
// epilogue then overwrites each pair in place with d = U - S W_k^T (each lane owns its DT words exclusively), so U
// needs no separate buffer.
__device__ __forceinline__ void wy_stage_ut(__nv_bfloat16 (*dt)[WY_C], const __nv_bfloat16* __restrict__ src,
                                            int row0, int head, int heads, int rows, int tid) {
    const int vr = (tid & 15) * 8;         // 8 consecutive values a thread
    const int tword = tid >> 4;            // 0..15 (row pair)
    const int t0 = 2 * tword;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 a = zero, b = zero;
    if (row0 + t0 < rows)
        a = __ldg(reinterpret_cast<const uint4*>(src + ((size_t)(row0 + t0) * heads + head) * D + vr));
    if (row0 + t0 + 1 < rows)
        b = __ldg(reinterpret_cast<const uint4*>(src + ((size_t)(row0 + t0 + 1) * heads + head) * D + vr));
    const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lo = (j & 1) ? (aw[j >> 1] >> 16) : (aw[j >> 1] & 0xffffu);
        const uint32_t hi = (j & 1) ? (bw[j >> 1] >> 16) : (bw[j >> 1] & 0xffffu);
        *wy_dt_ptr(dt, vr + j, tword) = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
    }
}

// Stage one 64-key half of the FP32 state registers into Ss[value][local key]. Warp w owns keys [16w, 16w+16), so
// half kh is written by warps 4kh..4kh+3; each lane packs its mma C-fragment pairs (columns 2tl, 2tl+1) to bf16.
__device__ __forceinline__ void wy_stage_state_half(__nv_bfloat16 (*Ss)[WY_S2K], const float (&st)[8][2][4],
                                                    int kh, int warp, int g, int tl) {
    const int j = warp & 3;
    if ((warp >> 2) != kh) return;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const int lkey = 16 * j + 8 * nl + 2 * tl;
            *reinterpret_cast<uint32_t*>(&Ss[vr0][lkey]) = p2_pack_f2(st[mt][nl][0], st[mt][nl][1]);
            *reinterpret_cast<uint32_t*>(&Ss[vr1][lkey]) = p2_pack_f2(st[mt][nl][2], st[mt][nl][3]);
        }
    }
}

// Accumulate one 64-key half of out[value][row] = A[chunk row][key] @ state[value][key]^T (warp owns the 16 value
// rows 16*warp..+16, all 4 chunk-row n8 tiles). Half 0 runs keys 0..63, half 1 keys 64..127, in the original k order.
__device__ __forceinline__ void wy_acc_half(float (&acc)[4][4], const __nv_bfloat16 (*Ss)[WY_S2K],
                                            const __nv_bfloat16 (*A)[WY_LD], int kh, int warp, int g, int tl) {
    const int vr0 = 16 * warp + g, vr1 = vr0 + 8;
    const int kbase = kh * 64;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
        uint32_t a[4];
        a[0] = p2_load32(&Ss[vr0][kk + 2 * tl]);
        a[1] = p2_load32(&Ss[vr1][kk + 2 * tl]);
        a[2] = p2_load32(&Ss[vr0][kk + 2 * tl + 8]);
        a[3] = p2_load32(&Ss[vr1][kk + 2 * tl + 8]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int arb = 8 * nt + g;
            const uint32_t b0 = p2_load32(&A[arb][kbase + kk + 2 * tl]);
            const uint32_t b1 = p2_load32(&A[arb][kbase + kk + 2 * tl + 8]);
            p2_mma_bf16(acc[nt], a, b0, b1);
        }
    }
}

// K_tail B-fragment word: packs rows t0, t0+1 of key `key` (zero past the partial chunk's `n` rows).
// `OPT` (REXL3_LING_KDA_WY2_OPT): for a full 32-row chunk the row bounds are statically satisfied, so the two
// predicated loads become unconditional `__ldg` reads of the exact same two addresses (same bits, no branches).
template <bool OPT = false>
__device__ __forceinline__ uint32_t wy_kt_word(const __nv_bfloat16* __restrict__ ktb, int row0, int n, int head,
                                               int heads, int key, int t0) {
    if constexpr (OPT) {
        if (n == WY_C) {
            const size_t stride = (size_t)heads * D;
            const __nv_bfloat16* p = ktb + ((size_t)(row0 + t0) * heads + head) * D + key;
            const uint16_t lo = __bfloat16_as_ushort(__ldg(p));
            const uint16_t hi = __bfloat16_as_ushort(__ldg(p + stride));
            return (uint32_t)lo | ((uint32_t)hi << 16);
        }
    }
    uint16_t lo = 0, hi = 0;
    if (t0 < n) lo = __bfloat16_as_ushort(ktb[((size_t)(row0 + t0) * heads + head) * D + key]);
    if (t0 + 1 < n) hi = __bfloat16_as_ushort(ktb[((size_t)(row0 + t0 + 1) * heads + head) * D + key]);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Stage 1: one CTA per (chunk, head). Exact zero-overflow decay products, recursive-factor akk/aqk tiles and the four
// intra-chunk matmuls (U, O_intra, W_k, Q_eff) run as bf16 `mma.sync.m16n8k16` with FP32 accumulators; the 32x32
// lower-triangular inverse Mb = (I + diag(beta) akk)^-1 diag(beta) is solved in place in FP32 on warp 0.
template <bool OPT>
__global__ void __launch_bounds__(256, 3) ling_kda_prefill_wy_stage1_kernel(
        const float* __restrict__ q, const float* __restrict__ k,
        const __nv_bfloat16* __restrict__ v, const float* __restrict__ g_in, const float* __restrict__ beta,
        float* /*S*/, int* /*parity*/, int /*slot*/, int rows, int heads, __nv_bfloat16* __restrict__ y,
        const float* __restrict__ z, const __nv_bfloat16* /*norm_w*/, float /*eps*/, __half* /*out*/,
        const __nv_bfloat16* /*raw*/, __nv_bfloat16* /*conv_pool*/, int* /*head_cnt*/,
        const __half* /*ko_suh*/, __half* /*ko_xh*/) {
    __shared__ __align__(16) WyS1Smem sm;
    // Wave 25: grid = (heads, n_chunks) with head = blockIdx.x: a wave of CTAs (all 64 heads of one 32-row chunk) reads
    // and writes every row's full 16 KiB head-strip contiguously instead of 256 B slices at 16 KiB strides, so the
    // kernel reaches the practical DRAM roof (211 GB/s vs 195 GB/s chunk-major). Same per-CTA work and outputs.
    const int head = blockIdx.x;
    const int ci = blockIdx.y;
    const int r0 = ci * WY_C;
    const int n = min(WY_C, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tl = lane & 3;
    const size_t M = (size_t)rows * heads * D;
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(q);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(k);
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(g_in);
    __nv_bfloat16* wk_arr = reinterpret_cast<__nv_bfloat16*>(const_cast<float*>(q)) + M;     // W_k
    __nv_bfloat16* u_arr = reinterpret_cast<__nv_bfloat16*>(const_cast<float*>(k)) + M;      // U
    __nv_bfloat16* qe_arr = reinterpret_cast<__nv_bfloat16*>(const_cast<float*>(g_in)) + M;  // Q_eff
    __nv_bfloat16* oi_arr = reinterpret_cast<__nv_bfloat16*>(const_cast<float*>(z)) + M;     // O_intra
    __nv_bfloat16* kt_arr = const_cast<__nv_bfloat16*>(v);                                   // K_tail (v in place)
    float* pend_arr = reinterpret_cast<float*>(y);                                           // P_end

    // ---- load: g/k as padded bf16 tiles (g = 1, k = 0 past `n`), q staged coalesced into the transient u.qt tile
    // (zero past `n`), zero the akk/aqk accumulators (aqk as bf16), beta
    {
        const uint4 one = make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = tid * 2 + j;
            const int row = e >> 4, d8 = (e & 15) * 8;
            uint4 ug = one, uk = make_uint4(0, 0, 0, 0), uq = make_uint4(0, 0, 0, 0);
            if (r0 + row < rows) {
                const size_t o = ((size_t)(r0 + row) * heads + head) * D + d8;
                ug = *reinterpret_cast<const uint4*>(gb + o);
                uk = *reinterpret_cast<const uint4*>(kb + o);
                uq = *reinterpret_cast<const uint4*>(qb + o);
            }
            *reinterpret_cast<uint4*>(&sm.g[row][d8]) = ug;
            *reinterpret_cast<uint4*>(&sm.k[row][d8]) = uk;
            *reinterpret_cast<uint4*>(&sm.u.qt[row][d8]) = uq;
        }
        const float4 zf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int zr = tid >> 3, zc = (tid & 7) * 4;
        *reinterpret_cast<float4*>(&sm.a.tri.akk[zr][zc]) = zf;
        if (tid < WY_C * WY_C / 8) {
            const int e = tid * 8;   // 8 bf16 = 16 B a thread, 128 threads cover 32x32
            *reinterpret_cast<uint4*>(&sm.a.tri.aqk[e >> 5][e & 31]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < WY_C) sm.beta[tid] = (tid < n) ? __ldg(beta + (size_t)(r0 + tid) * heads + head) : 0.0f;
    }
    __syncthreads();

    // ---- aqk[r][r] = q_r . k_r (no decay term; reads the staged q tile)
    {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            float acc = 0.0f;
            const int d0 = lane * 4;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = d0 + e;
                acc = __fmaf_rn(__bfloat162float(sm.u.qt[r][d]), __bfloat162float(sm.k[r][d]), acc);
            }
            acc = ling_warp_sum(acc);
            if (lane == 0) sm.a.tri.aqk[r][r] = __float2bfloat16_rn(acc);
        }
    }
    // Move each thread's q column (d < 128) into registers; every read of the staged tile (diag + columns) completes
    // at the barrier before L1 overwrites the union with the A/B scaling tiles.
    uint32_t qr[16];
    if (tid < D) wy_read_q(qr, sm.u.qt, tid);
    __syncthreads();

    // ---- akk/aqk lower triangles: exact factor splits with row-anchored decay products (all factors in (0, 1])
    // L1: rows 16..31 x cols 0..15 via anchor 15 -> 16x16 akk (k rows) then 16x16 aqk (q rows)
    if constexpr (OPT) {
        if (tid >= D) {
            const int t = tid - D;
            if (t < 64) wy_scale_ku_pk(sm.u.s.A, sm.k, sm.g, 0, 0, 16, t);
            else wy_scale_kl_pk(sm.u.s.B, sm.k, sm.g, 0, 0, 16, t - 64);
        }
    } else {
        if (tid < D) wy_scale_ku(sm.u.s.A, sm.k, sm.g, 0, 0, 16, tid);
        else wy_scale_kl(sm.u.s.B, sm.k, sm.g, 0, 0, 16, tid - D);
    }
    __syncthreads();
    if (warp < 2) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, warp * 8, g, tl);
        const int rr0 = 16 + g, rr1 = rr0 + 8, t0 = warp * 8 + 2 * tl, t1 = t0 + 1;
        sm.a.tri.akk[rr0][t0] = acc[0]; sm.a.tri.akk[rr0][t1] = acc[1];
        sm.a.tri.akk[rr1][t0] = acc[2]; sm.a.tri.akk[rr1][t1] = acc[3];
    }
    __syncthreads();
    if (tid < D) wy_scale_qu<0, 16>(sm.u.s.A, qr, sm.g, 0, tid);
    __syncthreads();
    if (warp < 2) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, warp * 8, g, tl);
        const int rr0 = 16 + g, rr1 = rr0 + 8, t0 = warp * 8 + 2 * tl, t1 = t0 + 1;
        sm.a.tri.aqk[rr0][t0] = __float2bfloat16_rn(acc[0]); sm.a.tri.aqk[rr0][t1] = __float2bfloat16_rn(acc[1]);
        sm.a.tri.aqk[rr1][t0] = __float2bfloat16_rn(acc[2]); sm.a.tri.aqk[rr1][t1] = __float2bfloat16_rn(acc[3]);
    }
    __syncthreads();
    // L2: [0..15] rows 8..15 x cols 0..7 via anchor 7, and [16..31] rows 24..31 x cols 16..23 via anchor 23
#pragma unroll
    for (int l2 = 0; l2 < 2; ++l2) {
        const int a0 = l2 * 16;
        if constexpr (OPT) {
            if (tid < D) {
                if (l2 == 0) wy_scale_qu<0, 8>(sm.u.s.A, qr, sm.g, 8, tid);
                else wy_scale_qu<16, 8>(sm.u.s.A, qr, sm.g, 8, tid);
            } else {
                const int t = tid - D;
                if (t < 64) wy_scale_ku_pk(sm.u.s.A, sm.k, sm.g, 0, a0, 8, t);
                else wy_scale_kl_pk(sm.u.s.B, sm.k, sm.g, 0, a0, 8, t - 64);
            }
        } else if (tid < D) {
            wy_scale_ku(sm.u.s.A, sm.k, sm.g, 0, a0, 8, tid);
            if (l2 == 0) wy_scale_qu<0, 8>(sm.u.s.A, qr, sm.g, 8, tid);
            else wy_scale_qu<16, 8>(sm.u.s.A, qr, sm.g, 8, tid);
        } else {
            wy_scale_kl(sm.u.s.B, sm.k, sm.g, 0, a0, 8, tid - D);
        }
        __syncthreads();
        if (warp == 0) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, 0, g, tl);
            const int rr = a0 + 8 + g, col0 = a0 + 2 * tl, col1 = col0 + 1;
            sm.a.tri.akk[rr][col0] = acc[0]; sm.a.tri.akk[rr][col1] = acc[1];
            sm.a.tri.aqk[rr][col0] = __float2bfloat16_rn(acc[2]); sm.a.tri.aqk[rr][col1] = __float2bfloat16_rn(acc[3]);
        }
        __syncthreads();
    }
    // L3: four 4x4 blocks packed two per 16x8 tile (blocks 0,8 at base 0; blocks 16,24 at base 16)
#pragma unroll
    for (int l3 = 0; l3 < 2; ++l3) {
        const int base = l3 * 16;
        if constexpr (OPT) {
            if (tid < D) {
                if (l3 == 0) wy_scale_l3_qu<0>(sm.u.s.A, qr, sm.g, tid);
                else wy_scale_l3_qu<16>(sm.u.s.A, qr, sm.g, tid);
            } else {
                const int t = tid - D;
                if (t < 64) {
                    if (l3 == 0) wy_scale_l3_ku_pk<0>(sm.u.s.A, sm.k, sm.g, t);
                    else wy_scale_l3_ku_pk<16>(sm.u.s.A, sm.k, sm.g, t);
                } else {
                    if (l3 == 0) wy_scale_l3_kl_pk<0>(sm.u.s.B, sm.k, sm.g, t - 64);
                    else wy_scale_l3_kl_pk<16>(sm.u.s.B, sm.k, sm.g, t - 64);
                }
            }
        } else if (tid < D) {
            if (l3 == 0) wy_scale_l3_a<0>(sm.u.s.A, sm.k, sm.g, qr, tid);
            else wy_scale_l3_a<16>(sm.u.s.A, sm.k, sm.g, qr, tid);
        } else {
            wy_scale_kl(sm.u.s.B, sm.k, sm.g, 0, base, 4, tid - D);
            wy_scale_kl(sm.u.s.B, sm.k, sm.g, 4, base + 8, 4, tid - D);
        }
        __syncthreads();
        if (warp == 0) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, 0, g, tl);
            auto put = [&](int row, int col, float val) {
                const int mb = row >> 3, nb = col >> 2;
                if (mb != nb) return;
                const int a = base + 8 * mb;
                const int rf = row & 7;
                const int rr = a + 4 + (rf & 3);
                const int t = a + (col & 3);
                if (rf < 4) sm.a.tri.akk[rr][t] = val; else sm.a.tri.aqk[rr][t] = __float2bfloat16_rn(val);
            };
            put(g, 2 * tl, acc[0]); put(g, 2 * tl + 1, acc[1]);
            put(g + 8, 2 * tl, acc[2]); put(g + 8, 2 * tl + 1, acc[3]);
        }
        __syncthreads();
    }
    // L4: eight 2x2 blocks packed four per 16x8 tile (blocks 0,4,8,12 at base 0; 16,20,24,28 at base 16)
#pragma unroll
    for (int l4 = 0; l4 < 2; ++l4) {
        const int base = l4 * 16;
        if constexpr (OPT) {
            if (tid < D) {
                if (l4 == 0) wy_scale_l4_qu<0>(sm.u.s.A, qr, sm.g, tid);
                else wy_scale_l4_qu<16>(sm.u.s.A, qr, sm.g, tid);
            } else {
                const int t = tid - D;
                if (t < 64) {
                    if (l4 == 0) wy_scale_l4_ku_pk<0>(sm.u.s.A, sm.k, sm.g, t);
                    else wy_scale_l4_ku_pk<16>(sm.u.s.A, sm.k, sm.g, t);
                } else {
                    if (l4 == 0) wy_scale_l4_kl_pk<0>(sm.u.s.B, sm.k, sm.g, t - 64);
                    else wy_scale_l4_kl_pk<16>(sm.u.s.B, sm.k, sm.g, t - 64);
                }
            }
        } else if (tid < D) {
            if (l4 == 0) wy_scale_l4_a<0>(sm.u.s.A, sm.k, sm.g, qr, tid);
            else wy_scale_l4_a<16>(sm.u.s.A, sm.k, sm.g, qr, tid);
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) wy_scale_kl(sm.u.s.B, sm.k, sm.g, 2 * b, base + 4 * b, 2, tid - D);
        }
        __syncthreads();
        if (warp == 0) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, 0, g, tl);
            auto put = [&](int row, int col, float val) {
                const int mb = row >> 2, nb = col >> 1;
                if (mb != nb) return;
                const int a = base + 4 * mb;
                const int rf = row & 3;
                const int rr = a + 2 + (rf & 1);
                const int t = a + (col & 1);
                if (rf < 2) sm.a.tri.akk[rr][t] = val; else sm.a.tri.aqk[rr][t] = __float2bfloat16_rn(val);
            };
            put(g, 2 * tl, acc[0]); put(g, 2 * tl + 1, acc[1]);
            put(g + 8, 2 * tl, acc[2]); put(g + 8, 2 * tl + 1, acc[3]);
        }
        __syncthreads();
    }
    // L5: sixteen 1x1 strict-lower entries packed eight per 16x8 tile (blocks 0..14 at base 0; 16..30 at base 16)
#pragma unroll
    for (int l5 = 0; l5 < 2; ++l5) {
        const int base = l5 * 16;
        if constexpr (OPT) {
            if (tid < D) {
                if (l5 == 0) wy_scale_l5_qu<0>(sm.u.s.A, qr, sm.g, tid);
                else wy_scale_l5_qu<16>(sm.u.s.A, qr, sm.g, tid);
            } else {
                const int t = tid - D;
                if (t < 64) {
                    if (l5 == 0) wy_scale_l5_ku_pk<0>(sm.u.s.A, sm.k, sm.g, t);
                    else wy_scale_l5_ku_pk<16>(sm.u.s.A, sm.k, sm.g, t);
                } else {
                    if (l5 == 0) wy_scale_l5_kl_pk<0>(sm.u.s.B, sm.k, sm.g, t - 64);
                    else wy_scale_l5_kl_pk<16>(sm.u.s.B, sm.k, sm.g, t - 64);
                }
            }
        } else if (tid < D) {
            if (l5 == 0) wy_scale_l5_a<0>(sm.u.s.A, sm.k, sm.g, qr, tid);
            else wy_scale_l5_a<16>(sm.u.s.A, sm.k, sm.g, qr, tid);
        } else {
#pragma unroll
            for (int b = 0; b < 8; ++b) wy_scale_kl(sm.u.s.B, sm.k, sm.g, b, base + 2 * b, 1, tid - D);
        }
        __syncthreads();
        if (warp == 0) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_mma_tile_k128(acc, sm.u.s.A, sm.u.s.B, 0, 0, g, tl);
            auto put = [&](int row, int col, float val) {
                const int mb = row >> 1, nb = col;
                if (mb != nb) return;
                const int a = base + 2 * mb;
                if ((row & 1) == 0) sm.a.tri.akk[a + 1][a] = val; else sm.a.tri.aqk[a + 1][a] = __float2bfloat16_rn(val);
            };
            put(g, 2 * tl, acc[0]); put(g, 2 * tl + 1, acc[1]);
            put(g + 8, 2 * tl, acc[2]); put(g + 8, 2 * tl + 1, acc[3]);
        }
        __syncthreads();
    }

    // ---- Mb = (I + diag(beta) akk)^-1 diag(beta) in place over sm.a.tri.akk (warp 0, one column per lane).
    // Row r reads akk[r][t] (still original) and Mb[t][j] (rows t < r already overwritten); upper triangle stays 0.
    if (warp == 0) {
        const int j = lane;
        for (int r = 0; r < WY_C; ++r) {
            float acc0 = 0.0f, acc1 = 0.0f;
            if (j < r) {
                int t = j;
                for (; t + 1 < r; t += 2) {
                    acc0 = __fmaf_rn(sm.a.tri.akk[r][t], sm.a.tri.akk[t][j], acc0);
                    acc1 = __fmaf_rn(sm.a.tri.akk[r][t + 1], sm.a.tri.akk[t + 1][j], acc1);
                }
                if (t < r) acc0 = __fmaf_rn(sm.a.tri.akk[r][t], sm.a.tri.akk[t][j], acc0);
            }
            const float val = (r == j) ? sm.beta[r] : -sm.beta[r] * (acc0 + acc1);
            __syncwarp();
            if (j <= r) sm.a.tri.akk[r][j] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    // bf16 A-operand tiles for the four GEMMs (union u.m now that the akk/aqk staging buffers are dead)
    for (int i = tid; i < WY_C * WY_C; i += 256) {
        const int r = i >> 5, c = i & 31;
        sm.u.m.mb[r][c] = __float2bfloat16_rn(sm.a.tri.akk[r][c]);
        sm.u.m.aqb[r][c] = sm.a.tri.aqk[r][c];
    }
    __syncthreads();

    // ---- chain 1: U = Mb V and O_intra = aqk U, half-tiled over the 64 value columns
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        // stage V^T half h into bt (64 transposed [value][row] columns, 8 bf16 per thread)
        {
            const int row = tid >> 3, chunk = (tid & 7) * 8;
            uint4 u = make_uint4(0, 0, 0, 0);
            if (r0 + row < rows) {
                const size_t o = ((size_t)(r0 + row) * heads + head) * D + h * WY_HALF + chunk;
                u = *reinterpret_cast<const uint4*>(v + o);
            }
            const uint16_t* w = reinterpret_cast<const uint16_t*>(&u);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                *reinterpret_cast<uint16_t*>(&sm.a.bt[chunk + j][row]) = w[j];
        }
        __syncthreads();
        float acc[2][4];
        wy_gemm_half(acc, sm.u.m.mb, sm.a.bt, warp, g, tl);
        {
            const int col = h * WY_HALF + warp * 8 + 2 * tl;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = mi * 16 + g;
                if (row < n) {
                    const size_t o = ((size_t)(r0 + row) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(u_arr + o) = p2_pack_f2(acc[mi][0], acc[mi][1]);
                }
                if (row + 8 < n) {
                    const size_t o = ((size_t)(r0 + row + 8) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(u_arr + o) = p2_pack_f2(acc[mi][2], acc[mi][3]);
                }
            }
        }
        __syncthreads();
        // stage U^T into bt from the accumulators (overwrites V^T)
        {
            const int cl0 = warp * 8 + 2 * tl, cl1 = cl0 + 1;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0 = mi * 16 + g, row1 = row0 + 8;
                sm.a.bt[cl0][row0] = __float2bfloat16_rn(acc[mi][0]);
                sm.a.bt[cl1][row0] = __float2bfloat16_rn(acc[mi][1]);
                sm.a.bt[cl0][row1] = __float2bfloat16_rn(acc[mi][2]);
                sm.a.bt[cl1][row1] = __float2bfloat16_rn(acc[mi][3]);
            }
        }
        __syncthreads();
        // O_intra = aqk U
        {
            float ao[2][4];
            wy_gemm_half(ao, sm.u.m.aqb, sm.a.bt, warp, g, tl);
            const int col = h * WY_HALF + warp * 8 + 2 * tl;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = mi * 16 + g;
                if (row < n) {
                    const size_t o = ((size_t)(r0 + row) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(oi_arr + o) = p2_pack_f2(ao[mi][0], ao[mi][1]);
                }
                if (row + 8 < n) {
                    const size_t o = ((size_t)(r0 + row + 8) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(oi_arr + o) = p2_pack_f2(ao[mi][2], ao[mi][3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- suffix products: K_tail[t] = k_t * prod_{i>t} g_i (written in place over v, all v reads done), P_end
    if constexpr (OPT) {
        if (tid < D / 2) {
            const int d2 = 2 * tid;
            float s0 = 1.0f, s1 = 1.0f;
#pragma unroll
            for (int r = WY_C - 1; r >= 0; --r) {
                if (r < n) {
                    const size_t o = ((size_t)(r0 + r) * heads + head) * D + d2;
                    float k0, k1;
                    wy_unpack2(p2_load32(&sm.k[r][d2]), k0, k1);
                    *reinterpret_cast<uint32_t*>(kt_arr + o) = wy_pack2(k0 * s0, k1 * s1);
                }
                float g0, g1;
                wy_unpack2(p2_load32(&sm.g[r][d2]), g0, g1);
                s0 *= g0;
                s1 *= g1;
            }
            const size_t po = ((size_t)ci * heads + head) * D + d2;
            pend_arr[po] = s0;
            pend_arr[po + 1] = s1;
        }
    } else if (tid < D) {
        const int d = tid;
        float s = 1.0f;
#pragma unroll
        for (int r = WY_C - 1; r >= 0; --r) {
            if (r < n) {
                const size_t o = ((size_t)(r0 + r) * heads + head) * D + d;
                kt_arr[o] = __float2bfloat16_rn(__bfloat162float(sm.k[r][d]) * s);
            }
            s *= __bfloat162float(sm.g[r][d]);
        }
        pend_arr[((size_t)ci * heads + head) * D + d] = s;
    }
    __syncthreads();

    // ---- chain 2: W_k = Mb X (X = k * prefix-prod(g), staged as X^T) and Q_eff = Yq - aqk W_k.
    // Yq = q * prefix(g) is materialised per 64-column half into the dead a.yq/bt tile after the aqk GEMM (q from the
    // owning thread's register column, 0 past `n`).
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (tid < WY_HALF) {
            const int dl = tid, d = h * WY_HALF + dl;
            wy_chain2_stage<0>(sm.a.bt, sm.k, sm.g, dl, d, 1.0f);
        }
        __syncthreads();
        float acc[2][4];
        wy_gemm_half(acc, sm.u.m.mb, sm.a.bt, warp, g, tl);
        {
            const int col = h * WY_HALF + warp * 8 + 2 * tl;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = mi * 16 + g;
                if (row < n) {
                    const size_t o = ((size_t)(r0 + row) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(wk_arr + o) = p2_pack_f2(acc[mi][0], acc[mi][1]);
                }
                if (row + 8 < n) {
                    const size_t o = ((size_t)(r0 + row + 8) * heads + head) * D + col;
                    *reinterpret_cast<uint32_t*>(wk_arr + o) = p2_pack_f2(acc[mi][2], acc[mi][3]);
                }
            }
        }
        __syncthreads();
        {
            const int cl0 = warp * 8 + 2 * tl, cl1 = cl0 + 1;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row0 = mi * 16 + g, row1 = row0 + 8;
                sm.a.bt[cl0][row0] = __float2bfloat16_rn(acc[mi][0]);
                sm.a.bt[cl1][row0] = __float2bfloat16_rn(acc[mi][1]);
                sm.a.bt[cl0][row1] = __float2bfloat16_rn(acc[mi][2]);
                sm.a.bt[cl1][row1] = __float2bfloat16_rn(acc[mi][3]);
            }
        }
        __syncthreads();
        {
            float ao[2][4];
            wy_gemm_half(ao, sm.u.m.aqb, sm.a.bt, warp, g, tl);
            __syncthreads();   // every warp's aqk GEMM read of bt is done: bt is dead and holds this half's Yq
            if ((tid >> 6) == h) {
                const int d = tid, dl = tid - h * WY_HALF;
                wy_yq_fill<0>(sm.a.yq, qr, sm.g, dl, d, 1.0f);
            }
            __syncthreads();
            const int col = h * WY_HALF + warp * 8 + 2 * tl;
            const int cl = warp * 8 + 2 * tl;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = mi * 16 + g;
                if (row < n) {
                    const size_t o = ((size_t)(r0 + row) * heads + head) * D + col;
                    const float q0 = __bfloat162float(sm.a.yq[row][cl]) - ao[mi][0];
                    const float q1 = __bfloat162float(sm.a.yq[row][cl + 1]) - ao[mi][1];
                    *reinterpret_cast<uint32_t*>(qe_arr + o) = p2_pack_f2(q0, q1);
                }
                if (row + 8 < n) {
                    const size_t o = ((size_t)(r0 + row + 8) * heads + head) * D + col;
                    const float q0 = __bfloat162float(sm.a.yq[row + 8][cl]) - ao[mi][2];
                    const float q1 = __bfloat162float(sm.a.yq[row + 8][cl + 1]) - ao[mi][3];
                    *reinterpret_cast<uint32_t*>(qe_arr + o) = p2_pack_f2(q0, q1);
                }
            }
        }
        __syncthreads();
    }
}

// Stage 2: one CTA per head. Pure bf16-MMA state scan over the chunks + fused gated RMSNorm / k.o rotation epilogue.
// `OPT` (REXL3_LING_KDA_WY2_OPT, default false) is a pure bit-identical micro-optimization: the U tile and P_end are
// staged in the dead window after the first half-GEMM instead of at the loop top, which removes the end-of-chunk
// `__syncthreads()` (DT/pend are no longer live after the epilogue barrier); tile/K_tail loads go through `__ldg`
// with a branch-free 32-row path, and the FP32 state load/store uses 64-bit `float2` words.
template <bool RZ, bool OPT = false>
__global__ void __launch_bounds__(256, 2) ling_kda_prefill_wy_stage2_kernel(
        const float* __restrict__ q, const float* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g_in, const float* __restrict__ /*beta*/, float* S, int* __restrict__ parity,
        int slot, int rows, int heads, __nv_bfloat16* __restrict__ y, const float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __half* __restrict__ out,
        const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool, int* __restrict__ head_cnt,
        const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh, int fast_exp) {
    extern __shared__ __align__(16) unsigned char wy_s2_raw[];
    WyS2Smem& sm = *reinterpret_cast<WyS2Smem*>(wy_s2_raw);
    const int head = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int cur = parity[slot] & 1;
    const size_t M = (size_t)rows * heads * D;

    // FP32 state in mma accumulator layout: warp w owns keys [16w, 16w+16) (2 n tiles of 8 keys), all 128 value rows
    // (8 m tiles of 16) -> 16 tiles, 64 floats a lane.
    float st[8][2][4];
    {
        const size_t sh = (size_t)D * D;
        const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * sh;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                const int key = 16 * warp + 8 * nl + 2 * tl;
                const float* p0 = rd + (size_t)vr0 * D + key;
                const float* p1 = rd + (size_t)vr1 * D + key;
                if constexpr (OPT) {
                    // (key, key+1) is an 8-byte aligned pair: one 64-bit read-only load per value row.
                    const float2 a = __ldg(reinterpret_cast<const float2*>(p0));
                    const float2 b = __ldg(reinterpret_cast<const float2*>(p1));
                    st[mt][nl][0] = a.x; st[mt][nl][1] = a.y;
                    st[mt][nl][2] = b.x; st[mt][nl][3] = b.y;
                } else {
                    st[mt][nl][0] = p0[0]; st[mt][nl][1] = p0[1];
                    st[mt][nl][2] = p1[0]; st[mt][nl][3] = p1[1];
                }
            }
        }
    }
    const int n_chunks = (rows + WY_C - 1) / WY_C;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int r0 = ci * WY_C;
        const int n = min(WY_C, rows - r0);
        // ---- d phase: stage W_k into A, U transposed into swizzled DT, P_end, and state half 0 into Ss
        wy_stage_chunk_tile<OPT>(sm.A, reinterpret_cast<const __nv_bfloat16*>(q) + M, r0, head, heads, rows, tid);
        if constexpr (!OPT) {
            wy_stage_ut(sm.DT, reinterpret_cast<const __nv_bfloat16*>(k) + M, r0, head, heads, rows, tid);
            if (tid < D)
                sm.pend[tid] = reinterpret_cast<const float*>(y)[((size_t)ci * heads + head) * D + tid];
        }
        wy_stage_state_half(sm.Ss, st, 0, warp, g, tl);
        __syncthreads();
        // d^T[value][t] = U[t][value] - (W_k S^T)[t][value]: tile (mt = warp, nt = 0..3), K = keys (2 x 4 x 16)
        {
            float acc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            wy_acc_half(acc, sm.Ss, sm.A, 0, warp, g, tl);
            if constexpr (OPT) {
                // U (`k` plane) and P_end are dead after the previous chunk's state update, which every warp has
                // retired before the barrier above, so stage them in this window (after the kh0 GEMM read of Ss/A)
                // instead of at the loop top: the chunk's end-of-chunk barrier is then no longer needed to protect
                // DT/pend reads, saving one `__syncthreads()` per 32-row chunk. Same loads, same bytes, same order.
                wy_stage_ut(sm.DT, reinterpret_cast<const __nv_bfloat16*>(k) + M, r0, head, heads, rows, tid);
                if (tid < D)
                    sm.pend[tid] =
                        __ldg(reinterpret_cast<const float*>(y) + ((size_t)ci * heads + head) * D + tid);
            }
            __syncthreads();
            wy_stage_state_half(sm.Ss, st, 1, warp, g, tl);
            __syncthreads();
            wy_acc_half(acc, sm.Ss, sm.A, 1, warp, g, tl);
            const int vr0 = 16 * warp + g, vr1 = vr0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tword = 4 * nt + tl;
                uint32_t* p0 = wy_dt_ptr(sm.DT, vr0, tword);
                uint32_t* p1 = wy_dt_ptr(sm.DT, vr1, tword);
                const uint32_t u0 = *p0, u1 = *p1;
                const float u00 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u0 & 0xffffu)));
                const float u01 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u0 >> 16)));
                const float u10 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u1 & 0xffffu)));
                const float u11 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u1 >> 16)));
                *p0 = p2_pack_f2(u00 - acc[nt][0], u01 - acc[nt][1]);
                *p1 = p2_pack_f2(u10 - acc[nt][2], u11 - acc[nt][3]);
            }
        }
        __syncthreads();
        // ---- y phase: Q_eff into A, O_intra into ysm, state half 0 into Ss
        wy_stage_chunk_tile<OPT>(sm.A, reinterpret_cast<const __nv_bfloat16*>(g_in) + M, r0, head, heads, rows, tid);
        wy_stage_chunk_tile<OPT>(sm.ysm, reinterpret_cast<const __nv_bfloat16*>(z) + M, r0, head, heads, rows, tid);
        wy_stage_state_half(sm.Ss, st, 0, warp, g, tl);
        __syncthreads();
        // y^T[value][t] = O_intra[t][value] + (Q_eff S^T)[t][value], written back into ysm[chunk row][value]
        {
            float acc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            wy_acc_half(acc, sm.Ss, sm.A, 0, warp, g, tl);
            __syncthreads();
            wy_stage_state_half(sm.Ss, st, 1, warp, g, tl);
            __syncthreads();
            wy_acc_half(acc, sm.Ss, sm.A, 1, warp, g, tl);
            const int vr0 = 16 * warp + g, vr1 = vr0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tl;
                const float y00 = __bfloat162float(sm.ysm[t0][vr0]) + acc[nt][0];
                const float y01 = __bfloat162float(sm.ysm[t0 + 1][vr0]) + acc[nt][1];
                const float y10 = __bfloat162float(sm.ysm[t0][vr1]) + acc[nt][2];
                const float y11 = __bfloat162float(sm.ysm[t0 + 1][vr1]) + acc[nt][3];
                sm.ysm[t0][vr0] = RZ ? __float2bfloat16_rz(y00) : __float2bfloat16_rn(y00);
                sm.ysm[t0 + 1][vr0] = RZ ? __float2bfloat16_rz(y01) : __float2bfloat16_rn(y01);
                sm.ysm[t0][vr1] = RZ ? __float2bfloat16_rz(y10) : __float2bfloat16_rn(y10);
                sm.ysm[t0 + 1][vr1] = RZ ? __float2bfloat16_rz(y11) : __float2bfloat16_rn(y11);
            }
        }
        __syncthreads();
        // state: S[vr][key] = S[vr][key] * P_end[key] + sum_t d[t][vr] K_tail[t][key] (2 k steps of 16 chunk rows).
        // K_tail's B fragments are loaded straight from global (4 registers per key n-tile, one n-tile at a time)
        // instead of a 10 KiB transposed shared tile; DT is re-read per n-tile from the swizzled smem tile.
        {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
#pragma unroll
                for (int nl = 0; nl < 2; ++nl) {
                    const int key = 16 * warp + 8 * nl + 2 * tl;
                    const float p0 = sm.pend[key], p1 = sm.pend[key + 1];
                    st[mt][nl][0] *= p0; st[mt][nl][1] *= p1;
                    st[mt][nl][2] *= p0; st[mt][nl][3] *= p1;
                }
            }
            // One n-tile of keys at a time: 4 K_tail B-fragment registers instead of 8 keeps the kernel at 128
            // regs with zero stack spills (DT is re-read from smem per n-tile, cheap and conflict-free).
#pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                const int key = 16 * warp + 8 * nl + g;
                const uint32_t b0 = wy_kt_word<OPT>(v, r0, n, head, heads, key, 2 * tl);
                const uint32_t b1 = wy_kt_word<OPT>(v, r0, n, head, heads, key, 2 * tl + 8);
                const uint32_t b2 = wy_kt_word<OPT>(v, r0, n, head, heads, key, 16 + 2 * tl);
                const uint32_t b3 = wy_kt_word<OPT>(v, r0, n, head, heads, key, 24 + 2 * tl);
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
                    uint32_t a0[4], a1[4];
                    a0[0] = *wy_dt_ptr(sm.DT, vr0, tl);
                    a0[1] = *wy_dt_ptr(sm.DT, vr1, tl);
                    a0[2] = *wy_dt_ptr(sm.DT, vr0, tl + 4);
                    a0[3] = *wy_dt_ptr(sm.DT, vr1, tl + 4);
                    a1[0] = *wy_dt_ptr(sm.DT, vr0, 8 + tl);
                    a1[1] = *wy_dt_ptr(sm.DT, vr1, 8 + tl);
                    a1[2] = *wy_dt_ptr(sm.DT, vr0, 12 + tl);
                    a1[3] = *wy_dt_ptr(sm.DT, vr1, 12 + tl);
                    p2_mma_bf16(st[mt][nl], a0, b0, b1);
                    p2_mma_bf16(st[mt][nl], a1, b2, b3);
                }
            }
        }
        // fused gated RMSNorm + k.o input rotation for this chunk's rows (8 warps, 4 rows a warp)
        {
            // Reloaded per chunk (tiny, L1-resident) so these 8 registers are not live across the GEMM/state-update
            // phases; keeps the 2-CTA/SM launch bound at 128 regs with zero stack spills.
            float wt[4];
            ling_load4_bf16(norm_w + lane * 4, wt);
            const __nv_bfloat16* zb = reinterpret_cast<const __nv_bfloat16*>(z);
            float ssuh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (ko_suh) {
                const uint2 us = __ldg(reinterpret_cast<const uint2*>(ko_suh + (size_t)head * D + lane * 4));
                const half2* hs = reinterpret_cast<const half2*>(&us);
                const float2 sa = __half22float2(hs[0]);
                const float2 sb = __half22float2(hs[1]);
                ssuh[0] = sa.x; ssuh[1] = sa.y; ssuh[2] = sb.x; ssuh[3] = sb.y;
            }
            // Keep this row loop rolled: unrolled x4 the four rows' norm/rotation temporaries overlap and push the
            // kernel over the 128-register 2-CTA/SM bound (spilling 16 B); 8 warps hide the latency anyway.
#pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                const int t = warp + rr * 8;
                if (t >= n) continue;
                const int row = r0 + t;
                const size_t off = ((size_t)row * heads + head) * D + lane * 4;
                float x[4];
                {
                    const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&sm.ysm[t][lane * 4]);
                    const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&sm.ysm[t][lane * 4 + 2]);
                    x[0] = __low2float(a0); x[1] = __high2float(a0);
                    x[2] = __low2float(a1); x[3] = __high2float(a1);
                }
                float zf[4];
                ling_load4_bf16(zb + off, zf);
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
                ss = ling_warp_sum(ss);
                const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
                __half2 h[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float o[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int c = 2 * i + e;
                        o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_fast(fast_exp != 0, zf[c]);
                    }
                    h[i] = __floats2half2_rn(o[0], o[1]);
                }
                uint2 uo;
                uo.x = *reinterpret_cast<const unsigned*>(&h[0]);
                uo.y = *reinterpret_cast<const unsigned*>(&h[1]);
                *reinterpret_cast<uint2*>(out + off) = uo;
                if (ko_suh && ko_xh) {
                    float vv4[4];
                    vv4[0] = __half2float(h[0].x);
                    vv4[1] = __half2float(h[0].y);
                    vv4[2] = __half2float(h[1].x);
                    vv4[3] = __half2float(h[1].y);
                    const int col = lane * 4;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) vv4[jj] *= ssuh[jj];
                    gbx::fwht128(vv4, lane);
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) vv4[jj] *= gbx::HAD_SCALE;
                    __half2 q0 = __floats2half2_rn(vv4[0], vv4[1]), q1 = __floats2half2_rn(vv4[2], vv4[3]);
                    uint2 qu;
                    qu.x = *reinterpret_cast<const unsigned*>(&q0);
                    qu.y = *reinterpret_cast<const unsigned*>(&q1);
                    *reinterpret_cast<uint2*>(ko_xh + ((size_t)row * heads + head) * 128 + col) = qu;
                }
            }
        }
        if constexpr (!OPT) __syncthreads();
    }
    const size_t sh = (size_t)D * D;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * sh;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const int key = 16 * warp + 8 * nl + 2 * tl;
            float* p0 = wr + (size_t)vr0 * D + key;
            float* p1 = wr + (size_t)vr1 * D + key;
            if constexpr (OPT) {
                *reinterpret_cast<float2*>(p0) = make_float2(st[mt][nl][0], st[mt][nl][1]);
                *reinterpret_cast<float2*>(p1) = make_float2(st[mt][nl][2], st[mt][nl][3]);
            } else {
                p0[0] = st[mt][nl][0]; p0[1] = st[mt][nl][1];
                p1[0] = st[mt][nl][2]; p1[1] = st[mt][nl][3];
            }
        }
    }
    // ----. commit tail: the conv shift of this head's channels off `raw`, then the grid-wide parity flip (one CTA
    // per head: the self-resetting counter at head_cnt[heads] flips the parity only after every head CTA arrived, so
    // every CTA of the grid has read `parity[slot]`).
    const int conv_dim = 3 * heads * D;
    const int ch_base = head * (conv_dim / heads);
    __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int off_ch = threadIdx.x + 256 * k;
        if (off_ch >= 3 * D) continue;
        const int ch = ch_base + off_ch;
        if (ch >= conv_dim) continue;
        __nv_bfloat16 nw[KEEP];
#pragma unroll
        for (int i = 0; i < KEEP; ++i) {
            const int e = rows + i;
            nw[i] = e < KEEP ? pool[(size_t)e * conv_dim + ch] : raw[(size_t)(e - KEEP) * conv_dim + ch];
        }
#pragma unroll
        for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim + ch] = nw[i];
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + heads, 1);
        if (prev == heads - 1) {
            head_cnt[heads] = 0;
            parity[slot] ^= 1;
        }
    }
}

// ---- Stage-2 V-split (`REXL3_LING_KDA_WY2_VSPLIT=1`, default ON; `=0` rolls back to the 64-CTA kernel) ----------
// The recurrent state S[value][key] updates row-wise in the 128 value rows: d[t][vr], y[t][vr] and S[vr][*] depend
// only on S[vr][*], while the q/k/g planes (the A tile) and P_end are read-only and shared by all value rows. So the
// 128 value rows split across independent CTAs with bit-identical results: VSPLIT = 4 CTAs of DV = 32 value rows
// (grid = (4, heads) = 256 CTAs at heads = 64) replace the 64-CTA grid whose 2-on-16 / 1-on-32-SM imbalance left
// 32 SMs idle for half the kernel. The gated RMSNorm + k.o rotation epilogue needs all 128 values of a row, so the
// split CTAs write the bf16 raw-y rows into `out` (reinterpreted as bf16 scratch, same footprint) and a
// warp-per-row follow-up kernel does the norm/rotation and overwrites `out` with the final fp16 rows.
constexpr int WY2_VSPLIT = 4;
constexpr int WY2_DV = D / WY2_VSPLIT;      // 32 value rows per CTA
constexpr int WY2_MT = WY2_DV / 16;         // 2 m-tiles of 16 value rows

struct WyS2VSmem {
    __nv_bfloat16 Ss[WY2_DV][WY_S2K];   // state copy of this CTA's value slice [local value][key half]
    __nv_bfloat16 A[WY_C][WY_LD];       // W_k then Q_eff: [chunk row][key] (shared read-only across CTAs)
    __nv_bfloat16 ysm[WY_C][WY2_DV];    // staged O_intra slice, then this chunk's bf16 y rows
    __nv_bfloat16 DT[WY2_DV][WY_C];     // d transposed [local value][chunk row], stride 32, XOR-swizzled
    float pend[D];                      // per-key chunk decay P_end
};
static_assert(sizeof(WyS2VSmem) <= 24576, "stage-2 v-split shared memory must stay well under the 48 KiB default carveout");

// Stage one chunk's bf16 tile columns [v0, v0+WY2_DV) from a [row][head][D] plane into a [32][WY2_DV] shared tile.
__device__ __forceinline__ void wy_stage_chunk_tile_vslice(__nv_bfloat16 (*dst)[WY2_DV], const __nv_bfloat16* __restrict__ src,
                                                           int v0, int row0, int head, int heads, int rows, int tid) {
    if (tid < WY_C * (WY2_DV / 8)) {   // 32 rows x 4 uint4 = 128 vectors
        const int t = tid >> 2, vc = (tid & 3) * 8;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + t < rows) {
            const size_t gidx = ((size_t)(row0 + t) * heads + head) * D + v0 + vc;
            u = *reinterpret_cast<const uint4*>(src + gidx);
        }
        *reinterpret_cast<uint4*>(&dst[t][vc]) = u;
    }
}

// Stage U's value slice [v0, v0+WY2_DV) transposed into the swizzled DT tile as bf16 pairs (zero past `rows`).
__device__ __forceinline__ void wy_stage_ut_vslice(__nv_bfloat16 (*dt)[WY_C], const __nv_bfloat16* __restrict__ src,
                                                   int v0, int row0, int head, int heads, int rows, int tid) {
    if (tid >= 64) return;                // 4 value blocks of 8 x 16 row pairs
    const int vr = (tid & 3) * 8;         // local value offset
    const int tword = tid >> 2;           // 0..15 (row pair)
    const int t0 = 2 * tword;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 a = zero, b = zero;
    if (row0 + t0 < rows)
        a = __ldg(reinterpret_cast<const uint4*>(src + ((size_t)(row0 + t0) * heads + head) * D + v0 + vr));
    if (row0 + t0 + 1 < rows)
        b = __ldg(reinterpret_cast<const uint4*>(src + ((size_t)(row0 + t0 + 1) * heads + head) * D + v0 + vr));
    const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lo = (j & 1) ? (aw[j >> 1] >> 16) : (aw[j >> 1] & 0xffffu);
        const uint32_t hi = (j & 1) ? (bw[j >> 1] >> 16) : (bw[j >> 1] & 0xffffu);
        *wy_dt_ptr(dt, vr + j, tword) = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
    }
}

// MT-tile variant of wy_stage_state_half (only this CTA's value slice is staged).
template <int MT>
__device__ __forceinline__ void wy_stage_state_half_mt(__nv_bfloat16 (*Ss)[WY_S2K], const float (&st)[MT][2][4],
                                                       int kh, int warp, int g, int tl) {
    const int j = warp & 3;
    if ((warp >> 2) != kh) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const int lkey = 16 * j + 8 * nl + 2 * tl;
            *reinterpret_cast<uint32_t*>(&Ss[vr0][lkey]) = p2_pack_f2(st[mt][nl][0], st[mt][nl][1]);
            *reinterpret_cast<uint32_t*>(&Ss[vr1][lkey]) = p2_pack_f2(st[mt][nl][2], st[mt][nl][3]);
        }
    }
}

// One n8 chunk-row tile (nt) of out[value][row] for value tile vt, key half kh, in the original k order.
__device__ __forceinline__ void wy_acc_half_vt(float (&acc)[4], const __nv_bfloat16 (*Ss)[WY_S2K],
                                               const __nv_bfloat16 (*A)[WY_LD], int kh, int vt, int nt, int g, int tl) {
    const int vr0 = 16 * vt + g, vr1 = vr0 + 8;
    const int arb = 8 * nt + g;
    const int kbase = kh * 64;
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
        uint32_t a[4];
        a[0] = p2_load32(&Ss[vr0][kk + 2 * tl]);
        a[1] = p2_load32(&Ss[vr1][kk + 2 * tl]);
        a[2] = p2_load32(&Ss[vr0][kk + 2 * tl + 8]);
        a[3] = p2_load32(&Ss[vr1][kk + 2 * tl + 8]);
        const uint32_t b0 = p2_load32(&A[arb][kbase + kk + 2 * tl]);
        const uint32_t b1 = p2_load32(&A[arb][kbase + kk + 2 * tl + 8]);
        p2_mma_bf16(acc, a, b0, b1);
    }
}

template <bool RZ>
__global__ void __launch_bounds__(256, 2) ling_kda_prefill_wy_stage2_vsplit_kernel(
        const float* __restrict__ q, const float* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g_in, const float* __restrict__ /*beta*/, float* S, int* __restrict__ parity,
        int slot, int rows, int heads, __nv_bfloat16* __restrict__ y, const float* __restrict__ z,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __half* __restrict__ out,
        const __nv_bfloat16* __restrict__ raw, __nv_bfloat16* __restrict__ conv_pool, int* __restrict__ head_cnt,
        const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh, int fast_exp) {
    (void)norm_w; (void)eps; (void)ko_suh; (void)ko_xh; (void)fast_exp;
    __shared__ __align__(16) WyS2VSmem sm;
    const int v_blk = blockIdx.x;
    const int head = blockIdx.y;
    const int v0 = v_blk * WY2_DV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tl = lane & 3;
    const int cur = parity[slot] & 1;
    const size_t M = (size_t)rows * heads * D;
    const int vt = warp & 1;          // value tile (16 rows) this warp computes
    const int nt = warp >> 1;         // n8 chunk-row tile (8 rows) this warp computes

    float st[WY2_MT][2][4];
    {
        const size_t sh = (size_t)D * D;
        const float* rd = S + (((size_t)slot * 2 + cur) * heads + head) * sh;
#pragma unroll
        for (int mt = 0; mt < WY2_MT; ++mt) {
            const int vr0 = v0 + 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                const int key = 16 * warp + 8 * nl + 2 * tl;
                const float* p0 = rd + (size_t)vr0 * D + key;
                const float* p1 = rd + (size_t)vr1 * D + key;
                st[mt][nl][0] = p0[0]; st[mt][nl][1] = p0[1];
                st[mt][nl][2] = p1[0]; st[mt][nl][3] = p1[1];
            }
        }
    }
    const int n_chunks = (rows + WY_C - 1) / WY_C;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int r0 = ci * WY_C;
        const int n = min(WY_C, rows - r0);
        wy_stage_chunk_tile(sm.A, reinterpret_cast<const __nv_bfloat16*>(q) + M, r0, head, heads, rows, tid);
        wy_stage_ut_vslice(sm.DT, reinterpret_cast<const __nv_bfloat16*>(k) + M, v0, r0, head, heads, rows, tid);
        if (tid < D)
            sm.pend[tid] = reinterpret_cast<const float*>(y)[((size_t)ci * heads + head) * D + tid];
        wy_stage_state_half_mt<WY2_MT>(sm.Ss, st, 0, warp, g, tl);
        __syncthreads();
        {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_acc_half_vt(acc, sm.Ss, sm.A, 0, vt, nt, g, tl);
            __syncthreads();
            wy_stage_state_half_mt<WY2_MT>(sm.Ss, st, 1, warp, g, tl);
            __syncthreads();
            wy_acc_half_vt(acc, sm.Ss, sm.A, 1, vt, nt, g, tl);
            const int vr0 = 16 * vt + g, vr1 = vr0 + 8;
            const int tword = 4 * nt + tl;
            uint32_t* p0 = wy_dt_ptr(sm.DT, vr0, tword);
            uint32_t* p1 = wy_dt_ptr(sm.DT, vr1, tword);
            const uint32_t u0 = *p0, u1 = *p1;
            const float u00 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u0 & 0xffffu)));
            const float u01 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u0 >> 16)));
            const float u10 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u1 & 0xffffu)));
            const float u11 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(u1 >> 16)));
            *p0 = p2_pack_f2(u00 - acc[0], u01 - acc[1]);
            *p1 = p2_pack_f2(u10 - acc[2], u11 - acc[3]);
        }
        __syncthreads();
        wy_stage_chunk_tile(sm.A, reinterpret_cast<const __nv_bfloat16*>(g_in) + M, r0, head, heads, rows, tid);
        wy_stage_chunk_tile_vslice(sm.ysm, reinterpret_cast<const __nv_bfloat16*>(z) + M, v0, r0, head, heads, rows, tid);
        wy_stage_state_half_mt<WY2_MT>(sm.Ss, st, 0, warp, g, tl);
        __syncthreads();
        {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            wy_acc_half_vt(acc, sm.Ss, sm.A, 0, vt, nt, g, tl);
            __syncthreads();
            wy_stage_state_half_mt<WY2_MT>(sm.Ss, st, 1, warp, g, tl);
            __syncthreads();
            wy_acc_half_vt(acc, sm.Ss, sm.A, 1, vt, nt, g, tl);
            const int vr0 = 16 * vt + g, vr1 = vr0 + 8;
            const int t0 = 8 * nt + 2 * tl;
            const float y00 = __bfloat162float(sm.ysm[t0][vr0]) + acc[0];
            const float y01 = __bfloat162float(sm.ysm[t0 + 1][vr0]) + acc[1];
            const float y10 = __bfloat162float(sm.ysm[t0][vr1]) + acc[2];
            const float y11 = __bfloat162float(sm.ysm[t0 + 1][vr1]) + acc[3];
            sm.ysm[t0][vr0] = RZ ? __float2bfloat16_rz(y00) : __float2bfloat16_rn(y00);
            sm.ysm[t0 + 1][vr0] = RZ ? __float2bfloat16_rz(y01) : __float2bfloat16_rn(y01);
            sm.ysm[t0][vr1] = RZ ? __float2bfloat16_rz(y10) : __float2bfloat16_rn(y10);
            sm.ysm[t0 + 1][vr1] = RZ ? __float2bfloat16_rz(y11) : __float2bfloat16_rn(y11);
        }
        __syncthreads();
        // coalesced copy of this chunk's bf16 y rows into the `out` scratch (128 uint4, threads 0..127)
        {
            __nv_bfloat16* yraw = reinterpret_cast<__nv_bfloat16*>(out);
            if (tid < WY_C * (WY2_DV / 8)) {
                const int t = tid >> 2, vc = (tid & 3) * 8;
                if (t < n) {
                    const size_t o = ((size_t)(r0 + t) * heads + head) * D + v0 + vc;
                    *reinterpret_cast<uint4*>(yraw + o) = *reinterpret_cast<const uint4*>(&sm.ysm[t][vc]);
                }
            }
        }
        // state update: S[vr][key] = S[vr][key] * P_end[key] + sum_t d[t][vr] K_tail[t][key], same k order.
        {
#pragma unroll
            for (int mt = 0; mt < WY2_MT; ++mt) {
#pragma unroll
                for (int nl = 0; nl < 2; ++nl) {
                    const int key = 16 * warp + 8 * nl + 2 * tl;
                    const float p0 = sm.pend[key], p1 = sm.pend[key + 1];
                    st[mt][nl][0] *= p0; st[mt][nl][1] *= p1;
                    st[mt][nl][2] *= p0; st[mt][nl][3] *= p1;
                }
            }
#pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                const int key = 16 * warp + 8 * nl + g;
                const uint32_t b0 = wy_kt_word(v, r0, n, head, heads, key, 2 * tl);
                const uint32_t b1 = wy_kt_word(v, r0, n, head, heads, key, 2 * tl + 8);
                const uint32_t b2 = wy_kt_word(v, r0, n, head, heads, key, 16 + 2 * tl);
                const uint32_t b3 = wy_kt_word(v, r0, n, head, heads, key, 24 + 2 * tl);
#pragma unroll
                for (int mt = 0; mt < WY2_MT; ++mt) {
                    const int vr0 = 16 * mt + g, vr1 = vr0 + 8;
                    uint32_t a0[4], a1[4];
                    a0[0] = *wy_dt_ptr(sm.DT, vr0, tl);
                    a0[1] = *wy_dt_ptr(sm.DT, vr1, tl);
                    a0[2] = *wy_dt_ptr(sm.DT, vr0, tl + 4);
                    a0[3] = *wy_dt_ptr(sm.DT, vr1, tl + 4);
                    a1[0] = *wy_dt_ptr(sm.DT, vr0, 8 + tl);
                    a1[1] = *wy_dt_ptr(sm.DT, vr1, 8 + tl);
                    a1[2] = *wy_dt_ptr(sm.DT, vr0, 12 + tl);
                    a1[3] = *wy_dt_ptr(sm.DT, vr1, 12 + tl);
                    p2_mma_bf16(st[mt][nl], a0, b0, b1);
                    p2_mma_bf16(st[mt][nl], a1, b2, b3);
                }
            }
        }
        __syncthreads();
    }
    const size_t sh = (size_t)D * D;
    float* wr = S + (((size_t)slot * 2 + (cur ^ 1)) * heads + head) * sh;
#pragma unroll
    for (int mt = 0; mt < WY2_MT; ++mt) {
        const int vr0 = v0 + 16 * mt + g, vr1 = vr0 + 8;
#pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            const int key = 16 * warp + 8 * nl + 2 * tl;
            float* p0 = wr + (size_t)vr0 * D + key;
            float* p1 = wr + (size_t)vr1 * D + key;
            p0[0] = st[mt][nl][0]; p0[1] = st[mt][nl][1];
            p1[0] = st[mt][nl][2]; p1[1] = st[mt][nl][3];
        }
    }
    // Commit tail: only slice 0 of each head advances the conv shift; every CTA joins the self-resetting parity
    // counter (target heads * WY2_VSPLIT) so parity flips only after every CTA of the grid has read it.
    if (v_blk == 0) {
        const int conv_dim = 3 * heads * D;
        const int ch_base = head * (conv_dim / heads);
        __nv_bfloat16* pool = conv_pool + (size_t)slot * KEEP * conv_dim;
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
            const int off_ch = threadIdx.x + 256 * k2;
            if (off_ch >= 3 * D) continue;
            const int ch = ch_base + off_ch;
            if (ch >= conv_dim) continue;
            __nv_bfloat16 nw[KEEP];
#pragma unroll
            for (int i = 0; i < KEEP; ++i) {
                const int e = rows + i;
                nw[i] = e < KEEP ? pool[(size_t)e * conv_dim + ch] : raw[(size_t)(e - KEEP) * conv_dim + ch];
            }
#pragma unroll
            for (int i = 0; i < KEEP; ++i) pool[(size_t)i * conv_dim + ch] = nw[i];
        }
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(head_cnt + heads, 1);
        if (prev == heads * WY2_VSPLIT - 1) {
            head_cnt[heads] = 0;
            parity[slot] ^= 1;
        }
    }
}

// Stage-2 V-split epilogue: one warp per (row, head) computes the gated RMSNorm + k.o rotation from the bf16 raw-y
// rows the split scan wrote into `out` (reinterpreted as bf16 scratch) and overwrites `out` with the fp16 result.
// Same arithmetic order as the fused epilogue (lane l owns columns 4l..4l+3, ling_warp_sum tree) -> bit-identical.
__global__ void __launch_bounds__(256) ling_kda_wy_stage2_epilogue_kernel(
        const float* __restrict__ z, const __nv_bfloat16* __restrict__ norm_w, float eps, __half* __restrict__ out,
        const __half* __restrict__ ko_suh, __half* __restrict__ ko_xh, int rows, int heads, int fast_exp) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t rowid = (size_t)blockIdx.x * 8 + warp;
    if (rowid >= (size_t)rows * heads) return;
    const int head = (int)(rowid % (size_t)heads);
    float wt[4];
    ling_load4_bf16(norm_w + lane * 4, wt);
    const __nv_bfloat16* zb = reinterpret_cast<const __nv_bfloat16*>(z);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(out);
    float ssuh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ko_suh) {
        const uint2 us = __ldg(reinterpret_cast<const uint2*>(ko_suh + (size_t)head * D + lane * 4));
        const half2* hs = reinterpret_cast<const half2*>(&us);
        const float2 sa = __half22float2(hs[0]);
        const float2 sb = __half22float2(hs[1]);
        ssuh[0] = sa.x; ssuh[1] = sa.y; ssuh[2] = sb.x; ssuh[3] = sb.y;
    }
    const size_t off = rowid * D + lane * 4;
    float x[4];
    {
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(yb + off);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(yb + off + 2);
        x[0] = __low2float(a0); x[1] = __high2float(a0);
        x[2] = __low2float(a1); x[3] = __high2float(a1);
    }
    float zf[4];
    ling_load4_bf16(zb + off, zf);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = ss + x[i] * x[i];
    ss = ling_warp_sum(ss);
    const float rmf = 1.0f / sqrtf(ss / (float)D + eps);
    __half2 h[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float o[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int c = 2 * i + e;
            o[e] = ((x[c] * wt[c]) * rmf) * ling_sigmoid_fast(fast_exp != 0, zf[c]);
        }
        h[i] = __floats2half2_rn(o[0], o[1]);
    }
    uint2 uo;
    uo.x = *reinterpret_cast<const unsigned*>(&h[0]);
    uo.y = *reinterpret_cast<const unsigned*>(&h[1]);
    *reinterpret_cast<uint2*>(out + off) = uo;
    if (ko_suh && ko_xh) {
        float vv4[4];
        vv4[0] = __half2float(h[0].x);
        vv4[1] = __half2float(h[0].y);
        vv4[2] = __half2float(h[1].x);
        vv4[3] = __half2float(h[1].y);
        const int col = lane * 4;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) vv4[jj] *= ssuh[jj];
        gbx::fwht128(vv4, lane);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) vv4[jj] *= gbx::HAD_SCALE;
        __half2 q0 = __floats2half2_rn(vv4[0], vv4[1]), q1 = __floats2half2_rn(vv4[2], vv4[3]);
        uint2 qu;
        qu.x = *reinterpret_cast<const unsigned*>(&q0);
        qu.y = *reinterpret_cast<const unsigned*>(&q1);
        *reinterpret_cast<uint2*>(ko_xh + rowid * 128 + col) = qu;
    }
}

// One-time `MaxShared` carveout opt-in for the three WY prefill kernels (function-local static: initialized once, so a
// later CUDA graph capture only reads the flag and never calls `cudaFuncSetAttribute`). Failure is non-fatal: the
// kernels still launch at the driver's default 48 KiB carveout.
static inline bool ling_kda_pf_smem_carveout() {
    if (!ling_kda_pf_max_smem()) return false;
    static int ok = -1;
    if (ok < 0) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage1_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        const cudaError_t e1b = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage1_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        const cudaError_t e2 = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage2_kernel<true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        const cudaError_t e3 = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage2_kernel<false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        const cudaError_t e4 = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage2_kernel<true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        const cudaError_t e5 = cudaFuncSetAttribute(
            (const void*)ling_kda_prefill_wy_stage2_kernel<false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        ok = (e1 == cudaSuccess && e1b == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess &&
              e4 == cudaSuccess && e5 == cudaSuccess) ? 1 : 0;
        (void)cudaGetLastError();
    }
    return ok != 0;
}

GB_EXPORT int gb_ling_kda_prefill_chunk_norm_commit(const float* q, const float* k, const void* v, const float* g,
                                                    const float* beta, float* S, int* parity, int slot, int rows,
                                                    int heads, int rz, void* y, const float* z, const void* norm_w,
                                                    float eps, void* out, const void* raw, void* conv_pool,
                                                    int* head_cnt, void* stream, const void* ko_suh, void* ko_xh) {
    if (rows < 1 || heads < 1 || heads % 4 != 0 || slot < 0) return (int)cudaErrorInvalidValue;
    if ((ko_suh == nullptr) != (ko_xh == nullptr)) return (int)cudaErrorInvalidValue;
    const dim3 grid(D / 64, heads);
    cudaStream_t st = gb_stream(stream);
    const bool opt = ling_kda_prefill_opt();
    const bool bf16 = ling_kda_prefill_bf16();
    // Opt-in 1-CTA VS = 128 tensor-core kernel (REXL3_LING_KDA_PREFILL_MMA=1, default 0): reads the same bf16-packed
    // q/k/g/z layout as the default path below, but with one CTA per head it runs 1 CTA/SM and stalls on a wave-2 tail.
    if (bf16 && ling_kda_prefill_mma()) {
        const dim3 grid_full(1, heads);
        if (rz)
            ling_kda_prefill_chunk_norm_commit_mma_kernel<true><<<grid_full, 256, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y,
                z, (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
        else
            ling_kda_prefill_chunk_norm_commit_mma_kernel<false><<<grid_full, 256, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y,
                z, (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
        return GB_CHECK_LAUNCH();
    }
    // Default C = 32 two-stage WY/UT BF16-MMA path (`ling_kda_prefill_wy`, default ON; `=0` rolls back to the BF16-IO
    // `opt_kernel<64, RZ, true>` below). Needs the bf16-packed q/k/g/z planes and `rows >= 2` so P_end (4 B per channel
    // per chunk) fits in the free `y` buffer (2 B per element per row); at rows = 8192 (chunks = 256) P_end is
    // 4 * 256 = 1024 B/channel vs y's 2 * 8192 = 16384 B/channel (16x headroom), and every chunk loop/grid is a runtime
    // int (no <= 128-chunk or <= 4096-row array/gate anywhere).
    if (bf16 && ling_kda_prefill_wy() && rows >= 2) {
        constexpr int s2_smem = (int)sizeof(WyS2Smem);
        const int n_chunks = (rows + WY_C - 1) / WY_C;
        // Wave 25: head-major grid (heads, n_chunks) so a wave covers all heads of one chunk (contiguous 16 KiB
        // head-strips per row); see the mapping note at the top of ling_kda_prefill_wy_stage1_kernel.
        const dim3 g1((unsigned)heads, (unsigned)n_chunks);
        const dim3 g2((unsigned)heads);
        // Exact IEEE expf in the stage-2 gated-RMSNorm sigmoid by default (REXL3_LING_KDA_WY_FAST_EXP=1 opts
        // the SFU __expf back in for A/B); the 100 KiB MaxShared carveout stays on regardless.
        const int fast_exp = (ling_kda_pf_max_smem() && ling_kda_wy_fast_exp()) ? 1 : 0;
        // Wave 33 stage-1 scaling opt (default OFF; REXL3_LING_KDA_WY1_OPT=1 opts into the packed-ku/kl path).
        const bool wy1_opt = ling_kda_wy1_opt();
        // Wave 33 stage-2 scan micro-opt (default OFF; REXL3_LING_KDA_WY2_OPT=1 opts in).
        const bool wy2_opt = ling_kda_wy2_opt();
        // Default V-split stage 2 (`REXL3_LING_KDA_WY2_VSPLIT=1`): grid = (4, heads) x DV = 32 value rows per CTA,
        // then a warp-per-row epilogue over the bf16 raw-y rows written into `out` as scratch.
        if (ling_kda_wy2_vsplit()) {
            (void)ling_kda_pf_smem_carveout();
            if (wy1_opt)
                ling_kda_prefill_wy_stage1_kernel<true><<<g1, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
            else
                ling_kda_prefill_wy_stage1_kernel<false><<<g1, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
            const int rc1v = GB_CHECK_LAUNCH();
            if (rc1v != 0) return rc1v;
            const dim3 g2v((unsigned)WY2_VSPLIT, (unsigned)heads);
            if (rz)
                ling_kda_prefill_wy_stage2_vsplit_kernel<true><<<g2v, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh, fast_exp);
            else
                ling_kda_prefill_wy_stage2_vsplit_kernel<false><<<g2v, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh, fast_exp);
            const int rc2v = GB_CHECK_LAUNCH();
            if (rc2v != 0) return rc2v;
            const size_t nrow = (size_t)rows * (size_t)heads;
            const dim3 gep((unsigned)((nrow + 7) / 8));
            ling_kda_wy_stage2_epilogue_kernel<<<gep, 256, 0, st>>>(
                z, (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __half*)ko_suh, (__half*)ko_xh,
                rows, heads, fast_exp);
            return GB_CHECK_LAUNCH();
        }
        // One-time dynamic-smem opt-in (function-local static: initialized once, so a later CUDA graph capture only reads
        // the flag and never calls `cudaFuncSetAttribute`). One entry per (RZ, OPT) stage-2 instantiation.
        static const int fit_rz =
            (int)cudaFuncSetAttribute(ling_kda_prefill_wy_stage2_kernel<true, false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, s2_smem);
        static const int fit_rn =
            (int)cudaFuncSetAttribute(ling_kda_prefill_wy_stage2_kernel<false, false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, s2_smem);
        static const int fit_rz_o =
            (int)cudaFuncSetAttribute(ling_kda_prefill_wy_stage2_kernel<true, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, s2_smem);
        static const int fit_rn_o =
            (int)cudaFuncSetAttribute(ling_kda_prefill_wy_stage2_kernel<false, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, s2_smem);
        const int fit_this = rz ? (wy2_opt ? fit_rz_o : fit_rz) : (wy2_opt ? fit_rn_o : fit_rn);
        if (fit_this == 0) {
            (void)ling_kda_pf_smem_carveout();
            // Exact IEEE expf in the stage-2 gated-RMSNorm sigmoid by default (REXL3_LING_KDA_WY_FAST_EXP=1 opts
            // the SFU __expf back in for A/B); the 100 KiB MaxShared carveout stays on regardless.
            if (wy1_opt)
                ling_kda_prefill_wy_stage1_kernel<true><<<g1, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
            else
                ling_kda_prefill_wy_stage1_kernel<false><<<g1, 256, 0, st>>>(
                    q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,
                    (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,
                    (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh);
            const int rc1 = GB_CHECK_LAUNCH();
            if (rc1 != 0) return rc1;
#define LING_KDA_WY2_LAUNCH(RZ_, OPT_)                                                                        \
    ling_kda_prefill_wy_stage2_kernel<RZ_, OPT_><<<g2, 256, (size_t)s2_smem, st>>>(                           \
        q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads, (__nv_bfloat16*)y, z,           \
        (const __nv_bfloat16*)norm_w, eps, (__half*)out, (const __nv_bfloat16*)raw,                           \
        (__nv_bfloat16*)conv_pool, head_cnt, (const __half*)ko_suh, (__half*)ko_xh, fast_exp)
            if (rz) {
                if (wy2_opt) LING_KDA_WY2_LAUNCH(true, true);
                else LING_KDA_WY2_LAUNCH(true, false);
            } else {
                if (wy2_opt) LING_KDA_WY2_LAUNCH(false, true);
                else LING_KDA_WY2_LAUNCH(false, false);
            }
#undef LING_KDA_WY2_LAUNCH
            return GB_CHECK_LAUNCH();
        }
    }
#define LING_KDA_PCC_LAUNCH(RZ_, BF16_)                                                                       \
    ling_kda_prefill_chunk_norm_commit_opt_kernel<64, RZ_, BF16_><<<grid, 128, 0, st>>>(                      \
        q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads,                                 \
        (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, eps, (__half*)out,                                \
        (const __nv_bfloat16*)raw, (__nv_bfloat16*)conv_pool, head_cnt,                                       \
        (const __half*)ko_suh, (__half*)ko_xh)
    if (bf16) {
        // Default BF16-IO path: 2-CTA VS = 64 opt kernel (128 CTAs) reading packed bf16 q/k/g/z (half the DRAM reads).
        if (rz) LING_KDA_PCC_LAUNCH(true, true);
        else LING_KDA_PCC_LAUNCH(false, true);
        return GB_CHECK_LAUNCH();
    }
    if (rz) {
        if (opt) LING_KDA_PCC_LAUNCH(true, false);
        else
            ling_kda_prefill_chunk_norm_commit_kernel<64, true><<<grid, 128, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, eps, (__half*)out,
                (const __nv_bfloat16*)raw, (__nv_bfloat16*)conv_pool, head_cnt,
                (const __half*)ko_suh, (__half*)ko_xh);
    } else {
        if (opt) LING_KDA_PCC_LAUNCH(false, false);
        else
            ling_kda_prefill_chunk_norm_commit_kernel<64, false><<<grid, 128, 0, st>>>(
                q, k, (const __nv_bfloat16*)v, g, beta, S, parity, slot, rows, heads,
                (__nv_bfloat16*)y, z, (const __nv_bfloat16*)norm_w, eps, (__half*)out,
                (const __nv_bfloat16*)raw, (__nv_bfloat16*)conv_pool, head_cnt,
                (const __half*)ko_suh, (__half*)ko_xh);
    }
#undef LING_KDA_PCC_LAUNCH
    return GB_CHECK_LAUNCH();
}
