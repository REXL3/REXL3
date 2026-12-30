// gb-nvcc: --fmad=false
// Ling-3.3-flash CSA (compress-4 weighted-pool indexer + absorbed w_kc/w_vc sparse MLA).
//
// Exact upstream equations (`modeling_bailing_moe_v3_3.py`, Ling-3.3-flash):
//   * `BailingCSAIndexer.__init__` L1009-1028: ratio=4, budget = index_topk/ratio = 512 pools, heads=32, dim=128,
//     rotary_dim = qk_rope_head_dim = 64, interleaved rope (indexer_rope_interleave), k_norm = LayerNorm(128, eps=1e-6) with
//     weight + bias, wk_gate + wk_gate_ape[4,128] (index_weighted_pooling).
//   * `BailingCSAIndexer._rotate` L1030-1037: leading 64 channels rotate, `(2i, 2i+1)` pairs (`apply_rotary_pos_emb_interleave`
//     L983-1000); the remaining 64 channels pass through.
//   * `BailingCSAIndexer._pool` L1047-1058: `logits = wk_gate(x) + wk_gate_ape`, per-dimension softmax over the 4 tokens of
//     the block, `pooled = sum_j softmax_j(logits) * wk(x)_j`, `key = LayerNorm(pooled.to(raw.dtype))`, rotated by the BLOCK's
//     first token's cos/sin.
//   * `BailingCSAIndexer.forward` L1061-1098: `scores[q,h,b] = relu(q[h] . key[b]) * weights_proj(x)[q,h]`, summed over the
//     32 indexer heads; only COMPLETE blocks compete (`complete = all 4 tokens visible`); top-512 complete blocks by score (ties
//     to the lower block index), plus the 0..3 visible tokens of the incomplete trailing block (never inside the budget); dense
//     (no selection) while total visible tokens < (budget + 1) * ratio = 2052.
//   * `BailingMoeV3MultiLatentAttention.forward` L1203-1216: `q_lat = q_pass @ w_kc` (per head 128 -> 512), absorbed query
//     `[q_lat(512) || q_rot(64)]`, key row `[latent(512) || k_rot(64)]`, `scaling = 192^-0.5` (rope_scaling null, L1160-1166),
//     softmax over the selected tokens only with weights rounded to bf16 (L1213), context = weighted sum of the 512-d latent
//     (NOT the rope part), `attn_out = context @ w_vc` (per head 512 -> 128, L1216).
//   * `BailingMoeV3MultiLatentAttention` L1248-1254: head-wise `g_proj` sigmoid gate, `gate = sigmoid(g_proj(x).float())`
//     rounded to bf16, multiplied per head.
//
// Row invariance: every output is a pure function of one row's own inputs and the planes/cache; no atomics in the
// data path (only the shared-memory selection histogram uses shared atomics over the row's own scores); every
// reduction order is fixed by geometry; the selection is exact and index-tie-broken. Score, absorb, attend and
// expand run on BF16 tensor cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, F32 accumulate) with
// fixed k16 chains; the pool / selection kernels stay compiled with --fmad=false and explicit __fadd_rn/__fmul_rn
// so the Rust host oracle (`ling_csa.rs`) reproduces their arithmetic.
#include "common.cuh"
#include <cuda_fp8.h>
#include <math.h>
#include <cstdlib>

namespace {

typedef uint16_t u16;
typedef uint32_t u32;
typedef uint8_t u8;

// Prefill CSA optimizations (multi-row score tiling + barrier merge): default ON, `REXL3_LING_CSA_PREFILL_OPT=0` reverts.
static inline bool ling_csa_prefill_opt() {
    const char* v = getenv("REXL3_LING_CSA_PREFILL_OPT");
    return !(v != nullptr && v[0] == '0');
}
// Wave 21: `ling_csa_attend_kernel`'s 47,616 B static shared memory (2 CTAs/SM = 95,232 B + 2 x 1 KiB reserved =
// 97,280 B) cannot fit GB10's default 48 KiB carveout, so the driver ran 1 CTA/SM (8 warps) despite the
// `__launch_bounds__(256, 2)` register budget. Opting the function into
// `cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared` (100 KiB) restores 2 CTAs/SM.
// Default ON; `REXL3_LING_CSA_ATTEND_MAX_SMEM=0` skips the opt-in and restores the default-carveout launch.
static inline bool ling_csa_attend_max_smem() {
    const char* v = getenv("REXL3_LING_CSA_ATTEND_MAX_SMEM");
    return !(v != nullptr && v[0] == '0');
}

// Wave 22: dynamic-shared-memory 2-stage `cp.async` KV ring (`ling_csa_attend_dbuf_kernel`). The 16-key KV tile is
// staged with `cp.async.cg.shared.global` into a 2-stage ring held in `extern __shared__` dynamic memory
// (47,616 B <= 72 KiB, opted into MaxShared + MaxDynamicSharedMemorySize in the launcher) and launched with the same
// grid/block as `ling_csa_attend_kernel`. The sparse top-k gather for tile t+1 is issued before the QK MMA / online
// softmax / PV MMA of tile t, so its DRAM latency overlaps the tensor-core work. Default ON (`REXL3_LING_CSA_ATTEND_DBUF=0`
// rolls back to the static-shared single-buffered `ling_csa_attend_kernel`).
static inline bool ling_csa_attend_dbuf() {
    const char* v = getenv("REXL3_LING_CSA_ATTEND_DBUF");
    return !(v != nullptr && v[0] == '0');
}

// Opt-in dense multi-row attend prefill kernel: default OFF (the per-row `ling_csa_attend_kernel` already handles the
// dense slices 3x faster in the Wave 5 measurement: 43 ms vs 108-128 ms on 144 dense slices), `REXL3_LING_CSA_ATTEND_DENSE=1`
// enables it for A/B experiments.
static inline bool ling_csa_attend_dense() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("REXL3_LING_CSA_ATTEND_DENSE");
        cached = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return cached != 0;
}

// E4M3 m16n8k32 prefill attend path: opt-in OFF by default (Wave 11 nsys: on-the-fly K/V quantization in the inner loop
// regressed 4K prefill 247.7 -> 364.7 ms vs BF16 cp.async), `REXL3_LING_CSA_ATTEND_FP8=1` enables it for future
// E4M3-KV storage work. Only rows >= ATT8_MIN_ROWS (prefill) take the FP8 kernel; decode keeps BF16.
static inline bool ling_csa_attend_fp8() {
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 890
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("REXL3_LING_CSA_ATTEND_FP8");
        cached = (v != nullptr && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    return cached != 0;
#else
    return false;
#endif
}

// 64-head single-CTA attend kernel: default OFF (=0, the 2-CTA 32-head kernel); `REXL3_LING_CSA_ATTEND_64H=1` opts in.
// Wave-18 live A/B on GB10 measured the 64H single CTA regressing 4K prefill by -130 ms: the 1-CTA schedule drops
// occupancy to 1 CTA/SM, while the 2-CTA 32-head kernel keeps 2 CTAs/SM and restores the 1,149/1,208/1,229 tok/s
// prefill baseline. Dispatch also keeps the 2-CTA path below ATT64_MIN_ROWS: with rows < 2*SM the 64H grid leaves
// SMs idle (e.g. rows=8 sparse measured 1.4x slower).
constexpr int ATT64_MIN_ROWS = 96;
static inline bool ling_csa_attend_64h() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("REXL3_LING_CSA_ATTEND_64H");
        cached = (v != nullptr && v[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

constexpr int CSA_RATIO = 4;         // index_compress_ratio
constexpr int CSA_D = 128;           // index_head_dim
constexpr int CSA_IH = 32;           // index_n_heads
constexpr int CSA_RDIM = 64;         // qk_rope_head_dim (leading rotary channels)
constexpr int CSA_FREQ = 32;         // rotary pairs = CSA_RDIM / 2
constexpr int CSA_HEADS = 64;        // num_attention_heads
constexpr int CSA_LATENT = 512;      // kv_lora_rank
constexpr int CSA_NO = 128;          // qk_nope_head_dim
constexpr int CSA_V = 128;           // v_head_dim
constexpr int CSA_KEY = 576;         // cache row: latent 512 | k_rope 64
constexpr int CSA_QDIM = 192;        // qk_head_dim = 128 + 64
constexpr int CSA_SEL_POOLS = 512;   // index_topk / ratio = 2048 / 4
constexpr int CSA_TOPK = 2048;
constexpr int CSA_K_OUT = 2051;      // 2048 + 3 tail tokens
constexpr int CSA_K_STRIDE = 2056;   // selection row stride (multiple of 4 ints)
// 512 rows per launch (4x wider prefill slices): every kernel indexes rows via size_t/long long, grid y fits 65535,
// and all shared arrays are row-independent, so rows = 512 at kv_len = 262,144 stays in 32-bit range everywhere.
constexpr int CSA_MAX_ROWS = 512;
constexpr int CSA_PAGE_TOKENS = 256;
constexpr int ERR_INVALID = 1;

static_assert(CSA_TOPK == CSA_SEL_POOLS * CSA_RATIO, "geometry");
static_assert(CSA_KEY == CSA_LATENT + CSA_RDIM, "cache row width");
static_assert(CSA_QDIM == CSA_NO + CSA_RDIM, "outer query width");
static_assert(CSA_K_STRIDE >= CSA_K_OUT && CSA_K_STRIDE % 4 == 0, "selection stride");

__device__ __forceinline__ float bf2f(u16 u) { return __uint_as_float((u32)u << 16); }
__device__ __forceinline__ u16 f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

// BF16 tensor-core plumbing (shared with ling_mla_attn.cu's verified m16n8k16 row.col F32 path).
__device__ __forceinline__ u32 csa_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void csa_cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(csa_smem_u32(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void csa_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void csa_wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void csa_ldmatrix4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(csa_smem_u32(p)));
}
__device__ __forceinline__ void csa_ldmatrix4t(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(csa_smem_u32(p)));
}
// Two 8x8 b16 matrices (rows from lanes 0..7 for register 0, lanes 8..15 for register 1; lanes 16..31 ignored).
__device__ __forceinline__ void csa_ldmatrix2(u32 (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(csa_smem_u32(p)));
}
__device__ __forceinline__ void csa_mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void csa_mma0(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}
// E4M3 m16n8k32 tensor-core plumbing (sm_89+): 2x the BF16 m16n8k16 FLOP/instruction and 2x the GB10 tensor-core peak.
// Fragment layout (PTX ISA m16n8k32 e4m3, 4-byte A regs / 2-byte B regs): lane (g = lane>>2, t = lane&3) holds
//   A: a0 = A[g][4t..4t+3], a1 = A[g+8][4t..4t+3], a2 = A[g][16+4t..19+4t], a3 = A[g+8][16+4t..19+4t] (byte i = element i);
//   B: b0 = B[n=g][4t..4t+3], b1 = B[n=g][16+4t..19+4t]  (B col-major: n=g, k along bytes);
//   D: d0,d1 = D[g][2t], D[g][2t+1]; d2,d3 = D[g+8][2t], D[g+8][2t+1].
__device__ __forceinline__ void csa_mma8(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}
__device__ __forceinline__ void csa_mma8z(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}
// Max of the unsigned bf16 magnitudes (sign bit cleared: bf16 magnitude order == u16 order) of 2 packed bf16 values.
__device__ __forceinline__ void csa_maxabs_bf2(u32& mlo, u32& mhi, u32 w) {
    w &= 0x7fff7fffu;
    mlo = max(mlo, w & 0xffffu);
    mhi = max(mhi, w & 0xffff0000u);
}
// Four bf16 values (uint2 = 2 u32) -> four E4M3 bytes (byte 0 = element 0), each multiplied by inv then RNE-saturated.
__device__ __forceinline__ u32 csa_cvt_e4m3x4(uint2 v, float inv) {
    const float2 a = make_float2(__uint_as_float((v.x & 0xffffu) << 16), __uint_as_float(v.x & 0xffff0000u));
    const float2 b = make_float2(__uint_as_float((v.y & 0xffffu) << 16), __uint_as_float(v.y & 0xffff0000u));
    const __nv_fp8x2_storage_t p0 =
        __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(a.x, inv), __fmul_rn(a.y, inv)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 =
        __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(b.x, inv), __fmul_rn(b.y, inv)), __NV_SATFINITE, __NV_E4M3);
    return (u32)p0 | ((u32)p1 << 16);
}
// Two floats -> two E4M3 bytes (low byte = first float).
__device__ __forceinline__ u32 csa_cvt_e4m3x2(float a, float b) {
    return (u32)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ u32 pack2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<u32*>(&v);
}
__device__ __forceinline__ float csa_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// fixed xor-butterfly inclusive scan over 32 lanes (order fixed by the lane geometry).
__device__ __forceinline__ int warp_incl_scan(int v, int lane) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    return v;
}

// Selection CTA width (256 threads: 8 warps, shared histogram of 256 bins).
constexpr int BLK = 256;

// paged row address of token `pos` of `slot` in a [.. PAGE_TOKENS][row_width] plane (the latent/feature block table).
__device__ __forceinline__ long long csa_page_row(const int* block_table, int max_blocks, int slot, int pos) {
    const int blk = block_table[(size_t)slot * max_blocks + pos / CSA_PAGE_TOKENS];
    return (long long)blk * CSA_PAGE_TOKENS + (pos % CSA_PAGE_TOKENS);
}

// fp32 order key for the selection bisection (finite scores only; -0 == +0, monotonic).
__device__ __forceinline__ u32 csa_order_key(float f) {
    u32 u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ----------------------------------------------------------------------------------------------------------------
// Speculative-tree contract helpers (locked contract: rows in [2..=8], n_seq == 1, root = node 0, topological order
// 0 <= parent[r] < r). The three packed 64-bit words carry one byte per node / winning-path slot:
//   * `anc_mask` byte r: bit j set iff 0 <= j <= r is on the root-to-r path (always bits 0 and r);
//   * `tree_depths` byte r: depth[r] in 0..7 (distance from root 0; node r's RoPE position is `base_pos + depth[r]`);
//   * `win_path` byte i: row index of the i-th accepted tree node (strictly increasing, win_path[0] == 0, so
//     win_path[i] >= i and the in-place compaction copy base_pos + win_path[i] -> base_pos + i is race-free).
// Tree node r ALWAYS lives in cache slot `base_pos + r` (siblings at the same depth have the SAME RoPE position but
// DISTINCT cache rows; nothing ever collides on the RoPE position).
__device__ __forceinline__ int csa_tree_byte(uint64_t packed, int idx) {
    return (int)((packed >> (8 * idx)) & 0xFFull);
}
__device__ __forceinline__ int csa_tree_depth(uint64_t tree_depths, int r) { return csa_tree_byte(tree_depths, r); }
__device__ __forceinline__ u32 csa_tree_anc(uint64_t anc_mask, int r) { return (u32)csa_tree_byte(anc_mask, r); }
__device__ __forceinline__ int csa_tree_anc_count(u32 bits) {
    int n = 0;
    for (int b = 0; b < 8; ++b) n += (int)((bits >> b) & 1u);
    return n;
}
// Node index of the k-th (0-based, ascending) set bit of an 8-bit ancestor mask = the k-th node of the root-to-r path.
__device__ __forceinline__ int csa_tree_anc_nth(u32 bits, int k) {
    for (int j = 0; j < 8; ++j) {
        if ((bits >> j) & 1u) {
            if (k == 0) return j;
            --k;
        }
    }
    return -1;
}

// ----------------------------------------------------------------------------------------------------------------
// 1. Raw indexer feature write: wk(x) and wk_gate(x) rows into their paged planes at the rows' token positions.
//    Reuse rung 1: this is a plain copy of the linear projections' output rows; no existing kernel writes two named
//    planes by (slot, pos), and every CSA layer has its own planes, so it stays family-local.
__global__ void __launch_bounds__(CSA_D) ling_csa_feat_put_kernel(const u16* __restrict__ wk_rows, const u16* __restrict__ wkg_rows,
                                                                 const int* __restrict__ block_table, int max_blocks,
                                                                 const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                                 int rows, u16* __restrict__ wk_plane, u16* __restrict__ wkg_plane) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (r >= rows) return;
    const int pos = row_pos[r];
    if (pos < 0) return;
    const int slot = row_slot[r];
    if (block_table[(size_t)slot * max_blocks + pos / CSA_PAGE_TOKENS] < 0) return;
    const long long row = csa_page_row(block_table, max_blocks, slot, pos);
    wk_plane[row * CSA_D + d] = wk_rows[(size_t)r * CSA_D + d];
    wkg_plane[row * CSA_D + d] = wkg_rows[(size_t)r * CSA_D + d];
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Compress-4 weighted pool (`_pool`, L1047-1058): one block per row that completes a block (pos % 4 == 3).
//    softmax over the 4 tokens per dim in fp32 (member order), weighted sum, bf16 round, LayerNorm (two-pass fp32,
//    biased var, eps, weight+bias), then interleaved RoPE on the leading 64 dims with the block's FIRST token cos/sin.
//    Reuse rung 1: the upstream pool equation is unique to Ling-3.3 CSA (softmax gate over the block, then LN, then
//    rope); no existing pooling kernel has that order.
__global__ void __launch_bounds__(CSA_D) ling_csa_pool_kernel(const u16* __restrict__ wk_plane, const u16* __restrict__ wkg_plane,
                                                              const float* __restrict__ ape, const u16* __restrict__ ln_w,
                                                              const u16* __restrict__ ln_b, const float* __restrict__ inv_freq,
                                                              const int* __restrict__ block_table, int max_blocks,
                                                              const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                              int rows, int pool_slot_stride, int max_pools, u16* __restrict__ pool) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (r >= rows) return;
    const int pos = row_pos[r];
    if (pos < 0 || ((pos + 1) % CSA_RATIO) != 0) return;
    const int slot = row_slot[r];
    const int p = (pos + 1) / CSA_RATIO - 1;
    if (p >= max_pools) return;
    const int tok0 = p * CSA_RATIO;
    __shared__ float xs[CSA_D], ys[CSA_D];
    __shared__ float mean_s, rstd_s;
    float g[CSA_RATIO], k[CSA_RATIO];
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) {
        const int t = tok0 + j;
        if (block_table[(size_t)slot * max_blocks + t / CSA_PAGE_TOKENS] < 0) return;
        const long long row = csa_page_row(block_table, max_blocks, slot, t);
        g[j] = __fadd_rn(bf2f(wkg_plane[row * CSA_D + d]), ape[j * CSA_D + d]);
        k[j] = bf2f(wk_plane[row * CSA_D + d]);
    }
    const float m = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3]));
    float e[CSA_RATIO], s = 0.f;
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) {
        e[j] = expf(__fsub_rn(g[j], m));
        s = __fadd_rn(s, e[j]);
    }
    float pooled = 0.f;
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) pooled = __fadd_rn(pooled, __fmul_rn(__fdiv_rn(e[j], s), k[j]));
    // pooled.to(raw.dtype): one bf16 rounding before the LayerNorm, as upstream L1057
    const float x = bf2f(f2bf(pooled));

    xs[d] = x;
    __syncthreads();
    // fixed-order two-pass LayerNorm statistics on thread 0 (row invariant, matches the host oracle's ascending sums)
    if (d == 0) {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < CSA_D; ++i) sum = __fadd_rn(sum, xs[i]);
        const float mean = __fmul_rn(sum, 1.0f / (float)CSA_D);
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < CSA_D; ++i) {
            const float dd = __fsub_rn(xs[i], mean);
            sq = __fadd_rn(sq, __fmul_rn(dd, dd));
        }
        const float var = __fmul_rn(sq, 1.0f / (float)CSA_D);
        mean_s = mean;
        rstd_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, 1e-6f)));
    }
    __syncthreads();
    const float mean = mean_s, rstd = rstd_s;
    ys[d] = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xs[d], mean), rstd), bf2f(ln_w[d])), bf2f(ln_b[d]));
    __syncthreads();

    // interleaved RoPE on the leading CSA_RDIM channels, cos/sin of the block's FIRST token (L1050, L1058).
    u16* prow = pool + ((size_t)slot * pool_slot_stride + p) * CSA_D;
    if (d < CSA_FREQ) {
        // thread i writes the pair (2i, 2i+1)
        const int i = d;
        const double angle = (double)tok0 * (double)inv_freq[i];
        const float c = (float)cos(angle), sn = (float)sin(angle);
        const float a = ys[2 * i], b = ys[2 * i + 1];
        prow[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, sn)));
        prow[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, sn)));
    } else if (d >= CSA_RDIM) {
        prow[d] = f2bf(ys[d]);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3. Block scoring (`forward` L1088-1089): one CTA per (row, P_TILE = 64 consecutive pools), 128 threads.
//    Shared-Q multi-pool BF16 tensor-core kernel: q[32][128] (8 KiB) and the 64-pool key tile (16 KiB) are staged
//    once via 16-byte vector loads, then 32 heads x 64 pools x 128 dims are contracted with m16n8k16 row.col MMAs
//    (F32 accumulate). Warp wid owns head tile mi = wid>>1 (16 heads) and pool half nhalf = wid&1 (32 pools), so
//    every pool is scored by exactly one warp pair; relu(dot)*w is reduced over the 16 heads of each tile by an
//    xor butterfly over the 8 row groups and the two head tiles are added in smem.
//    score = sum_h relu(q[h] . key) * weights_proj(x)[h], summed in a fixed deterministic tree.
//    Incomplete pools (4p + 3 > pos) are masked to -inf so they never enter the top-512 budget (L1092-1094).
//    When `skip_dense` is set, dense rows (pos+1 < 2052) and incomplete pools are not computed/written at all:
//    ling_csa_select_kernel never reads them (it only reads complete pools 0..(pos+1)/4-1).
//    Reuse rung 1: relu(q.k) * w over 32 heads summed into one pool score is the Ling-3.3 indexer's own equation.
constexpr int SC_P_TILE = 64;
constexpr int SC_PAD = CSA_D + 8;  // 136 halves = 272 B: ldmatrix rows stay 16-byte aligned and bank-spread
constexpr int SC_BLK = 128;

__global__ void __launch_bounds__(SC_BLK) ling_csa_score_kernel(const u16* __restrict__ q, const float* __restrict__ w,
                                                               const u16* __restrict__ pool, int pool_slot_stride,
                                                               int n_pools_max, int s_stride,
                                                               const int* __restrict__ row_slot,
                                                               const int* __restrict__ row_pos, int rows, int skip_dense,
                                                               float* __restrict__ scores) {
    const int p0 = blockIdx.x * SC_P_TILE;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= rows || p0 >= n_pools_max) return;
    const int slot = row_slot[r];
    const int pos = row_pos[r];
    auto mask_out = [&]() {
        if (tid < SC_P_TILE) {
            const int p = p0 + tid;
            if (p < n_pools_max) scores[(size_t)r * s_stride + p] = -INFINITY;
        }
    };
    if (slot < 0 || pos < 0) {
        mask_out();
        return;
    }
    if (skip_dense && (pos + 1) < (CSA_SEL_POOLS + 1) * CSA_RATIO) return;
    if (p0 * CSA_RATIO + CSA_RATIO - 1 > pos) {
        if (!skip_dense) mask_out();
        return;
    }

    __shared__ __align__(16) u16 sq[CSA_IH * SC_PAD];
    __shared__ __align__(16) u16 skt[SC_P_TILE * SC_PAD];
    __shared__ float spart[2][SC_P_TILE];

    const int lane = tid & 31, wid = tid >> 5;
    const int g = lane >> 2, t = lane & 3, mt = lane >> 3;
    const int mi = wid >> 1, nhalf = wid & 1;

    // Stage q[r][32][128]: 4 threads per head, 16-byte vector loads.
    {
        const int hq = tid >> 2, sub = tid & 3;
        const u16* qrow = q + ((size_t)r * CSA_IH + hq) * CSA_D;
#pragma unroll
        for (int c8 = sub; c8 < CSA_D / 8; c8 += 4) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(qrow + c8 * 8));
            *reinterpret_cast<uint4*>(sq + hq * SC_PAD + c8 * 8) = v;
        }
    }
    // Stage the 64-pool key tile: 2 threads per pool, complete pools only (incomplete rows are zero-filled).
    {
        const int pl = tid >> 1, sub = tid & 1;
        const int gp = p0 + pl;
        const bool comp = (gp < n_pools_max) && (gp * CSA_RATIO + CSA_RATIO - 1 <= pos);
        const u16* krow = comp ? pool + ((size_t)slot * pool_slot_stride + gp) * CSA_D : pool;
#pragma unroll
        for (int c8 = sub; c8 < CSA_D / 8; c8 += 2) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (comp) v = __ldg(reinterpret_cast<const uint4*>(krow + c8 * 8));
            *reinterpret_cast<uint4*>(skt + pl * SC_PAD + c8 * 8) = v;
        }
    }
    __syncthreads();

    u32 qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        csa_ldmatrix4(qa[k], sq + (mi * 16 + (lane & 15)) * SC_PAD + 16 * k + (lane >> 4) * 8);

    float s[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[i][e] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nabs = nhalf * 4 + 2 * j;
            u32 b[4];
            csa_ldmatrix4(b, skt + (8 * (nabs + (mt >> 1)) + (lane & 7)) * SC_PAD + 16 * k + (mt & 1) * 8);
            if (k == 0) {
                csa_mma0(s[2 * j], qa[k], b[0], b[1]);
                csa_mma0(s[2 * j + 1], qa[k], b[2], b[3]);
            } else {
                csa_mma(s[2 * j], qa[k], b[0], b[1]);
                csa_mma(s[2 * j + 1], qa[k], b[2], b[3]);
            }
        }
    }

    const float wg = __ldg(w + (size_t)r * CSA_IH + mi * 16 + g);
    const float wg8 = __ldg(w + (size_t)r * CSA_IH + mi * 16 + g + 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float r0 = s[i][0] > 0.f ? s[i][0] : 0.f;
        const float r1 = s[i][1] > 0.f ? s[i][1] : 0.f;
        const float r2 = s[i][2] > 0.f ? s[i][2] : 0.f;
        const float r3 = s[i][3] > 0.f ? s[i][3] : 0.f;
        float u0 = __fmaf_rn(r2, wg8, __fmul_rn(r0, wg));
        float u1 = __fmaf_rn(r3, wg8, __fmul_rn(r1, wg));
#pragma unroll
        for (int m = 4; m <= 16; m <<= 1) {
            u0 = __fadd_rn(u0, __shfl_xor_sync(0xffffffffu, u0, m));
            u1 = __fadd_rn(u1, __shfl_xor_sync(0xffffffffu, u1, m));
        }
        if (g == 0) {
            spart[mi][nhalf * 32 + i * 8 + 2 * t] = u0;
            spart[mi][nhalf * 32 + i * 8 + 2 * t + 1] = u1;
        }
    }
    __syncthreads();
    if (tid < SC_P_TILE) {
        const int p = p0 + tid;
        if (p < n_pools_max) {
            const bool complete = (p * CSA_RATIO + CSA_RATIO - 1) <= pos;
            if (!skip_dense) {
                scores[(size_t)r * s_stride + p] = complete ? __fadd_rn(spart[0][tid], spart[1][tid]) : -INFINITY;
            } else if (complete) {
                scores[(size_t)r * s_stride + p] = __fadd_rn(spart[0][tid], spart[1][tid]);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3b. Prefill multi-row tiled scoring: Q_TILE = 16 consecutive query rows share each staged 64-pool key tile.
//     Same per-row arithmetic (identical q stage, BF16 m16n8k16 chain, relu*w and butterfly head sum, same write
//     masks), so every score bit is identical to `ling_csa_score_kernel`, but the key plane is read once per 16 rows
//     (16x fewer key DRAM reads) and the grid has 16x fewer CTAs (the old grid paid ~0.26 ms of pure CTA dispatch on
//     a 1026-pool-tile grid even when every row was dense). Inactive row tiles return before staging anything.
constexpr int SC_QTILE = 16;

__global__ void __launch_bounds__(SC_BLK) ling_csa_score_prefill_kernel(const u16* __restrict__ q, const float* __restrict__ w,
                                                               const u16* __restrict__ pool, int pool_slot_stride,
                                                               int n_pools_max, int s_stride,
                                                               const int* __restrict__ row_slot,
                                                               const int* __restrict__ row_pos, int rows, int skip_dense,
                                                               float* __restrict__ scores) {
    const int p0 = blockIdx.x * SC_P_TILE;
    const int r0 = blockIdx.y * SC_QTILE;
    const int tid = threadIdx.x;
    if (r0 >= rows || p0 >= n_pools_max) return;
    const int rlast = min(r0 + SC_QTILE, rows);
    int slot0 = -1;
    bool same_slot = true;
    bool any_compute = false;
    for (int r = r0; r < rlast; ++r) {
        const int slot = row_slot[r];
        const int pos = row_pos[r];
        if (slot < 0 || pos < 0) continue;
        if (skip_dense && (pos + 1) < (CSA_SEL_POOLS + 1) * CSA_RATIO) continue;
        if (p0 * CSA_RATIO + CSA_RATIO - 1 > pos) continue;
        any_compute = true;
        if (slot0 < 0) slot0 = slot;
        else if (slot != slot0) same_slot = false;
    }
    if (!any_compute) {
        // Every row of the tile is dense (skip_dense), invalid, or past its pool range: replicate only the old
        // `mask_out` writes (-inf columns) that apply when skip_dense is clear.
        if (!skip_dense && tid < SC_P_TILE) {
            const int p = p0 + tid;
            if (p < n_pools_max) {
                for (int r = r0; r < rlast; ++r) {
                    const int slot = row_slot[r], pos = row_pos[r];
                    const bool maskrow =
                        (slot < 0 || pos < 0) || (p0 * CSA_RATIO + CSA_RATIO - 1 > pos);
                    if (maskrow) scores[(size_t)r * s_stride + p] = -INFINITY;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) u16 sq[CSA_IH * SC_PAD];
    __shared__ __align__(16) u16 skt[SC_P_TILE * SC_PAD];
    __shared__ float spart[2][SC_P_TILE];

    const int lane = tid & 31, wid = tid >> 5;
    const int g = lane >> 2, t = lane & 3, mt = lane >> 3;
    const int mi = wid >> 1, nhalf = wid & 1;

    auto stage_kt = [&](int slot, int pos, bool all_pools) {
        const int pl = tid >> 1, sub = tid & 1;
        const int gp = p0 + pl;
        const bool comp = (gp < n_pools_max) &&
                          (all_pools || (gp * CSA_RATIO + CSA_RATIO - 1 <= pos));
        const u16* krow = comp ? pool + ((size_t)slot * pool_slot_stride + gp) * CSA_D : pool;
#pragma unroll
        for (int c8 = sub; c8 < CSA_D / 8; c8 += 2) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (comp) v = __ldg(reinterpret_cast<const uint4*>(krow + c8 * 8));
            *reinterpret_cast<uint4*>(skt + pl * SC_PAD + c8 * 8) = v;
        }
    };
    auto mask_out = [&](int r) {
        if (tid < SC_P_TILE) {
            const int p = p0 + tid;
            if (p < n_pools_max) scores[(size_t)r * s_stride + p] = -INFINITY;
        }
    };

    if (same_slot) {
        stage_kt(slot0, 0, true);
        __syncthreads();
    }

    for (int r = r0; r < rlast; ++r) {
        const int slot = row_slot[r];
        const int pos = row_pos[r];
        if (slot < 0 || pos < 0) {
            mask_out(r);
            continue;
        }
        if (skip_dense && (pos + 1) < (CSA_SEL_POOLS + 1) * CSA_RATIO) continue;
        if (p0 * CSA_RATIO + CSA_RATIO - 1 > pos) {
            if (!skip_dense) mask_out(r);
            continue;
        }
        if (!same_slot) stage_kt(slot, pos, false);
        // Stage q[r][32][128]: 4 threads per head, 16-byte vector loads.
        {
            const int hq = tid >> 2, sub = tid & 3;
            const u16* qrow = q + ((size_t)r * CSA_IH + hq) * CSA_D;
#pragma unroll
            for (int c8 = sub; c8 < CSA_D / 8; c8 += 4) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(qrow + c8 * 8));
                *reinterpret_cast<uint4*>(sq + hq * SC_PAD + c8 * 8) = v;
            }
        }
        __syncthreads();

        u32 qa[8][4];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            csa_ldmatrix4(qa[k], sq + (mi * 16 + (lane & 15)) * SC_PAD + 16 * k + (lane >> 4) * 8);

        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[i][e] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nabs = nhalf * 4 + 2 * j;
                u32 b[4];
                csa_ldmatrix4(b, skt + (8 * (nabs + (mt >> 1)) + (lane & 7)) * SC_PAD + 16 * k + (mt & 1) * 8);
                if (k == 0) {
                    csa_mma0(s[2 * j], qa[k], b[0], b[1]);
                    csa_mma0(s[2 * j + 1], qa[k], b[2], b[3]);
                } else {
                    csa_mma(s[2 * j], qa[k], b[0], b[1]);
                    csa_mma(s[2 * j + 1], qa[k], b[2], b[3]);
                }
            }
        }

        const float wg = __ldg(w + (size_t)r * CSA_IH + mi * 16 + g);
        const float wg8 = __ldg(w + (size_t)r * CSA_IH + mi * 16 + g + 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float r0v = s[i][0] > 0.f ? s[i][0] : 0.f;
            const float r1v = s[i][1] > 0.f ? s[i][1] : 0.f;
            const float r2v = s[i][2] > 0.f ? s[i][2] : 0.f;
            const float r3v = s[i][3] > 0.f ? s[i][3] : 0.f;
            float u0 = __fmaf_rn(r2v, wg8, __fmul_rn(r0v, wg));
            float u1 = __fmaf_rn(r3v, wg8, __fmul_rn(r1v, wg));
#pragma unroll
            for (int m = 4; m <= 16; m <<= 1) {
                u0 = __fadd_rn(u0, __shfl_xor_sync(0xffffffffu, u0, m));
                u1 = __fadd_rn(u1, __shfl_xor_sync(0xffffffffu, u1, m));
            }
            if (g == 0) {
                spart[mi][nhalf * 32 + i * 8 + 2 * t] = u0;
                spart[mi][nhalf * 32 + i * 8 + 2 * t + 1] = u1;
            }
        }
        __syncthreads();
        if (tid < SC_P_TILE) {
            const int p = p0 + tid;
            if (p < n_pools_max) {
                const bool complete = (p * CSA_RATIO + CSA_RATIO - 1) <= pos;
                if (!skip_dense) {
                    scores[(size_t)r * s_stride + p] = complete ? __fadd_rn(spart[0][tid], spart[1][tid]) : -INFINITY;
                } else if (complete) {
                    scores[(size_t)r * s_stride + p] = __fadd_rn(spart[0][tid], spart[1][tid]);
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. Exact top-512 pool selection (`forward` L1074-1097): one block per row, 256 threads.
//    Sparse rows find the exact k-th largest 32-bit fp32 order key with a 4-pass 8-bit MSB radix histogram
//    (256 shared bins per pass, 4 passes instead of 32 bisection rounds); each pass also yields the exact count
//    of keys strictly above the chosen byte, so the final pass gives both the threshold `thresh` and the exact
//    number of ties still to take (`n_eq_take = k - n_gt`). Emission then walks the row in tiled 2048-pool chunks
//    (8 pools per thread) with a packed (above, equal) block prefix scan and writes each selected pool's 4 tokens
//    in ascending pool order, ties to the lowest pool index. The 0..3 tail tokens of the incomplete trailing block
//    are always kept, OUTSIDE the budget. A dense row (pos + 1 < 2052) has meta = (0, 0) and reads every key 0..pos.
//    Reuse rung 1: exact index-tie-broken selection with the tail rule is CSA's contract; the DSA top-512 selector
//    (dsa_select.cu) has a different score dtype and tail rule.
__global__ void __launch_bounds__(BLK) ling_csa_select_kernel(const float* __restrict__ scores, int s_stride,
                                                              const int* __restrict__ row_pos, int rows, int* __restrict__ out,
                                                              int* __restrict__ meta) {
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows) return;
    const int pos = row_pos[r];
    const float* row = scores + (size_t)r * s_stride;
    int* orow = out + (size_t)r * CSA_K_STRIDE;
    __shared__ int hist[256];
    __shared__ int sb, sgtb;
    __shared__ int wsum[BLK / 32], wpre[BLK / 32], tile_total;
    if (pos < 0) {
        if (t == 0) {
            meta[2 * r] = 0;
            meta[2 * r + 1] = 0;
        }
        return;
    }
    // upstream L1070: total < (budget + 1) * ratio -> dense, every visible token kept
    const bool dense = (pos + 1) < (CSA_SEL_POOLS + 1) * CSA_RATIO;
    if (dense) {
        if (t == 0) {
            meta[2 * r] = 0;
            meta[2 * r + 1] = 0;
        }
        return;
    }
    const int T = (pos + 1) / CSA_RATIO;      // complete pools
    const int tail = (pos + 1) % CSA_RATIO;   // visible tokens of the incomplete block
    const int k = CSA_SEL_POOLS < T ? CSA_SEL_POOLS : T;
    const bool all_take = T <= k;
    u32 thresh = 0;
    int n_eq_take = 0;
    if (!all_take) {
        u32 prefix = 0, highmask = 0;
        int rem = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            for (int i = t; i < T; i += BLK) {
                const u32 key = csa_order_key(row[i]);
                if ((key & highmask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffu], 1);
            }
            __syncthreads();
            if (t == 0) {
                int cum = 0, bb = 0, gtb = 0;
                for (int b = 255; b >= 0; --b) {
                    const int c = hist[b];
                    if (cum + c >= rem) {
                        bb = b;
                        gtb = cum;
                        break;
                    }
                    cum += c;
                }
                sb = bb;
                sgtb = gtb;
            }
            __syncthreads();
            const int bb = sb, gtb = sgtb;
            prefix |= ((u32)bb << shift);
            rem -= gtb;
            highmask |= (0xffu << shift);
        }
        thresh = prefix;
        n_eq_take = rem;
    }
    // ---- index-ordered emission: 2048 pools a tile, 8 pools a thread, packed (gt, eq) block scan
    const int lane = t & 31, warp = t >> 5;
    constexpr int EPT = 8;
    constexpr int TILE = BLK * EPT;
    const int ntiles = (T + TILE - 1) / TILE;
    int gt_base = 0, eq_base = 0;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int i0 = tile * TILE + t * EPT;
        u32 keys[EPT];
        if (i0 + EPT <= T && ((reinterpret_cast<size_t>(row + i0) & 15u) == 0)) {
            const float4 a = *reinterpret_cast<const float4*>(row + i0);
            const float4 b = *reinterpret_cast<const float4*>(row + i0 + 4);
            keys[0] = csa_order_key(a.x);
            keys[1] = csa_order_key(a.y);
            keys[2] = csa_order_key(a.z);
            keys[3] = csa_order_key(a.w);
            keys[4] = csa_order_key(b.x);
            keys[5] = csa_order_key(b.y);
            keys[6] = csa_order_key(b.z);
            keys[7] = csa_order_key(b.w);
        } else {
#pragma unroll
            for (int e = 0; e < EPT; ++e) keys[e] = (i0 + e < T) ? csa_order_key(row[i0 + e]) : 0u;
        }
        unsigned gtm = 0, eqm = 0;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (i0 + e < T) {
                if (all_take || keys[e] > thresh) gtm |= 1u << e;
                else if (keys[e] == thresh) eqm |= 1u << e;
            }
        }
        const int packed = __popc(gtm) | (__popc(eqm) << 16);
        const int incl = warp_incl_scan(packed, lane);
        if (lane == 31) wsum[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            const int x = lane < (BLK / 32) ? wsum[lane] : 0;
            const int wi = warp_incl_scan(x, lane);
            if (lane < (BLK / 32)) wpre[lane] = wi - x;
            if (lane == (BLK / 32) - 1) tile_total = wi;
        }
        __syncthreads();
        const int excl = wpre[warp] + incl - packed;
        int gt_before = gt_base + (excl & 0xffff);
        int eq_before = eq_base + (excl >> 16);
        if (gtm | eqm) {
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if ((gtm >> e) & 1u) {
                    const int eq_used = eq_before < n_eq_take ? eq_before : n_eq_take;
                    const int pos_out = gt_before + eq_used;
                    const int id = (i0 + e) * CSA_RATIO;
                    *reinterpret_cast<int4*>(orow + pos_out * CSA_RATIO) = make_int4(id, id + 1, id + 2, id + 3);
                    ++gt_before;
                } else if ((eqm >> e) & 1u) {
                    if (eq_before < n_eq_take) {
                        const int pos_out = gt_before + eq_before;
                        const int id = (i0 + e) * CSA_RATIO;
                        *reinterpret_cast<int4*>(orow + pos_out * CSA_RATIO) = make_int4(id, id + 1, id + 2, id + 3);
                    }
                    ++eq_before;
                }
            }
        }
        gt_base += tile_total & 0xffff;
        eq_base += tile_total >> 16;
    }
    __syncthreads();
    int found = gt_base + (eq_base < n_eq_take ? eq_base : n_eq_take);
    if (found > k) found = k;
    const int first = found * CSA_RATIO;
    for (int i = t; i < CSA_K_STRIDE - first; i += BLK) orow[first + i] = i < tail ? T * CSA_RATIO + i : -1;
    if (t == 0) {
        meta[2 * r] = 1;
        meta[2 * r + 1] = first + tail;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4b. Tree-safe prefix selection (`ling_csa_select_tree_kernel`): the EXACT selection kernel above over a scalar
//     committed-prefix position `pos` (all tree rows share the committed prefix selection; the per-row ancestor
//     window is appended by `ling_csa_attend_tree_kernel`). A caller verifying at `base_pos` passes
//     `pos = base_pos - 1`, so the selected pools are exactly the pools complete in the committed prefix (4p + 3 <
//     base_pos), the tail is the `base_pos % 4` committed tokens of the straddling pool, and a dense prefix
//     (`base_pos < 2052`) returns meta = (0, 0) so the tree attend reads tokens 0..base_pos-1 densely.
//     Reuse rung 1: same contract and emission order as `ling_csa_select_kernel`, only the position source differs.
template <bool META_DEV>
__global__ void __launch_bounds__(BLK) ling_csa_select_tree_kernel(const float* __restrict__ scores, int s_stride,
                                                                   int pos_s, int rows, int* __restrict__ out,
                                                                   int* __restrict__ meta,
                                                                   const uint64_t* __restrict__ tree_meta) {
    // CUDA-graph-safe `_dev` path: pos = base_pos - 1, with base_pos = high 32 bits of `tree_meta[3]`.
    const int pos = META_DEV ? (int)(uint32_t)(__ldg(&tree_meta[3]) >> 32) - 1 : pos_s;
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows) return;
    const float* row = scores + (size_t)r * s_stride;
    int* orow = out + (size_t)r * CSA_K_STRIDE;
    __shared__ int hist[256];
    __shared__ int sb, sgtb;
    __shared__ int wsum[BLK / 32], wpre[BLK / 32], tile_total;
    if (pos < 0) {
        if (t == 0) {
            meta[2 * r] = 0;
            meta[2 * r + 1] = 0;
        }
        return;
    }
    const bool dense = (pos + 1) < (CSA_SEL_POOLS + 1) * CSA_RATIO;
    if (dense) {
        if (t == 0) {
            meta[2 * r] = 0;
            meta[2 * r + 1] = 0;
        }
        return;
    }
    const int T = (pos + 1) / CSA_RATIO;
    const int tail = (pos + 1) % CSA_RATIO;
    const int k = CSA_SEL_POOLS < T ? CSA_SEL_POOLS : T;
    const bool all_take = T <= k;
    u32 thresh = 0;
    int n_eq_take = 0;
    if (!all_take) {
        u32 prefix = 0, highmask = 0;
        int rem = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            for (int i = t; i < T; i += BLK) {
                const u32 key = csa_order_key(row[i]);
                if ((key & highmask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffu], 1);
            }
            __syncthreads();
            if (t == 0) {
                int cum = 0, bb = 0, gtb = 0;
                for (int b = 255; b >= 0; --b) {
                    const int c = hist[b];
                    if (cum + c >= rem) {
                        bb = b;
                        gtb = cum;
                        break;
                    }
                    cum += c;
                }
                sb = bb;
                sgtb = gtb;
            }
            __syncthreads();
            const int bb = sb, gtb = sgtb;
            prefix |= ((u32)bb << shift);
            rem -= gtb;
            highmask |= (0xffu << shift);
        }
        thresh = prefix;
        n_eq_take = rem;
    }
    const int lane = t & 31, warp = t >> 5;
    constexpr int EPT = 8;
    constexpr int TILE = BLK * EPT;
    const int ntiles = (T + TILE - 1) / TILE;
    int gt_base = 0, eq_base = 0;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int i0 = tile * TILE + t * EPT;
        u32 keys[EPT];
        if (i0 + EPT <= T && ((reinterpret_cast<size_t>(row + i0) & 15u) == 0)) {
            const float4 a = *reinterpret_cast<const float4*>(row + i0);
            const float4 b = *reinterpret_cast<const float4*>(row + i0 + 4);
            keys[0] = csa_order_key(a.x);
            keys[1] = csa_order_key(a.y);
            keys[2] = csa_order_key(a.z);
            keys[3] = csa_order_key(a.w);
            keys[4] = csa_order_key(b.x);
            keys[5] = csa_order_key(b.y);
            keys[6] = csa_order_key(b.z);
            keys[7] = csa_order_key(b.w);
        } else {
#pragma unroll
            for (int e = 0; e < EPT; ++e) keys[e] = (i0 + e < T) ? csa_order_key(row[i0 + e]) : 0u;
        }
        unsigned gtm = 0, eqm = 0;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (i0 + e < T) {
                if (all_take || keys[e] > thresh) gtm |= 1u << e;
                else if (keys[e] == thresh) eqm |= 1u << e;
            }
        }
        const int packed = __popc(gtm) | (__popc(eqm) << 16);
        const int incl = warp_incl_scan(packed, lane);
        if (lane == 31) wsum[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            const int x = lane < (BLK / 32) ? wsum[lane] : 0;
            const int wi = warp_incl_scan(x, lane);
            if (lane < (BLK / 32)) wpre[lane] = wi - x;
            if (lane == (BLK / 32) - 1) tile_total = wi;
        }
        __syncthreads();
        const int excl = wpre[warp] + incl - packed;
        int gt_before = gt_base + (excl & 0xffff);
        int eq_before = eq_base + (excl >> 16);
        if (gtm | eqm) {
#pragma unroll
            for (int e = 0; e < EPT; ++e) {
                if ((gtm >> e) & 1u) {
                    const int eq_used = eq_before < n_eq_take ? eq_before : n_eq_take;
                    const int pos_out = gt_before + eq_used;
                    const int id = (i0 + e) * CSA_RATIO;
                    *reinterpret_cast<int4*>(orow + pos_out * CSA_RATIO) = make_int4(id, id + 1, id + 2, id + 3);
                    ++gt_before;
                } else if ((eqm >> e) & 1u) {
                    if (eq_before < n_eq_take) {
                        const int pos_out = gt_before + eq_before;
                        const int id = (i0 + e) * CSA_RATIO;
                        *reinterpret_cast<int4*>(orow + pos_out * CSA_RATIO) = make_int4(id, id + 1, id + 2, id + 3);
                    }
                    ++eq_before;
                }
            }
        }
        gt_base += tile_total & 0xffff;
        eq_base += tile_total >> 16;
    }
    __syncthreads();
    int found = gt_base + (eq_base < n_eq_take ? eq_base : n_eq_take);
    if (found > k) found = k;
    const int first = found * CSA_RATIO;
    for (int i = t; i < CSA_K_STRIDE - first; i += BLK) orow[first + i] = i < tail ? T * CSA_RATIO + i : -1;
    if (t == 0) {
        meta[2 * r] = 1;
        meta[2 * r + 1] = first + tail;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 5. Interleaved RoPE on the leading 64 channels (`apply_rotary_pos_emb_interleave` L983-1000): `(2i, 2i+1)` pairs,
//    per-row cos/sin [rows][32]. Reuse rung 1: CSA's query rope layout (leading 64 of 128 indexer dims) is specific.
__global__ void __launch_bounds__(CSA_FREQ) ling_csa_rope_kernel(u16* __restrict__ x, const float* __restrict__ cos_tbl,
                                                                const float* __restrict__ sin_tbl, int rows, int heads, int head_dim) {
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (r >= rows || h >= heads || i >= CSA_FREQ) return;
    u16* row = x + ((size_t)r * heads + h) * head_dim;
    const float a = bf2f(row[2 * i]), b = bf2f(row[2 * i + 1]);
    const float c = cos_tbl[(size_t)r * CSA_FREQ + i], s = sin_tbl[(size_t)r * CSA_FREQ + i];
    row[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    row[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
}

// ----------------------------------------------------------------------------------------------------------------
// 5b. Split the outer query and RoPE its rope slice, fully on device (`forward` L945-959): BF16 `q [rows][64][192]`
//     per head is `[nope(128) || rope(64)]` (`torch.split(q_states, [nope, rope], dim=-1)`); write `q_nope
//     [rows][64][128]` verbatim and `q_rot [rows][64][64]` rotated on the interleaved pairs `(2i, 2i+1)` of the rope
//     slice, with the row's position (`row_pos[r]`) indexing the F32 `[max_pos][32]` cos/sin tables of the mla_gated
//     RopeTables (`cos[pos * 32 + i] = cos(pos * inv_freq[i])`, `inv_freq[i] = theta^(-2i/64)`).
//     Storage of the rotated pair is HALF-SPLIT (`rot[i] = a c - b s`, `rot[32 + i] = b c + a s`), exactly as
//     `mla_gated::kv_prep_rope` writes the cache rope half and `mla_gated`'s `q_rope_kernel` writes `q_rot`; the
//     attention score `q_rot . k_rot` then matches the upstream interleaved-layout score (a common permutation of the
//     64 rope channels leaves the dot product unchanged). A padding row (`pos < 0`) writes zero `q_rot`.
//     Reuse rung 1: the 192-wide `[nope|rope]` head split is CSA's outer-query layout.
__global__ void __launch_bounds__(128) ling_csa_split_q_rope_kernel(const u16* __restrict__ q, const float* __restrict__ cos_tbl,
                                                                    const float* __restrict__ sin_tbl, const int* __restrict__ row_pos,
                                                                    int rows, u16* __restrict__ q_nope, u16* __restrict__ q_rot) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    if (r >= rows || h >= CSA_HEADS) return;
    const u16* qh = q + ((size_t)r * CSA_HEADS + h) * CSA_QDIM;
    u16* nope = q_nope + ((size_t)r * CSA_HEADS + h) * CSA_NO;
    u16* rot = q_rot + ((size_t)r * CSA_HEADS + h) * CSA_RDIM;
    if (t < CSA_NO) nope[t] = qh[t];
    const int pos = row_pos[r];
    if (pos < 0) {
        if (t < CSA_RDIM) rot[t] = 0;
        return;
    }
    if (t < CSA_FREQ) {
        const int i = t;
        const float a = bf2f(qh[CSA_NO + 2 * i]), b = bf2f(qh[CSA_NO + 2 * i + 1]);
        const float c = cos_tbl[(size_t)pos * CSA_FREQ + i], s = sin_tbl[(size_t)pos * CSA_FREQ + i];
        rot[i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
        rot[CSA_FREQ + i] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 5c. Interleaved RoPE from the shared cos/sin table, addressed by each row's device position (`row_pos[r]`), on the
//     leading 64 channels of BF16 `x [rows][heads][head_dim]` in place. Indexer Q (`idx_q`) is rotated with this so
//     no host cos/sin computation or upload is needed per call; the pool keys are rotated with the same interleaved
//     convention (both sides store pairs `(2i, 2i+1)`). A padding row (`pos < 0`) is left unchanged (angle-0 table
//     is the identity), matching the previous `pos.max(0)` behavior.
__global__ void __launch_bounds__(CSA_FREQ) ling_csa_rope_table_kernel(u16* __restrict__ x, const float* __restrict__ cos_tbl,
                                                                      const float* __restrict__ sin_tbl,
                                                                      const int* __restrict__ row_pos, int rows, int heads,
                                                                      int head_dim) {
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (r >= rows || h >= heads || i >= CSA_FREQ) return;
    const int pos = row_pos[r];
    if (pos < 0) return;
    u16* row = x + ((size_t)r * heads + h) * head_dim;
    const float a = bf2f(row[2 * i]), b = bf2f(row[2 * i + 1]);
    const float c = cos_tbl[(size_t)pos * CSA_FREQ + i], s = sin_tbl[(size_t)pos * CSA_FREQ + i];
    row[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    row[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
}

// ----------------------------------------------------------------------------------------------------------------
// 6. Absorb (`forward` L1204): `q_lat[h][c] = sum_{d<128} q_nope[h][d] * w_kc[h][d][c]`, c < 512, ascending d.
//    BF16 tensor-core GEMM (modeled on ling_mla_attn.cu's mma_kernel): one CTA = 16 rows x 128 columns of one head,
//    grid = (ceil(rows/16), 4, 64), 128 threads = 4 warps of 16 rows x 32 columns. K passes are BK=32 in a 3-stage
//    cp.async ring (`uint4`/16-byte transfers) with padded shared rows (A 40, B 136 halves) so every ldmatrix hits
//    distinct banks; the contraction is a fixed ascending k16 chain per 128-k fold block (absorb K=128 has one fold;
//    expand K=512 folds four 128-k blocks with one IEEE fp32 add each, preserving the original ascending order).
//    Shared: 3*16*40*2 + 3*32*136*2 + 64 = 30,016 B. Reuse rung 1: the 3-D w_kc/w_vc head-major layout is CSA's.
constexpr int CSA_BK = 32;
constexpr int CSA_STAGES = 3;
constexpr int CSA_ATHR = 128;
constexpr int CSA_BM = 16;
constexpr int CSA_BN = 128;
constexpr int CSA_APAD = CSA_BK + 8;
constexpr int CSA_BPAD = CSA_BN + 8;
constexpr int CSA_FOLD_K = 128;

template <int K, int N, bool GATED>
__global__ void __launch_bounds__(CSA_ATHR) ling_csa_gemm_kernel(const u16* __restrict__ x, int64_t xs, int head_stride,
                                                                const u16* __restrict__ w, u16* __restrict__ y, int rows,
                                                                const float* __restrict__ gate, int nh) {
    static_assert(K % CSA_FOLD_K == 0 && CSA_FOLD_K % CSA_BK == 0 && N % CSA_BN == 0, "tiling");
    __shared__ __align__(16) u16 sa[CSA_STAGES][CSA_BM * CSA_APAD];
    __shared__ __align__(16) u16 sb[CSA_STAGES][CSA_BK * CSA_BPAD];
    __shared__ float sgate[CSA_BM];
    (void)sgate;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wn = warp;  // columns 32 wn .. 32 wn + 31 (4 warps x 32 = BN = 128)
    const int m0 = blockIdx.x * CSA_BM, n0 = blockIdx.y * CSA_BN, h = blockIdx.z;
    const u16* xh = x + (int64_t)h * head_stride;
    const u16* wh = w + (int64_t)h * K * N;

    if constexpr (GATED) {
        if (tid < CSA_BM) {
            const int rr = m0 + tid;
            float g = 0.f;
            if (rr < rows) {
                g = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__ldg(gate + (size_t)rr * nh + h))));
                g = bf2f(f2bf(g));
            }
            sgate[tid] = g;
        }
        __syncthreads();
    }

    auto load = [&](int stage, int kt) {
        const int k0 = kt * CSA_BK;
        {
            const int r = tid >> 2, c = tid & 3;
            if (tid < CSA_BM * (CSA_BK / 8)) {
                const int gr = m0 + r;
                const bool v = gr < rows;
                csa_cp16(&sa[stage][r * CSA_APAD + c * 8], xh + (int64_t)(v ? gr : 0) * xs + k0 + c * 8, v);
            }
        }
#pragma unroll
        for (int i = tid; i < CSA_BK * (CSA_BN / 8); i += CSA_ATHR) {
            const int kr = i / (CSA_BN / 8), c = i % (CSA_BN / 8);
            csa_cp16(&sb[stage][kr * CSA_BPAD + c * 8], wh + (int64_t)(k0 + kr) * N + n0 + c * 8, true);
        }
    };

    float part[4][4], tot[4][4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            part[nj][e] = 0.0f;
            tot[nj][e] = 0.0f;
        }

    constexpr int KT = K / CSA_BK;
    constexpr int FOLD = CSA_FOLD_K / CSA_BK;
#pragma unroll
    for (int s = 0; s < CSA_STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        csa_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        csa_wait_group<CSA_STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + CSA_STAGES - 1;
            if (nk < KT) load(nk % CSA_STAGES, nk);
            csa_commit();
        }
        const u16* A = sa[kt % CSA_STAGES];
        const u16* B = sb[kt % CSA_STAGES];
#pragma unroll
        for (int kk = 0; kk < CSA_BK; kk += 16) {
            u32 af[4];
            csa_ldmatrix4(af, A + (lane & 15) * CSA_APAD + kk + (lane >> 4) * 8);
            u32 bf[4][2];
#pragma unroll
            for (int nj = 0; nj < 4; nj += 2) {
                const int qq = lane >> 3, jj = lane & 7;
                u32 rr[4];
                csa_ldmatrix4t(rr, B + (kk + (qq & 1) * 8 + jj) * CSA_BPAD + wn * 32 + nj * 8 + (qq >> 1) * 8);
                bf[nj][0] = rr[0];
                bf[nj][1] = rr[1];
                bf[nj + 1][0] = rr[2];
                bf[nj + 1][1] = rr[3];
            }
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) csa_mma(part[nj], af, bf[nj][0], bf[nj][1]);
        }
        if ((kt + 1) % FOLD == 0) {
#pragma unroll
            for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tot[nj][e] = __fadd_rn(tot[nj][e], part[nj][e]);
                    part[nj][e] = 0.0f;
                }
        }
    }
    csa_wait_group<0>();

    const int g = lane >> 2, t = lane & 3;
    const int r0 = m0 + g;
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int col = h * N + n0 + wn * 32 + nj * 8 + 2 * t;
        float v0 = tot[nj][0], v1 = tot[nj][1], v2 = tot[nj][2], v3 = tot[nj][3];
        if constexpr (GATED) {
            const float gate_lo = sgate[g], gate_hi = sgate[g + 8];
            v0 = __fmul_rn(bf2f(f2bf(v0)), gate_lo);
            v1 = __fmul_rn(bf2f(f2bf(v1)), gate_lo);
            v2 = __fmul_rn(bf2f(f2bf(v2)), gate_hi);
            v3 = __fmul_rn(bf2f(f2bf(v3)), gate_hi);
        }
        if (r0 < rows) *reinterpret_cast<u32*>(y + (int64_t)r0 * (nh * N) + col) = pack2(v0, v1);
        if (r0 + 8 < rows) *reinterpret_cast<u32*>(y + (int64_t)(r0 + 8) * (nh * N) + col) = pack2(v2, v3);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7. Absorbed sparse attention (`forward` L1210-1215): grid = (rows, 2), one CTA per (row, 32-head group).
//    GQA-32 BF16 tensor-core tiled online-softmax attention modeled on ling_mla_attn.cu's attn_kernel:
//    * 256 threads = 8 warps; warp w: head tile mi = w>>2 (16 heads of the CTA's 32), latent d-quarter dq = w&3
//      (128 of the 512 latent columns). Grid y=0/1 covers heads 0..31 / 32..63, so the selected/dense KV rows
//      (nkeys <= 2051) are staged ONCE per CTA and read by all 32 heads (instead of 64 CTAs reading the cache twice).
//    * KV tiles of KT=16 keys ([16, 576] BF16, row stride KPAD=584) are double-buffered in static shared memory
//      (2 stages = 36.5 KiB) with cp.async 16-byte copies; token j maps to `tok = sparse ? selrow[j] : j` and
//      `csa_page_row(slot, tok)`, keys past nkeys are zero-filled and masked in the softmax.
//    * QK: Q[32 heads, 576] x K[16 keys, 576]^T via m16n8k16 BF16 MMA (F32 accumulate); each d-quarter warp
//      computes its 128 latent-column partial scores, the four quarters sum in fixed order dq=0..3 through a shared
//      float4 exchange, the rope 64 part is computed once by dq=0 and added last.
//    * Softmax: log2-domain online softmax per head (m, l) with keys in ascending order; attention weights are
//      packed to BF16 (upstream L1213) as the PV A operand; PV accumulates P[32 heads, 16 keys] x V_latent[16,512]
//      with m16n8k16 MMA over each warp's 128 latent output columns; final context = bf16(o / l) (quad-summed l).
//    * Padding rows (pos < 0 or nkeys <= 0) zero this CTA's 32 heads and exit.
//    Never reads the rope part as a value. Shared memory: 47,616 B (static, fits 2 CTAs/SM inside the 100 KiB
//    `MaxShared` carveout opted in below, STACK: 0).
//    Reuse rung 1: gather-by-selection attention over a [latent|k_rope] cache is CSA's sparse contract.
constexpr int ATT_KT = 16;                 // keys a tile
constexpr int ATT_HT = 16;                 // heads an MMA tile
constexpr int ATT_MT = 2;                  // MMA head tiles a CTA (32 heads)
constexpr int ATT_NWQ = 4;                 // d-quarters = warps a head tile
constexpr int ATT_DQ = CSA_LATENT / ATT_NWQ;  // 128 latent columns a warp
constexpr int ATT_TNTHR = 256;
constexpr int ATT_KPAD = CSA_KEY + 8;      // 584 halves: ldmatrix bank spread, 16-byte row alignment
constexpr int ATT_SWAPS = 2;               // key tile stages
constexpr int ATT_SX_F4 = (ATT_KT / 8) * 32;  // 64 float4 per (head tile, d-quarter) score exchange
constexpr int ATT_KV_BYTES = ATT_SWAPS * ATT_KT * ATT_KPAD * 2;  // 37,376 B
constexpr int ATT_SX_BYTES = ATT_MT * ATT_NWQ * ATT_SX_F4 * 16;  //  8,192 B
constexpr int ATT_SR_BYTES = ATT_MT * ATT_SX_F4 * 16;            //  2,048 B
constexpr int ATT_SMEM_BYTES = ATT_KV_BYTES + ATT_SX_BYTES + ATT_SR_BYTES;  // 47,616 B
static_assert(ATT_SMEM_BYTES <= 48 * 1024, "attend static shared exceeds 48 KiB");

// 64-head single-CTA variant (`REXL3_LING_CSA_ATTEND_64H=1`, default OFF; the 2-CTA 32-head kernel is the default):
// one 512-thread CTA covers ALL 64 heads of one query row (`grid = (rows, 1, 1)`). 16 warps = 4 head tiles of 16 heads
// (mi = wid >> 2, 0..3) x 4 latent d-quarters (dq = wid & 3, 0..3). The double-buffered 16-key KV cache tile
// (37,376 B) is staged ONCE and shared by all 64 heads, so the 576-wide latent row (and each sparse top-k index
// gather) is read once per row instead of twice (two 32-head CTAs). Per-warp QK/PV/softmax ownership, k16 chains,
// score exchange order (dq = 0..3 then rope) and log2 online-softmax fold are identical to the 32-head kernel, so the
// outputs are bit-identical. Shared memory is dynamic (57,856 B, opt-in via cudaFuncAttributeMaxDynamicSharedMemorySize
// in the launcher); `__launch_bounds__(512, 1)` keeps the 128-register budget at 16 warps/SM, the same warp residency
// as two 8-warp CTAs. Each head tile's four d-quarter warps exchange scores through their own named barrier
// (`bar.sync 2 + mi, 128`), so a head tile never waits on the other three.
constexpr int ATT64_NTHR = 512;
constexpr int ATT64_NHT = 4;                                                        // 16-head tiles per CTA (64 heads)
constexpr int ATT64_SX_BYTES = ATT64_NHT * ATT_NWQ * ATT_SX_F4 * 16;                // 16,384 B
constexpr int ATT64_SR_BYTES = ATT64_NHT * ATT_SX_F4 * 16;                          //  4,096 B
constexpr int ATT64_SMEM_BYTES = ATT_KV_BYTES + ATT64_SX_BYTES + ATT64_SR_BYTES;    // 57,856 B
static_assert(ATT64_SMEM_BYTES <= 99 * 1024, "attend 64H dynamic shared exceeds sm_121 opt-in cap");

// Dense prefill regime: select marks every row with `pos + 1 < (budget + 1) * ratio` dense (meta = (0, 0)) and every
// row at or past that cutoff sparse. A 16-row query tile whose rows are all valid dense rows of ONE slot shares the
// same contiguous key range 0..max_pos (causal per row), so `ling_csa_attend_prefill_dense_kernel` tiles QT = 16
// query rows per CTA and stages each 16-key cache tile ONCE for all 16 rows (16x less KV traffic than the per-row
// kernel), while preserving the per-warp m16n8k16 fragment ownership, score exchange order (dq = 0..3 then rope) and
// online-softmax fold of `ling_csa_attend_kernel` bit for bit. Opt-in via `REXL3_LING_CSA_ATTEND_DENSE=1` (default OFF:
// the per-row kernel already ran the dense slices ~3x faster in the Wave 5 measurement); the per-row kernel writes
// every row first and this kernel recomputes the dense tiles bit-identically.
constexpr int ATT_QT = 16;                                            // query rows a prefill CTA
constexpr int CSA_DENSE_CUTOFF = (CSA_SEL_POOLS + 1) * CSA_RATIO;     // 2052: dense while pos + 1 < cutoff
static_assert(ATT_QT == ATT_KT, "dense query tile width matches the key tile width");

__device__ __forceinline__ bool csa_dense_tile_ok(const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                  const int* __restrict__ meta, int rows, int r0) {
    if (r0 < 0 || r0 >= rows) return false;
    const int rlast = min(r0 + ATT_QT, rows);
    const int slot0 = row_slot[r0];
    if (slot0 < 0) return false;
    for (int r = r0; r < rlast; ++r) {
        const int pos = row_pos[r];
        if (row_slot[r] != slot0 || pos < 0 || pos + 1 >= CSA_DENSE_CUTOFF || meta[2 * r] != 0) return false;
    }
    return true;
}

__global__ void __launch_bounds__(ATT_TNTHR, 2) ling_csa_attend_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                                                                    const u16* __restrict__ cache, int cache_stride,
                                                                    const int* __restrict__ block_table, int max_blocks,
                                                                    const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                                    const int* __restrict__ sel, int sel_stride,
                                                                    const int* __restrict__ meta, float scale, int rows,
                                                                    u16* __restrict__ out) {
    const int row = blockIdx.x;
    const int hgroup = blockIdx.y;  // 0: heads 0..31, 1: heads 32..63
    if (row >= rows) return;
    __shared__ __align__(16) unsigned char smem_raw[ATT_SMEM_BYTES];
    u16* sKV = reinterpret_cast<u16*>(smem_raw);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES + ATT_SX_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int mi = wid >> 2, dq = wid & 3;  // head tile of the pair, d-quarter
    const int pos = row_pos[row];
    const int2 md = make_int2(meta[2 * row], meta[2 * row + 1]);
    const bool sparse = md.x != 0;
    const int nkeys = sparse ? md.y : (pos >= 0 ? pos + 1 : 0);
    if (pos < 0 || nkeys <= 0) {
        const int base_h = hgroup * (ATT_MT * ATT_HT);
        for (int idx = tid; idx < (ATT_MT * ATT_HT) * CSA_LATENT; idx += ATT_TNTHR) {
            const int hh = idx >> 9, c = idx & (CSA_LATENT - 1);
            out[((size_t)row * CSA_HEADS + base_h + hh) * CSA_LATENT + c] = 0;
        }
        return;
    }
    const int h0 = hgroup * (ATT_MT * ATT_HT) + mi * ATT_HT;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;  // mma row group, column pair, 8-key half
    const int slot = row_slot[row];
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int* selrow = sel + (size_t)row * sel_stride;
    const int total = (nkeys + ATT_KT - 1) / ATT_KT;

    // Stage key tile t (keys t*16 .. t*16+15) into stage st. 16 threads a key: each computes the paged row once
    // and issues its share of the 72 16-byte chunks (5 passes of 16 threads cover 16 keys = 256 threads).
    auto stage = [&](int t, int st) {
        const int j = tid >> 4;    // key in tile 0..15
        const int sub = tid & 15;
        const int jj = t * ATT_KT + j;
        bool in = jj < nkeys;
        const u16* rowbase = cache;
        if (in) {
            const int tok = sparse ? selrow[jj] : jj;
            if (tok >= 0) {
                const int blk = tbl[tok / CSA_PAGE_TOKENS];
                const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
                rowbase = cache + cr * cache_stride;
            } else {
                in = false;
            }
        }
#pragma unroll
        for (int c8 = sub; c8 < CSA_KEY / 8; c8 += 16)
            csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + c8 * 8, rowbase + c8 * 8, in);
    };
    stage(0, 0);
    csa_commit();

    // Q fragments: 16 heads x 128 latent columns of this warp's d-quarter.
    u32 qa[ATT_DQ / 16][4];
    {
        const u16* qrow = q_lat + ((size_t)row * CSA_HEADS + h0) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
        for (int k = 0; k < ATT_DQ / 16; ++k) {
            qa[k][0] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k);
            qa[k][1] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k);
            qa[k][2] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k + 8);
            qa[k][3] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k + 8);
        }
    }
    // rope fragments are loaded per key tile (only dq=0 warps; the 4 KiB q_rot slice is L1-hot), keeping the kernel
    // at 128 registers with zero spills so two CTAs (16 warps) fit one SM.
    const u16* qrow_rot = q_rot + ((size_t)row * CSA_HEADS + h0) * CSA_RDIM + 2 * qd;

    u16* dst0 = out + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
    u16* dst1 = out + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 2 * qd;

    float o[ATT_DQ / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    for (int t = 0; t < total; ++t) {
        csa_wait_group<0>();
        __syncthreads();  // tile t visible to every warp
        if (t + 1 < total) stage(t + 1, (t + 1) & 1);
        csa_commit();
        const u16* tile = sKV + (t & 1) * ATT_KT * ATT_KPAD;

        // ---- QK of this d-quarter: 16 heads x 16 keys over 128 latent columns, 8 k16 steps from +0.0
        float s[ATT_KT / 8][4];
        {
#pragma unroll
            for (int k = 0; k < ATT_DQ / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + 16 * k + (mt & 1) * 8);
                if (k == 0) {
                    csa_mma0(s[0], qa[k], b[0], b[1]);
                    csa_mma0(s[1], qa[k], b[2], b[3]);
                } else {
                    csa_mma(s[0], qa[k], b[0], b[1]);
                    csa_mma(s[1], qa[k], b[2], b[3]);
                }
            }
        }
        // ---- four quarters' partial scores summed in fixed order dq = 0, 1, 2, 3; rope (dq=0) is computed into
        // its separate sR region before the single head-tile barrier so one barrier covers both exchanges.
        float4* mine = sX + (mi * ATT_NWQ + dq) * ATT_SX_F4;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) mine[n * 32 + lane] = make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
        if (dq == 0) {
            float srq[ATT_KT / 8][4];
#pragma unroll
            for (int k = 0; k < CSA_RDIM / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + CSA_LATENT + 16 * k + (mt & 1) * 8);
                u32 qr4[4];
                qr4[0] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k);
                qr4[1] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k);
                qr4[2] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k + 8);
                qr4[3] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k + 8);
                if (k == 0) {
                    csa_mma0(srq[0], qr4, b[0], b[1]);
                    csa_mma0(srq[1], qr4, b[2], b[3]);
                } else {
                    csa_mma(srq[0], qr4, b[0], b[1]);
                    csa_mma(srq[1], qr4, b[2], b[3]);
                }
            }
            float4* dst = sR + mi * ATT_SX_F4;
#pragma unroll
            for (int n = 0; n < ATT_KT / 8; ++n) dst[n * 32 + lane] = make_float4(srq[n][0], srq[n][1], srq[n][2], srq[n][3]);
        }
        __syncthreads();  // the four warps of each head tile exchange scores
        const float4* all = sX + mi * ATT_NWQ * ATT_SX_F4;
        const float4* rp = sR + mi * ATT_SX_F4;
        float sc[ATT_KT / 8][4];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const float4 a = all[0 * ATT_SX_F4 + n * 32 + lane], b = all[1 * ATT_SX_F4 + n * 32 + lane];
            const float4 c = all[2 * ATT_SX_F4 + n * 32 + lane], d = all[3 * ATT_SX_F4 + n * 32 + lane];
            const float4 v = rp[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain): mask keys >= nkeys, per-row m/l update, keys ascending
        const int kb = t * ATT_KT + 2 * qd;
        bool v0[ATT_KT / 8], v1[ATT_KT / 8];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            v0[n] = kb + 8 * n < nkeys;
            v1[n] = kb + 8 * n + 1 < nkeys;
        }
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = v1[n] ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = v0[n] ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = v1[n] ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = v1[n] ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = v0[n] ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = v1[n] ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        u32 pa[ATT_KT / 16][4];
#pragma unroll
        for (int j = 0; j < ATT_KT / 16; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const u32 wlo = pa[n >> 1][(n & 1) * 2], whi = pa[n >> 1][(n & 1) * 2 + 1];
            const float x0 = __uint_as_float(wlo << 16), x1 = __uint_as_float(wlo & 0xffff0000u);
            const float y0 = __uint_as_float(whi << 16), y1 = __uint_as_float(whi & 0xffff0000u);
            s0 = __fadd_rn(s0, __fadd_rn(x0, x1));
            s1 = __fadd_rn(s1, __fadd_rn(y0, y1));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < ATT_DQ / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        // ---- PV over this quarter's output columns, keys in ascending k16 order
#pragma unroll
        for (int ks = 0; ks < ATT_KT / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < ATT_DQ / 8; i += 2) {
                u32 b[4];
                csa_ldmatrix4t(b, tile + (16 * ks + 8 * (mt & 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + i * 8 + (mt >> 1) * 8);
                csa_mma(o[i], pa[ks], b[0], b[1]);
                csa_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
    }
    csa_wait_group<0>();

    // Head denominator is the sum of the four qd lanes' partial weights (each lane summed its own keys).
    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) {
        *reinterpret_cast<u32*>(dst0 + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
        *reinterpret_cast<u32*>(dst1 + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7a-tree. Zero-extra-VRAM speculative-tree masked attention (`gb_ling_csa_attend_tree`): the EXACT online-softmax /
// QK / PV math of `ling_csa_attend_kernel` (same grid (rows, 2), 256 threads, k16 chains, dq = 0..3 score exchange,
// log2 fold, PV order, 47,616 B static shared memory, same 128-register budget), but the key list of row r is the
// committed prefix followed by ONLY the ancestors of r:
//   keys(jj) = prefix_sparse ? sel[r][jj] : jj                 for jj < prefix_n   (committed tokens, ascending)
//            = base_pos + n-th ancestor bit of anc byte r       for jj >= prefix_n  (window path nodes, ascending)
// Because the ancestor bits of r are the root-to-r path in ascending node order, this list is exactly the sequence of
// keys a sequential T = 1 CSA sees along that path (committed 0..base_pos-1, then the path's tokens at
// base_pos + depth = base_pos, base_pos + 1, ...), in the SAME ascending order and count: the softmax fold therefore
// reproduces the sequential run. Non-ancestor window positions are never staged (no -inf branch needed: they are
// absent from the key list), so sibling rows at `base_pos + j` can never leak into row r.
template <bool META_DEV>
__global__ void __launch_bounds__(ATT_TNTHR, 2) ling_csa_attend_tree_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                                                                            const u16* __restrict__ cache, int cache_stride,
                                                                            const int* __restrict__ block_table, int max_blocks,
                                                                            int slot_s, int base_pos_s, int rows,
                                                                            uint64_t anc_mask_s, const int* __restrict__ sel,
                                                                            int sel_stride, int prefix_n_s,
                                                                            int prefix_sparse_s, float scale,
                                                                            u16* __restrict__ out,
                                                                            const uint64_t* __restrict__ tree_meta) {
    // CUDA-graph-safe `_dev` path: slot, base_pos, anc_mask, prefix_n, prefix_sparse come from
    // `tree_meta` on device (tree_meta[3], [2], [4]). Bit-identical math to the scalar-topology kernel.
    const uint64_t meta_slot_pos = META_DEV ? __ldg(&tree_meta[3]) : 0ull;
    const int slot = META_DEV ? (int)(uint32_t)meta_slot_pos : slot_s;
    const int base_pos = META_DEV ? (int)(uint32_t)(meta_slot_pos >> 32) : base_pos_s;
    const uint64_t anc_mask = META_DEV ? __ldg(&tree_meta[2]) : anc_mask_s;
    const uint64_t meta_prefix = META_DEV ? __ldg(&tree_meta[4]) : 0ull;
    const int prefix_n = META_DEV ? (int)(uint32_t)meta_prefix : prefix_n_s;
    const int prefix_sparse = META_DEV ? (int)(uint32_t)(meta_prefix >> 32) : prefix_sparse_s;
    const int row = blockIdx.x;
    const int hgroup = blockIdx.y;  // 0: heads 0..31, 1: heads 32..63
    if (row >= rows) return;
    __shared__ __align__(16) unsigned char smem_raw[ATT_SMEM_BYTES];
    u16* sKV = reinterpret_cast<u16*>(smem_raw);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES + ATT_SX_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int mi = wid >> 2, dq = wid & 3;  // head tile of the pair, d-quarter
    const u32 anc_bits = csa_tree_anc(anc_mask, row);
    const int nkeys = (anc_bits != 0u && prefix_n >= 0) ? prefix_n + csa_tree_anc_count(anc_bits) : 0;
    if (nkeys <= 0) {
        const int base_h = hgroup * (ATT_MT * ATT_HT);
        for (int idx = tid; idx < (ATT_MT * ATT_HT) * CSA_LATENT; idx += ATT_TNTHR) {
            const int hh = idx >> 9, c = idx & (CSA_LATENT - 1);
            out[((size_t)row * CSA_HEADS + base_h + hh) * CSA_LATENT + c] = 0;
        }
        return;
    }
    const int h0 = hgroup * (ATT_MT * ATT_HT) + mi * ATT_HT;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;  // mma row group, column pair, 8-key half
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int* selrow = sel != nullptr ? sel + (size_t)row * sel_stride : nullptr;
    const int total = (nkeys + ATT_KT - 1) / ATT_KT;

    // Stage key tile t (keys t*16 .. t*16+15) into stage st. Committed prefix tokens first, then row r's ancestors
    // (ascending node index == ascending path depth); only ancestor rows are ever read from the window.
    auto stage = [&](int t, int st) {
        const int j = tid >> 4;    // key in tile 0..15
        const int sub = tid & 15;
        const int jj = t * ATT_KT + j;
        bool in = jj < nkeys;
        const u16* rowbase = cache;
        if (in) {
            int tok;
            if (jj < prefix_n) {
                tok = prefix_sparse ? selrow[jj] : jj;
            } else {
                const int a = csa_tree_anc_nth(anc_bits, jj - prefix_n);
                tok = a < 0 ? -1 : base_pos + a;
            }
            if (tok >= 0) {
                const int blk = tbl[tok / CSA_PAGE_TOKENS];
                const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
                rowbase = cache + cr * cache_stride;
            } else {
                in = false;
            }
        }
#pragma unroll
        for (int c8 = sub; c8 < CSA_KEY / 8; c8 += 16)
            csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + c8 * 8, rowbase + c8 * 8, in);
    };
    stage(0, 0);
    csa_commit();

    // Q fragments: 16 heads x 128 latent columns of this warp's d-quarter.
    u32 qa[ATT_DQ / 16][4];
    {
        const u16* qrow = q_lat + ((size_t)row * CSA_HEADS + h0) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
        for (int k = 0; k < ATT_DQ / 16; ++k) {
            qa[k][0] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k);
            qa[k][1] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k);
            qa[k][2] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k + 8);
            qa[k][3] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k + 8);
        }
    }
    const u16* qrow_rot = q_rot + ((size_t)row * CSA_HEADS + h0) * CSA_RDIM + 2 * qd;

    u16* dst0 = out + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
    u16* dst1 = out + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 2 * qd;

    float o[ATT_DQ / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    for (int t = 0; t < total; ++t) {
        csa_wait_group<0>();
        __syncthreads();
        if (t + 1 < total) stage(t + 1, (t + 1) & 1);
        csa_commit();
        const u16* tile = sKV + (t & 1) * ATT_KT * ATT_KPAD;

        // ---- QK of this d-quarter: 16 heads x 16 keys over 128 latent columns, 8 k16 steps from +0.0
        float s[ATT_KT / 8][4];
        {
#pragma unroll
            for (int k = 0; k < ATT_DQ / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + 16 * k + (mt & 1) * 8);
                if (k == 0) {
                    csa_mma0(s[0], qa[k], b[0], b[1]);
                    csa_mma0(s[1], qa[k], b[2], b[3]);
                } else {
                    csa_mma(s[0], qa[k], b[0], b[1]);
                    csa_mma(s[1], qa[k], b[2], b[3]);
                }
            }
        }
        // ---- four quarters' partial scores summed in fixed order dq = 0, 1, 2, 3; rope (dq=0) is computed into
        // its separate sR region before the single head-tile barrier so one barrier covers both exchanges.
        float4* mine = sX + (mi * ATT_NWQ + dq) * ATT_SX_F4;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) mine[n * 32 + lane] = make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
        if (dq == 0) {
            float srq[ATT_KT / 8][4];
#pragma unroll
            for (int k = 0; k < CSA_RDIM / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + CSA_LATENT + 16 * k + (mt & 1) * 8);
                u32 qr4[4];
                qr4[0] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k);
                qr4[1] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k);
                qr4[2] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k + 8);
                qr4[3] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k + 8);
                if (k == 0) {
                    csa_mma0(srq[0], qr4, b[0], b[1]);
                    csa_mma0(srq[1], qr4, b[2], b[3]);
                } else {
                    csa_mma(srq[0], qr4, b[0], b[1]);
                    csa_mma(srq[1], qr4, b[2], b[3]);
                }
            }
            float4* dst = sR + mi * ATT_SX_F4;
#pragma unroll
            for (int n = 0; n < ATT_KT / 8; ++n) dst[n * 32 + lane] = make_float4(srq[n][0], srq[n][1], srq[n][2], srq[n][3]);
        }
        __syncthreads();
        const float4* all = sX + mi * ATT_NWQ * ATT_SX_F4;
        const float4* rp = sR + mi * ATT_SX_F4;
        float sc[ATT_KT / 8][4];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const float4 a = all[0 * ATT_SX_F4 + n * 32 + lane], b = all[1 * ATT_SX_F4 + n * 32 + lane];
            const float4 c = all[2 * ATT_SX_F4 + n * 32 + lane], d = all[3 * ATT_SX_F4 + n * 32 + lane];
            const float4 v = rp[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain): mask keys >= nkeys, per-row m/l update, keys ascending
        const int kb = t * ATT_KT + 2 * qd;
        bool v0[ATT_KT / 8], v1[ATT_KT / 8];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            v0[n] = kb + 8 * n < nkeys;
            v1[n] = kb + 8 * n + 1 < nkeys;
        }
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = v1[n] ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = v0[n] ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = v1[n] ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = v1[n] ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = v0[n] ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = v1[n] ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        u32 pa[ATT_KT / 16][4];
#pragma unroll
        for (int j = 0; j < ATT_KT / 16; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const u32 wlo = pa[n >> 1][(n & 1) * 2], whi = pa[n >> 1][(n & 1) * 2 + 1];
            const float x0 = __uint_as_float(wlo << 16), x1 = __uint_as_float(wlo & 0xffff0000u);
            const float y0 = __uint_as_float(whi << 16), y1 = __uint_as_float(whi & 0xffff0000u);
            s0 = __fadd_rn(s0, __fadd_rn(x0, x1));
            s1 = __fadd_rn(s1, __fadd_rn(y0, y1));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < ATT_DQ / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        // ---- PV over this quarter's output columns, keys in ascending k16 order
#pragma unroll
        for (int ks = 0; ks < ATT_KT / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < ATT_DQ / 8; i += 2) {
                u32 b[4];
                csa_ldmatrix4t(b, tile + (16 * ks + 8 * (mt & 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + i * 8 + (mt >> 1) * 8);
                csa_mma(o[i], pa[ks], b[0], b[1]);
                csa_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
    }
    csa_wait_group<0>();

    // Head denominator is the sum of the four qd lanes' partial weights (each lane summed its own keys).
    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) {
        *reinterpret_cast<u32*>(dst0 + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
        *reinterpret_cast<u32*>(dst1 + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7a-dbuf. Dynamic-shared-memory 2-stage `cp.async` KV ring (`REXL3_LING_CSA_ATTEND_DBUF=1`, default ON;
// `=0` rolls back to the static-shared `ling_csa_attend_kernel`). Same grid `(rows, 2)`, 256 threads, same QK k16
// chain, rope, dq = 0..3 score exchange order, log2 online-softmax fold and PV order, so every output bit matches
// `ling_csa_attend_kernel` exactly. The 2 x 16-key KV tile ring (ATT_KV_BYTES) + score exchange + rope buffers are
// held in `extern __shared__` dynamic memory (47,616 B <= 72 KiB, opted into MaxShared + MaxDynamicSharedMemorySize).
//
// Wave 27 audit (the 47,616 B figure is NOT single-buffered): `ATT_SWAPS = 2` already enters `ATT_KV_BYTES`, so the
// budget is 2 x 16 keys x 584 halves x 2 B = 37,376 B for the ring + 8,192 B score exchange + 2,048 B rope = 47,616 B.
// The static kernel is the same 2-stage ring at the same 47,616 B, which is why both measure identically; this kernel
// only moves the ring into dynamic memory so the same layout survives a runtime-sized attribute opt-in.
//   * Occupancy: 2 CTAs/SM needs 2 x 47,616 + 2 x 1,024 reserved = 97,280 B <= the 100 KiB MaxShared carveout, so the
//     `__launch_bounds__(256, 2)` grid keeps 2 CTAs/SM (no occupancy drop). A 3-stage ring would cost
//     3 x 18,688 + 10,240 = 66,304 B, i.e. 1 CTA/SM (8 warps instead of 16) and was rejected on that arithmetic.
//   * Overlap: each iteration commits exactly ONE `cp.async` group (tile t+1) and waits with `wait_group<0>` at the top
//     of the following iteration, so the group that `wait_group<0>` drains is the one issued before the whole QK MMA /
//     softmax / PV MMA body of the previous tile — the gather of tile t+1 genuinely runs in flight during tile t's
//     tensor-core work (with a single committed group `wait_group<0>` and `wait_group<1>` are the same wait).
//   * Hazard: stage(t+1) writes ring slot `(t+1) & 1`, last read during iteration t-1; the `__syncthreads()` before the
//     `stage()` call is what makes that overwrite safe (it also publishes tile t to every warp after the wait).
// ----------------------------------------------------------------------------------------------------------------
constexpr int ATT_DBUF_SMEM_BYTES = ATT_SMEM_BYTES;  // 47,616 B
static_assert(ATT_DBUF_SMEM_BYTES <= 72 * 1024, "attend dbuf dynamic shared exceeds the 72 KiB target");

__global__ void __launch_bounds__(ATT_TNTHR, 2) ling_csa_attend_dbuf_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                                                                         const u16* __restrict__ cache, int cache_stride,
                                                                         const int* __restrict__ block_table, int max_blocks,
                                                                         const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                                         const int* __restrict__ sel, int sel_stride,
                                                                         const int* __restrict__ meta, float scale, int rows,
                                                                         u16* __restrict__ out) {
    const int row = blockIdx.x;
    const int hgroup = blockIdx.y;  // 0: heads 0..31, 1: heads 32..63
    if (row >= rows) return;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    u16* sKV = reinterpret_cast<u16*>(smem_raw);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES + ATT_SX_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int mi = wid >> 2, dq = wid & 3;  // head tile of the pair, d-quarter
    const int pos = row_pos[row];
    const int2 md = make_int2(meta[2 * row], meta[2 * row + 1]);
    const bool sparse = md.x != 0;
    const int nkeys = sparse ? md.y : (pos >= 0 ? pos + 1 : 0);
    if (pos < 0 || nkeys <= 0) {
        const int base_h = hgroup * (ATT_MT * ATT_HT);
        for (int idx = tid; idx < (ATT_MT * ATT_HT) * CSA_LATENT; idx += ATT_TNTHR) {
            const int hh = idx >> 9, c = idx & (CSA_LATENT - 1);
            out[((size_t)row * CSA_HEADS + base_h + hh) * CSA_LATENT + c] = 0;
        }
        return;
    }
    const int h0 = hgroup * (ATT_MT * ATT_HT) + mi * ATT_HT;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;  // mma row group, column pair, 8-key half
    const int slot = row_slot[row];
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int* selrow = sel + (size_t)row * sel_stride;
    const int total = (nkeys + ATT_KT - 1) / ATT_KT;

    // Stage key tile t (keys t*16 .. t*16+15) into stage st via cp.async. 16 threads a key: each computes the paged
    // row once and issues its share of the 72 16-byte chunks (5 passes of 16 threads cover 16 keys = 256 threads).
    auto stage = [&](int t, int st) {
        const int j = tid >> 4;    // key in tile 0..15
        const int sub = tid & 15;
        const int jj = t * ATT_KT + j;
        bool in = jj < nkeys;
        const u16* rowbase = cache;
        if (in) {
            const int tok = sparse ? selrow[jj] : jj;
            if (tok >= 0) {
                const int blk = tbl[tok / CSA_PAGE_TOKENS];
                const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
                rowbase = cache + cr * cache_stride;
            } else {
                in = false;
            }
        }
#pragma unroll
        for (int c8 = sub; c8 < CSA_KEY / 8; c8 += 16)
            csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + c8 * 8, rowbase + c8 * 8, in);
    };
    stage(0, 0);
    csa_commit();

    // Q fragments: 16 heads x 128 latent columns of this warp's d-quarter.
    u32 qa[ATT_DQ / 16][4];
    {
        const u16* qrow = q_lat + ((size_t)row * CSA_HEADS + h0) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
        for (int k = 0; k < ATT_DQ / 16; ++k) {
            qa[k][0] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k);
            qa[k][1] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k);
            qa[k][2] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k + 8);
            qa[k][3] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k + 8);
        }
    }
    const u16* qrow_rot = q_rot + ((size_t)row * CSA_HEADS + h0) * CSA_RDIM + 2 * qd;

    u16* dst0 = out + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
    u16* dst1 = out + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 2 * qd;

    float o[ATT_DQ / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    for (int t = 0; t < total; ++t) {
        // Tile t's cp.async is complete; the barrier also guarantees every warp finished reading the stage that the
        // prefetch below overwrites ((t+1)&1 == the stage consumed at t-1).
        csa_wait_group<0>();
        __syncthreads();  // tile t visible to every warp (and iteration t-1's reads done before t+1 overwrite the stage)
        if (t + 1 < total) stage(t + 1, (t + 1) & 1);
        csa_commit();
        const u16* tile = sKV + (t & 1) * ATT_KT * ATT_KPAD;

        // ---- QK of this d-quarter: 16 heads x 16 keys over 128 latent columns, 8 k16 steps from +0.0
        float s[ATT_KT / 8][4];
        {
#pragma unroll
            for (int k = 0; k < ATT_DQ / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + 16 * k + (mt & 1) * 8);
                if (k == 0) {
                    csa_mma0(s[0], qa[k], b[0], b[1]);
                    csa_mma0(s[1], qa[k], b[2], b[3]);
                } else {
                    csa_mma(s[0], qa[k], b[0], b[1]);
                    csa_mma(s[1], qa[k], b[2], b[3]);
                }
            }
        }
        // ---- four quarters' partial scores summed in fixed order dq = 0, 1, 2, 3; rope (dq=0) is computed into
        // its separate sR region before the single head-tile barrier so one barrier covers both exchanges.
        float4* mine = sX + (mi * ATT_NWQ + dq) * ATT_SX_F4;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) mine[n * 32 + lane] = make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
        if (dq == 0) {
            float srq[ATT_KT / 8][4];
#pragma unroll
            for (int k = 0; k < CSA_RDIM / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + CSA_LATENT + 16 * k + (mt & 1) * 8);
                u32 qr4[4];
                qr4[0] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k);
                qr4[1] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k);
                qr4[2] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k + 8);
                qr4[3] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k + 8);
                if (k == 0) {
                    csa_mma0(srq[0], qr4, b[0], b[1]);
                    csa_mma0(srq[1], qr4, b[2], b[3]);
                } else {
                    csa_mma(srq[0], qr4, b[0], b[1]);
                    csa_mma(srq[1], qr4, b[2], b[3]);
                }
            }
            float4* dst = sR + mi * ATT_SX_F4;
#pragma unroll
            for (int n = 0; n < ATT_KT / 8; ++n) dst[n * 32 + lane] = make_float4(srq[n][0], srq[n][1], srq[n][2], srq[n][3]);
        }
        __syncthreads();  // the four warps of each head tile exchange scores
        const float4* all = sX + mi * ATT_NWQ * ATT_SX_F4;
        const float4* rp = sR + mi * ATT_SX_F4;
        float sc[ATT_KT / 8][4];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const float4 a = all[0 * ATT_SX_F4 + n * 32 + lane], b = all[1 * ATT_SX_F4 + n * 32 + lane];
            const float4 c = all[2 * ATT_SX_F4 + n * 32 + lane], d = all[3 * ATT_SX_F4 + n * 32 + lane];
            const float4 v = rp[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain): mask keys >= nkeys, per-row m/l update, keys ascending
        const int kb = t * ATT_KT + 2 * qd;
        bool v0[ATT_KT / 8], v1[ATT_KT / 8];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            v0[n] = kb + 8 * n < nkeys;
            v1[n] = kb + 8 * n + 1 < nkeys;
        }
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = v1[n] ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = v0[n] ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = v1[n] ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = v1[n] ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = v0[n] ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = v1[n] ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        u32 pa[ATT_KT / 16][4];
#pragma unroll
        for (int j = 0; j < ATT_KT / 16; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const u32 wlo = pa[n >> 1][(n & 1) * 2], whi = pa[n >> 1][(n & 1) * 2 + 1];
            const float x0 = __uint_as_float(wlo << 16), x1 = __uint_as_float(wlo & 0xffff0000u);
            const float y0 = __uint_as_float(whi << 16), y1 = __uint_as_float(whi & 0xffff0000u);
            s0 = __fadd_rn(s0, __fadd_rn(x0, x1));
            s1 = __fadd_rn(s1, __fadd_rn(y0, y1));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < ATT_DQ / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        // ---- PV over this quarter's output columns, keys in ascending k16 order
#pragma unroll
        for (int ks = 0; ks < ATT_KT / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < ATT_DQ / 8; i += 2) {
                u32 b[4];
                csa_ldmatrix4t(b, tile + (16 * ks + 8 * (mt & 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + i * 8 + (mt >> 1) * 8);
                csa_mma(o[i], pa[ks], b[0], b[1]);
                csa_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
    }
    csa_wait_group<0>();

    // Head denominator is the sum of the four qd lanes' partial weights (each lane summed its own keys).
    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) {
        *reinterpret_cast<u32*>(dst0 + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
        *reinterpret_cast<u32*>(dst1 + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7a-64. 64-head single-CTA attend kernel (`REXL3_LING_CSA_ATTEND_64H=1`, default OFF; the 2-CTA 32-head kernel of section 7 is the default):
// grid = (rows, 1, 1), 512 threads = 16 warps = 4 head tiles (mi = 0..3) x 4 d-quarters (dq = 0..3). Bit-identical to
// `ling_csa_attend_kernel` per head (same QK k16 chain, rope, dq = 0..3 exchange order, softmax fold and PV order);
// the KV tile and each sparse top-k index gather are staged once for all 64 heads instead of once per 32-head CTA.
// Per-head-tile named barrier (ids 2..5; 0 is __syncthreads()). Register operand form: an inline-asm `if`-chain of
// immediate bar.sync ids was mis-compiled by nvcc here (one barrier dropped), while ling_mla_attn.cu's register form works.
__device__ __forceinline__ void csa_tile_bar(int mi) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(2 + mi) : "memory");
}

__global__ void __launch_bounds__(ATT64_NTHR, 1)
ling_csa_attend64_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                         const u16* __restrict__ cache, int cache_stride,
                         const int* __restrict__ block_table, int max_blocks,
                         const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                         const int* __restrict__ sel, int sel_stride,
                         const int* __restrict__ meta, float scale, int rows,
                         u16* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    u16* sKV = reinterpret_cast<u16*>(smem_raw);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT_KV_BYTES + ATT64_SX_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int mi = wid >> 2, dq = wid & 3;  // head tile 0..3, d-quarter 0..3
    const int pos = row_pos[row];
    const int2 md = make_int2(meta[2 * row], meta[2 * row + 1]);
    const bool sparse = md.x != 0;
    const int nkeys = sparse ? md.y : (pos >= 0 ? pos + 1 : 0);
    if (pos < 0 || nkeys <= 0) {
        for (int idx = tid; idx < CSA_HEADS * CSA_LATENT; idx += ATT64_NTHR) {
            const int hh = idx >> 9, c = idx & (CSA_LATENT - 1);
            out[((size_t)row * CSA_HEADS + hh) * CSA_LATENT + c] = 0;
        }
        return;
    }
    const int h0 = mi * ATT_HT;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int slot = row_slot[row];
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int* selrow = sel + (size_t)row * sel_stride;
    const int total = (nkeys + ATT_KT - 1) / ATT_KT;

    // Stage key tile t into stage st: warp j (0..15) owns key j, its 32 lanes cover the 72 16-byte chunks of the row.
    auto stage = [&](int t, int st) {
        const int j = wid;         // key in tile 0..15 (one warp per key)
        const int sub = lane;
        const int jj = t * ATT_KT + j;
        bool in = jj < nkeys;
        const u16* rowbase = cache;
        if (in) {
            const int tok = sparse ? selrow[jj] : jj;
            if (tok >= 0) {
                const int blk = tbl[tok / CSA_PAGE_TOKENS];
                const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
                rowbase = cache + cr * cache_stride;
            } else {
                in = false;
            }
        }
        // 576 halves = 72 16-byte chunks: lanes 0..31 cover 0..31 then 32..63, lanes 0..7 cover 64..71.
        csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + sub * 8, rowbase + sub * 8, in);
        csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + (sub + 32) * 8, rowbase + (sub + 32) * 8, in);
        if (sub < CSA_KEY / 8 - 64)
            csa_cp16(sKV + (st * ATT_KT + j) * ATT_KPAD + (sub + 64) * 8, rowbase + (sub + 64) * 8, in);
    };
    stage(0, 0);
    csa_commit();

    // Q fragments: 16 heads x 128 latent columns of this warp's d-quarter.
    u32 qa[ATT_DQ / 16][4];
    {
        const u16* qrow = q_lat + ((size_t)row * CSA_HEADS + h0) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
        for (int k = 0; k < ATT_DQ / 16; ++k) {
            qa[k][0] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k);
            qa[k][1] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k);
            qa[k][2] = *reinterpret_cast<const u32*>(qrow + (size_t)g * CSA_LATENT + 16 * k + 8);
            qa[k][3] = *reinterpret_cast<const u32*>(qrow + (size_t)(g + 8) * CSA_LATENT + 16 * k + 8);
        }
    }
    float o[ATT_DQ / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    for (int t = 0; t < total; ++t) {
        csa_wait_group<0>();
        __syncthreads();  // tile t visible to every warp (and iteration t-1's reads done before t+1 overwrite the stage)
        if (t + 1 < total) stage(t + 1, (t + 1) & 1);
        csa_commit();
        const u16* tile = sKV + (t & 1) * ATT_KT * ATT_KPAD;

        // ---- QK of this d-quarter: 16 heads x 16 keys over 128 latent columns, 8 k16 steps from +0.0
        float s[ATT_KT / 8][4];
        {
#pragma unroll
            for (int k = 0; k < ATT_DQ / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + 16 * k + (mt & 1) * 8);
                if (k == 0) {
                    csa_mma0(s[0], qa[k], b[0], b[1]);
                    csa_mma0(s[1], qa[k], b[2], b[3]);
                } else {
                    csa_mma(s[0], qa[k], b[0], b[1]);
                    csa_mma(s[1], qa[k], b[2], b[3]);
                }
            }
        }
        // ---- four quarters' partial scores summed in fixed order dq = 0, 1, 2, 3; rope (dq=0) into its sR region
        // before the per-head-tile barrier so one barrier covers both exchanges.
        float4* mine = sX + (mi * ATT_NWQ + dq) * ATT_SX_F4;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) mine[n * 32 + lane] = make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
        if (dq == 0) {
            const u16* qrow_rot = q_rot + ((size_t)row * CSA_HEADS + h0) * CSA_RDIM + 2 * qd;
            float srq[ATT_KT / 8][4];
#pragma unroll
            for (int k = 0; k < CSA_RDIM / 16; ++k) {
                u32 b[4];
                csa_ldmatrix4(b, tile + (8 * (mt >> 1) + (lane & 7)) * ATT_KPAD + CSA_LATENT + 16 * k + (mt & 1) * 8);
                u32 qr4[4];
                qr4[0] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k);
                qr4[1] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k);
                qr4[2] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)g * CSA_RDIM + 16 * k + 8);
                qr4[3] = *reinterpret_cast<const u32*>(qrow_rot + (size_t)(g + 8) * CSA_RDIM + 16 * k + 8);
                if (k == 0) {
                    csa_mma0(srq[0], qr4, b[0], b[1]);
                    csa_mma0(srq[1], qr4, b[2], b[3]);
                } else {
                    csa_mma(srq[0], qr4, b[0], b[1]);
                    csa_mma(srq[1], qr4, b[2], b[3]);
                }
            }
            float4* dst = sR + mi * ATT_SX_F4;
#pragma unroll
            for (int n = 0; n < ATT_KT / 8; ++n) dst[n * 32 + lane] = make_float4(srq[n][0], srq[n][1], srq[n][2], srq[n][3]);
        }
        csa_tile_bar(1 + mi);  // the four d-quarter warps of head tile mi exchange scores
        const float4* all = sX + mi * ATT_NWQ * ATT_SX_F4;
        const float4* rp = sR + mi * ATT_SX_F4;
        float sc[ATT_KT / 8][4];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const float4 a = all[0 * ATT_SX_F4 + n * 32 + lane], b = all[1 * ATT_SX_F4 + n * 32 + lane];
            const float4 c = all[2 * ATT_SX_F4 + n * 32 + lane], d = all[3 * ATT_SX_F4 + n * 32 + lane];
            const float4 v = rp[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain): mask keys >= nkeys, per-row m/l update, keys ascending
        const int kb = t * ATT_KT + 2 * qd;
        bool v0[ATT_KT / 8], v1[ATT_KT / 8];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            v0[n] = kb + 8 * n < nkeys;
            v1[n] = kb + 8 * n + 1 < nkeys;
        }
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = v1[n] ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = v0[n] ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = v1[n] ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            sc[n][0] = v0[n] ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = v1[n] ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = v0[n] ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = v1[n] ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        u32 pa[ATT_KT / 16][4];
#pragma unroll
        for (int j = 0; j < ATT_KT / 16; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const u32 wlo = pa[n >> 1][(n & 1) * 2], whi = pa[n >> 1][(n & 1) * 2 + 1];
            const float x0 = __uint_as_float(wlo << 16), x1 = __uint_as_float(wlo & 0xffff0000u);
            const float y0 = __uint_as_float(whi << 16), y1 = __uint_as_float(whi & 0xffff0000u);
            s0 = __fadd_rn(s0, __fadd_rn(x0, x1));
            s1 = __fadd_rn(s1, __fadd_rn(y0, y1));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < ATT_DQ / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        // ---- PV over this quarter's output columns, keys in ascending k16 order
#pragma unroll
        for (int ks = 0; ks < ATT_KT / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < ATT_DQ / 8; i += 2) {
                u32 b[4];
                csa_ldmatrix4t(b, tile + (16 * ks + 8 * (mt & 1) + (lane & 7)) * ATT_KPAD + dq * ATT_DQ + i * 8 + (mt >> 1) * 8);
                csa_mma(o[i], pa[ks], b[0], b[1]);
                csa_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
    }
    csa_wait_group<0>();

    // Head denominator is the sum of the four qd lanes' partial weights (each lane summed its own keys).
    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
    u16* dst0 = out + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
    u16* dst1 = out + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) {
        *reinterpret_cast<u32*>(dst0 + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
        *reinterpret_cast<u32*>(dst1 + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7a. E4M3 m16n8k32 prefill attention (`REXL3_LING_CSA_ATTEND_FP8`, opt-in OFF by default; =1 enables for
//     __CUDA_ARCH_LIST__ >= 890). Same CTA / warp ownership, per-head-tile score exchange order (dq = 0,1,2,3
//     then rope) and log2-domain online-softmax fold as the BF16 kernel, with:
//   * per-(head, d-quarter) E4M3 quantization of q_lat (qa8[4][4] = 16 regs instead of the 32 BF16 regs) and per-head
//     E4M3 q_rot (qr8[2][4]); the scale qmax/448 is folded into the warp's partial scores before the exchange, so each
//     d-quarter quantizes on its own 128-column max with no cross-warp reduction;
//   * ATT8_KT = 32-key tiles staged as E4M3 rows sKV[32][584] (18,688 B) + per-key scale sKS[32] (one kmax over all 576
//     dims of a key, 8 threads a key, 9 16-byte chunks each: pass 1 max, pass 2 L1-hot reload + cvt.rn.satfinite.e4m3x2);
//     a 32-key tile is one k32 step for PV and 4 k32 steps for QK -> half the QK/PV chain and fewer barriers per key;
//   * PV's B operand (V^T: n = 8 latent dims, k = 32 keys, E4M3 col-major) is transposed in registers from sKV with
//     4 LDS.32 + 3 __byte_perm per fragment (a 4x4 byte transpose; sKV stride 584 B makes the 8 distinct lane addresses
//     conflict-free with 4-lane broadcast); P is quantized per head tile with pmax = max_j p_j*kscale_j and its
//     m16n8k32 A fragment built from the softmax lane layout with warp shuffles + __byte_perm; pmax/448 scales the PV
//     result before the o accumulation (exact per-tile scaling).
//   Shared memory: sKV 18,688 + sKS 128 + sX 16,384 + sR 4,096 = 39,296 B (<= 48 KiB default, 2 CTAs/SM).
//   Padding rows (pos < 0 or nkeys <= 0) zero this CTA's 32 heads and exit, as in the BF16 kernel.
constexpr int ATT8_MIN_ROWS = 64;          // prefill only; decode keeps the exact BF16 kernel
constexpr int ATT8_KT = 32;                // keys a tile (4 n8 key tiles)
constexpr int ATT8_N8 = ATT8_KT / 8;       // 4
constexpr int ATT8_KPAD = CSA_KEY + 8;     // 584 bytes: 8-byte row alignment, bank-spread rows
constexpr int ATT8_F4 = ATT8_N8 * 32;      // 128 float4 per (head tile, d-quarter) score exchange
constexpr int ATT8_KV_BYTES = ATT8_KT * ATT8_KPAD;              // 18,688 B
constexpr int ATT8_KS_BYTES = ATT8_KT * 4;                      //    128 B
constexpr int ATT8_SX_BYTES = ATT_MT * ATT_NWQ * ATT8_F4 * 16;  // 16,384 B
constexpr int ATT8_SR_BYTES = ATT_MT * ATT8_F4 * 16;            //  4,096 B
constexpr int ATT8_SMEM_OFF_KS = ATT8_KV_BYTES;
constexpr int ATT8_SMEM_OFF_SX = ATT8_SMEM_OFF_KS + ATT8_KS_BYTES;
constexpr int ATT8_SMEM_OFF_SR = ATT8_SMEM_OFF_SX + ATT8_SX_BYTES;
constexpr int ATT8_SMEM_BYTES = ATT8_SMEM_OFF_SR + ATT8_SR_BYTES;  // 39,296 B
static_assert(ATT8_SMEM_BYTES <= 48 * 1024, "FP8 attend static shared exceeds 48 KiB");

__global__ void __launch_bounds__(ATT_TNTHR, 2)
ling_csa_attend_fp8_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                           const u16* __restrict__ cache, int cache_stride,
                           const int* __restrict__ block_table, int max_blocks,
                           const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                           const int* __restrict__ sel, int sel_stride,
                           const int* __restrict__ meta, float scale, int rows,
                           u16* __restrict__ out) {
    const int row = blockIdx.x;
    const int hgroup = blockIdx.y;  // 0: heads 0..31, 1: heads 32..63
    if (row >= rows) return;
    __shared__ __align__(16) unsigned char smem_raw[ATT8_SMEM_BYTES];
    u8* sKV = reinterpret_cast<u8*>(smem_raw);
    float* sKS = reinterpret_cast<float*>(smem_raw + ATT8_SMEM_OFF_KS);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT8_SMEM_OFF_SX);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT8_SMEM_OFF_SR);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int mi = wid >> 2, dq = wid & 3;  // head tile of the pair, d-quarter
    const int pos = row_pos[row];
    const int2 md = make_int2(meta[2 * row], meta[2 * row + 1]);
    const bool sparse = md.x != 0;
    const int nkeys = sparse ? md.y : (pos >= 0 ? pos + 1 : 0);
    if (pos < 0 || nkeys <= 0) {
        const int base_h = hgroup * (ATT_MT * ATT_HT);
        for (int idx = tid; idx < (ATT_MT * ATT_HT) * CSA_LATENT; idx += ATT_TNTHR) {
            const int hh = idx >> 9, c = idx & (CSA_LATENT - 1);
            out[((size_t)row * CSA_HEADS + base_h + hh) * CSA_LATENT + c] = 0;
        }
        return;
    }
    const int h0 = hgroup * (ATT_MT * ATT_HT) + mi * ATT_HT;
    const int g = lane >> 2, qd = lane & 3;
    const int slot = row_slot[row];
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int* selrow = sel + (size_t)row * sel_stride;
    const int total = (nkeys + ATT8_KT - 1) / ATT8_KT;

    // ---- Q fragments: 16 heads x 128 latent columns of this warp's d-quarter, E4M3 with per-head (this d-quarter)
    //      scale qmax/448. Lane (g, t) owns 32 values of head g and 32 of head g+8 (128 columns / 4 t lanes).
    const u16* qrow_lo = q_lat + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 4 * qd;
    const u16* qrow_hi = q_lat + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 4 * qd;
    float qscale_lo, qscale_hi;
    u32 qa8[4][4];
    {
        u32 mlo_l = 0, mhi_l = 0, mlo_h = 0, mhi_h = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int o = 32 * k + 16 * c;
                const uint2 vlo = __ldg(reinterpret_cast<const uint2*>(qrow_lo + o));
                const uint2 vhi = __ldg(reinterpret_cast<const uint2*>(qrow_hi + o));
                csa_maxabs_bf2(mlo_l, mhi_l, vlo.x);
                csa_maxabs_bf2(mlo_l, mhi_l, vlo.y);
                csa_maxabs_bf2(mlo_h, mhi_h, vhi.x);
                csa_maxabs_bf2(mlo_h, mhi_h, vhi.y);
            }
        u32 ul = max(mlo_l, mhi_l >> 16), uh = max(mlo_h, mhi_h >> 16);
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            ul = max(ul, __shfl_xor_sync(0xffffffffu, ul, x));
            uh = max(uh, __shfl_xor_sync(0xffffffffu, uh, x));
        }
        const float qmax_l = bf2f((u16)ul), qmax_h = bf2f((u16)uh);
        qscale_lo = __fdiv_rn(qmax_l, 448.0f);
        qscale_hi = __fdiv_rn(qmax_h, 448.0f);
        const float inv_l = qmax_l > 0.0f ? __fdiv_rn(448.0f, qmax_l) : 0.0f;
        const float inv_h = qmax_h > 0.0f ? __fdiv_rn(448.0f, qmax_h) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int o = 32 * k + 16 * c;
                const uint2 vlo = __ldg(reinterpret_cast<const uint2*>(qrow_lo + o));
                const uint2 vhi = __ldg(reinterpret_cast<const uint2*>(qrow_hi + o));
                qa8[k][2 * c] = csa_cvt_e4m3x4(vlo, inv_l);
                qa8[k][2 * c + 1] = csa_cvt_e4m3x4(vhi, inv_h);
            }
    }

    // ---- Rope Q fragments (dq == 0 warps only): 16 heads x 64 rope dims, per-head E4M3 scale.
    float qrot_s_lo = 0.0f, qrot_s_hi = 0.0f;
    u32 qr8[2][4];
#pragma unroll
    for (int k = 0; k < 2; ++k) qr8[k][0] = qr8[k][1] = qr8[k][2] = qr8[k][3] = 0u;
    if (dq == 0) {
        const u16* rrow_lo = q_rot + ((size_t)row * CSA_HEADS + h0 + g) * CSA_RDIM + 4 * qd;
        const u16* rrow_hi = q_rot + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_RDIM + 4 * qd;
        u32 mlo_l = 0, mhi_l = 0, mlo_h = 0, mhi_h = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int o = 32 * k + 16 * c;
                const uint2 vlo = __ldg(reinterpret_cast<const uint2*>(rrow_lo + o));
                const uint2 vhi = __ldg(reinterpret_cast<const uint2*>(rrow_hi + o));
                csa_maxabs_bf2(mlo_l, mhi_l, vlo.x);
                csa_maxabs_bf2(mlo_l, mhi_l, vlo.y);
                csa_maxabs_bf2(mlo_h, mhi_h, vhi.x);
                csa_maxabs_bf2(mlo_h, mhi_h, vhi.y);
            }
        u32 ul = max(mlo_l, mhi_l >> 16), uh = max(mlo_h, mhi_h >> 16);
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            ul = max(ul, __shfl_xor_sync(0xffffffffu, ul, x));
            uh = max(uh, __shfl_xor_sync(0xffffffffu, uh, x));
        }
        const float qmax_l = bf2f((u16)ul), qmax_h = bf2f((u16)uh);
        qrot_s_lo = __fdiv_rn(qmax_l, 448.0f);
        qrot_s_hi = __fdiv_rn(qmax_h, 448.0f);
        const float inv_l = qmax_l > 0.0f ? __fdiv_rn(448.0f, qmax_l) : 0.0f;
        const float inv_h = qmax_h > 0.0f ? __fdiv_rn(448.0f, qmax_h) : 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int o = 32 * k + 16 * c;
                const uint2 vlo = __ldg(reinterpret_cast<const uint2*>(rrow_lo + o));
                const uint2 vhi = __ldg(reinterpret_cast<const uint2*>(rrow_hi + o));
                qr8[k][2 * c] = csa_cvt_e4m3x4(vlo, inv_l);
                qr8[k][2 * c + 1] = csa_cvt_e4m3x4(vhi, inv_h);
            }
    }

    // ---- Stage key tile t into sKV (32 rows of 584 E4M3 bytes) + sKS[32]. 8 threads a key, 9 16-byte chunks each.
    auto stage = [&](int t) {
        const int key = tid >> 3;  // key in tile 0..31
        const int sub = tid & 7;   // 16-byte chunk lane
        const int jj = t * ATT8_KT + key;
        bool in = jj < nkeys;
        const u16* rowbase = cache;
        if (in) {
            const int tok = sparse ? selrow[jj] : jj;
            if (tok >= 0) {
                const int blk = tbl[tok / CSA_PAGE_TOKENS];
                const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
                rowbase = cache + cr * cache_stride;
            } else {
                in = false;
            }
        }
        u32 mlo = 0, mhi = 0;
        if (in) {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(rowbase + (sub + 8 * i) * 8));
                csa_maxabs_bf2(mlo, mhi, v.x);
                csa_maxabs_bf2(mlo, mhi, v.y);
                csa_maxabs_bf2(mlo, mhi, v.z);
                csa_maxabs_bf2(mlo, mhi, v.w);
            }
        }
        u32 mu = max(mlo, mhi >> 16);
#pragma unroll
        for (int x = 1; x <= 4; x *= 2) mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, x));
        const float kmax = bf2f((u16)mu);
        const float kinv = kmax > 0.0f ? __fdiv_rn(448.0f, kmax) : 0.0f;
        if (sub == 0) sKS[key] = __fdiv_rn(kmax, 448.0f);
        u8* dst = sKV + key * ATT8_KPAD + sub * 8;
        if (in) {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(rowbase + (sub + 8 * i) * 8));
                const u32 w0 = csa_cvt_e4m3x4(make_uint2(v.x, v.y), kinv);
                const u32 w1 = csa_cvt_e4m3x4(make_uint2(v.z, v.w), kinv);
                *reinterpret_cast<uint2*>(dst + 64 * i) = make_uint2(w0, w1);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) *reinterpret_cast<uint2*>(dst + 64 * i) = make_uint2(0u, 0u);
        }
    };
    stage(0);
    __syncthreads();  // tile 0 visible to every warp

    float o[ATT_DQ / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    for (int t = 0; t < total; ++t) {
        // ---- QK of this d-quarter: 16 heads x 32 keys over 128 latent columns, 4 k32 steps.
        //      B fragment of lane (g,t): key n*8+g, latent bytes dq*128 + 32k + 4t (+16 for b1), 4-byte LDS.32.
        {
            float s[ATT8_N8][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#pragma unroll
                for (int n = 0; n < ATT8_N8; ++n) {
                    const u8* kr = sKV + (size_t)(n * 8 + g) * ATT8_KPAD + dq * ATT_DQ + 32 * k;
                    const u32 b0 = *reinterpret_cast<const u32*>(kr + 4 * qd);
                    const u32 b1 = *reinterpret_cast<const u32*>(kr + 16 + 4 * qd);
                    if (k == 0) csa_mma8z(s[n], qa8[k], b0, b1);
                    else csa_mma8(s[n], qa8[k], b0, b1);
                }
            }
            float4* mine = sX + (mi * ATT_NWQ + dq) * ATT8_F4;
#pragma unroll
            for (int n = 0; n < ATT8_N8; ++n) {
                const int key0 = 8 * n + 2 * qd;  // tile-local key 0..31 into sKS
                const float k0 = sKS[key0], k1 = sKS[key0 + 1];
                mine[n * 32 + lane] = make_float4(__fmul_rn(__fmul_rn(s[n][0], qscale_lo), k0),
                                                  __fmul_rn(__fmul_rn(s[n][1], qscale_lo), k1),
                                                  __fmul_rn(__fmul_rn(s[n][2], qscale_hi), k0),
                                                  __fmul_rn(__fmul_rn(s[n][3], qscale_hi), k1));
            }
        }
        // rope partial (dq == 0 warps): 64 dims = 2 k32 steps, added last in the exchange sum.
        if (dq == 0) {
            float sr[ATT8_N8][4];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int n = 0; n < ATT8_N8; ++n) {
                    const u8* kr = sKV + (size_t)(n * 8 + g) * ATT8_KPAD + CSA_LATENT + 32 * k;
                    const u32 b0 = *reinterpret_cast<const u32*>(kr + 4 * qd);
                    const u32 b1 = *reinterpret_cast<const u32*>(kr + 16 + 4 * qd);
                    if (k == 0) csa_mma8z(sr[n], qr8[k], b0, b1);
                    else csa_mma8(sr[n], qr8[k], b0, b1);
                }
            }
#pragma unroll
            for (int n = 0; n < ATT8_N8; ++n) {
                const int key0 = 8 * n + 2 * qd;  // tile-local key 0..31 into sKS
                const float k0 = sKS[key0], k1 = sKS[key0 + 1];
                sR[mi * ATT8_F4 + n * 32 + lane] =
                    make_float4(__fmul_rn(__fmul_rn(sr[n][0], qrot_s_lo), k0),
                                __fmul_rn(__fmul_rn(sr[n][1], qrot_s_lo), k1),
                                __fmul_rn(__fmul_rn(sr[n][2], qrot_s_hi), k0),
                                __fmul_rn(__fmul_rn(sr[n][3], qrot_s_hi), k1));
            }
        }
        __syncthreads();  // the four warps of each head tile exchange scores

        // ---- exchange: four d-quarters summed in fixed order dq = 0,1,2,3, rope (dq=0) added last
        const float4* all = sX + mi * ATT_NWQ * ATT8_F4;
        const float4* rp = sR + mi * ATT8_F4;
        float sc[ATT8_N8][4];
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            const float4 a = all[0 * ATT8_F4 + n * 32 + lane], b = all[1 * ATT8_F4 + n * 32 + lane];
            const float4 c = all[2 * ATT8_F4 + n * 32 + lane], d = all[3 * ATT8_F4 + n * 32 + lane];
            const float4 v = rp[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain), keys ascending
        const int kb = t * ATT8_KT + 2 * qd;
        bool v0[ATT8_N8], v1[ATT8_N8];
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            v0[n] = kb + 8 * n < nkeys;
            v1[n] = kb + 8 * n + 1 < nkeys;
        }
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            sc[n][0] = v0[n] ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = v1[n] ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = v0[n] ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = v1[n] ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            sc[n][0] = v0[n] ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = v1[n] ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = v0[n] ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = v1[n] ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            s0 = __fadd_rn(s0, __fadd_rn(sc[n][0], sc[n][1]));
            s1 = __fadd_rn(s1, __fadd_rn(sc[n][2], sc[n][3]));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;

        // ---- P quantization for PV: fold per-key kscale into p, quantize per head tile (pmax = max_j p_j*kscale_j),
        //      and assemble the m16n8k32 A fragment [16 heads x 32 keys] from the softmax lane layout.
        //      Source lane (g, t_s) owns keys {8n+2t_s, 8n+2t_s+1} of heads g / g+8; target lane (g, t') needs keys
        //      4t'..4t'+3 (a0/a1) and 16+4t'..19+4t' (a2/a3) = source lanes 4g+2(t'&1), +1 of group n = t'>>1
        //      (+2 for the upper 16 keys), repacked with __byte_perm.
        float pm0 = 0.0f, pm1 = 0.0f;
        u32 pw[ATT8_N8];
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            const int key0 = 8 * n + 2 * qd;  // tile-local key 0..31 into sKS
            const float k0 = sKS[key0], k1 = sKS[key0 + 1];
            sc[n][0] = __fmul_rn(sc[n][0], k0);
            sc[n][1] = __fmul_rn(sc[n][1], k1);
            sc[n][2] = __fmul_rn(sc[n][2], k0);
            sc[n][3] = __fmul_rn(sc[n][3], k1);
            pm0 = fmaxf(pm0, fmaxf(sc[n][0], sc[n][1]));
            pm1 = fmaxf(pm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, x));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, x));
        }
        const float pinv0 = pm0 > 0.0f ? __fdiv_rn(448.0f, pm0) : 0.0f;
        const float pinv1 = pm1 > 0.0f ? __fdiv_rn(448.0f, pm1) : 0.0f;
        const float po0 = __fdiv_rn(pm0, 448.0f);
        const float po1 = __fdiv_rn(pm1, 448.0f);
#pragma unroll
        for (int n = 0; n < ATT8_N8; ++n) {
            const u32 lo = csa_cvt_e4m3x2(__fmul_rn(sc[n][0], pinv0), __fmul_rn(sc[n][1], pinv0));
            const u32 hi = csa_cvt_e4m3x2(__fmul_rn(sc[n][2], pinv1), __fmul_rn(sc[n][3], pinv1));
            pw[n] = lo | (hi << 16);
        }
        u32 pa[4];
        {
            const int sa = 4 * g + 2 * (qd & 1), sb = sa + 1;
            const bool up = qd >= 2;
            const u32 w00 = __shfl_sync(0xffffffffu, pw[0], sa), w10 = __shfl_sync(0xffffffffu, pw[0], sb);
            const u32 w01 = __shfl_sync(0xffffffffu, pw[1], sa), w11 = __shfl_sync(0xffffffffu, pw[1], sb);
            const u32 lo0 = up ? w01 : w00, lo1 = up ? w11 : w10;
            pa[0] = __byte_perm(lo0, lo1, 0x5410);
            pa[1] = __byte_perm(lo0, lo1, 0x7632);
            const u32 w02 = __shfl_sync(0xffffffffu, pw[2], sa), w12 = __shfl_sync(0xffffffffu, pw[2], sb);
            const u32 w03 = __shfl_sync(0xffffffffu, pw[3], sa), w13 = __shfl_sync(0xffffffffu, pw[3], sb);
            const u32 hi0 = up ? w03 : w02, hi1 = up ? w13 : w12;
            pa[2] = __byte_perm(hi0, hi1, 0x5410);
            pa[3] = __byte_perm(hi0, hi1, 0x7632);
        }
#pragma unroll
        for (int i = 0; i < ATT_DQ / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }

        // ---- PV: P[16 heads x 32 keys] x V^T[32 keys x 128 latent cols]. B fragment of lane (g,t) for output tile i
        //      (dims dq*128 + i*8 .. +7): b0 = V bytes of keys 4t..4t+3 at dim i*8+g, b1 = keys 16+4t..16+4t+3.
        //      sKV row stride 584 B: the 4 word loads at keys 4t+m hit 8 distinct addresses (4-lane broadcast), and the
        //      4x4 byte transpose selects byte r = g&3 with __byte_perm.
        {
            const int r4 = g & 3, q2 = g >> 2;
            const u32 selb = (u32)r4 | ((4u + (u32)r4) << 4);
            const u8* kvbase = sKV + (size_t)(4 * qd) * ATT8_KPAD + dq * ATT_DQ + 4 * q2;
#pragma unroll
            for (int i = 0; i < ATT_DQ / 8; ++i) {
                const u8* kvi = kvbase + 8 * i;
                u32 u0 = *reinterpret_cast<const u32*>(kvi + 0 * ATT8_KPAD);
                u32 u1 = *reinterpret_cast<const u32*>(kvi + 1 * ATT8_KPAD);
                u32 u2 = *reinterpret_cast<const u32*>(kvi + 2 * ATT8_KPAD);
                u32 u3 = *reinterpret_cast<const u32*>(kvi + 3 * ATT8_KPAD);
                const u32 b0 = __byte_perm(__byte_perm(u0, u1, selb), __byte_perm(u2, u3, selb), 0x5410);
                u0 = *reinterpret_cast<const u32*>(kvi + 16 * ATT8_KPAD);
                u1 = *reinterpret_cast<const u32*>(kvi + 17 * ATT8_KPAD);
                u2 = *reinterpret_cast<const u32*>(kvi + 18 * ATT8_KPAD);
                u3 = *reinterpret_cast<const u32*>(kvi + 19 * ATT8_KPAD);
                const u32 b1 = __byte_perm(__byte_perm(u0, u1, selb), __byte_perm(u2, u3, selb), 0x5410);
                float tmp[4];
                csa_mma8z(tmp, pa, b0, b1);
                o[i][0] = __fmaf_rn(tmp[0], po0, o[i][0]);
                o[i][1] = __fmaf_rn(tmp[1], po0, o[i][1]);
                o[i][2] = __fmaf_rn(tmp[2], po1, o[i][2]);
                o[i][3] = __fmaf_rn(tmp[3], po1, o[i][3]);
            }
        }
        __syncthreads();  // every warp done reading sKV before the next tile overwrites it
        if (t + 1 < total) {
            stage(t + 1);
            __syncthreads();  // tile t+1 visible to every warp
        }
    }

    // Head denominator is the sum of the four qd lanes' partial weights.
    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
    u16* dst0 = out + ((size_t)row * CSA_HEADS + h0 + g) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
    u16* dst1 = out + ((size_t)row * CSA_HEADS + h0 + g + 8) * CSA_LATENT + dq * ATT_DQ + 2 * qd;
#pragma unroll
    for (int i = 0; i < ATT_DQ / 8; ++i) {
        *reinterpret_cast<u32*>(dst0 + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
        *reinterpret_cast<u32*>(dst1 + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7b. Dense prefill multi-query-row attention (opt-in: `REXL3_LING_CSA_ATTEND_DENSE=1`, default OFF).
//     One CTA owns a tile of ATT_QT = 16 consecutive query rows x ONE head: grid = (ceil(rows/16), 64), 256 threads
//     (8 warps). Each warp owns 64 of the 512 latent output columns for PV (`o` is 8 m16n8 tiles = 32 floats/lane
//     instead of 64, keeping per-thread state small enough for 2 CTAs/SM with no spills). For QK the 8 warps split the
//     two 8-key halves of the 16-key tile x the four d-quarters of the 512 latent columns: warp
//     wid = key_half * 4 + dq (key_half 0 => keys 0..7, 1 => keys 8..15; dq => latent cols dq*128..dq*128+127).
//     The m16n8k16 operands are transposed relative to `ling_csa_attend_kernel`:
//       * A [16 rows x 16 dims] = the 16 QUERY ROWS (old: 16 heads of a head tile), loaded once per CTA into the
//         warp's 8 k16 A-fragments (`qa`) of its d-quarter, fixed ascending k16 chain from +0.0.
//       * B [8 keys x 16 dims] per key half = the tile's keys, staged once into shared memory (`sK`, 16 x 584 halves,
//         18,688 B) by all 256 threads (16 threads a key, 16-byte cp.async chunks; keys past max_nkeys zero-filled).
//       * Score exchange (4 d-quarters x 64 float4) and rope partial (dq == 0 warps, one per key half, 64 float4)
//         use the same per-lane layout and the same `(((p0+p1)+p2)+p3)+rope` fixed order as `ling_csa_attend_kernel`;
//         each row masks its own keys by its own causal length `row_pos[r] + 1`.
//       * PV: A [16 rows x 16 keys] = the packed BF16 softmax weights (same pa layout), B = the transposed latent
//         columns of this warp's 64 output columns; O [16 rows x 64 cols] = 32 floats/lane (8 m16n8 tiles), same
//         rescale order per 16-key tile as the per-row kernel.
//     Because every MMA k-window, online-softmax fold and reduction order matches `ling_csa_attend_kernel`'s, each
//     dense row's output bits are identical to the per-row kernel's (row invariance across chunk shapes), while the
//     KV cache is read once per 16 query rows instead of once per row and the grid is (ceil(rows/16) * 64) CTAs
//     instead of (rows * 2) serial-key CTAs.
//     Shared memory: sK 18,688 B + sX 4,096 B + sR 1,024 B = 23,808 B (up to 4 CTAs/SM on SM121's 100 KiB shared
//     memory with the max-shared carveout). __launch_bounds__(256, 2) caps ptxas at 128 regs/thread so two 256-thread
//     CTAs (16 warps, 4x the old 4-warp CTA) fit one SM's 65,536-register file even with the 32-float O accumulators.
constexpr int ATT_PF_THR = 256;
constexpr int ATT_PF_QW = CSA_LATENT / 8;                                 // 64 output columns a warp
constexpr int ATT_PF_SX_BYTES = ATT_NWQ * ATT_SX_F4 * 16;                  // 4,096 B
constexpr int ATT_PF_SR_BYTES = ATT_SX_F4 * 16;                           // 1,024 B
constexpr int ATT_PF_K_BYTES = ATT_KT * ATT_KPAD * 2;                     // 18,688 B
constexpr int ATT_PF_SMEM_BYTES = ATT_PF_K_BYTES + ATT_PF_SX_BYTES + ATT_PF_SR_BYTES;  // 23,808 B
static_assert(ATT_PF_SMEM_BYTES <= ATT_SMEM_BYTES, "dense prefill shared memory must not grow");
static_assert(ATT_PF_QW * 8 == CSA_LATENT, "8 warps cover the 512 latent columns");

__global__ void __launch_bounds__(ATT_PF_THR, 2)
ling_csa_attend_prefill_dense_kernel(const u16* __restrict__ q_lat, const u16* __restrict__ q_rot,
                                     const u16* __restrict__ cache, int cache_stride,
                                     const int* __restrict__ block_table, int max_blocks,
                                     const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                     const int* __restrict__ meta, float scale, int rows, u16* __restrict__ out) {
    const int r0 = blockIdx.x * ATT_QT;
    const int head = blockIdx.y;  // 0..63
    if (r0 >= rows) return;
    if (!csa_dense_tile_ok(row_slot, row_pos, meta, rows, r0)) return;
    __shared__ __align__(16) unsigned char smem_raw[ATT_PF_SMEM_BYTES];
    u16* sK = reinterpret_cast<u16*>(smem_raw);
    float4* sX = reinterpret_cast<float4*>(smem_raw + ATT_PF_K_BYTES);
    float4* sR = reinterpret_cast<float4*>(smem_raw + ATT_PF_K_BYTES + ATT_PF_SX_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;  // wid = key_half * 4 + d-quarter
    const int kh = wid >> 2, dq = wid & 3;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int rlast = min(r0 + ATT_QT, rows);
    const int slot = row_slot[r0];
    const int* tbl = block_table + (size_t)slot * max_blocks;
    int max_nkeys = 0;
    for (int r = r0; r < rlast; ++r) {
        const int nk = row_pos[r] + 1;
        if (nk > max_nkeys) max_nkeys = nk;
    }
    const int total = (max_nkeys + ATT_KT - 1) / ATT_KT;
    const int row_lo = r0 + g, row_hi = r0 + g + 8;  // M rows held by lane group g
    const bool ok_lo = row_lo < rlast, ok_hi = row_hi < rlast;
    const int nkeys_lo = ok_lo ? row_pos[row_lo] + 1 : 0;
    const int nkeys_hi = ok_hi ? row_pos[row_hi] + 1 : 0;

    // Q A-fragments [16 query rows x this warp's d-quarter of 128 latent columns] (same fragment layout as the old
    // kernel's per-head A loads, with query rows in place of heads).
    u32 qa[ATT_DQ / 16][4];
    const u16* ql_lo = q_lat + ((size_t)(ok_lo ? row_lo : r0) * CSA_HEADS + head) * CSA_LATENT;
    const u16* ql_hi = q_lat + ((size_t)(ok_hi ? row_hi : r0) * CSA_HEADS + head) * CSA_LATENT;
#pragma unroll
    for (int k = 0; k < ATT_DQ / 16; ++k) {
        const int c = dq * ATT_DQ + 16 * k + 2 * qd;
        qa[k][0] = ok_lo ? *reinterpret_cast<const u32*>(ql_lo + c) : 0u;
        qa[k][1] = ok_hi ? *reinterpret_cast<const u32*>(ql_hi + c) : 0u;
        qa[k][2] = ok_lo ? *reinterpret_cast<const u32*>(ql_lo + c + 8) : 0u;
        qa[k][3] = ok_hi ? *reinterpret_cast<const u32*>(ql_hi + c + 8) : 0u;
    }
    // Rope A-fragments (dq == 0 warps only, 64 channels) are loaded per key tile from the L1-hot q_rot slice, as in
    // the per-row kernel, so no 16 extra Q registers stay live across the KV loop.
    const u16* qrot_lo = q_rot + ((size_t)(ok_lo ? row_lo : r0) * CSA_HEADS + head) * CSA_RDIM + 2 * qd;
    const u16* qrot_hi = q_rot + ((size_t)(ok_hi ? row_hi : r0) * CSA_HEADS + head) * CSA_RDIM + 2 * qd;

    // Stage key tile t (keys t*16 .. t*16+15) into sK; 256 threads = 16 threads a key (5 16-byte chunks each). Keys
    // at or past max_nkeys are zero-filled (cp.async src-size 0), so a shorter row's masked keys carry V = 0.
    auto stage_k = [&](int t) {
        const int key = tid >> 4, sub = tid & 15;
        const int jj = t * ATT_KT + key;
        const bool in = jj < max_nkeys;
        const int tok = in ? jj : 0;
        const int blk = tbl[tok / CSA_PAGE_TOKENS];
        const long long cr = (long long)blk * CSA_PAGE_TOKENS + (tok % CSA_PAGE_TOKENS);
        const u16* rowbase = cache + cr * cache_stride;
#pragma unroll
        for (int c8 = sub; c8 < CSA_KEY / 8; c8 += 16)
            csa_cp16(sK + key * ATT_KPAD + c8 * 8, rowbase + c8 * 8, in);
    };

    float o[ATT_PF_QW / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_PF_QW / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale2 = __fmul_rn(scale, LOG2E);

    stage_k(0);
    csa_commit();
    for (int t = 0; t < total; ++t) {
        csa_wait_group<0>();
        __syncthreads();  // tile t visible to every warp
        const u16* tile = sK;

        // ---- QK: 16 query rows x this warp's 8-key half over this d-quarter's 128 latent columns, ascending k16
        float sv[4];
        {
            const int ldrow = kh * 8 + (lane & 7);
            const int ldcol = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int k = 0; k < ATT_DQ / 16; ++k) {
                u32 b[2];
                csa_ldmatrix2(b, tile + ldrow * ATT_KPAD + dq * ATT_DQ + 16 * k + ldcol);
                if (k == 0) {
                    csa_mma0(sv, qa[k], b[0], b[1]);
                } else {
                    csa_mma(sv, qa[k], b[0], b[1]);
                }
            }
        }
        if (dq == 0) {
            float sr[4];
            const int ldrow = kh * 8 + (lane & 7);
            const int ldcol = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int k = 0; k < CSA_RDIM / 16; ++k) {
                u32 b[2];
                csa_ldmatrix2(b, tile + ldrow * ATT_KPAD + CSA_LATENT + 16 * k + ldcol);
                u32 qr4[4];
                qr4[0] = ok_lo ? *reinterpret_cast<const u32*>(qrot_lo + 16 * k) : 0u;
                qr4[1] = ok_hi ? *reinterpret_cast<const u32*>(qrot_hi + 16 * k) : 0u;
                qr4[2] = ok_lo ? *reinterpret_cast<const u32*>(qrot_lo + 16 * k + 8) : 0u;
                qr4[3] = ok_hi ? *reinterpret_cast<const u32*>(qrot_hi + 16 * k + 8) : 0u;
                if (k == 0) {
                    csa_mma0(sr, qr4, b[0], b[1]);
                } else {
                    csa_mma(sr, qr4, b[0], b[1]);
                }
            }
            sR[kh * 32 + lane] = make_float4(sr[0], sr[1], sr[2], sr[3]);
        }
        // ---- d-quarter partials exchange: fixed dq = 0, 1, 2, 3 sum, rope added last (identical to per-row kernel)
        sX[dq * ATT_SX_F4 + kh * 32 + lane] = make_float4(sv[0], sv[1], sv[2], sv[3]);
        __syncthreads();
        float sc[ATT_KT / 8][4];
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const float4 a = sX[0 * ATT_SX_F4 + n * 32 + lane], b = sX[1 * ATT_SX_F4 + n * 32 + lane];
            const float4 c = sX[2 * ATT_SX_F4 + n * 32 + lane], d = sX[3 * ATT_SX_F4 + n * 32 + lane];
            const float4 v = sR[n * 32 + lane];
            sc[n][0] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x), v.x);
            sc[n][1] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y), v.y);
            sc[n][2] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.z, b.z), c.z), d.z), v.z);
            sc[n][3] = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(a.w, b.w), c.w), d.w), v.w);
        }

        // ---- online softmax fold (log2 domain): each row masks keys >= its own nkeys = pos + 1
        const int kb = t * ATT_KT + 2 * qd;
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const int kk = kb + 8 * n;
            sc[n][0] = kk < nkeys_lo ? __fmul_rn(sc[n][0], scale2) : -INFINITY;
            sc[n][1] = kk + 1 < nkeys_lo ? __fmul_rn(sc[n][1], scale2) : -INFINITY;
            sc[n][2] = kk < nkeys_hi ? __fmul_rn(sc[n][2], scale2) : -INFINITY;
            sc[n][3] = kk + 1 < nkeys_hi ? __fmul_rn(sc[n][3], scale2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
#pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const float a0 = m0 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m0, n0));
        const float a1 = m1 == -INFINITY ? 0.0f : csa_ex2(__fsub_rn(m1, n1));
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const int kk = kb + 8 * n;
            sc[n][0] = kk < nkeys_lo ? csa_ex2(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = kk + 1 < nkeys_lo ? csa_ex2(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = kk < nkeys_hi ? csa_ex2(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = kk + 1 < nkeys_hi ? csa_ex2(__fsub_rn(sc[n][3], n1)) : 0.0f;
        }
        u32 pa[ATT_KT / 16][4];
#pragma unroll
        for (int j = 0; j < ATT_KT / 16; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < ATT_KT / 8; ++n) {
            const u32 wlo = pa[n >> 1][(n & 1) * 2], whi = pa[n >> 1][(n & 1) * 2 + 1];
            const float x0 = __uint_as_float(wlo << 16), x1 = __uint_as_float(wlo & 0xffff0000u);
            const float y0 = __uint_as_float(whi << 16), y1 = __uint_as_float(whi & 0xffff0000u);
            s0 = __fadd_rn(s0, __fadd_rn(x0, x1));
            s1 = __fadd_rn(s1, __fadd_rn(y0, y1));
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < ATT_PF_QW / 8; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }
        // ---- PV over this warp's 64 latent output columns, keys ascending (one k16 instruction per tile)
#pragma unroll
        for (int i = 0; i < ATT_PF_QW / 8; i += 2) {
            u32 b[4];
            csa_ldmatrix4t(b, tile + (8 * (mt & 1) + (lane & 7)) * ATT_KPAD + wid * ATT_PF_QW + i * 8 + (mt >> 1) * 8);
            csa_mma(o[i], pa[0], b[0], b[1]);
            csa_mma(o[i + 1], pa[0], b[2], b[3]);
        }
        __syncthreads();  // every warp done reading sK before the next tile overwrites it
        if (t + 1 < total) {
            stage_k(t + 1);
            csa_commit();
        }
    }

    float lf0 = l0, lf1 = l1;
#pragma unroll
    for (int x = 1; x <= 2; x *= 2) {
        lf0 = __fadd_rn(lf0, __shfl_xor_sync(0xffffffffu, lf0, x));
        lf1 = __fadd_rn(lf1, __shfl_xor_sync(0xffffffffu, lf1, x));
    }
    const float il0 = lf0 > 0.0f ? __fdiv_rn(1.0f, lf0) : 0.0f;
    const float il1 = lf1 > 0.0f ? __fdiv_rn(1.0f, lf1) : 0.0f;
    if (ok_lo) {
        u16* dst = out + ((size_t)row_lo * CSA_HEADS + head) * CSA_LATENT + wid * ATT_PF_QW + 2 * qd;
#pragma unroll
        for (int i = 0; i < ATT_PF_QW / 8; ++i)
            *reinterpret_cast<u32*>(dst + 8 * i) = pack2(__fmul_rn(o[i][0], il0), __fmul_rn(o[i][1], il0));
    }
    if (ok_hi) {
        u16* dst = out + ((size_t)row_hi * CSA_HEADS + head) * CSA_LATENT + wid * ATT_PF_QW + 2 * qd;
#pragma unroll
        for (int i = 0; i < ATT_PF_QW / 8; ++i)
            *reinterpret_cast<u32*>(dst + 8 * i) = pack2(__fmul_rn(o[i][2], il1), __fmul_rn(o[i][3], il1));
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 8. Expand + head-wise sigmoid gate (`forward` L1216, L1248-1254): `out[h][d] = bf16(context[h] @ w_vc[h])`, then
//    multiplied by bf16(sigmoid(g_proj(x)[h])). Optional gate (nullable; the ungated path instantiates GATED=false).
//    Uses the same BF16 tensor-core GEMM template as absorb with K=512, N=128 (grid (ceil(rows/16), 1, 64)):
//    the gate is resolved once per (row, head) into shared memory, then the bf16-rounded accumulator is multiplied
//    by the bf16-rounded sigmoid and rounded once more, matching the upstream double rounding. Shared: 30,016 B.
//    Reuse rung 1: the head-major 3-D w_vc layout and bf16-rounded gate multiply are CSA's.

// ----------------------------------------------------------------------------------------------------------------
// 9. Speculative-tree cache append and winning-path compaction (zero extra VRAM).
//
// 9a. `ling_csa_append_tree_kernel` (`gb_ling_csa_append_tree`): the tree-safe twin of `gb_mlag_kv_prep` for one
//     single-sequence verify window. For every tree node r in 0..rows-1 it writes the RMSNormed latent + rotated
//     k_rope into cache slot `base_pos + r` (page-table indexed, so a window straddling a 256-token page boundary
//     writes across the two pages), with the RoPE angle taken at the node's TRUE sequence position
//     `rope_pos = base_pos + depth[r]` (byte r of `tree_depths`). Siblings at the same depth share `rope_pos` but
//     never share a cache row, so nothing collides. The arithmetic (fixed tree reduction for the latent RMSNorm,
//     half-split rope pair `(2i, 2i+1)`) is the exact arithmetic of `gb_mlag_kv_prep`, so a sequential T = 1 append
//     and a tree append of the same token produce identical cache bits.
//     VL packs (`rope_per_row != 0`, e.g. Ling-3.3-Flash-V2): cos/sin are per-row `[rows][FREQ]` tables where row r
//     ALREADY carries the exact M-RoPE values for `base_pos + depth[r]`; index the r-th table row directly instead of
//     `base_pos + depth[r]` (which would read past the table and panic the host assertion).
template <bool META_DEV>
__global__ void __launch_bounds__(256) ling_csa_append_tree_kernel(const u16* __restrict__ kv, int kv_stride,
                                                                   const u16* __restrict__ norm_w,
                                                                   const float* __restrict__ cos,
                                                                   const float* __restrict__ sin, int table_stride,
                                                                   const int* __restrict__ block_table, int max_blocks,
                                                                   int slot_s, int base_pos_s, int rows,
                                                                   uint64_t tree_depths_s, int rope_per_row,
                                                                   u16* __restrict__ cache, int cache_stride,
                                                                   const uint64_t* __restrict__ tree_meta) {
    // CUDA-graph-safe `_dev` path: slot/base_pos/tree_depths come from `tree_meta` on device.
    const uint64_t meta_slot_pos = META_DEV ? __ldg(&tree_meta[3]) : 0ull;
    const int slot = META_DEV ? (int)(uint32_t)meta_slot_pos : slot_s;
    const int base_pos = META_DEV ? (int)(uint32_t)(meta_slot_pos >> 32) : base_pos_s;
    const uint64_t tree_depths = META_DEV ? __ldg(&tree_meta[1]) : tree_depths_s;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int depth = csa_tree_depth(tree_depths, r);
    const int pos = base_pos + r;             // cache slot of node r
    const int rope_pos = rope_per_row ? r : (base_pos + depth);  // VL pack: per-row table; else position-indexed
    const int blk = block_table[(size_t)slot * max_blocks + pos / CSA_PAGE_TOKENS];
    if (blk < 0) return;
    const u16* src = kv + (size_t)r * kv_stride;
    u16* dst = cache + ((size_t)blk * CSA_PAGE_TOKENS + (pos % CSA_PAGE_TOKENS)) * cache_stride;
    __shared__ float red[256];
    // latent RMSNorm: fixed ascending tree reduction, bit-identical to kv_prep_kernel (mla_gated.cu).
    float ss = 0.0f;
    for (int c = threadIdx.x; c < CSA_LATENT; c += 256) {
        const float v = bf2f(src[c]);
        ss = __fmaf_rn(v, v, ss);
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        const float r0 = red[threadIdx.x] + red[threadIdx.x + 128];
        const float r2 = red[threadIdx.x + 64] + red[threadIdx.x + 192];
        const float r1 = red[threadIdx.x + 32] + red[threadIdx.x + 160];
        const float r3 = red[threadIdx.x + 96] + red[threadIdx.x + 224];
        float v = (r0 + r2) + (r1 + r3);
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(__fdiv_rn(red[0], (float)CSA_LATENT) + 1e-6f);
    for (int c = threadIdx.x; c < CSA_LATENT; c += 256) {
        dst[c] = f2bf(__fmul_rn(__fmul_rn(bf2f(src[c]), inv), bf2f(norm_w[c])));
    }
    // rope at the TRUE position: pair (2i, 2i+1) rotated with cos/sin[rope_pos][i], stored half-split.
    const float* cs = cos + (size_t)rope_pos * table_stride;
    const float* sn = sin + (size_t)rope_pos * table_stride;
    for (int i = threadIdx.x; i < CSA_FREQ; i += 256) {
        const float a = bf2f(src[CSA_LATENT + 2 * i]);
        const float b = bf2f(src[CSA_LATENT + 2 * i + 1]);
        const float ci = cs[i], si = sn[i];
        dst[CSA_LATENT + i] = f2bf(__fsub_rn(__fmul_rn(a, ci), __fmul_rn(b, si)));
        dst[CSA_LATENT + CSA_FREQ + i] = f2bf(__fadd_rn(__fmul_rn(b, ci), __fmul_rn(a, si)));
    }
}

// 9b. `ling_csa_compact_kv_kernel`: copy cache row (latent + k_rope) from slot position `base_pos + win_path[i]`
//     to `base_pos + i` for the winning path's i in 0..win_len-1. `win_path` is strictly increasing with
//     win_path[0] == 0, so `win_path[i] >= i`: no destination is ever a source of a later copy and the in-place,
//     page-table-addressed compaction is race-free (one block per i, 256 threads copy the 576-wide row).
__global__ void __launch_bounds__(256) ling_csa_compact_kv_kernel(u16* __restrict__ cache, int cache_stride,
                                                                 const int* __restrict__ block_table, int max_blocks,
                                                                 int slot, int base_pos, int win_len,
                                                                 uint64_t win_path) {
    const int i = blockIdx.x;
    if (i >= win_len) return;
    const int src_pos = base_pos + csa_tree_byte(win_path, i);
    const int dst_pos = base_pos + i;
    if (src_pos == dst_pos) return;
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int sb = tbl[src_pos / CSA_PAGE_TOKENS];
    const int db = tbl[dst_pos / CSA_PAGE_TOKENS];
    if (sb < 0 || db < 0) return;
    const u16* src = cache + ((size_t)sb * CSA_PAGE_TOKENS + (src_pos % CSA_PAGE_TOKENS)) * cache_stride;
    u16* dst = cache + ((size_t)db * CSA_PAGE_TOKENS + (dst_pos % CSA_PAGE_TOKENS)) * cache_stride;
    for (int c = threadIdx.x; c < cache_stride; c += 256) dst[c] = src[c];
}

// 9c. `ling_csa_compact_feat_kernel`: the same winning-path compaction for the indexer's raw `wk(x)` and
//     `wk_gate(x)` paged feature planes (128 bf16 each). One block per path slot, 128 threads.
__global__ void __launch_bounds__(CSA_D) ling_csa_compact_feat_kernel(u16* __restrict__ wk_plane, u16* __restrict__ wkg_plane,
                                                                     const int* __restrict__ block_table, int max_blocks,
                                                                     int slot, int base_pos, int win_len,
                                                                     uint64_t win_path) {
    const int i = blockIdx.x;
    const int d = threadIdx.x;
    if (i >= win_len) return;
    const int src_pos = base_pos + csa_tree_byte(win_path, i);
    const int dst_pos = base_pos + i;
    if (src_pos == dst_pos) return;
    const int* tbl = block_table + (size_t)slot * max_blocks;
    const int sb = tbl[src_pos / CSA_PAGE_TOKENS];
    const int db = tbl[dst_pos / CSA_PAGE_TOKENS];
    if (sb < 0 || db < 0) return;
    const size_t srow = (size_t)sb * CSA_PAGE_TOKENS + (src_pos % CSA_PAGE_TOKENS);
    const size_t drow = (size_t)db * CSA_PAGE_TOKENS + (dst_pos % CSA_PAGE_TOKENS);
    wk_plane[drow * CSA_D + d] = wk_plane[srow * CSA_D + d];
    wkg_plane[drow * CSA_D + d] = wkg_plane[srow * CSA_D + d];
}

// 9d. `ling_csa_compact_pool_kernel`: refresh the indexer pool entries that the compacted path touched — pools
//     p in `[base_pos / 4, (base_pos + win_len - 1) / 4]` that are COMPLETE after compaction (4p + 3 <=
//     base_pos + win_len - 1). The pool equation, bf16 rounding, LayerNorm statistics and block-first-token rope
//     are the exact arithmetic of `ling_csa_pool_kernel` over the (already compacted) feature planes, so the pool
//     plane matches a sequential T = 1 append of the winning path. Incomplete trailing pools are left alone: a
//     later normal `pool_update` overwrites them when their fourth token lands.
__global__ void __launch_bounds__(CSA_D) ling_csa_compact_pool_kernel(const u16* __restrict__ wk_plane,
                                                                      const u16* __restrict__ wkg_plane,
                                                                      const float* __restrict__ ape,
                                                                      const u16* __restrict__ ln_w,
                                                                      const u16* __restrict__ ln_b,
                                                                      const float* __restrict__ inv_freq,
                                                                      const int* __restrict__ block_table, int max_blocks,
                                                                      int slot, int base_pos, int win_len,
                                                                      int pool_slot_stride, int max_pools,
                                                                      u16* __restrict__ pool) {
    const int p = base_pos / CSA_RATIO + blockIdx.x;
    const int d = threadIdx.x;
    if (p * CSA_RATIO + CSA_RATIO - 1 > base_pos + win_len - 1 || p >= max_pools) return;
    const int tok0 = p * CSA_RATIO;
    __shared__ float xs[CSA_D], ys[CSA_D];
    __shared__ float mean_s, rstd_s;
    float g[CSA_RATIO], k[CSA_RATIO];
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) {
        const int t = tok0 + j;
        if (block_table[(size_t)slot * max_blocks + t / CSA_PAGE_TOKENS] < 0) return;
        const long long row = csa_page_row(block_table, max_blocks, slot, t);
        g[j] = __fadd_rn(bf2f(wkg_plane[row * CSA_D + d]), ape[j * CSA_D + d]);
        k[j] = bf2f(wk_plane[row * CSA_D + d]);
    }
    const float m = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3]));
    float e[CSA_RATIO], s = 0.f;
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) {
        e[j] = expf(__fsub_rn(g[j], m));
        s = __fadd_rn(s, e[j]);
    }
    float pooled = 0.f;
#pragma unroll
    for (int j = 0; j < CSA_RATIO; ++j) pooled = __fadd_rn(pooled, __fmul_rn(__fdiv_rn(e[j], s), k[j]));
    const float x = bf2f(f2bf(pooled));
    xs[d] = x;
    __syncthreads();
    if (d == 0) {
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < CSA_D; ++i) sum = __fadd_rn(sum, xs[i]);
        const float mean = __fmul_rn(sum, 1.0f / (float)CSA_D);
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < CSA_D; ++i) {
            const float dd = __fsub_rn(xs[i], mean);
            sq = __fadd_rn(sq, __fmul_rn(dd, dd));
        }
        const float var = __fmul_rn(sq, 1.0f / (float)CSA_D);
        mean_s = mean;
        rstd_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, 1e-6f)));
    }
    __syncthreads();
    const float mean = mean_s, rstd = rstd_s;
    ys[d] = __fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xs[d], mean), rstd), bf2f(ln_w[d])), bf2f(ln_b[d]));
    __syncthreads();
    u16* prow = pool + ((size_t)slot * pool_slot_stride + p) * CSA_D;
    if (d < CSA_FREQ) {
        const int i = d;
        const double angle = (double)tok0 * (double)inv_freq[i];
        const float c = (float)cos(angle), sn = (float)sin(angle);
        const float a = ys[2 * i], b = ys[2 * i + 1];
        prow[2 * i] = f2bf(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, sn)));
        prow[2 * i + 1] = f2bf(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, sn)));
    } else if (d >= CSA_RDIM) {
        prow[d] = f2bf(ys[d]);
    }
}

// Indexer tree feature write (`gb_ling_csa_append_indexer_tree_raw`): write tree node r's raw `wk(x)` / `wk_gate(x)`
// rows into paged feature slots `base_pos + r`, exactly like `ling_csa_feat_put_kernel` but with an implicit scalar
// slot base (siblings get DISTINCT slots `base_pos + r`; nothing collides on a shared depth). `planes.pool` is NOT
// touched: during a verify the committed pools `< base_pos / 4` are read-only, and `compact_tree_kv` compacts these
// feature rows along `win_path` and refreshes every touched pool on commit.
template <bool META_DEV>
__global__ void __launch_bounds__(CSA_D) ling_csa_append_indexer_tree_kernel(const u16* __restrict__ wk_rows,
                                                                            const u16* __restrict__ wkg_rows,
                                                                            const int* __restrict__ block_table,
                                                                            int max_blocks, int slot_s, int base_pos_s,
                                                                            int rows, u16* __restrict__ wk_plane,
                                                                            u16* __restrict__ wkg_plane,
                                                                            const uint64_t* __restrict__ tree_meta) {
    // CUDA-graph-safe `_dev` path: slot/base_pos come from `tree_meta[3]` on device.
    const uint64_t meta_slot_pos = META_DEV ? __ldg(&tree_meta[3]) : 0ull;
    const int slot = META_DEV ? (int)(uint32_t)meta_slot_pos : slot_s;
    const int base_pos = META_DEV ? (int)(uint32_t)(meta_slot_pos >> 32) : base_pos_s;
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (r >= rows) return;
    const int pos = base_pos + r;
    const int blk = block_table[(size_t)slot * max_blocks + pos / CSA_PAGE_TOKENS];
    if (blk < 0) return;
    const size_t row = (size_t)blk * CSA_PAGE_TOKENS + (pos % CSA_PAGE_TOKENS);
    wk_plane[row * CSA_D + d] = wk_rows[(size_t)r * CSA_D + d];
    wkg_plane[row * CSA_D + d] = wkg_rows[(size_t)r * CSA_D + d];
}

}  // namespace

GB_EXPORT int gb_ling_csa_feat_put(const void* wk_rows, const void* wkg_rows, const int* block_table, int max_blocks,
                                   const int* row_slot, const int* row_pos, int rows, void* wk_plane, void* wkg_plane, void* stream) {
    if (wk_rows == nullptr || wkg_rows == nullptr || wk_plane == nullptr || wkg_plane == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS || max_blocks <= 0) return ERR_INVALID;
    ling_csa_feat_put_kernel<<<rows, CSA_D, 0, gb_stream(stream)>>>((const u16*)wk_rows, (const u16*)wkg_rows, block_table, max_blocks,
                                                                    row_slot, row_pos, rows, (u16*)wk_plane, (u16*)wkg_plane);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_pool(const void* wk_plane, const void* wkg_plane, const void* ape, const void* ln_w, const void* ln_b,
                               const void* inv_freq, const int* block_table, int max_blocks, const int* row_slot,
                               const int* row_pos, int rows, int pool_slot_stride, int max_pools, void* pool, void* stream) {
    if (wk_plane == nullptr || wkg_plane == nullptr || ape == nullptr || ln_w == nullptr || ln_b == nullptr || inv_freq == nullptr ||
        pool == nullptr)
        return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS || max_blocks <= 0 || max_pools <= 0) return ERR_INVALID;
    ling_csa_pool_kernel<<<rows, CSA_D, 0, gb_stream(stream)>>>((const u16*)wk_plane, (const u16*)wkg_plane, (const float*)ape,
                                                                (const u16*)ln_w, (const u16*)ln_b, (const float*)inv_freq, block_table,
                                                                max_blocks, row_slot, row_pos, rows, pool_slot_stride, max_pools,
                                                                (u16*)pool);
    return GB_CHECK_LAUNCH();
}

namespace {
int ling_csa_score_launch(const void* q, const void* w, const void* pool, int pool_slot_stride, int n_pools_max,
                          int s_stride, const int* row_slot, const int* row_pos, int rows, int skip_dense, void* scores,
                          void* stream) {
    if (q == nullptr || w == nullptr || pool == nullptr || scores == nullptr || row_slot == nullptr || row_pos == nullptr)
        return ERR_INVALID;
    if (rows <= 0 || n_pools_max <= 0) return 0;
    if (rows > CSA_MAX_ROWS || pool_slot_stride <= 0 || n_pools_max > s_stride || n_pools_max > pool_slot_stride)
        return ERR_INVALID;
    // Pool tile goes on gridDim.x (limit 2^31 - 1), not gridDim.y (limit 65535), because 262K context has 65536
    // pools and 1M context has 262144 pools. Each CTA covers SC_P_TILE = 64 consecutive pools for one row; the
    // prefill kernel tiles SC_QTILE = 16 query rows per CTA sharing the staged key tile (`REXL3_LING_CSA_PREFILL_OPT=0`
    // turns it off; rows < 16 keep the per-row kernel).
    const unsigned gx = (unsigned)((n_pools_max + SC_P_TILE - 1) / SC_P_TILE);
    if (rows >= SC_QTILE && ling_csa_prefill_opt()) {
        dim3 grid(gx, (unsigned)((rows + SC_QTILE - 1) / SC_QTILE));
        ling_csa_score_prefill_kernel<<<grid, SC_BLK, 0, gb_stream(stream)>>>((const u16*)q, (const float*)w, (const u16*)pool,
                                                                              pool_slot_stride, n_pools_max, s_stride, row_slot,
                                                                              row_pos, rows, skip_dense, (float*)scores);
        return GB_CHECK_LAUNCH();
    }
    dim3 grid(gx, (unsigned)rows);
    ling_csa_score_kernel<<<grid, SC_BLK, 0, gb_stream(stream)>>>((const u16*)q, (const float*)w, (const u16*)pool,
                                                                 pool_slot_stride, n_pools_max, s_stride, row_slot, row_pos,
                                                                 rows, skip_dense, (float*)scores);
    return GB_CHECK_LAUNCH();
}
}  // namespace

GB_EXPORT int gb_ling_csa_score(const void* q, const void* w, const void* pool, int pool_slot_stride, int n_pools_max,
                                int s_stride, const int* row_slot, const int* row_pos, int rows, void* scores, void* stream) {
    return ling_csa_score_launch(q, w, pool, pool_slot_stride, n_pools_max, s_stride, row_slot, row_pos, rows, 0, scores,
                                 stream);
}

GB_EXPORT int gb_ling_csa_score_fast(const void* q, const void* w, const void* pool, int pool_slot_stride, int n_pools_max,
                                     int s_stride, const int* row_slot, const int* row_pos, int rows, int skip_dense,
                                     void* scores, void* stream) {
    return ling_csa_score_launch(q, w, pool, pool_slot_stride, n_pools_max, s_stride, row_slot, row_pos, rows,
                                 skip_dense != 0 ? 1 : 0, scores, stream);
}

GB_EXPORT int gb_ling_csa_select(const void* scores, int s_stride, const int* row_pos, int rows, void* out, void* meta, void* stream) {
    if (scores == nullptr || row_pos == nullptr || out == nullptr || meta == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS) return ERR_INVALID;
    ling_csa_select_kernel<<<rows, BLK, 0, gb_stream(stream)>>>((const float*)scores, s_stride, row_pos, rows, (int*)out, (int*)meta);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_rope(void* x, const float* cos_tbl, const float* sin_tbl, int rows, int heads, int head_dim,
                               void* stream) {
    if (x == nullptr || cos_tbl == nullptr || sin_tbl == nullptr) return ERR_INVALID;
    if (rows <= 0 || heads <= 0) return 0;
    if (rows > CSA_MAX_ROWS || heads <= 0 || head_dim < CSA_RDIM) return ERR_INVALID;
    dim3 grid((unsigned)rows, (unsigned)heads);
    ling_csa_rope_kernel<<<grid, CSA_FREQ, 0, gb_stream(stream)>>>((u16*)x, cos_tbl, sin_tbl, rows, heads, head_dim);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_split_q_rope(const void* q, const void* cos_tbl, const void* sin_tbl, const int* row_pos, int rows,
                                       void* q_nope, void* q_rot, void* stream) {
    if (q == nullptr || cos_tbl == nullptr || sin_tbl == nullptr || row_pos == nullptr || q_nope == nullptr || q_rot == nullptr)
        return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS) return ERR_INVALID;
    dim3 grid((unsigned)rows, CSA_HEADS);
    ling_csa_split_q_rope_kernel<<<grid, 128, 0, gb_stream(stream)>>>((const u16*)q, (const float*)cos_tbl,
                                                                     (const float*)sin_tbl, row_pos, rows, (u16*)q_nope,
                                                                     (u16*)q_rot);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_rope_table(void* x, const void* cos_tbl, const void* sin_tbl, const int* row_pos, int rows, int heads,
                                     int head_dim, void* stream) {
    if (x == nullptr || cos_tbl == nullptr || sin_tbl == nullptr || row_pos == nullptr) return ERR_INVALID;
    if (rows <= 0 || heads <= 0) return 0;
    if (rows > CSA_MAX_ROWS || head_dim < CSA_RDIM) return ERR_INVALID;
    dim3 grid((unsigned)rows, (unsigned)heads);
    ling_csa_rope_table_kernel<<<grid, CSA_FREQ, 0, gb_stream(stream)>>>((u16*)x, (const float*)cos_tbl,
                                                                        (const float*)sin_tbl, row_pos, rows, heads, head_dim);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_absorb(const void* q_nope, const void* w_kc, void* q_lat, int rows, void* stream) {
    if (q_nope == nullptr || w_kc == nullptr || q_lat == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS) return ERR_INVALID;
    dim3 grid((unsigned)((rows + CSA_BM - 1) / CSA_BM), (unsigned)(CSA_LATENT / CSA_BN), (unsigned)CSA_HEADS);
    ling_csa_gemm_kernel<CSA_NO, CSA_LATENT, false><<<grid, CSA_ATHR, 0, gb_stream(stream)>>>(
        (const u16*)q_nope, (int64_t)CSA_HEADS * CSA_NO, CSA_NO, (const u16*)w_kc, (u16*)q_lat, rows, nullptr, CSA_HEADS);
    return GB_CHECK_LAUNCH();
}

// One-time `MaxShared` carveout opt-in for the 2-CTA 32-head attend kernel (function-local static: initialized once, so
// a later CUDA graph capture only reads the flag and never calls `cudaFuncSetAttribute`). Non-fatal on failure.
static inline bool ling_csa_attend_smem_carveout() {
    if (!ling_csa_attend_max_smem()) return false;
    static int ok = -1;
    if (ok < 0) {
        const cudaError_t e = cudaFuncSetAttribute((const void*)ling_csa_attend_kernel,
                                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   cudaSharedmemCarveoutMaxShared);
        ok = (e == cudaSuccess) ? 1 : 0;
        (void)cudaGetLastError();
    }
    return ok != 0;
}

// One-time opt-in for the dynamic-shared-memory dbuf attend kernel: both MaxDynamicSharedMemorySize (47,616 B) and
// MaxShared carveout (2 CTAs/SM inside 100 KiB: 2 x 47,616 + 2 KiB reserved = 97,280 B). Function-local static so a
// later CUDA graph capture only reads the flag. Non-fatal on failure (the launcher falls back to `ling_csa_attend_kernel`).
static inline bool ling_csa_attend_dbuf_smem_ok() {
    if (!ling_csa_attend_max_smem()) return false;
    static int ok = -1;
    if (ok < 0) {
        const cudaError_t e1 = cudaFuncSetAttribute((const void*)ling_csa_attend_dbuf_kernel,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_DBUF_SMEM_BYTES);
        const cudaError_t e2 = cudaFuncSetAttribute((const void*)ling_csa_attend_dbuf_kernel,
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    cudaSharedmemCarveoutMaxShared);
        ok = (e1 == cudaSuccess && e2 == cudaSuccess) ? 1 : 0;
        (void)cudaGetLastError();
    }
    return ok != 0;
}

static inline bool ling_csa_attend64_smem_ok() {
    static int ok = -1;
    if (ok < 0) {
        const cudaError_t e = cudaFuncSetAttribute((const void*)ling_csa_attend64_kernel,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, ATT64_SMEM_BYTES);
        ok = (e == cudaSuccess) ? 1 : 0;
        (void)cudaGetLastError();
    }
    return ok != 0;
}

GB_EXPORT int gb_ling_csa_attend(const void* q_lat, const void* q_rot, const void* cache, int cache_stride,
                                 const int* block_table, int max_blocks, const int* row_slot, const int* row_pos,
                                 const int* sel, int sel_stride, const int* meta, float scale, int rows, void* out,
                                 void* stream) {
    if (q_lat == nullptr || q_rot == nullptr || cache == nullptr || sel == nullptr || meta == nullptr || out == nullptr)
        return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS || max_blocks <= 0 || cache_stride < CSA_KEY || sel_stride < CSA_K_OUT) return ERR_INVALID;
    if (ling_csa_attend_64h() && rows >= ATT64_MIN_ROWS && ling_csa_attend64_smem_ok()) {
        // Default path: one 512-thread CTA covers all 64 heads of a row (grid = (rows, 1, 1)); the KV cache tile and
        // sparse top-k gathers are read once per row instead of once per 32-head CTA. Bit-identical to the 2-CTA path.
        dim3 grid64((unsigned)rows, 1);
        ling_csa_attend64_kernel<<<grid64, ATT64_NTHR, ATT64_SMEM_BYTES, gb_stream(stream)>>>(
            (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, row_slot,
            row_pos, sel, sel_stride, meta, scale, rows, (u16*)out);
        int rc = GB_CHECK_LAUNCH();
        if (rc || rows < ATT_QT || !ling_csa_attend_dense()) return rc;
        dim3 pgrid((unsigned)((rows + ATT_QT - 1) / ATT_QT), (unsigned)CSA_HEADS);
        ling_csa_attend_prefill_dense_kernel<<<pgrid, ATT_PF_THR, 0, gb_stream(stream)>>>(
            (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, row_slot,
            row_pos, meta, scale, rows, (u16*)out);
        return GB_CHECK_LAUNCH();
    }
    dim3 grid((unsigned)rows, 2);  // each CTA handles 32 of the 64 heads of one row
    // Prefill (rows >= ATT8_MIN_ROWS) takes the E4M3 m16n8k32 path only when opted in (`REXL3_LING_CSA_ATTEND_FP8=1`);
    // by default every row count keeps the exact BF16 kernel (Wave 11 nsys: FP8 path regressed 4K prefill by +117 ms).
    if (rows >= ATT8_MIN_ROWS && ling_csa_attend_fp8()) {
        ling_csa_attend_fp8_kernel<<<grid, ATT_TNTHR, 0, gb_stream(stream)>>>(
            (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, row_slot,
            row_pos, sel, sel_stride, meta, scale, rows, (u16*)out);
        return GB_CHECK_LAUNCH();
    }
    if (ling_csa_attend_dbuf() && ling_csa_attend_dbuf_smem_ok()) {
        // Default path: dynamic-shared-memory 2-stage cp.async KV ring, bit-identical to `ling_csa_attend_kernel`.
        ling_csa_attend_dbuf_kernel<<<grid, ATT_TNTHR, ATT_DBUF_SMEM_BYTES, gb_stream(stream)>>>(
            (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, row_slot,
            row_pos, sel, sel_stride, meta, scale, rows, (u16*)out);
    } else {
        // Rollback (`REXL3_LING_CSA_ATTEND_DBUF=0`) or failed attribute opt-in: static-shared single-buffered kernel.
        (void)ling_csa_attend_smem_carveout();
        ling_csa_attend_kernel<<<grid, ATT_TNTHR, 0, gb_stream(stream)>>>((const u16*)q_lat, (const u16*)q_rot, (const u16*)cache,
                                                                         cache_stride, block_table, max_blocks, row_slot, row_pos,
                                                                         sel, sel_stride, meta, scale, rows, (u16*)out);
    }
    int rc = GB_CHECK_LAUNCH();
    if (rc || rows < ATT_QT || !ling_csa_attend_dense()) return rc;
    // Opt-in experimental dense prefill kernel (default OFF: the per-row kernel above already beats it ~3x on the
    // dense slices). It recomputes the dense rows bit-identically after the per-row launch.
    dim3 pgrid((unsigned)((rows + ATT_QT - 1) / ATT_QT), (unsigned)CSA_HEADS);
    ling_csa_attend_prefill_dense_kernel<<<pgrid, ATT_PF_THR, 0, gb_stream(stream)>>>(
        (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, row_slot,
        row_pos, meta, scale, rows, (u16*)out);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_ling_csa_expand(const void* ctx, const void* w_vc, const void* gate, void* out, int rows, void* stream) {
    if (ctx == nullptr || w_vc == nullptr || out == nullptr) return ERR_INVALID;
    if (rows <= 0) return 0;
    if (rows > CSA_MAX_ROWS) return ERR_INVALID;
    dim3 grid((unsigned)((rows + CSA_BM - 1) / CSA_BM), (unsigned)(CSA_V / CSA_BN), (unsigned)CSA_HEADS);
    if (gate != nullptr) {
        ling_csa_gemm_kernel<CSA_LATENT, CSA_V, true><<<grid, CSA_ATHR, 0, gb_stream(stream)>>>(
            (const u16*)ctx, (int64_t)CSA_HEADS * CSA_LATENT, CSA_LATENT, (const u16*)w_vc, (u16*)out, rows,
            (const float*)gate, CSA_HEADS);
    } else {
        ling_csa_gemm_kernel<CSA_LATENT, CSA_V, false><<<grid, CSA_ATHR, 0, gb_stream(stream)>>>(
            (const u16*)ctx, (int64_t)CSA_HEADS * CSA_LATENT, CSA_LATENT, (const u16*)w_vc, (u16*)out, rows, nullptr,
            CSA_HEADS);
    }
    return GB_CHECK_LAUNCH();
}

// ====================================================================================================================
// Speculative-tree verify exports (locked contract: rows in [2..=8], n_seq == 1, root = node 0, topological order
// 0 <= parent[r] < r; `anc_mask` / `tree_depths` / `win_path` carry one byte per node / path slot).
// Every tree node is cached in slot position `base_pos + r`; its RoPE angle uses `base_pos + depth[r]`.

// kv: bf16 [rows][kv_stride >= 640] (latent 0..512, raw k_rope 512..576, pad ignored); norm_w bf16 [512];
// cos/sin f32 [max_pos][table_stride >= 32] (position-indexed) or [rows][table_stride >= 32] when `rope_per_row != 0`
// (VL packs: row r already holds the M-RoPE values for `base_pos + depth[r]`); cache bf16 [n_blocks][256][cache_stride
// >= 576].
GB_EXPORT int gb_ling_csa_append_tree(const void* kv, int kv_stride, const void* norm_w, const float* cos,
                                      const float* sin, int table_stride, const int* block_table, int max_blocks,
                                      int slot, int base_pos, int rows, uint64_t tree_depths, int rope_per_row,
                                      void* cache, int cache_stride, void* stream) {
    if (kv == nullptr || norm_w == nullptr || cos == nullptr || sin == nullptr || block_table == nullptr || cache == nullptr)
        return ERR_INVALID;
    if (rows < 2 || rows > 8 || kv_stride < 640 || table_stride < 32 || base_pos < 0 || slot < 0 || max_blocks <= 0 ||
        cache_stride < CSA_KEY)
        return ERR_INVALID;
    for (int r = 0; r < rows; ++r) {
        const int d = (int)((tree_depths >> (8 * r)) & 0xFFull);
        if (d < 0 || d > 7 || d > r) return ERR_INVALID;
    }
    ling_csa_append_tree_kernel<false><<<rows, 256, 0, gb_stream(stream)>>>(
        (const u16*)kv, kv_stride, (const u16*)norm_w, cos, sin, table_stride, block_table, max_blocks, slot, base_pos,
        rows, tree_depths, rope_per_row != 0 ? 1 : 0, (u16*)cache, cache_stride, nullptr);
    return GB_CHECK_LAUNCH();
}

// CUDA-graph-safe twin of `gb_ling_csa_append_tree`: `slot`, `base_pos`, `tree_depths` are read on
// device from `tree_meta` (tree_meta[3] / tree_meta[1]); `rows` stays a fixed graph-key scalar.
GB_EXPORT int gb_ling_csa_append_tree_dev(const void* kv, int kv_stride, const void* norm_w, const float* cos,
                                          const float* sin, int table_stride, const int* block_table, int max_blocks,
                                          const uint64_t* tree_meta, int rows, int rope_per_row, void* cache,
                                          int cache_stride, void* stream) {
    if (kv == nullptr || norm_w == nullptr || cos == nullptr || sin == nullptr || block_table == nullptr ||
        cache == nullptr || tree_meta == nullptr)
        return ERR_INVALID;
    if (rows < 2 || rows > 8 || kv_stride < 640 || table_stride < 32 || max_blocks <= 0 || cache_stride < CSA_KEY)
        return ERR_INVALID;
    ling_csa_append_tree_kernel<true><<<rows, 256, 0, gb_stream(stream)>>>(
        (const u16*)kv, kv_stride, (const u16*)norm_w, cos, sin, table_stride, block_table, max_blocks, 0, 0, rows, 0ull,
        rope_per_row != 0 ? 1 : 0, (u16*)cache, cache_stride, tree_meta);
    return GB_CHECK_LAUNCH();
}

// Indexer tree feature write (`gb_ling_csa_append_indexer_tree_raw`): write tree node r's raw `wk(x)` / `wk_gate(x)`
// rows into paged feature slots `base_pos + r`, exactly like `ling_csa_feat_put_kernel` but with an implicit scalar
// slot base (siblings get DISTINCT slots `base_pos + r`; nothing collides on a shared depth). `planes.pool` is NOT
// touched: during a verify the committed pools `< base_pos / 4` are read-only, and `compact_tree_kv` compacts these
// feature rows along `win_path` and refreshes every touched pool on commit.
GB_EXPORT int gb_ling_csa_append_indexer_tree_raw(const void* wk_rows, const void* wkg_rows, const int* block_table,
                                                  int max_blocks, int slot, int base_pos, int rows, void* wk_plane,
                                                  void* wkg_plane, void* stream) {
    if (wk_rows == nullptr || wkg_rows == nullptr || block_table == nullptr || wk_plane == nullptr || wkg_plane == nullptr)
        return ERR_INVALID;
    if (rows < 2 || rows > 8 || base_pos < 0 || slot < 0 || max_blocks <= 0) return ERR_INVALID;
    ling_csa_append_indexer_tree_kernel<false><<<rows, CSA_D, 0, gb_stream(stream)>>>(
        (const u16*)wk_rows, (const u16*)wkg_rows, block_table, max_blocks, slot, base_pos, rows, (u16*)wk_plane,
        (u16*)wkg_plane, nullptr);
    return GB_CHECK_LAUNCH();
}

// CUDA-graph-safe twin of `gb_ling_csa_append_indexer_tree_raw`.
GB_EXPORT int gb_ling_csa_append_indexer_tree_raw_dev(const void* wk_rows, const void* wkg_rows,
                                                      const int* block_table, int max_blocks, const uint64_t* tree_meta,
                                                      int rows, void* wk_plane, void* wkg_plane, void* stream) {
    if (wk_rows == nullptr || wkg_rows == nullptr || block_table == nullptr || wk_plane == nullptr ||
        wkg_plane == nullptr || tree_meta == nullptr)
        return ERR_INVALID;
    if (rows < 2 || rows > 8 || max_blocks <= 0) return ERR_INVALID;
    ling_csa_append_indexer_tree_kernel<true><<<rows, CSA_D, 0, gb_stream(stream)>>>(
        (const u16*)wk_rows, (const u16*)wkg_rows, block_table, max_blocks, 0, 0, rows, (u16*)wk_plane,
        (u16*)wkg_plane, tree_meta);
    return GB_CHECK_LAUNCH();
}

// committed-prefix selection at scalar `pos` (a verify window passes base_pos - 1): scores f32 [rows][s_stride],
// out i32 [rows][CSA_K_STRIDE], meta i32 [rows][2].
GB_EXPORT int gb_ling_csa_select_tree(const void* scores, int s_stride, int pos, int rows, void* out, void* meta,
                                      void* stream) {
    if (scores == nullptr || out == nullptr || meta == nullptr) return ERR_INVALID;
    if (rows < 2 || rows > 8 || s_stride <= 0) return ERR_INVALID;
    ling_csa_select_tree_kernel<false><<<rows, BLK, 0, gb_stream(stream)>>>((const float*)scores, s_stride, pos, rows,
                                                                          (int*)out, (int*)meta, nullptr);
    return GB_CHECK_LAUNCH();
}

// CUDA-graph-safe twin of `gb_ling_csa_select_tree`: pos = base_pos - 1 is read on device from the
// high 32 bits of `tree_meta[3]` (no per-round host scalar).
GB_EXPORT int gb_ling_csa_select_tree_dev(const void* scores, int s_stride, const uint64_t* tree_meta, int rows,
                                          void* out, void* meta, void* stream) {
    if (scores == nullptr || out == nullptr || meta == nullptr || tree_meta == nullptr) return ERR_INVALID;
    if (rows < 2 || rows > 8 || s_stride <= 0) return ERR_INVALID;
    ling_csa_select_tree_kernel<true><<<rows, BLK, 0, gb_stream(stream)>>>((const float*)scores, s_stride, 0, rows,
                                                                         (int*)out, (int*)meta, tree_meta);
    return GB_CHECK_LAUNCH();
}

// Tree-masked attention: key list of row r = committed prefix (dense 0..prefix_n-1 when prefix_sparse == 0, else
// sel[r][0..prefix_n-1]) followed by ONLY row r's ancestor window rows `base_pos + j` (ascending). Zero extra VRAM.
GB_EXPORT int gb_ling_csa_attend_tree(const void* q_lat, const void* q_rot, const void* cache, int cache_stride,
                                      const int* block_table, int max_blocks, int slot, int base_pos, int rows,
                                      uint64_t anc_mask, const int* sel, int sel_stride, int prefix_n, int prefix_sparse,
                                      float scale, void* out, void* stream) {
    if (q_lat == nullptr || q_rot == nullptr || cache == nullptr || block_table == nullptr || out == nullptr) return ERR_INVALID;
    if (rows < 2 || rows > 8 || base_pos < 0 || slot < 0 || max_blocks <= 0 || cache_stride < CSA_KEY || prefix_n < 0 ||
        prefix_sparse < 0 || prefix_sparse > 1)
        return ERR_INVALID;
    if (prefix_sparse != 0 && (sel == nullptr || sel_stride < CSA_K_OUT)) return ERR_INVALID;
    for (int r = 0; r < rows; ++r) {
        const uint32_t bits = (uint32_t)((anc_mask >> (8 * r)) & 0xFFull);
        if ((bits != 0u) && ((bits & (1u << r)) == 0u || (bits & ~((1u << (r + 1)) - 1u)) != 0u)) return ERR_INVALID;
    }
    dim3 grid((unsigned)rows, 2);  // each CTA handles 32 of the 64 heads of one row
    ling_csa_attend_tree_kernel<false><<<grid, ATT_TNTHR, 0, gb_stream(stream)>>>(
        (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, slot, base_pos,
        rows, anc_mask, sel, sel_stride, prefix_n, prefix_sparse, scale, (u16*)out, nullptr);
    return GB_CHECK_LAUNCH();
}

// CUDA-graph-safe twin of `gb_ling_csa_attend_tree`: slot/base_pos (tree_meta[3]), anc_mask
// (tree_meta[2]), prefix_n/prefix_sparse (tree_meta[4]) are read on device; `rows` stays a fixed
// graph-key scalar. The selected-prefix pointer/stride remain launch constants owned by the graph.
GB_EXPORT int gb_ling_csa_attend_tree_dev(const void* q_lat, const void* q_rot, const void* cache, int cache_stride,
                                          const int* block_table, int max_blocks, const uint64_t* tree_meta, int rows,
                                          const int* sel, int sel_stride, float scale, void* out, void* stream) {
    if (q_lat == nullptr || q_rot == nullptr || cache == nullptr || block_table == nullptr || out == nullptr ||
        tree_meta == nullptr)
        return ERR_INVALID;
    if (rows < 2 || rows > 8 || max_blocks <= 0 || cache_stride < CSA_KEY) return ERR_INVALID;
    dim3 grid((unsigned)rows, 2);  // each CTA handles 32 of the 64 heads of one row
    ling_csa_attend_tree_kernel<true><<<grid, ATT_TNTHR, 0, gb_stream(stream)>>>(
        (const u16*)q_lat, (const u16*)q_rot, (const u16*)cache, cache_stride, block_table, max_blocks, 0, 0, rows, 0ull,
        sel, sel_stride, 0, 0, scale, (u16*)out, tree_meta);
    return GB_CHECK_LAUNCH();
}

// Winning-path compaction: cache rows base_pos + win_path[i] -> base_pos + i (latent + k_rope), the indexer
// feature rows wk/wkg (when wk_plane and wkg_plane are both non-null), and the pool entries of every complete pool
// touched by the compacted path (when pool is non-null; requires ape/ln_w/ln_b/inv_freq and the pool geometry).
GB_EXPORT int gb_ling_csa_compact_tree_kv(void* cache, int cache_stride, const int* block_table, int max_blocks,
                                          int slot, int base_pos, int rows, int win_len, uint64_t win_path,
                                          void* wk_plane, void* wkg_plane, const void* ape, const void* ln_w,
                                          const void* ln_b, const void* inv_freq, int pool_slot_stride, int max_pools,
                                          void* pool, void* stream) {
    if (cache == nullptr || block_table == nullptr) return ERR_INVALID;
    if (rows < 2 || rows > 8 || win_len < 1 || win_len > rows || base_pos < 0 || slot < 0 || max_blocks <= 0 ||
        cache_stride < CSA_KEY)
        return ERR_INVALID;
    if ((wk_plane == nullptr) != (wkg_plane == nullptr)) return ERR_INVALID;
    if (pool != nullptr && (wk_plane == nullptr || ape == nullptr || ln_w == nullptr || ln_b == nullptr || inv_freq == nullptr ||
                            pool_slot_stride <= 0 || max_pools <= 0))
        return ERR_INVALID;
    int prev = -1;
    for (int i = 0; i < win_len; ++i) {
        const int node = (int)((win_path >> (8 * i)) & 0xFFull);
        if (node < 0 || node >= rows || node <= prev || (i == 0 && node != 0)) return ERR_INVALID;
        prev = node;
    }
    cudaStream_t s = gb_stream(stream);
    ling_csa_compact_kv_kernel<<<win_len, 256, 0, s>>>((u16*)cache, cache_stride, block_table, max_blocks, slot, base_pos,
                                                      win_len, win_path);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    if (wk_plane != nullptr) {
        ling_csa_compact_feat_kernel<<<win_len, CSA_D, 0, s>>>((u16*)wk_plane, (u16*)wkg_plane, block_table, max_blocks,
                                                               slot, base_pos, win_len, win_path);
        rc = GB_CHECK_LAUNCH();
        if (rc) return rc;
        if (pool != nullptr) {
            const int p0 = base_pos / CSA_RATIO;
            const int p1 = (base_pos + win_len - 1) / CSA_RATIO;
            const int np = p1 - p0 + 1;
            if (np > 0) {
                ling_csa_compact_pool_kernel<<<np, CSA_D, 0, s>>>(
                    (const u16*)wk_plane, (const u16*)wkg_plane, (const float*)ape, (const u16*)ln_w, (const u16*)ln_b,
                    (const float*)inv_freq, block_table, max_blocks, slot, base_pos, win_len, pool_slot_stride,
                    max_pools, (u16*)pool);
                rc = GB_CHECK_LAUNCH();
            }
        }
    }
    return rc;
}
