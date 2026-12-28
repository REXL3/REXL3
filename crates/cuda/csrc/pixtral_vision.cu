// NemoChonk vision tower: the kernels behind src/pixtral_vision.rs. The tower has 30 pre-norm blocks of width 2048 with 16 heads of 128, a 2-D rotary
// on q and k, full attention among the patches of one image, and a SwiGLU of 6144. Here are the rotary, the attention and the first half of the
// feed-forward; the other GEMMs, the norms and the adapter's activation are the other towers' kernels.
//
// Conventions: q, k and v are the fp16 output of one fused GEMM, a patch a row of [3 * 2048] halves (q | k | v, a head's 128 channels together, in the
// checkpoint's order). Patches are in block order: the four patches of a 28-pixel cell together (upper left, upper right, lower left, lower right), the
// cells in reading order. Scores, softmax and sums are fp32; the softmax weights are rounded to fp16 for the second product. Every kernel has a fixed
// reduction order and no atomics, and a query's result does not depend on which other queries share its thread block.

#include <math.h>
#include <stdint.h>

#include "common.cuh"

namespace {

constexpr int HID = 2048;       // width of the tower
constexpr int HEADS = 16;       // attention heads
constexpr int INTER = 6144;     // width of the gated feed-forward
constexpr int HD = 128;         // channels of a head
constexpr int LD3 = 3 * HID;    // halves of one q | k | v row
constexpr int PAIRS = HD / 2;   // rotary pairs of a head: the first half turns by the patch's row, the second by its column

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 16 bytes global -> shared; `valid` false zero-fills them without reading global memory
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// ---------------------------------------------------------------------------------------------------------------------
// Rotary. Channels (2p, 2p + 1) of every head of q and k turn by the angle of pair p: pairs 0..31 by the patch's row, 32..63 by its column.
// `turn` is the host's table [side][PAIRS] of (cos, sin): turn[i][p] is the angle of pair p at row (or column) i, so nothing is computed here but the
// turn itself. One block a cell of four patches; one warp a patch and half of the pairs, so every load and store is one whole 128-byte line: 32 lanes
// of one pair each, over the 32 heads of q and k.
// ---------------------------------------------------------------------------------------------------------------------

constexpr int ROPE_BATCH = 8;  // lines of a warp in flight together

__global__ void __launch_bounds__(256) rope_kernel(uint32_t* __restrict__ qkv, const float2* __restrict__ turn, int cells_wide) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cell = blockIdx.x, in_cell = warp >> 1, half = warp & 1;
    const int row = 2 * (cell / cells_wide) + (in_cell >> 1), col = 2 * (cell % cells_wide) + (in_cell & 1);
    const int pair = half * (PAIRS / 2) + lane;
    const float2 cs = turn[(half ? col : row) * PAIRS + pair];
    uint32_t* x = qkv + (size_t)(cell * 4 + in_cell) * (LD3 / 2) + pair;
#pragma unroll 1
    for (int h = 0; h < 2 * HEADS; h += ROPE_BATCH) {
        uint32_t v[ROPE_BATCH];
#pragma unroll
        for (int j = 0; j < ROPE_BATCH; ++j) v[j] = x[(h + j) * PAIRS];
#pragma unroll
        for (int j = 0; j < ROPE_BATCH; ++j) {
            const float2 ab = __half22float2(*reinterpret_cast<const __half2*>(&v[j]));
            x[(h + j) * PAIRS] = pack_h2(ab.x * cs.x - ab.y * cs.y, ab.y * cs.x + ab.x * cs.y);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Attention: softmax(q k^T / sqrt(128)) v over all P patches of one image, every head. One block is WARPS warps = 16 * WARPS queries of one head; the
// head's keys and values stream through shared memory in tiles of TILE_KEYS keys (cp.async, two buffers). A warp holds its 16 queries (32 registers a
// lane) and its fp32 sums (64). Per KEYS keys: scores by mma, the running maximum and sum in fp32 (log2 domain), the weights rounded to fp16 and
// multiplied into the sums by mma. Nothing of size P x P is stored. Shared rows are padded to 136 halves (272 bytes), so eight consecutive rows of one
// 16-byte chunk lie in eight different bank groups and ldmatrix has no conflicts.
//
// The shape is measured (docs/NEMOCHONK_VISION_CEILING.md): twelve warps are three a sub-core at 168 registers, and 69,632 bytes of shared memory allow
// one block an SM. Sixteen warps leave 128 registers a thread and gain nothing, eight or fewer read the keys and values more often.
// ---------------------------------------------------------------------------------------------------------------------

constexpr int AT_LD = HD + 8;       // halves of a shared row
constexpr int AT_ROW = AT_LD * 2;   // its bytes
constexpr int CHUNKS = HD / 8;      // 16-byte chunks of a head's row
constexpr int WARPS = 12, TILE_KEYS = 64, KEYS = 32;
constexpr int QUERIES = WARPS * 16, NT = WARPS * 32;
constexpr int SN = KEYS / 8;        // score fragments of 8 keys held at once
constexpr int TILE = TILE_KEYS * AT_ROW;
constexpr int SMEM = 4 * TILE;      // two buffers of keys and of values; the results on their way out need less
static_assert(QUERIES * AT_ROW <= SMEM && TILE_KEYS % KEYS == 0 && KEYS % 16 == 0, "attention shape");

__global__ void __launch_bounds__(NT, 1) attention_kernel(const half* __restrict__ qkv, half* __restrict__ out, int P, float scale_log2) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t k_base = smem_u32(smem_raw), v_base = k_base + 2 * TILE;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const half* head = qkv + blockIdx.y * HD;
    const int q0 = blockIdx.x * QUERIES, r0 = q0 + warp * 16 + g, r1 = r0 + 8;

    // the warp's queries as the A fragments of eight 16-wide steps
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        const int c0 = ks * 16 + 2 * t, c1 = c0 + 8;
        qa[ks][0] = r0 < P ? *reinterpret_cast<const uint32_t*>(head + (size_t)r0 * LD3 + c0) : 0u;
        qa[ks][1] = r1 < P ? *reinterpret_cast<const uint32_t*>(head + (size_t)r1 * LD3 + c0) : 0u;
        qa[ks][2] = r0 < P ? *reinterpret_cast<const uint32_t*>(head + (size_t)r0 * LD3 + c1) : 0u;
        qa[ks][3] = r1 < P ? *reinterpret_cast<const uint32_t*>(head + (size_t)r1 * LD3 + c1) : 0u;
    }

    float o[HD / 8][4];
#pragma unroll
    for (int i = 0; i < HD / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const int tiles = (P + TILE_KEYS - 1) / TILE_KEYS;
    auto load_tile = [&](int kt, int stage) {
        const uint32_t kb = k_base + stage * TILE, vb = v_base + stage * TILE;
        const half* kh = head + HID;
        for (int i = tid; i < TILE_KEYS * CHUNKS; i += NT) {
            const int key = i / CHUNKS, c = i % CHUNKS, gk = kt * TILE_KEYS + key;
            const bool ok = gk < P;
            const half* src = kh + (size_t)(ok ? gk : 0) * LD3 + c * 8;
            const uint32_t off = key * AT_ROW + c * 16;
            cp_async16(kb + off, src, ok);
            cp_async16(vb + off, src + HID, ok);
        }
    };
    load_tile(0, 0);
    cp_commit();
    for (int kt = 0; kt < tiles; ++kt) {
        cp_wait<0>();
        __syncthreads();  // tile kt is resident; everyone is done with the buffer refilled below
        if (kt + 1 < tiles) load_tile(kt + 1, (kt + 1) & 1);
        cp_commit();
        const uint32_t kb = k_base + (kt & 1) * TILE, vb = v_base + (kt & 1) * TILE;
#pragma unroll
        for (int step = 0; step < TILE_KEYS / KEYS; ++step) {
            // scores: SN fragments of 16 queries x 8 keys, eight steps over the channels; one ldmatrix serves two fragments
            float s[SN][4];
#pragma unroll
            for (int nt = 0; nt < SN; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < HD / 16; ++ks) {
#pragma unroll
                for (int jp = 0; jp < SN / 2; ++jp) {
                    const int row = step * KEYS + jp * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int chunk = ks * 2 + ((lane >> 3) & 1);
                    uint32_t b[4];
                    ldsm_x4(b, kb + row * AT_ROW + chunk * 16);
                    mma16816(s[2 * jp], qa[ks], b[0], b[1]);
                    mma16816(s[2 * jp + 1], qa[ks], b[2], b[3]);
                }
            }
            // keys past P (the last tile only) take no part
            if (kt == tiles - 1 && P % TILE_KEYS != 0) {
#pragma unroll
                for (int nt = 0; nt < SN; ++nt) {
                    const int key = kt * TILE_KEYS + step * KEYS + nt * 8 + 2 * t;
                    if (key >= P) s[nt][0] = s[nt][2] = -INFINITY;
                    if (key + 1 >= P) s[nt][1] = s[nt][3] = -INFINITY;
                }
            }
            float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < SN; ++nt) {
                t0 = fmaxf(t0, fmaxf(s[nt][0], s[nt][1]));
                t1 = fmaxf(t1, fmaxf(s[nt][2], s[nt][3]));
            }
#pragma unroll
            for (int d = 1; d <= 2; d <<= 1) {
                t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, d));
                t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, d));
            }
            // the running maximum in the scaled log2 domain; the first step always holds a key, so n0 and n1 are finite
            const float n0 = fmaxf(m0, t0 * scale_log2), n1 = fmaxf(m1, t1 * scale_log2);
            const float c0 = fast_exp2(m0 - n0), c1 = fast_exp2(m1 - n1);  // exp2(-inf) = 0 on the first step
            m0 = n0;
            m1 = n1;
            l0 *= c0;
            l1 *= c1;
            // the sums are rescaled only when some row's maximum moved (after the first tiles it almost never does)
            if (__any_sync(0xffffffffu, c0 != 1.f || c1 != 1.f)) {
#pragma unroll
                for (int i = 0; i < HD / 8; ++i) {
                    o[i][0] *= c0;
                    o[i][1] *= c0;
                    o[i][2] *= c1;
                    o[i][3] *= c1;
                }
            }
            // weights exp2(score * scale - maximum): fp16 as the A operand of the second product, their sum in fp32 on the unrounded values
            uint32_t w[SN][2];
#pragma unroll
            for (int nt = 0; nt < SN; ++nt) {
                const float p0 = fast_exp2(fmaf(s[nt][0], scale_log2, -n0)), p1 = fast_exp2(fmaf(s[nt][1], scale_log2, -n0));
                const float p2 = fast_exp2(fmaf(s[nt][2], scale_log2, -n1)), p3 = fast_exp2(fmaf(s[nt][3], scale_log2, -n1));
                l0 += p0 + p1;
                l1 += p2 + p3;
                w[nt][0] = pack_h2(p0, p1);
                w[nt][1] = pack_h2(p2, p3);
            }
            // sums += weights * values: 16 keys a step, 16 fragments of 8 channels; ldmatrix.trans, since values lie [key][channel]
#pragma unroll
            for (int kc = 0; kc < SN / 2; ++kc) {
                const uint32_t wa[4] = {w[2 * kc][0], w[2 * kc][1], w[2 * kc + 1][0], w[2 * kc + 1][1]};
                const int row = step * KEYS + kc * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int dp = 0; dp < HD / 16; ++dp) {
                    const int chunk = dp * 2 + (lane >> 4);
                    uint32_t b[4];
                    ldsm_x4_t(b, vb + row * AT_ROW + chunk * 16);
                    mma16816(o[2 * dp], wa, b[0], b[1]);
                    mma16816(o[2 * dp + 1], wa, b[2], b[3]);
                }
            }
        }
    }
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, d);
        l1 += __shfl_xor_sync(0xffffffffu, l1, d);
    }
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    // through shared memory, so that every store to global memory is a whole line of one row
    __syncthreads();
    uint8_t* stage = smem_raw + (warp * 16 + g) * AT_ROW + t * 4;
#pragma unroll
    for (int dn = 0; dn < HD / 8; ++dn) {
        *reinterpret_cast<uint32_t*>(stage + dn * 16) = pack_h2(o[dn][0] * i0, o[dn][1] * i0);
        *reinterpret_cast<uint32_t*>(stage + 8 * AT_ROW + dn * 16) = pack_h2(o[dn][2] * i1, o[dn][3] * i1);
    }
    __syncwarp();
    const int first = warp * 16 + (lane >> 4), c = lane & 15;
#pragma unroll
    for (int r = 0; r < 16; r += 2) {
        if (q0 + first + r < P)
            *reinterpret_cast<uint4*>(out + (size_t)(q0 + first + r) * HID + blockIdx.y * HD + c * 8) =
                *reinterpret_cast<const uint4*>(smem_raw + (first + r) * AT_ROW + c * 16);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Gated feed-forward, first half: y[m, n] = silu(x[m] . w1[n]) * (x[m] . w3[n]), both products in one block with fp32 sums, rounded to fp16 once. The two
// products share the loads of x, their results never leave the registers, and no second pass reads and writes them. A block makes 128 patches x 64
// columns: its B tile is 64 rows of w1 and the same 64 rows of w3; each of its 2 x 4 warps holds 64 x 16 results of either product. Two blocks fit an SM.
// ---------------------------------------------------------------------------------------------------------------------

constexpr int FF_M = 128, FF_N = 64, FF_K = 32, FF_STAGES = 3, FF_WM = 2, FF_WN = 4;
constexpr int FF_NT = FF_WM * FF_WN * 32;
constexpr int FF_WTM = FF_M / FF_WM, FF_WTN = FF_N / FF_WN;  // results of a warp
constexpr int FF_MI = FF_WTM / 16, FF_NI = FF_WTN / 8;       // in fragments of 16 x 8
constexpr int FF_CHUNKS = FF_K / 8, FF_PITCH = FF_K * 2;     // 16-byte chunks and bytes of a shared row
constexpr int FF_SMEM = FF_STAGES * (FF_M + 2 * FF_N) * FF_PITCH;
constexpr int FF_GROUP = 16;  // row tiles side by side before the next column tile, so blocks resident together read few rows of x and w
static_assert(FF_M * (FF_N * 2 + 16) <= FF_SMEM, "the results are staged in the loads' memory");

// chunk c of shared row r lies at c ^ ff_swizzle(r): eight rows of one chunk, which ldmatrix reads together, touch every bank once
__device__ __forceinline__ int ff_swizzle(int r) { return (r >> 1) & 3; }

// silu(g) * u with silu(g) = g / (1 + exp(-g)); rcp.approx is within one unit in the last place, and 0 for a gate far below zero
__device__ __forceinline__ float silu_mul(float g, float u) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(1.f + fast_exp2(-1.4426950408889634f * g)));
    return g * r * u;
}

__global__ void __launch_bounds__(FF_NT, 2) gated_kernel(const half* __restrict__ x, const half* __restrict__ w1, const half* __restrict__ w3,
                                                         half* __restrict__ y, int rows) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t x_base = smem_u32(smem_raw), w_base = x_base + FF_STAGES * FF_M * FF_PITCH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / FF_WN, wn = warp % FF_WN;
    int m0, n0;
    {
        constexpr int COLUMN_TILES = INTER / FF_N;
        const int row_tiles = (rows + FF_M - 1) / FF_M, group = blockIdx.x / (FF_GROUP * COLUMN_TILES), first = group * FF_GROUP;
        const int size = min(row_tiles - first, FF_GROUP), at = blockIdx.x - first * COLUMN_TILES;
        m0 = (first + at % size) * FF_M;
        n0 = at / size * FF_N;
    }
    auto load_step = [&](int stage, int k0) {
        const uint32_t xs = x_base + stage * (FF_M * FF_PITCH), ws = w_base + stage * (2 * FF_N * FF_PITCH);
        for (int i = tid; i < FF_M * FF_CHUNKS; i += FF_NT) {
            const int r = i / FF_CHUNKS, c = i % FF_CHUNKS, m = m0 + r;
            const bool ok = m < rows;
            cp_async16(xs + r * FF_PITCH + ((c ^ ff_swizzle(r)) << 4), x + (size_t)(ok ? m : 0) * HID + k0 + c * 8, ok);
        }
        for (int i = tid; i < 2 * FF_N * FF_CHUNKS; i += FF_NT) {
            const int r = i / FF_CHUNKS, c = i % FF_CHUNKS;
            const half* w = (r < FF_N ? w1 : w3) + (size_t)(n0 + r % FF_N) * HID;
            cp_async16(ws + r * FF_PITCH + ((c ^ ff_swizzle(r)) << 4), w + k0 + c * 8, true);
        }
    };

    float acc[2][FF_MI][FF_NI][4];  // [w1, w3]
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int mi = 0; mi < FF_MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < FF_NI; ++ni) acc[s][mi][ni][0] = acc[s][mi][ni][1] = acc[s][mi][ni][2] = acc[s][mi][ni][3] = 0.f;

    constexpr int STEPS = HID / FF_K;
#pragma unroll
    for (int s = 0; s < FF_STAGES - 1; ++s) {
        load_step(s, s * FF_K);
        cp_commit();
    }
    for (int step = 0; step < STEPS; ++step) {
        cp_wait<FF_STAGES - 2>();
        __syncthreads();  // step `step` is resident; everyone is done with the buffer refilled below
        if (step + FF_STAGES - 1 < STEPS) load_step((step + FF_STAGES - 1) % FF_STAGES, (step + FF_STAGES - 1) * FF_K);
        cp_commit();
        const int stage = step % FF_STAGES;
        const uint32_t xs = x_base + stage * (FF_M * FF_PITCH), ws = w_base + stage * (2 * FF_N * FF_PITCH);
#pragma unroll
        for (int ks = 0; ks < FF_K / 16; ++ks) {
            uint32_t a[FF_MI][4], b[2][FF_NI / 2][4];  // all fragments of the step first, so that no product waits for its own load
#pragma unroll
            for (int mi = 0; mi < FF_MI; ++mi) {
                const int r = wm * FF_WTM + mi * 16 + (lane & 15), c = ks * 2 + (lane >> 4);
                ldsm_x4(a[mi], xs + r * FF_PITCH + ((c ^ ff_swizzle(r)) << 4));
            }
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int nj = 0; nj < FF_NI / 2; ++nj) {
                    const int r = s * FF_N + wn * FF_WTN + nj * 16 + (lane & 7) + ((lane >> 4) << 3), c = ks * 2 + ((lane >> 3) & 1);
                    ldsm_x4(b[s][nj], ws + r * FF_PITCH + ((c ^ ff_swizzle(r)) << 4));
                }
#pragma unroll
            for (int mi = 0; mi < FF_MI; ++mi)
#pragma unroll
                for (int s = 0; s < 2; ++s)
#pragma unroll
                    for (int nj = 0; nj < FF_NI / 2; ++nj) {
                        mma16816(acc[s][mi][2 * nj], a[mi], b[s][nj][0], b[s][nj][1]);
                        mma16816(acc[s][mi][2 * nj + 1], a[mi], b[s][nj][2], b[s][nj][3]);
                    }
        }
    }

    // the results through shared memory, so that they are written in whole 128-byte lines
    cp_wait<0>();
    __syncthreads();
    constexpr int ROW = FF_N * 2 + 16;
#pragma unroll
    for (int mi = 0; mi < FF_MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < FF_NI; ++ni)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * FF_WTM + mi * 16 + g + 8 * h, c = wn * FF_WTN + ni * 8 + 2 * t;
                *reinterpret_cast<uint32_t*>(smem_raw + r * ROW + c * 2) =
                    pack_h2(silu_mul(acc[0][mi][ni][2 * h], acc[1][mi][ni][2 * h]), silu_mul(acc[0][mi][ni][2 * h + 1], acc[1][mi][ni][2 * h + 1]));
            }
    __syncthreads();
    for (int i = tid; i < FF_M * (FF_N / 8); i += FF_NT) {
        const int r = i / (FF_N / 8), c = i % (FF_N / 8), m = m0 + r;
        if (m < rows)
            *reinterpret_cast<uint4*>(y + (size_t)m * INTER + n0 + c * 8) = *reinterpret_cast<const uint4*>(smem_raw + r * ROW + c * 16);
    }
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------------------------
// Launchers. Each returns 0 or a cudaError_t from the launch. Pointers are device addresses; `stream` is a cudaStream_t.
// ----------------------------------------------------------------------------------------------------------------------------

// qkv fp16 [rows * cols, 3 * 2048] in block order, q and k turned in place; turn (cos, sin) fp32 [side][64][2] with side >= max(rows, cols).
GB_EXPORT int gb_pxv_rope(void* qkv, const void* turn, int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0 || (rows & 1) || (cols & 1) || ((uintptr_t)qkv & 127) != 0 || ((uintptr_t)turn & 7) != 0) return (int)cudaErrorInvalidValue;
    rope_kernel<<<(rows / 2) * (cols / 2), 256, 0, gb_stream(stream)>>>((uint32_t*)qkv, (const float2*)turn, cols / 2);
    return GB_CHECK_LAUNCH();
}

// qkv fp16 [P, 3 * 2048] -> out fp16 [P, 2048]: every patch of the image sees every patch.
GB_EXPORT int gb_pxv_attention(const void* qkv, void* out, int P, void* stream) {
    if (P <= 0 || ((uintptr_t)qkv & 15) != 0 || ((uintptr_t)out & 15) != 0) return (int)cudaErrorInvalidValue;
    static const cudaError_t configured = cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (configured != cudaSuccess) return (int)configured;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)HD);  // log2(e) / sqrt(128)
    attention_kernel<<<dim3((P + QUERIES - 1) / QUERIES, HEADS), NT, SMEM, gb_stream(stream)>>>((const half*)qkv, (half*)out, P, scale_log2);
    return GB_CHECK_LAUNCH();
}

// x fp16 [rows, 2048], w1 and w3 fp16 [6144, 2048] -> y fp16 [rows, 6144] = silu(x w1^T) * (x w3^T).
GB_EXPORT int gb_pxv_gated(const void* x, const void* w1, const void* w3, void* y, int rows, void* stream) {
    if (rows <= 0 || (((uintptr_t)x | (uintptr_t)w1 | (uintptr_t)w3 | (uintptr_t)y) & 127) != 0) return (int)cudaErrorInvalidValue;
    static const cudaError_t configured = cudaFuncSetAttribute(gated_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FF_SMEM);
    if (configured != cudaSuccess) return (int)configured;
    gated_kernel<<<(rows + FF_M - 1) / FF_M * (INTER / FF_N), FF_NT, FF_SMEM, gb_stream(stream)>>>((const half*)x, (const half*)w1, (const half*)w3, (half*)y,
                                                                                                  rows);
    return GB_CHECK_LAUNCH();
}
