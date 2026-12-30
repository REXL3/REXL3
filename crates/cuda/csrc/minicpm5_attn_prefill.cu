// MiniCPM5-15B-A2.5B fast dense causal GQA prefill attention: 32 bf16 query heads of 128 over 2 bf16 KV heads,
// scale 128^-0.5, 256-token paged KV behind a block table.
//
// This is the deep-position companion of the scalar kernel in minicpm5_attn.cu.  One CTA serves up to twelve rows of one
// slot, one KV head and one absolute 32,768-key split.  Its twelve warps own one row each and all sixteen query heads of
// the KV head, so every K/V tile is loaded once and used by 16 heads x 12 rows.  Inside a split the 64-key tiles advance
// in ascending absolute key order through an online softmax in the exp2 domain.  S = Q K^T and O += P V are bf16
// tensor-core m16n8k16 operations with fp32 accumulators; P is rounded to bf16 once per tile, the same rounding point
// the scalar arithmetic and the oracle use.  Splits are merged left to right in a second kernel.
//
// Row determinism is positional, not batch-shaped: tile and split boundaries are absolute key indices, the causal mask
// is the row's absolute position, and a row's mma A tile contains only that row's heads.  The rows sharing a CTA, the
// number of rows in a launch and the way a prompt was sliced change no input bit of a row's arithmetic.  A negative
// block-table entry is a hole: the tile is zero-filled exactly as the scalar kernel's missing-page reads are zero.
#include <stdint.h>

#include "common.cuh"

namespace {

constexpr int NQ = 32;
constexpr int NKV = 2;
constexpr int GRP = 16;
constexpr int D = 128;
constexpr int PAGE = 256;
constexpr int TILE = 64;
constexpr int KV_ROW = NKV * D;
constexpr int ROWS_CTA = 12;
constexpr int THREADS = ROWS_CTA * 32;
constexpr int SPLIT_KEYS = 32768;
constexpr int ROW_BYTES = D * 2;
constexpr int TILE_BYTES = TILE * ROW_BYTES;
constexpr int STAGES = 3;
constexpr int SMEM_BYTES = STAGES * 2 * TILE_BYTES;
constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;

// The 16-byte chunk c of key row r lives at c ^ (r & 7).  Consecutive key rows then land in different shared-memory
// bank groups for ldmatrix while cp.async still writes whole 16-byte pieces.
__device__ __forceinline__ uint32_t swz(int key, int chunk) { return (uint32_t)(key * ROW_BYTES + ((chunk ^ (key & 7)) << 4)); }

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 bytes global -> shared; `valid` false zero-fills the 16 bytes without reading global memory.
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
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ unsigned short f2bf(float x) {
    const __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *reinterpret_cast<const unsigned short*>(&b);
}

// The row blocks of a call: blocks[0].x is their count, blocks[1 + b] = (first row, rows <= ROWS_CTA) of block b.  A block
// holds consecutive rows of one slot that are all at position >= `from`; any other row ends it.  Only one thread runs;
// the plan is tiny and device-resident, so the whole attention call remains stream-ordered and graph-capturable.
__global__ void m5pf_plan_kernel(const int* __restrict__ slot, const int* __restrict__ pos, int rows, int from,
                                 int2* __restrict__ blocks) {
    if (threadIdx.x != 0) return;
    int nb = 0, first = 0, n = 0, cur = -1;
    for (int r = 0; r < rows; ++r) {
        if (pos[r] < from) {
            if (n > 0) blocks[1 + nb++] = make_int2(first, n);
            n = 0;
            continue;
        }
        const int s = slot[r];
        if (n > 0 && n < ROWS_CTA && s == cur) {
            ++n;
        } else {
            if (n > 0) blocks[1 + nb++] = make_int2(first, n);
            first = r;
            n = 1;
            cur = s;
        }
    }
    if (n > 0) blocks[1 + nb++] = make_int2(first, n);
    blocks[0] = make_int2(nb, 0);
}

// grid (row-block bound, KV head, split).  CTAs past the plan count, and splits past every row of their block, exit.
// The partial of (row r, split c, head h) is at ((r * stride + c) * 32 + h): fp32 (m, l) and an unnormalised fp32 o[128].
__global__ void __launch_bounds__(THREADS, 1)
m5pf_partial_kernel(const unsigned short* __restrict__ q, const unsigned short* __restrict__ kc,
                    const unsigned short* __restrict__ vc, const int* __restrict__ table, int max_blocks,
                    const int* __restrict__ slot, const int* __restrict__ pos, const int2* __restrict__ blocks,
                    int stride, float2* __restrict__ part_ml, float* __restrict__ part_o) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t kb0 = smem_u32(smem_raw);
    const uint32_t vb0 = kb0 + STAGES * TILE_BYTES;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
    if (blockIdx.x >= blocks[0].x) return;
    const int2 blk = blocks[1 + blockIdx.x];
    const int g = blockIdx.y, c = blockIdx.z;
    const int r0 = blk.x, nr = blk.y;
    int pmax = 0;
    for (int i = 0; i < nr; ++i) pmax = max(pmax, pos[r0 + i]);
    const int c_start = c * SPLIT_KEYS;
    if (c_start > pmax) return;
    const int key_end = min(c_start + SPLIT_KEYS, pmax + 1);
    const int ntiles = (key_end - c_start + TILE - 1) / TILE;
    const int* tab = table + (size_t)slot[r0] * (size_t)max_blocks;
    const bool active = warp < nr;
    const int row = r0 + (active ? warp : 0);
    const int my_pos = active ? pos[row] : -1;

    // The warp's A operand: Q of its own row, 16 heads of this KV head, 8 k-steps of 16 over the head dim.  The input
    // is already bf16, and each aligned u32 is the two-element fragment piece in the order mma expects.
    uint32_t qa[8][4];
    if (active) {
        const unsigned short* qr = q + ((size_t)row * NQ + (size_t)g * GRP) * D;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * t4, c1 = c0 + 8;
            qa[ks][0] = *reinterpret_cast<const uint32_t*>(qr + (size_t)g8 * D + c0);
            qa[ks][1] = *reinterpret_cast<const uint32_t*>(qr + (size_t)(g8 + 8) * D + c0);
            qa[ks][2] = *reinterpret_cast<const uint32_t*>(qr + (size_t)g8 * D + c1);
            qa[ks][3] = *reinterpret_cast<const uint32_t*>(qr + (size_t)(g8 + 8) * D + c1);
        }
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    // One tile of K and one of V (64 keys of this KV head, 256 bytes per key) into `stage`.  A tile never straddles a
    // 256-token page.  Keys beyond the block's deepest row, and every key of a negative-table hole, are zero-filled.
    auto load_tile = [&](int t, int stage) {
        const int ts = c_start + t * TILE;
        const int page = ts / PAGE;
        const int block = tab[page];
        const bool page_valid = block >= 0;
        const size_t tok0 = page_valid ? (size_t)block * PAGE + (size_t)(ts % PAGE) : 0;
        const uint32_t kb = kb0 + stage * TILE_BYTES, vb = vb0 + stage * TILE_BYTES;
        if (tid < 256) {
            const int ch = tid & 15;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = (tid >> 4) + 16 * i;
                const bool ok = page_valid && ts + key <= pmax;
                const size_t src = (tok0 + (size_t)(ok ? key : 0)) * KV_ROW + (size_t)g * D + (size_t)ch * 8;
                cp_async16(kb + swz(key, ch), ok ? kc + src : kc, ok);
                cp_async16(vb + swz(key, ch), ok ? vc + src : vc, ok);
            }
        }
    };

    // Keep STAGES - 1 tiles in flight.  Empty groups are committed too, so cp_wait<STAGES - 2> means tile t is resident.
    load_tile(0, 0);
    cp_commit();
    if (1 < ntiles) load_tile(1, 1);
    cp_commit();
    for (int t = 0; t < ntiles; ++t) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (t + STAGES - 1 < ntiles) load_tile(t + STAGES - 1, (t + STAGES - 1) % STAGES);
        cp_commit();
        const int ts = c_start + t * TILE;
        if (!active || ts > my_pos) continue;
        const uint32_t kb = kb0 + (t % STAGES) * TILE_BYTES, vb = vb0 + (t % STAGES) * TILE_BYTES;

        // S = Q K^T: 8 key n-tiles of 8, 8 k-steps of 16 over the head dim.  One ldmatrix supplies two n-tiles.
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const int krow = jp * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int chunk = ks * 2 + ((lane >> 3) & 1);
                uint32_t b[4];
                ldsm_x4(b, kb + swz(krow, chunk));
                mma_bf16(s[2 * jp], qa[ks], b[0], b[1]);
                mma_bf16(s[2 * jp + 1], qa[ks], b[2], b[3]);
            }
        }

        // The causal diagonal is an absolute-key mask.  Masked keys contribute exact zeros to both m and l.
        if (ts + TILE - 1 > my_pos) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key = ts + nt * 8 + 2 * t4;
                if (key > my_pos) s[nt][0] = s[nt][2] = neg_inf();
                if (key + 1 > my_pos) s[nt][1] = s[nt][3] = neg_inf();
            }
        }
        float tm0 = neg_inf(), tm1 = neg_inf();
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, o2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, o2));
        }
        const float n0 = fmaxf(m0, tm0 * SCALE_LOG2), n1 = fmaxf(m1, tm1 * SCALE_LOG2);
        const float c0 = fast_exp2(m0 - n0), c1 = fast_exp2(m1 - n1);
        m0 = n0;
        m1 = n1;
        l0 *= c0;
        l1 *= c1;
        if (__any_sync(0xffffffffu, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][0] *= c0;
                o[i][1] *= c0;
                o[i][2] *= c1;
                o[i][3] *= c1;
            }
        }

        // P = exp2(s * scale - max).  The denominator accumulates the fp32 value; PV uses its single bf16 rounding.
        uint32_t pk[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float p0 = fast_exp2(fmaf(s[nt][0], SCALE_LOG2, -n0));
            const float p1 = fast_exp2(fmaf(s[nt][1], SCALE_LOG2, -n0));
            const float p2 = fast_exp2(fmaf(s[nt][2], SCALE_LOG2, -n1));
            const float p3 = fast_exp2(fmaf(s[nt][3], SCALE_LOG2, -n1));
            l0 += p0 + p1;
            l1 += p2 + p3;
            pk[nt][0] = pack_bf2(p0, p1);
            pk[nt][1] = pack_bf2(p2, p3);
        }

        // O += P V: 4 k-steps of 16 keys and 16 n-tiles of 8 head dims.  V fragments use ldmatrix.trans because V is [key][dim].
#pragma unroll
        for (int kc16 = 0; kc16 < 4; ++kc16) {
            const uint32_t pa[4] = {pk[2 * kc16][0], pk[2 * kc16][1], pk[2 * kc16 + 1][0], pk[2 * kc16 + 1][1]};
            const int vrow = kc16 * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int chunk = dp * 2 + (lane >> 4);
                uint32_t b[4];
                ldsm_x4_t(b, vb + swz(vrow, chunk));
                mma_bf16(o[2 * dp], pa, b[0], b[1]);
                mma_bf16(o[2 * dp + 1], pa, b[2], b[3]);
            }
        }
    }

    if (!active || c_start > my_pos) return;
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const size_t base = ((size_t)row * (size_t)stride + (size_t)c) * NQ + (size_t)g * GRP;
    if (t4 == 0) {
        part_ml[base + g8] = make_float2(m0, l0);
        part_ml[base + g8 + 8] = make_float2(m1, l1);
    }
    float* pa = part_o + (base + (size_t)g8) * D;
    float* pb = part_o + (base + (size_t)g8 + 8) * D;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int d = dn * 8 + 2 * t4;
        *reinterpret_cast<float2*>(pa + d) = make_float2(o[dn][0], o[dn][1]);
        *reinterpret_cast<float2*>(pb + d) = make_float2(o[dn][2], o[dn][3]);
    }
}

// grid (row, query head), one thread per output dimension.  A row below `from` belongs to the scalar exact kernel and is left alone.
__global__ void __launch_bounds__(D) m5pf_merge_kernel(const int* __restrict__ pos, const float2* __restrict__ part_ml,
                                                       const float* __restrict__ part_o, int stride, int from,
                                                       unsigned short* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (pos[r] < from) return;
    const int chunks = pos[r] / SPLIT_KEYS + 1;
    float M = neg_inf(), L = 0.0f, O = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const size_t base = ((size_t)r * (size_t)stride + (size_t)c) * NQ + (size_t)h;
        const float2 ml = part_ml[base];
        const float oc = part_o[base * D + d];
        const float Mn = fmaxf(M, ml.x);
        const float a = (M == neg_inf()) ? 0.0f : fast_exp2(M - Mn);
        const float b = fast_exp2(ml.x - Mn);
        L = L * a + ml.y * b;
        O = O * a + oc * b;
        M = Mn;
    }
    out[((size_t)r * NQ + (size_t)h) * D + d] = f2bf(O / L);
}

__host__ __device__ constexpr int ceil_div_i(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr size_t align256(size_t x) { return (x + 255) / 256 * 256; }

struct Workspace {
    float* part_o;
    float2* part_ml;
    int2* blocks;
    size_t bytes;
};

void workspace_sizes(int rows, int max_context, size_t& o_bytes, size_t& ml_bytes, size_t& total) {
    const int splits = ceil_div_i(max_context, SPLIT_KEYS);
    const size_t pairs = (size_t)rows * (size_t)splits * NQ;
    o_bytes = align256(pairs * D * sizeof(float));
    ml_bytes = align256(pairs * sizeof(float2));
    total = o_bytes + ml_bytes + align256(((size_t)rows + 1) * sizeof(int2));
}

Workspace workspace_layout(unsigned char* ws, int rows, int max_context) {
    size_t o_bytes = 0, ml_bytes = 0, total = 0;
    workspace_sizes(rows, max_context, o_bytes, ml_bytes, total);
    Workspace w{reinterpret_cast<float*>(ws), reinterpret_cast<float2*>(ws + o_bytes),
                reinterpret_cast<int2*>(ws + o_bytes + ml_bytes), total};
    return w;
}

} // namespace

GB_EXPORT size_t gb_m5pf_attn_ws_bytes(int rows, int max_context) {
    if (rows <= 0 || max_context <= 0) return 0;
    size_t o_bytes = 0, ml_bytes = 0, total = 0;
    workspace_sizes(rows, max_context, o_bytes, ml_bytes, total);
    return total;
}

// q/out are bf16 [rows][32][128]; K/V are bf16 paged [block][256][2][128].  `max_context` is the workspace's positional
// capacity and sizes both the split grid and the partial stride.  Rows below `from` are skipped by every kernel.
GB_EXPORT int gb_m5pf_attention(const void* q, const void* k_cache, const void* v_cache, const void* block_tables,
                                const void* seq_ids, const void* positions, void* out, void* ws, int n_rows,
                                int max_blocks_per_seq, int row_blocks, int max_context, int from_pos, void* stream) {
    if (n_rows <= 0) return 0;
    if (!q || !k_cache || !v_cache || !block_tables || !seq_ids || !positions || !out || !ws || max_blocks_per_seq <= 0 ||
        row_blocks <= 0 || row_blocks > n_rows || max_context <= 0 || from_pos < 0) {
        return (int)cudaErrorInvalidValue;
    }
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(m5pf_partial_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        if (e != cudaSuccess) return (int)e;
        attr_set = true;
    }
    Workspace w = workspace_layout(reinterpret_cast<unsigned char*>(ws), n_rows, max_context);
    const int splits = ceil_div_i(max_context, SPLIT_KEYS);
    cudaStream_t st = gb_stream(stream);
    const int* slots = reinterpret_cast<const int*>(seq_ids);
    const int* pos = reinterpret_cast<const int*>(positions);
    m5pf_plan_kernel<<<1, 32, 0, st>>>(slots, pos, n_rows, from_pos, w.blocks);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    dim3 grid((unsigned)row_blocks, NKV, (unsigned)splits);
    m5pf_partial_kernel<<<grid, THREADS, SMEM_BYTES, st>>>(
        reinterpret_cast<const unsigned short*>(q), reinterpret_cast<const unsigned short*>(k_cache),
        reinterpret_cast<const unsigned short*>(v_cache), reinterpret_cast<const int*>(block_tables), max_blocks_per_seq,
        slots, pos, w.blocks, splits, w.part_ml, w.part_o);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    dim3 mgrid((unsigned)n_rows, NQ, 1);
    m5pf_merge_kernel<<<mgrid, D, 0, st>>>(pos, w.part_ml, w.part_o, splits, from_pos,
                                           reinterpret_cast<unsigned short*>(out));
    return GB_CHECK_LAUNCH();
}
