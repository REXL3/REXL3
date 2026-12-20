// gb-nvcc: --fmad=false
// MiniCPM5-MoE decode: pre-routed grouped EXL3 experts, strict-fp32 slot combine, additive shared expert.
//
// The grouped mma tile machinery below is MiniCPM5's instantiation of the repository's FrostMoE design (fmoe.cu): at most
// eight rows in an expert group, the expert's packed trellis streamed once for the whole group, fp32 K partials reduced in a
// fixed chunk order, and no floating-point atomics. The differences are the MiniCPM5 contract:
//   * routing is an input (pick i32 and fp32 weights [rows, topk]), not a softmax/noaux router computed here;
//   * the shared expert is not expert NE inside the route and is never sigmoid-gated; it is computed separately through
//     Exl3Weights and added once, weight 1.0, after every routed slot;
//   * slot weights stay fp32 and the combine is acc = fmaf(w, y, acc) in strict slot order, writing fp32 or bf16;
//   * rows 1..64 and topk 16 need 1,024 entries, so the grouping kernel's shared arrays are sized for exactly that full
//     capacity (FrostMoE's 768-entry fast path would not cover MiniCPM5; no spill path is needed here).
//
// A pair's arithmetic never depends on its row count or on another row: the mma columns are independent, empty columns are
// zero, every reduction/epilogue has a fixed order, and the final combine is elementwise. That is the decode row-invariance
// contract pinned by tests/minicpm5_moe.rs.

#include "common.cuh"
#include "exl3_linear_decode.cuh"

namespace m5moe {

constexpr int GT = 8;             // tokens a group (mma n8)
constexpr int WARPS = 4;          // warps a block
constexpr float RS128 = 0.088388347648318440f;   // 1 / sqrt(128)
constexpr float MUL1_SCALE = 1774.0f / 262144.0f; // fp16 0x1EEE
constexpr float MUL1_BIAS = -10.3828125f;         // fp16 0xC931
constexpr uint32_t MUL1_MUL = 0x83DCD12Du;

// ---------------------------------------------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------------------------------------------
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

__device__ __forceinline__ void st_bf16x4(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }

// ---------------------------------------------------------------------------------------------------------------
// Tile decoder (integer bits B = 1..8). A lane decodes the 8 values 8 * lane .. 8 * lane + 7 of the tile; they are
// the W^T A fragment of mma.m16n8k16: reg0 (n = g, k = 2t, 2t+1) = values 0, 1; reg1 (n = g + 8) = values 4, 5;
// reg2 (n = g, k = 2t + 8, 2t + 9) = values 2, 3; reg3 (n = g + 8, k + 8) = values 6, 7  (g = lane / 4, t = lane % 4).
// ---------------------------------------------------------------------------------------------------------------
// Tile geometry for an EXL3 width of K2 = 2 * K bits a value (the trellis' half-integer K2: 2..16). A tile holds 256
// values; K2 / 2 bits a value; 4 * K2 32-bit words. The 16-bit window of value p ends at stream_end(p) (the odd K2
// widths pack two values into three bits, so the windows land on the non-uniform offsets of gbx::stream_end).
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

// L2 evict-first load of one 32-bit word (the packed trellis tiles stream through once per call). It is the same
// ld.global.nc read as __ldg; the cache policy is a hint and cannot change the loaded bits. Precondition: `p` points into
// immutable global weight memory (never written during the kernel), so no `"memory"` clobber is needed. The form is
// createpolicy + ld.global.nc.L2::cache_hint, which needs sm_80+. The direct `ld.global.nc.L2::evict_first` spelling is
// not valid PTX below sm_100 (and only for 256-bit accesses on CUDA 12.8), so do not use it. Older archs take __ldg.
__device__ __forceinline__ uint32_t ldg_evict_first(const uint32_t* p) {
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
}


template <int K2, bool EF = false>
__device__ __forceinline__ void tile_load(const uint32_t* __restrict__ tile, int i0, uint32_t (&w)[GeoK<K2>::NL]) {
#pragma unroll
    for (int q = 0; q < GeoK<K2>::NL; ++q) {
        int idx = i0 + q;
        if (idx >= GeoK<K2>::NW) idx -= GeoK<K2>::NW;
        w[q] = EF ? ldg_evict_first(tile + idx) : __ldg(tile + idx);
    }
}

__device__ __forceinline__ float mul1(uint32_t s) {
    return fmaf((float)__dp4a(s * MUL1_MUL, 0x01010101u, 1024u), MUL1_SCALE, MUL1_BIAS);
}

// The 16-bit state of value j (0..7) of a lane, from its words and first-window bit offset (gbx::window16 over the
// 96-bit stream shifted so the lane's first window starts at bit 0). `w` points at the lane's words (at least
// GeoK<K2>::NL of them; the caller's arrays hold 3).
template <int K2>
__device__ __forceinline__ uint32_t lane_window(const uint32_t* w, int off0, int j) {
    constexpr int NL = GeoK<K2>::NL;
    const uint32_t c = NL > 2 ? w[2] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], off0);
    const uint32_t mid = __funnelshift_l(c, w[1], off0);
    const uint32_t lo = c << off0;
    return gbx::window16(hi, mid, lo, gbx::stream_end<K2>(j) - gbx::stream_end<K2>(0));
}

template <int K2>
__device__ __forceinline__ void tile_decode(const uint32_t* w, int off0, uint32_t (&a)[4]) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = mul1(lane_window<K2>(w, off0, j));
    a[0] = h2u(v[0], v[1]);
    a[1] = h2u(v[4], v[5]);
    a[2] = h2u(v[2], v[3]);
    a[3] = h2u(v[6], v[7]);
}

// acc[j] += W^T tile (kt, nb * 8 + j) * B(kt) for kt in [0, nkt), tiles of row kt at base + kt * stride_k + j * NW.
// getb(kt, b0, b1) supplies the B fragment (the group's tokens) of k tile kt.
template <int K2, bool EF = false, class GetB>
__device__ __forceinline__ void run_tiles(const uint32_t* __restrict__ base, size_t stride_k, int nkt, int lane,
                                          float (&acc)[8][4], GetB getb) {
    constexpr int NW = GeoK<K2>::NW, NL = GeoK<K2>::NL;
    int i0, off0;
    lane_origin<K2>(lane, i0, off0);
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

template <bool EF = false, class GetB>
__device__ __forceinline__ bool run_tiles_bits(int k2, const uint32_t* base, size_t stride_k, int nkt, int lane,
                                               float (&acc)[8][4], GetB getb) {
    switch (k2) {
        case 2: run_tiles<2, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 3: run_tiles<3, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 4: run_tiles<4, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 5: run_tiles<5, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 6: run_tiles<6, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 7: run_tiles<7, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 8: run_tiles<8, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 10: run_tiles<10, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 12: run_tiles<12, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 14: run_tiles<14, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        case 16: run_tiles<16, EF>(base, stride_k, nkt, lane, acc, getb); return true;
        default: return false;
    }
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

// ---------------------------------------------------------------------------------------------------------------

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
    float routed_limit, shared_limit;  // SwiGLU clamps (<= 0: no clamp)
    // pairs mode (a rank of a tensor-parallel group): own[e] != 0 for the experts this rank computes (the shared expert is entry
    // ne); a group of another expert is skipped. nullptr: every expert (the single-node path, unchanged).
    const int* own;
    // token rows staged a warp by gate_up_kernel_smem<NKC, true> only: min(T, GT) (a group never holds more tokens than the call). The
    // other gate/up kernels stage GT rows and never read it.
    int xrows;
};

__global__ void __launch_bounds__(WARPS * 32, 4) gate_up_kernel(GateUpArgs a) {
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

    const int e = r.g_exp[grp], ntok = r.g_ntok[grp], off = r.g_off[grp];
    if (a.own && !a.own[e]) return;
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
    run_tiles_bits(bits, base, stride_k, kblocks * 8, lane, acc, getb);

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
            if (limit > 0.0f) {
                gv = fminf(gv, limit);
                uv = fmaxf(-limit, fminf(uv, limit));
            }
            act[i] = gv / (1.f + expf(-gv)) * uv * sd[i];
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
    // pairs mode: own as in GateUpArgs; with pairs != 0 the kernel stops at y and the combine is a separate launch after the ranks'
    // exchange of y. fill_unowned controls whether slots owned by another rank are filled with -0.0 for the y all-reduce, or left as
    // arbitrary scratch for combine_owned_f32.
    const int* own;
    int pairs;
    int fill_unowned;
    // token rows staged a warp by down_kernel_smem only: min(T, GT) (down_kernel does not read it)
    int xrows;
};

// In-CTA shared-memory K-reduction for down_proj when KCD == I / 128 == 4 (I = 512, Qwen4-35B-A3B).
// One 4-warp CTA owns all 4 K-chunks of one (grp, nb): eliminates global `partd` writes, global `cntd` atomics,
// two __threadfence() barriers, and 4x __ldcg global re-reads, and parallelizes finish + combine across all 4 warps.
// Sums k = 0..KCD-1 in exact ascending order, producing identical bits to down_kernel.

__global__ void __launch_bounds__(WARPS * 32, 4) down_kernel(DownArgs a) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Route r = route_view(const_cast<void*>(a.route), a.emax);
    const int NBD = a.H >> 7, KCD = a.I >> 7;
    const int jobs = NBD * KCD;
    const int job = blockIdx.x * WARPS + warp;
    const int grp = job / jobs;
    const int U = r.hdr[0];
    if (grp >= U) return;
    const int q = job - grp * jobs;
    const int kc = q % KCD, nb = q / KCD;

    const int e = r.g_exp[grp], ntok = r.g_ntok[grp], off = r.g_off[grp];
    if (a.own && !a.own[e]) {
        // With the original pairs combine, another rank's slots hold -0.0 (x + -0.0 == x for every x, so the exchange's sum is the
        // owner's y bit for bit). The owned combine instead leaves those slots untouched and never reads them.
        if (a.fill_unowned && kc == 0) {
            const int col = nb * 128 + 4 * lane;
            for (int c = 0; c < ntok; ++c)
                *reinterpret_cast<float4*>(a.y + (size_t)(off + c) * a.H + col) = make_float4(-0.f, -0.f, -0.f, -0.f);
        }
        return;
    }
    const int bits = a.ktab[e * 3 + 2];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.dT[e]);
    const int g = lane >> 2, t = lane & 3;

    // the group's token column g: 8 k tiles of the rotated activations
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
    const size_t tw = 4 * (size_t)bits;  // K2 words a tile (4 * K2)
    const size_t stride_k = (size_t)(a.H >> 4) * tw;
    const uint32_t* base = T + (size_t)(kc * 8) * stride_k + (size_t)nb * 8 * tw;
    auto getb = [&](int kt, uint32_t& b0, uint32_t& b1) {
        // kt is a loop counter: select without dynamic register indexing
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
    run_tiles_bits(bits, base, stride_k, 8, lane, acc, getb);

    store_partials(acc, lane, ntok, [&](int c) {
        return a.partd + ((size_t)(off + c) * KCD + kc) * a.H + nb * 128;
    });
    __threadfence();
    int last = 0;
    if (lane == 0) last = atomicAdd(a.cntd + grp * NBD + nb, 1) == KCD - 1;
    last = __shfl_sync(0xffffffffu, last, 0);
    if (!last) return;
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
    if (a.pairs) return;  // the combine runs after the exchange (gb_fmoe_combine)
    __threadfence();
    int lastc = 0;
    if (lane == 0) lastc = atomicAdd(a.cntc + nb, 1) == U - 1;
    lastc = __shfl_sync(0xffffffffu, lastc, 0);
    if (!lastc) return;
    __threadfence();

    // every group finished column block nb: combine per token in top-k order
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
}

// ---------------------------------------------------------------------------------------------------------------


// ---------------------------------------------------------------------------------------------------------------
// Pre-routed grouping: copy MiniCPM5's pick/weight slots, then apply FrostMoE's deterministic grouping order.
// Entries are token-major. rank is the entry's ordinal among valid entries of the same expert; leaders are ranks
// divisible by GT; group ids are leaders in entry order; slot = group offset + rank % GT. Invalid expert ids are
// unrouted slots: e_slot stays -1 and the combine skips them.
// ---------------------------------------------------------------------------------------------------------------
constexpr int M5_ROUTE_THREADS = 512;
constexpr int M5_ROUTE_EMAX = 64 * 16;

__global__ void __launch_bounds__(M5_ROUTE_THREADS) m5_group_kernel(const int* __restrict__ pick,
                                                                    const float* __restrict__ wts,
                                                                    void* route_base, int emax, int T, int NE, int K) {
    __shared__ int s_exp[M5_ROUTE_EMAX];
    __shared__ float s_wt[M5_ROUTE_EMAX];
    __shared__ int s_rank[M5_ROUTE_EMAX];
    __shared__ int s_gid[M5_ROUTE_EMAX];
    __shared__ int s_ntok[M5_ROUTE_EMAX];
    __shared__ int s_goff[M5_ROUTE_EMAX];
    const int tid = threadIdx.x;
    const int E = T * K;
    Route r = route_view(route_base, emax);

    for (int i = tid; i < E; i += blockDim.x) {
        s_exp[i] = __ldg(pick + i);
        s_wt[i] = __ldg(wts + i);
    }
    __syncthreads();

    // The canonical grouping is a stable counting sort by first leader position. One thread scans the at most 1,024
    // entries once in token-major order; the parallel placement below is the only O(E) part. This replaces the quadratic
    // rank/leader searches, which cost ~190 us at rows=64 while producing exactly the same route arrays.
    __shared__ int s_count[512];
    __shared__ int s_group[512];
    for (int i = tid; i < 512; i += blockDim.x) {
        s_count[i] = 0;
        s_group[i] = 0;
    }
    for (int i = tid; i < E; i += blockDim.x) s_ntok[i] = 0;
    __syncthreads();

    if (tid == 0) {
        int U = 0, V = 0;
        for (int i = 0; i < E; ++i) {
            const int e = s_exp[i];
            if (e < 0 || e >= NE) {
                r.e_slot[i] = -1;
                s_rank[i] = -1;
                continue;
            }
            const int rk = s_count[e]++;
            s_rank[i] = rk;
            if ((rk % GT) == 0) s_group[e] = U++;
            const int gid = s_group[e];
            s_gid[i] = gid;
            ++s_ntok[gid];
            ++V;
        }
        int off = 0;
        for (int gid = 0; gid < U; ++gid) {
            s_goff[gid] = off;
            off += s_ntok[gid];
        }
        r.hdr[0] = U;
        r.hdr[1] = V;
        r.hdr[2] = T;
        r.hdr[3] = K;
    }
    __syncthreads();

    // every valid entry: slot = its group offset + rank % GT; leaders also write the group metadata
    for (int i = tid; i < E; i += blockDim.x) {
        const int e = s_exp[i], rk = s_rank[i];
        if (rk < 0) continue;
        const int gid = s_gid[i];
        const int slot = s_goff[gid] + rk % GT;
        r.s_tok[slot] = i / K;
        r.s_w[slot] = s_wt[i];
        r.e_slot[i] = slot;
        if ((rk % GT) == 0) {
            r.g_exp[gid] = e;
            r.g_ntok[gid] = s_ntok[gid];
            r.g_off[gid] = s_goff[gid];
        }
    }
}

// The fp32 strict-slot combine. One warp handles one (row, 128-column block): lane covers four columns, slots are serial in
// input slot order, and every routed multiply-add is explicit fmaf. The ungated shared expert is added once after the slots.
// When every valid routed weight is zero the shared row is copied instead, so the zero-routed boundary is bit-exact even at
// signed zero. Invalid picks have e_slot -1 and contribute nothing.
__global__ void __launch_bounds__(32) m5_combine_kernel(const void* route, int emax, const float* __restrict__ y,
                                                        const float* __restrict__ shared, void* __restrict__ out,
                                                        int H, int out_bf16) {
    const int lane = threadIdx.x;
    const int nb = blockIdx.x;
    const int tok = blockIdx.y;
    const Route r = route_view(const_cast<void*>(route), emax);
    const int col = nb * 128 + 4 * lane;
    const int K = r.hdr[3];
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    bool nonzero = false;
    for (int k = 0; k < K; ++k) {
        const int slot = r.e_slot[tok * K + k];
        if (slot < 0) continue;
        const float w = r.s_w[slot];
        const float4 x = ldcg4(y + (size_t)slot * H + col);
        v[0] = fmaf(w, x.x, v[0]);
        v[1] = fmaf(w, x.y, v[1]);
        v[2] = fmaf(w, x.z, v[2]);
        v[3] = fmaf(w, x.w, v[3]);
        nonzero |= w != 0.0f;
    }
    if (shared) {
        const float4 sh = ldcg4(shared + (size_t)tok * H + col);
        if (!nonzero) {
            v[0] = sh.x; v[1] = sh.y; v[2] = sh.z; v[3] = sh.w;
        } else {
            v[0] += sh.x; v[1] += sh.y; v[2] += sh.z; v[3] += sh.w;
        }
    }
    if (out_bf16) {
        st_bf16x4(static_cast<__nv_bfloat16*>(out) + (size_t)tok * H + col, v);
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + (size_t)tok * H + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

}  // namespace m5moe

using namespace m5moe;

// Workspace layout (bytes, each part 256-aligned): route | part | xd | partd | y | cnt | cntd | cntc.
// cntc and the DownArgs out pointer are vestigial here: the down kernel is launched in pairs mode (it stops at y) and the
// separate stream-ordered combine reads y only after the whole down kernel has completed.
struct M5Ws {
    char *route, *part, *xd, *partd, *y, *cnt, *cntd, *cntc;
    size_t total;
};

static size_t m5_al256(size_t v) { return (v + 255) & ~(size_t)255; }

static M5Ws m5_layout(char* base, int emax, int H, int I, int KC) {
    M5Ws w;
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += m5_al256(bytes); return p; };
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

// Bytes of workspace for up to max_tokens rows. Unlike FrostMoE there is no extra shared-expert entry: emax is exactly
// max_tokens * topk. The workspace must be zeroed once at allocation (the completion counters are reset by their last user).
GB_EXPORT size_t gb_m5_moe_workspace_bytes(int max_tokens, int topk, int H, int I, int KC) {
    if (max_tokens < 1 || topk < 1 || H % 128 || I % 128 || KC < 1 || (H / 128) % KC) return 0;
    const int emax = max_tokens * topk;
    return m5_layout(nullptr, emax, H, I, KC).total;
}

// Decode one pre-routed MoE layer. x bf16 [T,H]; pick i32 and wts fp32 [T,topk]; the nine tables hold NE entries each;
// ktab [NE][3] is K2 = twice the whole bit width of gate, up and down. shared is fp32 [T,H] or null; out is [T,H] fp32
// (out_bf16 == 0) or bf16. All launches are stream ordered and graph capturable.
GB_EXPORT int gb_m5_moe_decode(const void* x, const void* pick, const void* wts, const uint64_t* gT, const uint64_t* gSu,
                               const uint64_t* gSv, const uint64_t* uT, const uint64_t* uSu, const uint64_t* uSv,
                               const uint64_t* dT, const uint64_t* dSu, const uint64_t* dSv, const int* ktab,
                               const void* shared, void* out, int out_bf16, int T, int NE, int topk, int H, int I, int KC,
                               int max_tokens, void* ws, void* stream) {
    if (!x || !pick || !wts || !out || !ws || T < 1 || T > 64 || T > max_tokens || max_tokens > 64 || NE < 1 || NE > 512 ||
        topk < 1 || topk > 16 || H % 128 || I % 128 || KC < 1 || (H / 128) % KC)
        return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int emax = max_tokens * topk;
    const int E = T * topk;
    if (E > M5_ROUTE_EMAX || E > emax) return (int)cudaErrorInvalidValue;
    M5Ws w = m5_layout(static_cast<char*>(ws), emax, H, I, KC);

    m5_group_kernel<<<1, M5_ROUTE_THREADS, 0, st>>>(static_cast<const int*>(pick), static_cast<const float*>(wts), w.route,
                                                    emax, T, NE, topk);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;

    GateUpArgs ga{(const __nv_bfloat16*)x, w.route, emax, gT, gSu, gSv, uT, uSu, uSv, dSu, ktab,
                  (float*)w.part, (int*)w.cnt, (half*)w.xd, H, I, KC, NE, 0.0f, 0.0f, nullptr, GT};
    const int jobs_a = E * 2 * (I / 128) * KC;
    const size_t smem_a = (size_t)WARPS * GT * ((H / 128 / KC) * 128 + 8) * sizeof(half);
    if (smem_a > 48 * 1024) return (int)cudaErrorInvalidValue;
    gate_up_kernel<<<(jobs_a + WARPS - 1) / WARPS, WARPS * 32, smem_a, st>>>(ga);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;

    DownArgs da{(const half*)w.xd, w.route, emax, dT, dSv, ktab, (float*)w.partd, (float*)w.y, (int*)w.cntd,
                (int*)w.cntc, nullptr, H, I, nullptr, 1, 0, GT};
    const int jobs_b = E * (H / 128) * (I / 128);
    down_kernel<<<(jobs_b + WARPS - 1) / WARPS, WARPS * 32, 0, st>>>(da);
    rc = GB_CHECK_LAUNCH();
    if (rc) return rc;

    const dim3 grid((unsigned)(H / 128), (unsigned)T);
    m5_combine_kernel<<<grid, 32, 0, st>>>(w.route, emax, (const float*)w.y, static_cast<const float*>(shared), out, H,
                                           out_bf16);
    return GB_CHECK_LAUNCH();
}
