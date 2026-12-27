// HY4 fast MLA: WMMA uk/uvt over 64-row tiles (G3.3), a coalesced multi-SM GEMV for small row counts, the scalar
// attention kernel for sparse layers, and the shared-latent SWA flash kernel (G3.2).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include "cuda_caps.cuh"
#include <atomic>
#include <cstdint>
#include <cstdlib>

#define HI __float2half_rn
#define FH __half2float
#define FB __bfloat162float

__device__ inline float hy_sig(float x){ return 1.0f/(1.0f+expf(-x)); }
__device__ inline float hy_wsum(float x, int lane){
  (void)lane;
  for(int d=16;d;d>>=1) x+=__shfl_down_sync(0xffffffffu,x,d);
  return __shfl_sync(0xffffffffu,x,0);
}
__device__ inline void hy_rope(float &a,float &b,float c,float s){ float x=a; a=x*c-b*s; b=x*s+b*c; }
using namespace nvcuda;

// Prefill `mla_ql` storage switch: when the host predicate below holds, gb_hy4_mla_uk writes fp16 (cublasLt CUDA_R_16F,
// fp32 accumulate) and every prefill attention kernel reads `qlin` as `__half`; otherwise it stays fp32.
// Shared by gb_hy4_mla_uk and every qlin reader so the producer and consumers can never disagree.
__device__ __forceinline__ float hy4_qlin_load(const void* qlin, int q16, size_t idx){
  return q16 ? FH(reinterpret_cast<const __half*>(qlin)[idx]) : reinterpret_cast<const float*>(qlin)[idx];
}

// ============================================================== UK
// 64 rows x 64 cols per block, 4 warps. Warp w owns cols [16w, 16w+16) and all four 16-row fragments of the tile, so each
// kv_b slice (sB, 16 x 64) is loaded once per 64 rows instead of once per 16 rows (G3.3: 4x less kv_b traffic per chunk).
// Each output fragment runs the same mma_sync sequence as the 16-row kernel, so results should be bit-identical to it (the CPU
// model in mla_sim.rs checks the tiling indices; the GPU bits are not checked here).
// smem: sA 2 KiB + sB 2 KiB + sC 16 KiB.
// Q16: the fp16-prefill ql (rows >= 16, heads % 32 == 0, sm_80+): the fallback of the CUDA_R_16F cublasLt plan writes
// fp16 so it matches the fp16 layout every prefill attention kernel reads.
template <bool Q16>
__global__ void __launch_bounds__(128) hy4_mla_uk_kernel_tc(const __half* q, const __half* uk, void* ql, int rows, int heads){
  const int bm = blockIdx.y * 64;
  const int bn = blockIdx.x * 64;
  const int h = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  __shared__ __align__(256) __half sA[64*16];
  __shared__ __align__(256) __half sB[16*64];
  __shared__ __align__(256) float sC[4][4][16*16];

  wmma::fragment<wmma::accumulator,16,16,16,float> acc[4];
  for(int mi=0; mi<4; ++mi) wmma::fill_fragment(acc[mi], 0.0f);

  for(int kt=0; kt<192; kt+=16){
    for(int idx=tid; idx<64*16; idx+=128){
      const int m = idx / 16;
      const int k = idx % 16;
      const int row = bm + m;
      sA[m*16+k] = (row < rows) ? q[((row*heads+h)*256) + (kt+k)] : __float2half(0.0f);
    }
    for(int idx=tid; idx<16*64; idx+=128){
      const int k = idx / 64;
      const int n = idx % 64;
      sB[k*64+n] = uk[(h*192 + (kt+k))*512 + (bn+n)];
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> fragB;
    wmma::load_matrix_sync(fragB, sB + warp*16, 64);
    for(int mi=0; mi<4; ++mi){
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> fragA;
      wmma::load_matrix_sync(fragA, sA + mi*16*16, 16);
      wmma::mma_sync(acc[mi], fragA, fragB, acc[mi]);
    }
    __syncthreads();
  }
  for(int mi=0; mi<4; ++mi) wmma::store_matrix_sync(sC[warp][mi], acc[mi], 16, wmma::mem_row_major);
  __syncthreads();

  for(int i=tid; i<64*64; i+=128){
    const int m = i / 64;
    const int n = i % 64;
    const int row = bm + m;
    if(row < rows){
      const size_t o = (size_t)(row*heads+h)*512 + (bn+n);
      if constexpr (Q16) reinterpret_cast<__half*>(ql)[o] = __float2half_rn(sC[n/16][m/16][(m%16)*16 + (n%16)]);
      else reinterpret_cast<float*>(ql)[o] = sC[n/16][m/16][(m%16)*16 + (n%16)];
    }
  }
}

__global__ void hy4_mla_uk_kernel_small(const __half* q, const __half* uk, float* ql, int rows, int heads){
  int h = blockIdx.z;
  int tx = threadIdx.x;
  int c = blockIdx.x * 64 + tx;
  if(c >= 512) return;
  __shared__ float sq[7][192];
  for(int r=0;r<rows;r++){
    for(int d=tx; d<192; d+=64){
      sq[r][d] = FH(q[((r*heads+h)*256)+d]);
    }
  }
  __syncthreads();
  float acc[7]; for(int r=0;r<rows;r++) acc[r]=0.0f;
  for(int d=0; d<192; d++){
    float w = FH(uk[(h*192+d)*512 + c]);
    for(int r=0;r<rows;r++) acc[r] = fmaf(sq[r][d], w, acc[r]);
  }
  for(int r=0;r<rows;r++) ql[(r*heads+h)*512 + c] = acc[r];
}

// Pinned cublasLt strided-batched prefill GEMMs (uk and uvt): the same algorithm is queried once on a fixed reference row
// count (512) and per-head batch count, forced to split-K 1 with no reduction scheme and zero workspace, then reused for
// every actual rows (16..=2048). M/N only changes how many tiles the pinned kernel launches, so each output row's bits are
// independent of the chunk width and of the other rows. A rejected pin falls back to the row-invariant WMMA kernels.
namespace {
bool hy4_cuda_runtime_alive(){
  int dev = 0;
  return cudaGetDevice(&dev) == cudaSuccess;
}

// sm_80+ check for the mma.sync / cp.async / fp16-prefill dispatch paths.
static bool hy4_device_sm80_plus(){
  int dev = 0;
  if(cudaGetDevice(&dev) != cudaSuccess) return false;
  int major = 0;
  if(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
  return major >= 8;
}

// Prefill fp16 `mla_ql`: rows >= 16, heads a multiple of 32, sm_80+. One predicate used by the producer
// (gb_hy4_mla_uk) and every qlin reader.
static bool hy4_mla_q16(int rows, int heads){
  return rows >= 16 && heads > 0 && (heads % 32) == 0 && hy4_device_sm80_plus();
}

enum Hy4LtKind { kHy4LtUk = 0, kHy4LtUvt = 1, kHy4LtUkF16 = 2 };

struct Hy4LtPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  int kind = -1;
  int heads = 0;
  bool ready = false;
  void reset(){
    if(c) cublasLtMatrixLayoutDestroy(c);
    if(b) cublasLtMatrixLayoutDestroy(b);
    if(a) cublasLtMatrixLayoutDestroy(a);
    if(desc) cublasLtMatmulDescDestroy(desc);
    c = b = a = nullptr;
    desc = nullptr;
    ready = false;
    kind = -1;
    heads = 0;
  }
};

struct Hy4LtThread {
  static constexpr int kPlans = 16;
  cublasLtHandle_t lt = nullptr;
  Hy4LtPlan plans[kPlans];
  ~Hy4LtThread(){
    if(hy4_cuda_runtime_alive()){
      for(int i=0; i<kPlans; ++i) plans[i].reset();
      if(lt) cublasLtDestroy(lt);
    }
    lt = nullptr;
  }
};

Hy4LtThread& hy4_lt_thread(){
  static thread_local Hy4LtThread t;
  return t;
}

bool hy4_lt_set_layout(cublasLtMatrixLayout_t d, long long stride, int batches){
  return cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches)) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
}

// Build and pin the algorithm for one (kind, heads) problem at the reference row count: 2048 for the fp16 prefill ql
// (kHy4LtUkF16, the MLA_INNER_ROWS prefill chunk) and 512 for the fp32/decode plans, querying the heuristic with
// split-K = 1, no reduction and zero workspace. Returns false if the device/cuBLAS cannot pin one (caller falls back).
bool hy4_lt_plan_init(Hy4LtThread& th, Hy4LtPlan& p, int kind, int heads){
  p.reset();
  const bool is_uk = (kind != kHy4LtUvt);            // uk and its fp16-output variant share the uk shapes
  const bool f16out = (kind == kHy4LtUkF16);         // only the C layout type differs (fp16 output, fp32 accumulate)
  const int m = is_uk ? 512 : 256;
  const int k = is_uk ? 192 : 512;
  const long long lda = m;
  const long long ldb = (long long)heads * (is_uk ? 256 : 512);
  const long long ldc = (long long)heads * (is_uk ? 512 : 256);
  const long long sa = (long long)k * m;
  const long long sb = is_uk ? 256 : 512;
  const long long sc = is_uk ? 512 : 256;
  const uint64_t ref_rows = (kind == kHy4LtUkF16) ? 2048 : 512;

  cublasLtMatmulPreference_t pref = nullptr;
  auto fail = [&](){
    if(pref) cublasLtMatmulPreferenceDestroy(pref);
    p.reset();
    return false;
  };
  if(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return fail();
  const cublasOperation_t no = CUBLAS_OP_N;
  if(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)) != CUBLAS_STATUS_SUCCESS)
    return fail();
  if(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16F, m, k, lda) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16F, k, ref_rows, ldb) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatrixLayoutCreate(&p.c, f16out ? CUDA_R_16F : CUDA_R_32F, m, ref_rows, ldc) != CUBLAS_STATUS_SUCCESS)
    return fail();
  if(!hy4_lt_set_layout(p.a, sa, heads) || !hy4_lt_set_layout(p.b, sb, heads) || !hy4_lt_set_layout(p.c, sc, heads))
    return fail();

  const size_t no_workspace = 0;
  if(cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &no_workspace, sizeof(no_workspace)) != CUBLAS_STATUS_SUCCESS)
    return fail();
  cublasLtMatmulHeuristicResult_t results[4] = {};
  int nret = 0;
  if(cublasLtMatmulAlgoGetHeuristic(th.lt, p.desc, p.a, p.b, p.c, p.c, pref, 4, results, &nret) != CUBLAS_STATUS_SUCCESS || nret <= 0)
    return fail();
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;

  bool picked = false;
  for(int i=0; i<nret && !picked; ++i){
    if(results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize != 0) continue;
    cublasLtMatmulAlgo_t cand = results[i].algo;
    const uint32_t splitk = 1, red = CUBLASLT_REDUCTION_SCHEME_NONE;
    if(cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk)) != CUBLAS_STATUS_SUCCESS ||
       cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) != CUBLAS_STATUS_SUCCESS)
      continue;
    cublasLtMatmulHeuristicResult_t chk = {};
    if(cublasLtMatmulAlgoCheck(th.lt, p.desc, p.a, p.b, p.c, p.c, &cand, &chk) != CUBLAS_STATUS_SUCCESS) continue;
    if(chk.workspaceSize != 0) continue;
    p.algo = cand;
    picked = true;
  }
  if(!picked) return fail();
  p.kind = kind;
  p.heads = heads;
  p.ready = true;
  return true;
}

Hy4LtPlan* hy4_lt_plan(Hy4LtThread& th, int kind, int heads){
  if(!th.lt){
    if(cublasLtCreate(&th.lt) != CUBLAS_STATUS_SUCCESS){ th.lt = nullptr; return nullptr; }
  }
  Hy4LtPlan* empty = nullptr;
  for(Hy4LtPlan& p : th.plans){
    if(p.ready && p.kind == kind && p.heads == heads) return &p;
    if(!p.ready && !empty) empty = &p;
  }
  if(!empty) return nullptr;
  if(!hy4_lt_plan_init(th, *empty, kind, heads)) return nullptr;
  return empty;
}

// C = alpha * A * B on the pinned algorithm, strided-batched over `heads` batches. Layouts follow the column-major GEMM
// shapes of the existing calls; only the N (= rows) dimension and batch count change per call.
bool hy4_lt_strided_gemm(void* stream, int kind, int heads, int rows, const void* A, const void* B, void* C){
  if(rows < 1 || heads < 1) return false;
  Hy4LtThread& th = hy4_lt_thread();
  Hy4LtPlan* p = hy4_lt_plan(th, kind, heads);
  if(!p) return false;
  const uint64_t n = (uint64_t)rows;
  if(cublasLtMatrixLayoutSetAttribute(p->b, CUBLASLT_MATRIX_LAYOUT_COLS, &n, sizeof(n)) != CUBLAS_STATUS_SUCCESS ||
     cublasLtMatrixLayoutSetAttribute(p->c, CUBLASLT_MATRIX_LAYOUT_COLS, &n, sizeof(n)) != CUBLAS_STATUS_SUCCESS)
    return false;
  cublasLtMatmulHeuristicResult_t chk = {};
  if(cublasLtMatmulAlgoCheck(th.lt, p->desc, p->a, p->b, p->c, p->c, &p->algo, &chk) != CUBLAS_STATUS_SUCCESS)
    return false;
  if(chk.workspaceSize != 0) return false;
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasLtMatmul(th.lt, p->desc, &alpha, A, p->a, B, p->b, &beta, C, p->c, C, p->c,
                                           &p->algo, nullptr, 0, (cudaStream_t)stream);
  return st == CUBLAS_STATUS_SUCCESS;
}
}  // namespace

extern "C" cudaError_t gb_hy4_mla_uk(const void* q, const void* uk, void* ql, int rows, int heads, void* stream){
  // Prefill (rows >= 16, every chunk tier 16..2048): zero-copy strided-batched GEMM over the heads on one pinned split-K = 1
  // algorithm. Column-major, per head h:
  //   A = uk[h] is 512 x 192, ld 512, stride 192*512; B = q[., h, .] is 192 x rows, ld heads*256, stride 256;
  //   C = ql[., h, .] is 512 x rows, ld heads*512, stride 512;  C = A * B  ->  ql[r,h,n] = sum_k q[r,h,k] * uk[h,k,n].
  // Prefill fp16 ql (hy4_mla_q16): the same pinned GEMM with C laid out CUDA_R_16F (fp32 accumulate, rn store): half the
  // ql write traffic and half the qlin read traffic in every prefill attention kernel, bit-identical to fp32 -> half rn.
  const bool q16 = hy4_mla_q16(rows, heads);
  if(rows >= 16){
    if(hy4_lt_strided_gemm(stream, q16 ? kHy4LtUkF16 : kHy4LtUk, heads, rows, uk, q, ql)) return cudaSuccess;
  }
  if(rows >= 8){
    dim3 grid(512/64, (rows+63)/64, heads);
    if(q16) hy4_mla_uk_kernel_tc<true><<<grid, 128, 0, (cudaStream_t)stream>>>((const __half*)q,(const __half*)uk,ql,rows,heads);
    else hy4_mla_uk_kernel_tc<false><<<grid, 128, 0, (cudaStream_t)stream>>>((const __half*)q,(const __half*)uk,ql,rows,heads);
  } else {
    dim3 grid(512/64, 1, heads);
    hy4_mla_uk_kernel_small<<<grid, 64, 0, (cudaStream_t)stream>>>((const __half*)q,(const __half*)uk,(float*)ql,rows,heads);
  }
  return cudaGetLastError();
}

// ============================================================== ATTN (scalar; sparse layers and the fallback)
__global__ void hy4_mla_attn_kernel(const __half* q, const void* qlin, const float* sinks,
  const float* cs, const float* sn, const int* slots, const int* pos,
  const uint8_t* q4, const __half* bf, const int* sel, const int* meta,
  __half* ov, int rows, int heads, int cap, int window, int sel_stride, int ring_stride, int q16){
  int r = blockIdx.x;
  int h = blockIdx.y;
  int tid = threadIdx.x;
  if(r>=rows || h>=heads) return;
  int warp = tid>>5, lane=tid&31;
  int p = pos[r], s = slots[r];
  __shared__ float ql[512];
  __shared__ float qr[64];
  __shared__ float sh_m[8], sh_norm[8], sh_ov[8*512];
  if(p < 0){
    for(int c=tid; c<512; c+=256) ov[(size_t)(r*heads+h)*512 + c] = HI(0.0f);
    return;
  }
  for(int c=tid; c<512; c+=256) ql[c] = hy4_qlin_load(qlin, q16, (size_t)(r*heads+h)*512 + c);
  if(warp==0){
    float a=FH(q[(r*heads+h)*256 + 192 + 2*lane]);
    float b=FH(q[(r*heads+h)*256 + 192 + 2*lane + 1]);
    hy_rope(a,b,cs[p*32+lane],sn[p*32+lane]);
    qr[2*lane]=a; qr[2*lane+1]=b;
  }
  __syncthreads();

  float my_ov[16]; for(int k=0;k<16;k++) my_ov[k]=0.0f;
  float m=-1e30f, norm=0.0f;
  int lo = (window>0)? ((p-window+1)>0 ? (p-window+1) : 0) : 0;
  bool use_sel = (sel!=nullptr && meta!=nullptr && meta[2*r]);
  int nkeys = use_sel ? meta[2*r+1] : (p - lo + 1);
  size_t s_ring = (size_t)ring_stride; // SWA ring stride (F1); full-cap layers pass cap
  for(int idx=warp; idx<nkeys; idx+=8){
    int keypos = use_sel ? sel[(size_t)r*sel_stride + idx] : (lo+idx);
    size_t at = q4 ? ((size_t)s*cap + keypos)*400u : ((size_t)s*s_ring + (window>0 ? (size_t)(keypos % ring_stride) : (size_t)keypos))*576u;
    float kv_reg[16];
    float part=0.0f;
    for(int k=0;k<16;k++){
      int c = lane + 32*k;
      float kv = q4 ? 0.0f : 0.0f;
      if(q4){
        // hy_latent
        const uint8_t* row = q4 + at;
        int nib=(row[c/2]>>((c&1)*4))&15; if(nib>=8)nib-=16;
        kv = (float)nib * FH(((__half*)(row+256))[c/64]);
      } else {
        kv = FH(bf[at+c]);
      }
      kv_reg[k]=kv;
      part = fmaf(ql[c], kv, part);
    }
    float rk0, rk1;
    if(q4){
      rk0 = FH(((__half*)(q4+at+272))[2*lane]);
      rk1 = FH(((__half*)(q4+at+272))[2*lane+1]);
    } else {
      rk0 = FH(bf[at+512+2*lane]);
      rk1 = FH(bf[at+512+2*lane+1]);
    }
    part = fmaf(qr[2*lane], rk0, part);
    part = fmaf(qr[2*lane+1], rk1, part);
    float score = hy_wsum(part, lane) * 0.0625f;
    float nm = fmaxf(m, score);
    float rescale = expf(m - nm);
    float ev = expf(score - nm);
    norm = norm*rescale + ev;
    m = nm;
    for(int k=0;k<16;k++) my_ov[k] = fmaf(ev, kv_reg[k], my_ov[k]*rescale);
  }
  if(lane==0){ sh_m[warp]=m; sh_norm[warp]=norm; }
  for(int k=0;k<16;k++) sh_ov[warp*512 + lane + 32*k] = my_ov[k];
  __syncthreads();
  float gm = sinks[h];
  for(int w=0;w<8;w++) gm=fmaxf(gm, sh_m[w]);
  float gnorm = expf(sinks[h]-gm);
  float w_scale[8];
  for(int w=0;w<8;w++){
    float ws = (sh_norm[w]>0.0f)? expf(sh_m[w]-gm):0.0f;
    w_scale[w]=ws;
    gnorm += sh_norm[w]*ws;
  }
  for(int c=tid; c<512; c+=256){
    float acc=0.0f;
    for(int w=0;w<8;w++) acc = fmaf(w_scale[w], sh_ov[w*512+c], acc);
    ql[c]=acc;
  }
  __syncthreads();
  float denom = fmaxf(gnorm, 1e-30f);
  for(int c=tid; c<512; c+=256){
    ov[(size_t)(r*heads+h)*512 + c] = HI(ql[c]/denom);
  }
}

extern "C" cudaError_t gb_hy4_mla_attn(const void* q, const void* ql, const void* sinks,
  const void* cs, const void* sn, const void* slots, const void* pos,
  const void* q4, const void* bf, const void* sel, const void* meta,
  void* ov, int rows, int heads, int cap, int window, int sel_stride, int ring_stride, void* stream){
  if (ring_stride <= 0 || (window > 0 && ring_stride < window)) return cudaErrorInvalidValue;
  const int q16 = hy4_mla_q16(rows, heads) ? 1 : 0;
  hy4_mla_attn_kernel<<<dim3(rows,heads),256,0,(cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,
    (const int*)slots,(const int*)pos,(const uint8_t*)q4,(const __half*)bf,
    (const int*)sel,(const int*)meta,(__half*)ov,rows,heads,cap,window,sel_stride,ring_stride,q16);
  return cudaGetLastError();
}

// ============================================================== SWA FLASH (G3.2)
// Shared-latent flash MLA for SWA layers (q4 == NULL, no sparse selection), rows >= 16. One block = (row, 16-head group).
// MLA shares one latent per key across heads, so each 16-key tile of the window is staged once and serves all 16 heads.
// S = Q K^T and O += P V run on WMMA 16x16x16 fp16. Q and P are split into hi + lo fp16 (error ~2^-22 relative); K and V
// are the fp16 SWA ring (converted once at write time, see hy4_bf16_sat_h). Softmax, running max/sum, O and the sink
// stay fp32, as in hy4_mla_attn_kernel. Output: fp16 ov [rows][heads][512].
#define HY4_FLASH_HEADS 16    // heads per block (WMMA M)
#define HY4_FLASH_TILE 16     // keys per tile (WMMA N)
#define HY4_FLASH_LD 576      // 512 latent + 64 rope: fp16 elements per query row and per key row
#define HY4_FLASH_MAX_WINDOW 512
// dynamic smem (bytes): sQh 18432 | sQl 18432 | sK 18432 | sO 32768 | sPart 4096 | sS 1024 | sPh 512 | sPl 512 | sM 64 | sL 64 | sSc 64
#define HY4_FLASH_SMEM 94400

__device__ inline __half hy4_flash_sat_h(float v){
  return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}
__device__ inline void hy4_flash_split(__half* hi, __half* lo, float v){
  const float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
  const __half h = __float2half_rn(c);
  *hi = h;
  *lo = __float2half_rn(c - __half2float(h));
}
// 16-byte async copy into shared memory (cp.async.cg, sm_80+). src_size 0 zero-fills the 16 bytes without reading `src`.
__device__ inline void hy4_flash_cp_async16(__half* dst, const void* src, int src_size){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned smem = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem), "l"(src), "r"(src_size));
#else
  (void)dst; (void)src; (void)src_size;
#endif
}
__device__ inline void hy4_flash_cp_async_commit(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ inline void hy4_flash_cp_async_wait1(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ inline void hy4_flash_cp_async_wait0(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
// Raw fp16 tile copy into `sKbuf` (cp.async on sm_80+): the SWA ring is already fp16, so no conversion is needed.
// Keys past nkeys are zero-filled via src_size = 0.
__device__ inline void hy4_flash_issue_tile(const __half* __restrict__ bf, int s, int ring_stride,
  int lo, int t, int nkeys, int tid, __half* sKbuf){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  for(int i=tid; i<HY4_FLASH_TILE*72; i+=256){
    const int jj = i / 72, ch = i % 72;
    const int idx = t*HY4_FLASH_TILE + jj;
    const bool valid = idx < nkeys;
    const void* src = (const void*)bf;
    if(valid){
      const size_t at = ((size_t)s * (size_t)ring_stride + (size_t)((lo + idx) % ring_stride)) * 576u;
      src = (const void*)(bf + at + ch*8);
    }
    hy4_flash_cp_async16(sKbuf + jj*HY4_FLASH_LD + ch*8, src, valid ? 16 : 0);
  }
  hy4_flash_cp_async_commit();
#else
  (void)bf; (void)s; (void)ring_stride; (void)lo; (void)t; (void)nkeys; (void)tid; (void)sKbuf;
#endif
}
// Synchronous fallback for pre-sm_80: copy the fp16 ring tile straight into `sKbuf`.
__device__ inline void hy4_flash_stage_tile_sync(const __half* __restrict__ bf, int s, int ring_stride,
  int lo, int t, int nkeys, int tid, __half* sKbuf){
  for(int i=tid; i<HY4_FLASH_TILE*72; i+=256){
    const int jj = i / 72, ch = i % 72;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if(t*HY4_FLASH_TILE + jj < nkeys){
      const size_t at = ((size_t)s * (size_t)ring_stride + (size_t)((lo + t*HY4_FLASH_TILE + jj) % ring_stride)) * 576u;
      v = *reinterpret_cast<const uint4*>(bf + at + ch*8);
    }
    *reinterpret_cast<uint4*>(sKbuf + jj*HY4_FLASH_LD + ch*8) = v;
  }
}

__global__ void __launch_bounds__(256) hy4_mla_swa_flash_kernel(
  const __half* __restrict__ q, const void* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, int rows, int heads, int window, int ring_stride, int q16){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_FLASH_HEADS;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    return;
  }

  extern __shared__ __align__(256) unsigned char hy4_flash_smem[];
  __half* sQh = reinterpret_cast<__half*>(hy4_flash_smem);            // [16][576] query, hi
  __half* sQl = sQh + HY4_FLASH_HEADS*HY4_FLASH_LD;                    // [16][576] query, lo
  __half* sK  = sQl + HY4_FLASH_HEADS*HY4_FLASH_LD;                    // [16][576] staged key tile
  float*  sO  = reinterpret_cast<float*>(sK + HY4_FLASH_HEADS*HY4_FLASH_LD); // [16][512] unnormalised O
  float*  sPart = sO + HY4_FLASH_HEADS*512;                            // [4][16][16] S partials (4 warps)
  float*  sS  = sPart + 4*HY4_FLASH_HEADS*HY4_FLASH_TILE;              // [16][16] scores, then P (fp32)
  __half* sPh = reinterpret_cast<__half*>(sS + HY4_FLASH_HEADS*HY4_FLASH_TILE);  // [16][16] P, hi
  __half* sPl = sPh + HY4_FLASH_HEADS*HY4_FLASH_TILE;                  // [16][16] P, lo
  float*  sM  = reinterpret_cast<float*>(sPl + HY4_FLASH_HEADS*HY4_FLASH_TILE);  // [16] running max
  float*  sL  = sM + HY4_FLASH_HEADS;                                  // [16] running sum
  float*  sSc = sL + HY4_FLASH_HEADS;                                  // [16] per-tile rescale

  // Query of the 16 heads: ql (fp32, from the uk kernel) and the rotated rope query, each split into fp16 hi + lo.
  for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256){
    const int hh = i >> 9;
    const int c = i & 511;
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + c], &sQl[hh*HY4_FLASH_LD + c], hy4_qlin_load(qlin, q16, (size_t)(r*heads + h0 + hh)*512 + c));
  }
  for(int i=tid; i<HY4_FLASH_HEADS*32; i+=256){
    const int hh = i >> 5;
    const int j = i & 31;
    const size_t qb = (size_t)(r*heads + h0 + hh)*256;
    float a = FH(q[qb + 192 + 2*j]);
    float b = FH(q[qb + 192 + 2*j + 1]);
    hy_rope(a, b, cs[p*32 + j], sn[p*32 + j]);
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + 512 + 2*j],     &sQl[hh*HY4_FLASH_LD + 512 + 2*j],     a);
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + 512 + 2*j + 1], &sQl[hh*HY4_FLASH_LD + 512 + 2*j + 1], b);
  }
  for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) sO[i] = 0.0f;
  if(tid < HY4_FLASH_HEADS){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  // Window [lo..p] (causal, and at most `window` keys), walked in 16-key tiles.
  const int lo = (p - window + 1) > 0 ? (p - window + 1) : 0;
  const int nkeys = p - lo + 1;
  const int ntiles = (nkeys + HY4_FLASH_TILE - 1) / HY4_FLASH_TILE;
  for(int t=0; t<ntiles; ++t){
    const int k0 = lo + t*HY4_FLASH_TILE;

    // (a) stage 16 keys x 576 fp16 straight from the SWA ring. Keys past p are zero, so they add nothing to S, P or O.
    for(int i=tid; i<HY4_FLASH_TILE*72; i+=256){
      const int j = i / 72;
      const int ch = i % 72;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if(t*HY4_FLASH_TILE + j < nkeys){
        const size_t at = ((size_t)s * (size_t)ring_stride + (size_t)((k0 + j) % ring_stride)) * 576u;
        v = *reinterpret_cast<const uint4*>(bf + at + ch*8);
      }
      *reinterpret_cast<uint4*>(sK + j*HY4_FLASH_LD + ch*8) = v;
    }
    __syncthreads();

    // (b) S partials on tensor cores: warp w (w < 4) covers k-steps [9w, 9w+9) of the 36 that span the 576 dot product.
    if(warp < 4){
      wmma::fragment<wmma::accumulator,16,16,16,float> accS;
      wmma::fill_fragment(accS, 0.0f);
      for(int kt=warp*9; kt<warp*9+9; ++kt){
        const int kk = kt * 16;
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bK;
        wmma::load_matrix_sync(aH, sQh + kk, HY4_FLASH_LD);
        wmma::load_matrix_sync(aL, sQl + kk, HY4_FLASH_LD);
        wmma::load_matrix_sync(bK, sK + kk, HY4_FLASH_LD);
        wmma::mma_sync(accS, aH, bK, accS);
        wmma::mma_sync(accS, aL, bK, accS);
      }
      wmma::store_matrix_sync(sPart + warp*HY4_FLASH_HEADS*HY4_FLASH_TILE, accS, HY4_FLASH_TILE, wmma::mem_row_major);
    }
    __syncthreads();

    // (c) scores: sum the four partials, scale by 1/sqrt(256), and mask keys past p.
    {
      const int hh = tid >> 4;
      const int j = tid & 15;
      const int idx = hh*HY4_FLASH_TILE + j;
      const float v = ((sPart[idx] + sPart[256+idx]) + sPart[512+idx]) + sPart[768+idx];
      sS[idx] = (t*HY4_FLASH_TILE + j < nkeys) ? v * 0.0625f : -1e30f;
    }
    __syncthreads();

    // (d) online softmax, one thread per head: new running max, P = exp(S - max) in place, running sum, and the factor that
    //     rescales the O accumulated so far.
    if(tid < HY4_FLASH_HEADS){
      const int hh = tid;
      float tmax = -1e30f;
      for(int j=0; j<HY4_FLASH_TILE; ++j) tmax = fmaxf(tmax, sS[hh*HY4_FLASH_TILE + j]);
      const float mold = sM[hh];
      const float mnew = fmaxf(mold, tmax);
      const float scale = expf(mold - mnew);
      float lsum = 0.0f;
      for(int j=0; j<HY4_FLASH_TILE; ++j){
        const float pv = (t*HY4_FLASH_TILE + j < nkeys) ? expf(sS[hh*HY4_FLASH_TILE + j] - mnew) : 0.0f;
        sS[hh*HY4_FLASH_TILE + j] = pv;
        lsum += pv;
      }
      sM[hh] = mnew;
      sL[hh] = sL[hh]*scale + lsum;
      sSc[hh] = scale;
    }
    __syncthreads();

    // (e) O = O * scale + P V on tensor cores. P is split hi + lo; V is the tile's 512 latent columns.
    for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) sO[i] *= sSc[i >> 9];
    if(tid < HY4_FLASH_HEADS*HY4_FLASH_TILE) hy4_flash_split(&sPh[tid], &sPl[tid], sS[tid]);
    __syncthreads();
    {
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
      wmma::load_matrix_sync(aH, sPh, HY4_FLASH_TILE);
      wmma::load_matrix_sync(aL, sPl, HY4_FLASH_TILE);
      for(int f=0; f<4; ++f){
        const int c0 = (warp*4 + f) * 16;   // 32 column fragments over the 512 latent columns, 4 per warp
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bV;
        wmma::load_matrix_sync(bV, sK + c0, HY4_FLASH_LD);
        wmma::fragment<wmma::accumulator,16,16,16,float> accO;
        wmma::load_matrix_sync(accO, sO + c0, 512, wmma::mem_row_major);
        wmma::mma_sync(accO, aH, bV, accO);
        wmma::mma_sync(accO, aL, bV, accO);
        wmma::store_matrix_sync(sO + c0, accO, 512, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  // Finalise as hy4_mla_attn_kernel does: the sink joins the denominator; ov = O * ws / max(gnorm, 1e-30).
  if(tid < HY4_FLASH_HEADS){
    const float sink = sinks[h0 + tid];
    const float mm = sM[tid];
    const float ll = sL[tid];
    const float gm = fmaxf(sink, mm);
    const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
    const float gnorm = expf(sink - gm) + ll*wsc;
    sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
  }
  __syncthreads();
  for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256){
    ov[(size_t)(r*heads+h0)*512 + i] = HI(sO[i] * sSc[i >> 9]);
  }
}

// Shared-latent SWA flash attention over `rows` query rows (one chunk, at most 128 by the caller). Requires heads % 16 == 0,
// 1 <= window <= 512, ring_stride >= window, and a 16-byte aligned fp16 ring (the cache's SWA layer).
extern "C" cudaError_t gb_hy4_mla_swa_flash(const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* slots, const void* pos, const void* bf, void* ov, int rows, int heads, int window, int ring_stride, void* stream){
  if(rows <= 0 || heads <= 0 || heads % HY4_FLASH_HEADS != 0) return cudaErrorInvalidValue;
  if(window <= 0 || window > HY4_FLASH_MAX_WINDOW || ring_stride < window) return cudaErrorInvalidValue;
  if(bf == nullptr || (reinterpret_cast<uintptr_t>(bf) & 15u) != 0) return cudaErrorInvalidValue;
  static std::atomic<bool> smem_attr_set{false};
  if(!smem_attr_set.load(std::memory_order_acquire)){
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_swa_flash_kernel),
      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_FLASH_SMEM);
    if(e != cudaSuccess) return e;
    smem_attr_set.store(true, std::memory_order_release);
  }
  dim3 grid(rows, heads / HY4_FLASH_HEADS);
  const int q16 = hy4_mla_q16(rows, heads) ? 1 : 0;
  hy4_mla_swa_flash_kernel<<<grid, 256, HY4_FLASH_SMEM, (cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,
    (const int*)slots,(const int*)pos,(const __half*)bf,(__half*)ov,rows,heads,window,ring_stride,q16);
  return cudaGetLastError();
}

// ============================================================== SWA FLASH, WMMA, <= 48 KiB static smem (wave 5)
// Same numerics as hy4_mla_swa_flash_kernel (hi/lo fp16 Q and P, fp16 K/V with saturation, fp32 softmax and O, sink in the
// denominator), but: 8 warps split the 36 k-steps of S (5 or 4 each), Q hi/lo live in registers (loaded once), O lives in
// registers and is rescaled per tile through a per-warp scratch, and the softmax is a fused 16-lane shuffle per head.
// Static smem: sK 36864 (double-buffered [2][16][576], cp.async) | sPart 8192 | sPh 512 | sPl 512 | sM 64 | sL 64 | sSc 64 = 46272 B.
// Occupancy on sm_121 (100 KiB smem/SM, 1 KiB reserved per block): 2 blocks/SM by smem; __launch_bounds__(256, 2) caps
// registers at 128/thread, which is the expected binding limit (ptxas not run here).
#define HY4_SWA_WMMA_SMEM_BYTES (2*16*576*2 + 8*256*4 + 2*16*16*2 + 3*16*4)
static_assert(HY4_SWA_WMMA_SMEM_BYTES <= 49152, "SWA WMMA smem must fit the 48 KiB static limit");
static_assert(HY4_SWA_WMMA_SMEM_BYTES == 46272, "keep the layout comment in sync");

__device__ inline int hy4_swa_kb(int w){ return w < 4 ? 5*w : 20 + 4*(w-4); }   // first k-step of warp w
__device__ inline int hy4_swa_kn(int w){ return w < 4 ? 5 : 4; }               // k-steps of warp w (sum = 36)

__global__ void __launch_bounds__(256, 2) hy4_mla_swa_flash_wmma_kernel(
  const __half* __restrict__ q, const void* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, float* __restrict__ partial, int rows, int heads, int window, int ring_stride,
  int nsplit, int q16){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_FLASH_HEADS;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if(r >= rows || h0 >= heads || split >= nsplit) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    if(nsplit == 1){
      for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    } else {
      // Neutral split contribution: no keys (m = -1e30, l = 0) and a zero output.
      for(int i=tid; i<HY4_FLASH_HEADS*514; i+=256){
        const int hh = i / 514, c = i % 514;
        float* base = partial + ((size_t)(r*heads + h0 + hh)*nsplit + split)*514;
        base[c] = (c == 512) ? -1e30f : 0.0f;
      }
    }
    return;
  }
  __shared__ __align__(256) __half sK[2][HY4_FLASH_HEADS*HY4_FLASH_LD]; // 2 x 18432 B, double-buffered key/value tile [16][576]
  __shared__ __align__(256) float sPart[8*256];                        // 8192 B, S partials; per-warp 16x16 scratch / Q staging
  __shared__ __align__(256) __half sPh[HY4_FLASH_HEADS*HY4_FLASH_TILE]; // P hi [16][16]
  __shared__ __align__(256) __half sPl[HY4_FLASH_HEADS*HY4_FLASH_TILE]; // P lo [16][16]
  __shared__ float sM[HY4_FLASH_HEADS], sL[HY4_FLASH_HEADS], sSc[HY4_FLASH_HEADS];

  const int kb = hy4_swa_kb(warp), kn = hy4_swa_kn(warp);
  float* scr = sPart + warp*256;                 // this warp's 16x16 fp32 scratch (aliases its S partial)
  __half* bufH = reinterpret_cast<__half*>(scr); // this warp's Q staging, hi (512 B) and lo (512 B)
  __half* bufL = bufH + 256;

  // Q fragments: this warp's k-steps of [ql | rope] for the 16 heads, split into fp16 hi and lo. Held in registers.
  wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> qH[5], qL[5];
  #pragma unroll
  for(int i=0; i<5; ++i){
    if(i < kn){
      const int kt = kb + i;
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int hh = idx >> 4, k = idx & 15;
        float v;
        if(kt < 32){
          v = hy4_qlin_load(qlin, q16, (size_t)(r*heads + h0 + hh)*512 + kt*16 + k);
        } else {
          const int d = (kt - 32)*16 + k;            // rope dim 0..63
          const int j = d >> 1;
          const size_t qb = (size_t)(r*heads + h0 + hh)*256;
          const float a = FH(q[qb + 192 + 2*j]);
          const float b = FH(q[qb + 192 + 2*j + 1]);
          const float c = cs[p*32 + j], sv = sn[p*32 + j];
          v = (d & 1) ? (a*sv + b*c) : (a*c - b*sv);
        }
        const float cl = fminf(fmaxf(v, -65504.0f), 65504.0f);
        const __half hi = __float2half_rn(cl);
        bufH[idx] = hi;
        bufL[idx] = __float2half_rn(cl - __half2float(hi));
      }
      __syncwarp();
      wmma::load_matrix_sync(qH[i], bufH, 16);
      wmma::load_matrix_sync(qL[i], bufL, 16);
      __syncwarp();
    }
  }

  wmma::fragment<wmma::accumulator,16,16,16,float> accO[4];
  #pragma unroll
  for(int f=0; f<4; ++f) wmma::fill_fragment(accO[f], 0.0f);
  if(tid < HY4_FLASH_HEADS){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  const int lo = (p - window + 1) > 0 ? (p - window + 1) : 0;
  const int nkeys = p - lo + 1;
  const int ntiles = (nkeys + HY4_FLASH_TILE - 1) / HY4_FLASH_TILE;
  // nsplit == 1 walks every tile (the prefill path, unchanged). Decode splits tiles across blockIdx.z
  // (t_beg = split * ceil(ntiles / nsplit)); a split with no tiles writes a neutral partial below.
  int t_beg = 0, t_end = ntiles;
  if(nsplit > 1){
    const int tiles_per = (ntiles + nsplit - 1) / nsplit;
    t_beg = split * tiles_per;
    if(t_beg > ntiles) t_beg = ntiles;
    t_end = t_beg + tiles_per;
    if(t_end > ntiles) t_end = ntiles;
  }
  const int hh = tid >> 4;      // head of this thread in the softmax step
  const int j = tid & 15;       // key of this thread in the softmax step

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Prime the first tile of this split into buffer 0; each tile prefetches the next while it is consumed.
  if(t_beg < t_end) hy4_flash_issue_tile(bf, s, ring_stride, lo, t_beg, nkeys, tid, sK[0]);
#endif
  for(int t=t_beg; t<t_end; ++t){
    const int ti = t - t_beg;      // local tile index: double-buffer parity, independent of the split
    __half* sKcur = sK[ti & 1];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // (a1) prefetch tile t+1 into the other buffer; wait_group 1 leaves it in flight while tile t is consumed.
    if(t + 1 < t_end) hy4_flash_issue_tile(bf, s, ring_stride, lo, t + 1, nkeys, tid, sK[(ti + 1) & 1]);
    if(t + 1 < t_end) hy4_flash_cp_async_wait1(); else hy4_flash_cp_async_wait0();
#else
    hy4_flash_stage_tile_sync(bf, s, ring_stride, lo, t, nkeys, tid, sKcur);
#endif
    __syncthreads();

    // (b) S partial of this warp's k-steps: hi and lo MMA per k-step.
    {
      wmma::fragment<wmma::accumulator,16,16,16,float> accS;
      wmma::fill_fragment(accS, 0.0f);
      #pragma unroll
      for(int i=0; i<5; ++i){
        if(i < kn){
          wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bK;
          wmma::load_matrix_sync(bK, sKcur + (kb + i)*16, HY4_FLASH_LD);
          wmma::mma_sync(accS, qH[i], bK, accS);
          wmma::mma_sync(accS, qL[i], bK, accS);
        }
      }
      wmma::store_matrix_sync(sPart + warp*256, accS, 16, wmma::mem_row_major);
    }
    __syncthreads();

    // (c+d) fused: sum the 8 partials, scale, mask, online softmax for head hh, key j. Sixteen lanes share a head.
    {
      const int idx = hh*16 + j;
      float v = sPart[idx];
      #pragma unroll
      for(int w=1; w<8; ++w) v += sPart[w*256 + idx];
      const bool valid = (t*HY4_FLASH_TILE + j) < nkeys;
      const float sc = valid ? v * 0.0625f : -1e30f;
      float tmax = sc;
      #pragma unroll
      for(int off=8; off>0; off>>=1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
      const float mold = sM[hh];
      const float mnew = fmaxf(mold, tmax);
      const float pv = valid ? expf(sc - mnew) : 0.0f;
      float lsum = pv;
      #pragma unroll
      for(int off=8; off>0; off>>=1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
      const float scale = expf(mold - mnew);
      const __half phi = __float2half_rn(pv);
      sPh[idx] = phi;
      sPl[idx] = __float2half_rn(pv - __half2float(phi));
      // sM[hh] belongs to one warp (16 lanes per head). Every lane has read it above before lane 0 overwrites it, and the
      // write is visible to the warp before the block barrier. The shuffles already order these; the barriers make it explicit.
      __syncwarp();
      if(j == 0){
        sM[hh] = mnew;
        sL[hh] = sL[hh]*scale + lsum;
        sSc[hh] = scale;
      }
      __syncwarp();
    }
    __syncthreads();

    // (e) O = O * scale + P V on tensor cores. The rescale is skipped when every scale is exactly 1 (no rounding change).
    bool need = false;
    #pragma unroll
    for(int x=0; x<HY4_FLASH_HEADS; ++x) need |= (sSc[x] != 1.0f);
    if(need){
      #pragma unroll
      for(int f=0; f<4; ++f){
        wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for(int e=0; e<8; ++e){
          const int idx = lane*8 + e;
          scr[idx] *= sSc[idx >> 4];
        }
        __syncwarp();
        wmma::load_matrix_sync(accO[f], scr, 16, wmma::mem_row_major);
        __syncwarp();
      }
    }
    {
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
      wmma::load_matrix_sync(aH, sPh, HY4_FLASH_TILE);
      wmma::load_matrix_sync(aL, sPl, HY4_FLASH_TILE);
      #pragma unroll
      for(int f=0; f<4; ++f){
        const int c0 = (warp*4 + f) * 16;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bV;
        wmma::load_matrix_sync(bV, sKcur + c0, HY4_FLASH_LD);
        wmma::mma_sync(accO[f], aH, bV, accO[f]);
        wmma::mma_sync(accO[f], aL, bV, accO[f]);
      }
    }
    __syncthreads();
  }

  if(nsplit == 1){
    // Finalise: the sink joins the denominator; factor = wsc / max(gnorm, 1e-30), stored per head in sSc.
    if(tid < HY4_FLASH_HEADS){
      const float sink = sinks[h0 + tid];
      const float mm = sM[tid];
      const float ll = sL[tid];
      const float gm = fmaxf(sink, mm);
      const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
      const float gnorm = expf(sink - gm) + ll*wsc;
      sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
    }
    __syncthreads();
    #pragma unroll
    for(int f=0; f<4; ++f){
      const int c0 = (warp*4 + f) * 16;
      wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int row = idx >> 4, col = idx & 15;
        ov[(size_t)(r*heads + h0 + row)*512 + c0 + col] = HI(scr[idx] * sSc[row]);
      }
      __syncwarp();
    }
  } else {
    // Unnormalised split partials for hy4_mla_sparse_merge_kernel: O [512] per head, then m and l.
    #pragma unroll
    for(int f=0; f<4; ++f){
      const int c0 = (warp*4 + f) * 16;
      wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int row = idx >> 4, col = idx & 15;
        partial[((size_t)(r*heads + h0 + row)*nsplit + split)*514 + c0 + col] = scr[idx];
      }
      __syncwarp();
    }
    if(tid < HY4_FLASH_HEADS){
      float* base = partial + ((size_t)(r*heads + h0 + tid)*nsplit + split)*514;
      base[512] = sM[tid];
      base[513] = sL[tid];
    }
  }
}

// ============================================================== SWA FLASH, MMA m16n8k16, M=32 heads, BK=32 keys (wave 8)
// One block owns 32 heads (two 16-head halves) and walks 32-key tiles, 16 warps (512 threads):
//   mt = warp >> 3 (head half 0..1), kh = (warp >> 2) & 1 (key half: keys 0..15 vs 16..31),
//   kg = warp & 3 (S k-steps [9*kg, 9*kg+9) of the 36 over 576 dims),
//   vg = warp & 7 (V columns [64*vg, 64*vg+64), 8 m16n8 tiles = 32 fp32 accO registers per thread).
// Single fp16 Q and P (no hi/lo split): S and O accumulate in fp32, with fp32 online softmax, O and sink as in wave 5; the
// fp16 Q/P rounding is far below the bf16/Q4 KV quantization floor. All 16 warps work in S, softmax and O. Pure sm_80+
// mma.sync / ldmatrix / cp.async: no cluster PTX.
// Dynamic smem 93,568 B (cudaFuncSetAttribute, set once):
//   sK [2][32][576] fp16 73,728 | sPart [2][4][16][33] fp32 16,896 | sP [2][16][40] fp16 2,560 |
//   sM, sL, sSc [32] fp32 384. sPart also stages each warp's Q slice before the tile loop (16 warps x 512 B = 8 KiB).
// sPart rows are padded to 33 floats (32 bank columns per row, so eight warps writing/reading the same column of their
// 16-row blocks hit distinct banks instead of all landing on the same one). sP rows are padded to 40 halves (80 B:
// 16-byte aligned, row * 80 mod 128 takes 8 distinct 16-byte bank groups) so its ldmatrix.x4 hits no bank conflicts.
// sK is XOR-swizzled row-wise via hy4_sk_off (zero extra bytes).
#define HY4_MQ_HEAD_BLK 32
#define HY4_MQ_TILE 32
#define HY4_SP_STRIDE 40
#define HY4_SPART_STRIDE 33
#define HY4_SPART_BLK (16*HY4_SPART_STRIDE)
#define HY4_MQ_SMEM (2*HY4_MQ_TILE*HY4_FLASH_LD*2 + 2*4*HY4_SPART_BLK*4 + 2*16*HY4_SP_STRIDE*2 + 3*HY4_MQ_HEAD_BLK*4)
static_assert(HY4_MQ_SMEM == 93568, "keep the SWA MQ smem layout comment in sync");

// Half offset of 16-byte chunk `ch` (0..71, col = ch * 8) of row `row` (0..31) in the wave-8 sK layout [32][576].
// 576 halves = 72 chunks = 9 * 8 chunks, so (ch ^ (row & 7)) stays strictly inside the aligned 8-chunk (= 64-half) group:
// a bijection on [0..71] with zero extra smem bytes, 16-byte aligned for cp.async / uint4 / ldmatrix, and every 8-row
// ldmatrix.x4 or ldmatrix.x4.trans phase (rows r0..r0+7, r0 % 8 == 0) hits 8 distinct 16-byte bank groups: zero conflicts.
__device__ __forceinline__ int hy4_sk_off(int row, int ch) {
  return row * HY4_FLASH_LD + ((ch ^ (row & 7)) << 3);
}

// Chunk iterations per thread for a 32-key tile: 32 * 72 = 2,304 chunks over 512 threads (at most 5). The per-thread
// (jj, ch) coordinates are computed once before the tile loop and packed into one uint16_t ((jj << 8) | ch) each, so the
// hot loop has no integer /72 or %72 and the 5 entries cost a few registers instead of 10 (no stack spill).
constexpr int HY4_MQ_CHUNK_ITERS = (HY4_MQ_TILE*72 + 511) / 512;
__device__ __forceinline__ int hy4_mq_chunk_niter(int tid) {
  return (HY4_MQ_TILE*72 - 1 - tid) / 512 + 1;
}
// Raw fp16 tile copy of 32 keys into `sKbuf` (cp.async on sm_80+): the SWA ring is already fp16 (converted once at write
// time), so no in-place conversion is needed. Keys past nkeys are zero-filled via src_size = 0.
// `lo_mod` is lo % ring_stride (computed once before the tile loop), and idx < nkeys <= window <= ring_stride, so one
// conditional subtraction replaces the modulo: v = lo_mod + idx is in [0, 2*ring_stride) and wraps exactly.
// NITER is the compile-time chunk count of the calling threads (5 for tid < 256, 4 otherwise): the loop bound is a
// constant, so no per-thread `niter` register / branch remains and ptxas keeps the whole tile issue in registers (no
// STACK spill). `sbase` (the per-slot ring base) is hoisted once per call out of the chunk loop.
template <int NITER>
__device__ __forceinline__ void hy4_mq_issue_tile(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, const uint16_t (&pk)[HY4_MQ_CHUNK_ITERS],
  __half* sKbuf){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const size_t sbase = (size_t)s * (size_t)ring_stride * 576u;
  #pragma unroll
  for(int n=0; n<NITER; ++n){
    const int jj = pk[n] >> 8, ch = pk[n] & 255;
    const int idx = t*HY4_MQ_TILE + jj;
    const bool valid = idx < nkeys;
    const void* src = (const void*)bf;
    if(valid){
      int v = lo_mod + idx;
      if(v >= ring_stride) v -= ring_stride;
      const size_t at = sbase + (size_t)v * 576u;
      src = (const void*)(bf + at + ch*8);
    }
    hy4_flash_cp_async16(sKbuf + hy4_sk_off(jj, ch), src, valid ? 16 : 0);
  }
  hy4_flash_cp_async_commit();
#else
  (void)bf; (void)s; (void)ring_stride; (void)lo_mod; (void)t; (void)nkeys; (void)pk; (void)sKbuf;
#endif
}
// Warp-uniform dispatch (tid < 256 is the first 8 warps): NITER = 5 for the lower half of the block, 4 above.
__device__ __forceinline__ void hy4_mq_issue_tile_dispatch(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, int tid, const uint16_t (&pk)[HY4_MQ_CHUNK_ITERS], __half* sKbuf){
  if(tid < 256) hy4_mq_issue_tile<5>(bf, s, ring_stride, lo_mod, t, nkeys, pk, sKbuf);
  else          hy4_mq_issue_tile<4>(bf, s, ring_stride, lo_mod, t, nkeys, pk, sKbuf);
}
// Synchronous fallback for pre-sm_80: copy the fp16 ring tile straight into `sKbuf`.
__device__ inline void hy4_mq_stage_tile_sync(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, int niter, const uint16_t (&pk)[HY4_MQ_CHUNK_ITERS],
  __half* sKbuf){
  #pragma unroll
  for(int n=0; n<HY4_MQ_CHUNK_ITERS; ++n){
    if(n >= niter) break;
    const int jj = pk[n] >> 8, ch = pk[n] & 255;
    const int idx = t*HY4_MQ_TILE + jj;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if(idx < nkeys){
      int w = lo_mod + idx;
      if(w >= ring_stride) w -= ring_stride;
      const size_t at = ((size_t)s * (size_t)ring_stride + (size_t)w) * 576u;
      v = *reinterpret_cast<const uint4*>(bf + at + ch*8);
    }
    *reinterpret_cast<uint4*>(sKbuf + hy4_sk_off(jj, ch)) = v;
  }
}

// PTX tensor-core primitives (sm_80+). Lane address convention for ldmatrix.x4: block b (lanes 8b..8b+7) supplies the 8
// rows of its 8x8 b16 matrix; row = ((lane>>3)&1)*8 + (lane&7), col = (lane>>4)*8, so registers r0..r3 receive blocks
// 0 (rows 0-7, cols 0-7), 1 (rows 8-15, cols 0-7), 2 (rows 0-7, cols 8-15), 3 (rows 8-15, cols 8-15).
__device__ __forceinline__ void hy4_mma_ldmatrix_x4(unsigned int (&r)[4], const __half* p){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned sm = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sm));
#else
  (void)p; r[0]=0u; r[1]=0u; r[2]=0u; r[3]=0u;
#endif
}
__device__ __forceinline__ void hy4_mma_ldmatrix_x4_trans(unsigned int (&r)[4], const __half* p){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned sm = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sm));
#else
  (void)p; r[0]=0u; r[1]=0u; r[2]=0u; r[3]=0u;
#endif
}
// 32-bit shared-address forms for the MQ64 SWA kernel: its inner loops compute one shared base per call and add
// byte offsets there, which keeps the 64-bit generic pointer out of the ldmatrix hot loop (fewer address temps and
// fewer live registers around the score/O updates).
__device__ __forceinline__ unsigned hy4_smem_addr(const void* p){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return (unsigned)__cvta_generic_to_shared(p);
#else
  (void)p; return 0u;
#endif
}
__device__ __forceinline__ void hy4_mma_ldmatrix_x4_s(unsigned int (&r)[4], unsigned sm){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sm));
#else
  (void)sm; r[0]=0u; r[1]=0u; r[2]=0u; r[3]=0u;
#endif
}
__device__ __forceinline__ void hy4_mma_ldmatrix_x4_trans_s(unsigned int (&r)[4], unsigned sm){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sm));
#else
  (void)sm; r[0]=0u; r[1]=0u; r[2]=0u; r[3]=0u;
#endif
}
// D = A(16x16 row) * B(16x8 col) + D; a[0..3] A fragment, b[0..1] B fragment, acc[0..3] C/D fragment (in place).
__device__ __forceinline__ void hy4_mma_m16n8k16(float (&acc)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)a; (void)b; (void)acc;
#endif
}
// Named hardware barrier scoped to `nthreads` threads of one head half/quarter: `bar.sync bar_id, nthreads`. Every thread
// of the named group must arrive (bar ids 1/2 are disjoint from the block-wide __syncthreads() bar 0). Pre-sm_80 builds
// fall back to __syncthreads(), which is always safe because all threads of the block call the helper in the same order.
__device__ __forceinline__ void hy4_bar_sync(int bar_id, int nthreads){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(nthreads) : "memory");
#else
  (void)bar_id; (void)nthreads;
  __syncthreads();
#endif
}

// Query fragments for this warp: 9 k-steps of the 36 over 576 dims for the 16 heads of half mt, single fp16 (no hi/lo).
// k-steps 0..31 read qlin (fp16: the prefill fp16 ql of hy4_mla_q16 — this kernel only runs under that predicate); 32..35 are
// the rotated rope from q, cs, sn. Staged per k-step in the warp's 512 B slice of sPart (__half index warp*256) and loaded
// with ldmatrix.x4. The fp16 qlin is copied as raw half bits: one 16-byte uint4 load per lane per k-step.
__device__ __forceinline__ void hy4_mq_qload1(unsigned int (&qH)[9][4],
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ cs, const float* __restrict__ sn,
  __half* buf, int r, int heads, int h0, int p, int mt, int kg, int lane){
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  const int kb = 9*kg;
  // Each lane covers 8 contiguous qlin columns of one head: k 0..7 for even lanes, 8..15 for odd lanes (one 16-byte uint4).
  const int idx = lane*8;
  const int hh_q = mt*16 + (idx >> 4);
  const int k_q0 = idx & 15;
  #pragma unroll
  for(int i=0; i<9; ++i){
    const int kt = kb + i;
    if(kt < 32){
      const __half* qp = qlin + (size_t)(r*heads + h0 + hh_q)*512 + kt*16 + k_q0;
      *reinterpret_cast<uint4*>(buf + idx) = __ldg(reinterpret_cast<const uint4*>(qp));
    } else {
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int ii = idx + e;
        const int hh = mt*16 + (ii >> 4);
        const int k = ii & 15;
        const int d = (kt - 32)*16 + k;            // rope dim 0..63
        const int j = d >> 1;
        const size_t qb = (size_t)(r*heads + h0 + hh)*256;
        const float a = FH(q[qb + 192 + 2*j]);
        const float b2 = FH(q[qb + 192 + 2*j + 1]);
        const float c = cs[p*32 + j], sv = sn[p*32 + j];
        const float v = (d & 1) ? (a*sv + b2*c) : (a*c - b2*sv);
        buf[ii] = hy4_flash_sat_h(v);
      }
    }
    __syncwarp();
    hy4_mma_ldmatrix_x4(qH[i], buf + lrow*16 + lcol);
    __syncwarp();
  }
}

// S partial of this warp's 9 k-steps for its 16 heads x its 16-key half (kh), accumulated into two m16n8 tiles and stored
// into sPart[mt][kg][16][32] at columns kh*16 + n*8 + cc0 (the two key halves of a (mt,kg) pair write disjoint columns).
// K is [key][576] row-major, so a non-transposed ldmatrix.x4 of a 16-key x 16-dim block feeds B directly:
// {b[0],b[2]} keys 0..7 and {b[1],b[3]} keys 8..15 of this key half.
__device__ __forceinline__ void hy4_mq_scores2(float* sPart, const __half* sKcur,
  const unsigned int (&qH)[9][4], int mt, int kh, int kg, int lane){
  float accS[2][4];
  #pragma unroll
  for(int n=0; n<2; ++n){ accS[n][0]=0.0f; accS[n][1]=0.0f; accS[n][2]=0.0f; accS[n][3]=0.0f; }
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  #pragma unroll
  for(int i=0; i<9; ++i){
    const int kk = (9*kg + i)*16;
    unsigned int b[4];
    hy4_mma_ldmatrix_x4(b, sKcur + hy4_sk_off(kh*16 + lrow, (kk + lcol) >> 3));
    const unsigned int bA[2] = {b[0], b[2]};   // keys kh*16 + 0..7
    const unsigned int bB[2] = {b[1], b[3]};   // keys kh*16 + 8..15
    hy4_mma_m16n8k16(accS[0], qH[i], bA);
    hy4_mma_m16n8k16(accS[1], qH[i], bB);
  }
  const int rr0 = lane >> 2, rr1 = rr0 + 8;
  const int cc0 = (lane & 3)*2;
  float* dst = sPart + (mt*4 + kg)*HY4_SPART_BLK; // [16][33], padded rows (bank-conflict free)
  #pragma unroll
  for(int n=0; n<2; ++n){
    const int col = kh*16 + n*8 + cc0;
    dst[rr0*HY4_SPART_STRIDE + col]     = accS[n][0];
    dst[rr0*HY4_SPART_STRIDE + col + 1] = accS[n][1];
    dst[rr1*HY4_SPART_STRIDE + col]     = accS[n][2];
    dst[rr1*HY4_SPART_STRIDE + col + 1] = accS[n][3];
  }
}

// Fused score sum, 1/sqrt(256) scale, key mask and online softmax over 32 heads x 32 keys: 16 lanes per head, 2 keys each.
// Writes single fp16 P into sP[2][16][40] (40-half padded row stride) and updates sM, sL, sSc for the head.
// FULL_TILE: every key of the tile is valid (all interior tiles), so the tail mask is skipped; identical bits to the masked
// path on those tiles. The scale expf runs only on the lane that stores it (sub == 0), not on all 16 lanes of the head.
template <bool FULL_TILE>
__device__ __forceinline__ void hy4_mq_softmax512(const float* sPart, __half* sP,
  float* sM, float* sL, float* sSc, int tid, int t, int nkeys){
  const int hh = tid >> 4;                        // head 0..31
  const int sub = tid & 15;                       // lane in the head's 16-lane group
  const int mt = hh >> 4, lh = hh & 15;
  const float* base = sPart + (mt*64 + lh)*HY4_SPART_STRIDE; // kg 0 slot; kg stride HY4_SPART_BLK floats
  float sc[2];
  #pragma unroll
  for(int q=0; q<2; ++q){
    const int j = sub*2 + q;
    float v = base[j] + base[HY4_SPART_BLK + j];
    v += base[2*HY4_SPART_BLK + j];
    v += base[3*HY4_SPART_BLK + j];
    if constexpr (FULL_TILE) sc[q] = v*0.0625f;
    else sc[q] = (t*HY4_MQ_TILE + j < nkeys) ? v*0.0625f : -1e30f;
  }
  float tmax = fmaxf(sc[0], sc[1]);
  #pragma unroll
  for(int off=8; off>0; off>>=1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
  const float mold = sM[hh];
  const float mnew = fmaxf(mold, tmax);
  float lsum = 0.0f;
  __half* ph = sP + (mt*16 + lh)*HY4_SP_STRIDE;
  #pragma unroll
  for(int q=0; q<2; ++q){
    const int j = sub*2 + q;
    float pv;
    if constexpr (FULL_TILE) pv = expf(sc[q] - mnew);
    else {
      const bool valid = (t*HY4_MQ_TILE + j) < nkeys;
      pv = valid ? expf(sc[q] - mnew) : 0.0f;
    }
    lsum += pv;
    ph[j] = HI(pv);
  }
  #pragma unroll
  for(int off=8; off>0; off>>=1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
  if constexpr (FULL_TILE) { (void)t; (void)nkeys; }
  __syncwarp();
  if(sub == 0){
    const float scale = expf(mold - mnew);
    sM[hh] = mnew;
    sL[hh] = sL[hh]*scale + lsum;
    sSc[hh] = scale;
  }
  __syncwarp();
}

// O = O * sSc + P V for this warp's 16-head half and 64 V-columns (8 m16n8 tiles), all in registers. P is a single fp16
// matrix [16][32] loaded with ldmatrix.x4; V is [key][576] row-major so ldmatrix.x4.trans of a 16-key x 16-dim block gives
// {b[0],b[1]} for dims v0..v0+7 and {b[2],b[3]} for dims v0+8..v0+15 (B fragments, k over the 16 keys).
__device__ __forceinline__ void hy4_mq_o_update8(float (&accO)[8][4], const __half* sKcur,
  const __half* sP, const float* sSc, int mt, int vg, int lane){
  const int rr0 = lane >> 2, rr1 = rr0 + 8;
  const float sc0 = sSc[mt*16 + rr0], sc1 = sSc[mt*16 + rr1];
  // Exact O-rescale skip (wave 26): x * 1.0f is the IEEE identity for every finite float, so when no lane of the warp needs
  // a rescale (the running max never grew this tile, sSc == 1.0f for all 8 rr0 heads) the whole 8-tile FMUL loop drops.
  if(__any_sync(0xffffffffu, sc0 != 1.0f)){
    #pragma unroll
    for(int tt=0; tt<8; ++tt){ accO[tt][0] *= sc0; accO[tt][1] *= sc0; }
  }
  if(__any_sync(0xffffffffu, sc1 != 1.0f)){
    #pragma unroll
    for(int tt=0; tt<8; ++tt){ accO[tt][2] *= sc1; accO[tt][3] *= sc1; }
  }
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  const __half* p = sP + mt*16*HY4_SP_STRIDE;
  #pragma unroll
  for(int ks=0; ks<2; ++ks){
    const int k0 = ks*16;
    unsigned int a[4];
    hy4_mma_ldmatrix_x4(a, p + lrow*HY4_SP_STRIDE + k0 + lcol);
    #pragma unroll
    for(int pair=0; pair<4; ++pair){
      const int v0 = 64*vg + 16*pair;
      unsigned int b[4];
      hy4_mma_ldmatrix_x4_trans(b, sKcur + hy4_sk_off(k0 + lrow, (v0 + lcol) >> 3));
      const unsigned int bA[2] = {b[0], b[1]};   // dims v0..v0+7
      const unsigned int bB[2] = {b[2], b[3]};   // dims v0+8..v0+15
      hy4_mma_m16n8k16(accO[2*pair], a, bA);
      hy4_mma_m16n8k16(accO[2*pair + 1], a, bB);
    }
  }
}

// Shared body of the M=32 SWA kernel (16 warps, 512 threads; single fp16 Q and P, fp32 S/softmax/O/sink).
__device__ __forceinline__ void hy4_mq_body(unsigned char* smem_base,
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, int rows, int heads, int window, int ring_stride){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_MQ_HEAD_BLK;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    for(int i=tid; i<HY4_MQ_HEAD_BLK*512; i+=512) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    return;
  }
  __half* sK = reinterpret_cast<__half*>(smem_base);                          // [2][32][576]
  float* sPart = reinterpret_cast<float*>(sK + 2*HY4_MQ_TILE*HY4_FLASH_LD);   // [2][4][16][33]
  __half* sP = reinterpret_cast<__half*>(sPart + 2*4*HY4_SPART_BLK);          // [2][16][40]
  float* sM = reinterpret_cast<float*>(sP + 2*16*HY4_SP_STRIDE);              // [32]
  float* sL = sM + HY4_MQ_HEAD_BLK;
  float* sSc = sL + HY4_MQ_HEAD_BLK;

  const int mt = warp >> 3;          // 0..1 head half
  const int kh = (warp >> 2) & 1;    // 0..1 key half (keys 0..15 vs 16..31)
  const int kg = warp & 3;           // 0..3 S k-steps [9*kg, 9*kg+9)
  const int vg = warp & 7;           // 0..7 V columns [64*vg, 64*vg+64)
  __half* buf = reinterpret_cast<__half*>(sPart) + warp*256;   // 512 B per warp Q staging (16 warps = 8 KiB)
  unsigned int qH[9][4];
  hy4_mq_qload1(qH, q, qlin, cs, sn, buf, r, heads, h0, p, mt, kg, lane);

  float accO[8][4];
  #pragma unroll
  for(int tt=0; tt<8; ++tt){ accO[tt][0]=0.0f; accO[tt][1]=0.0f; accO[tt][2]=0.0f; accO[tt][3]=0.0f; }
  if(tid < HY4_MQ_HEAD_BLK){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  const int lo = (p - window + 1) > 0 ? (p - window + 1) : 0;
  const int nkeys = p - lo + 1;
  const int ntiles = (nkeys + HY4_MQ_TILE - 1) / HY4_MQ_TILE;
  // lo reduced once (pos can be a million); idx < nkeys <= window <= ring_stride makes a single conditional subtraction
  // the exact modulo in the tile loop. The per-thread chunk (jj, ch) coordinates are hoisted out of the tile loop too.
  const int lo_mod = lo % ring_stride;
  uint16_t mq_pk[HY4_MQ_CHUNK_ITERS];
  #pragma unroll
  for(int n=0; n<HY4_MQ_CHUNK_ITERS; ++n){
    const int ci = tid + n*512;
    const int jj = ci / 72, ch = ci % 72;
    mq_pk[n] = (uint16_t)((jj << 8) | ch);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if(ntiles > 0) hy4_mq_issue_tile_dispatch(bf, s, ring_stride, lo_mod, 0, nkeys, tid, mq_pk, sK);
#endif
  for(int t=0; t<ntiles; ++t){
    __half* sKcur = sK + (t & 1)*(HY4_MQ_TILE*HY4_FLASH_LD);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if(t + 1 < ntiles){
      __half* sKnxt = sK + ((t + 1) & 1)*(HY4_MQ_TILE*HY4_FLASH_LD);
      hy4_mq_issue_tile_dispatch(bf, s, ring_stride, lo_mod, t + 1, nkeys, tid, mq_pk, sKnxt);
    }
    if(t + 1 < ntiles) hy4_flash_cp_async_wait1(); else hy4_flash_cp_async_wait0();
#else
    hy4_mq_stage_tile_sync(bf, s, ring_stride, lo_mod, t, nkeys, hy4_mq_chunk_niter(tid), mq_pk, sKcur);
#endif
    __syncthreads();
    hy4_mq_scores2(sPart, sKcur, qH, mt, kh, kg, lane);
    __syncthreads();
    if(t*HY4_MQ_TILE + HY4_MQ_TILE <= nkeys)
      hy4_mq_softmax512<true>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    else
      hy4_mq_softmax512<false>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    __syncthreads();
    hy4_mq_o_update8(accO, sKcur, sP, sSc, mt, vg, lane);
    __syncthreads();
  }

  if(tid < HY4_MQ_HEAD_BLK){
    const float sink = sinks[h0 + tid];
    const float mm = sM[tid];
    const float ll = sL[tid];
    const float gm = fmaxf(sink, mm);
    const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
    const float gnorm = expf(sink - gm) + ll*wsc;
    sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
  }
  __syncthreads();
  {
    const int rr0 = lane >> 2, rr1 = rr0 + 8;
    const int cc0 = (lane & 3)*2;
    const int hrow = mt*16;
    const float f0 = sSc[hrow + rr0], f1 = sSc[hrow + rr1];
    #pragma unroll
    for(int tt=0; tt<8; ++tt){
      const int col = 64*vg + 8*tt + cc0;
      __half* out0 = ov + (size_t)(r*heads + h0 + hrow + rr0)*512 + col;
      __half* out1 = ov + (size_t)(r*heads + h0 + hrow + rr1)*512 + col;
      *reinterpret_cast<__half2*>(out0) = __halves2half2(HI(accO[tt][0]*f0), HI(accO[tt][1]*f0));
      *reinterpret_cast<__half2*>(out1) = __halves2half2(HI(accO[tt][2]*f1), HI(accO[tt][3]*f1));
    }
  }
}

__global__ void __launch_bounds__(512, 1) hy4_mla_swa_flash_mq_kernel(
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, int rows, int heads, int window, int ring_stride){
  extern __shared__ __align__(256) unsigned char hy4_mq_smem[];
  hy4_mq_body(hy4_mq_smem, q, qlin, sinks, cs, sn, slots, pos, bf, ov, rows, heads, window, ring_stride);
}

// Once-per-device dynamic smem opt-in (exact HY4_MQ_SMEM = 93,568 B) for the M=32 SWA kernel.
static cudaError_t hy4_mq_set_smem_attr(){
  static std::atomic<bool> done{false};
  if(done.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_swa_flash_mq_kernel),
    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_MQ_SMEM);
  if(e != cudaSuccess) return e;
  done.store(true, std::memory_order_release);
  return cudaSuccess;
}

// ============================================================== SWA FLASH, MMA m16n8k16, M=64 heads, BK=16 keys (wave 18B/20)
// One block owns 64 heads (four 16-head quarters) and walks 16-key tiles, 16 warps (512 threads):
//   mt = warp >> 2 (head quarter 0..3), kg = warp & 3 (S k-steps [9*kg, 9*kg+9) of the 36 over 576 dims, and the V
//   column group [128*kg, 128*kg+128): 16 m16n8 tiles = 64 fp32 accO registers per thread).
// Halves the SWA ring traffic of the M=32 kernel: one CTA streams the 512-token key row (590 KB) instead of two CTAs per row
// doing it. Wave 18B's BK=16 schedule (+21.4 tok/s over the M=32 kernel): single 16-key S partial per warp (accS[2][4] = 8
// regs), double-buffered sK[2][16][576] with cp.async wait_group 1, and k-steps 4..8 of Q staged in shared memory
// (qH[4][4] = 16 regs). The live array set is 64 accO + 16 qH + 8 accS = 88 registers, so 512 threads stay below the
// 128-register ceiling with STACK:0 (wave 19's BK=32 held 28 qH + 8 accS and spilled).
// Dynamic smem 99,072 B (cudaFuncSetAttribute, set once; +1,024 B static = 100,096 B <= 101,376 B GB10 limit):
//   sK [2][16][576] fp16 36,864 (double-buffered, cp.async wait_group 1) | sPart [4][4][16][17] fp32 17,408 |
//   sP [4][16][24] fp16 3,072 | sM, sL, sSc [64] fp32 768 | sQ [16][5][32][4] uint32 40,960.
// The score -> softmax -> O turns synchronise through quarter-scoped named barriers (`bar.sync (mt+1), 128`, mt = warp>>2
// == tid>>7 == hh>>4, so ids 1..4 each cover exactly one 128-thread head quarter); only the double-buffered sK staging
// and the tile turnover are block-wide __syncthreads(). hy4_mq64_o_update16 skips the O rescale when sSc is warp-uniform
// 1.0f (x * 1.0f is the IEEE identity, 0-ULP bit-exact).
// sK is XOR-swizzled row-wise via hy4_sk_off. sPart rows are padded to 17 floats (16 keys + 1) so the 4 kg partials read
// bank-conflict free. sP rows are padded to 24 halves (48 B: 16-byte aligned, row * 48 mod 128 takes 8 distinct 16-byte
// bank groups) so its ldmatrix.x4 hits no bank conflicts. sQ stores k-steps 4..8 of each warp's Q fragments off the register
// file (one conflict-free uint4 LDS.128 per step). All smem regions are addressed as constant byte offsets from the
// extern `hy4_mq64_smem` base (no live smem pointer registers across the tile loop). sPart also stages each warp's Q
// slice before the tile loop (16 warps x 512 B = 8 KiB).
#define HY4_MQ64_HEAD_BLK 64
#define HY4_MQ64_TILE 16
#define HY4_SP64_STRIDE 24
#define HY4_SPART64_STRIDE 17
#define HY4_SPART64_BLK (16*HY4_SPART64_STRIDE)
#define HY4_MQ64_QOFF_STEPS 5
#define HY4_MQ64_QH_REGS (9 - HY4_MQ64_QOFF_STEPS)
#define HY4_MQ64_SK_BYTES (2*HY4_MQ64_TILE*HY4_FLASH_LD*2)
#define HY4_MQ64_PART_BYTES (4*4*HY4_SPART64_BLK*4)
#define HY4_MQ64_P_BYTES (4*16*HY4_SP64_STRIDE*2)
#define HY4_MQ64_STATE_BYTES (3*HY4_MQ64_HEAD_BLK*4)
#define HY4_MQ64_Q_BYTES (16*HY4_MQ64_QOFF_STEPS*32*4*4)
#define HY4_MQ64_SMEM (HY4_MQ64_SK_BYTES + HY4_MQ64_PART_BYTES + HY4_MQ64_P_BYTES + HY4_MQ64_STATE_BYTES + HY4_MQ64_Q_BYTES)
static_assert(HY4_MQ64_SMEM == 99072, "keep the SWA MQ64 smem layout comment in sync");
static_assert(HY4_MQ64_SMEM + 1024 <= 101376, "SWA MQ64 smem including static must fit the 101,376 B GB10 limit");
static_assert(HY4_MQ64_SMEM <= 100352, "SWA MQ64 dynamic smem must leave 1,024 B static within the 101,376 B limiter");
static constexpr int HY4_MQ64_OFF_K = 0;
static constexpr int HY4_MQ64_OFF_PART = HY4_MQ64_OFF_K + HY4_MQ64_SK_BYTES;
static constexpr int HY4_MQ64_OFF_P = HY4_MQ64_OFF_PART + HY4_MQ64_PART_BYTES;
static constexpr int HY4_MQ64_OFF_M = HY4_MQ64_OFF_P + HY4_MQ64_P_BYTES;
static constexpr int HY4_MQ64_OFF_L = HY4_MQ64_OFF_M + HY4_MQ64_HEAD_BLK*4;
static constexpr int HY4_MQ64_OFF_SC = HY4_MQ64_OFF_L + HY4_MQ64_HEAD_BLK*4;
static constexpr int HY4_MQ64_OFF_Q = HY4_MQ64_OFF_SC + HY4_MQ64_HEAD_BLK*4;
static_assert(HY4_MQ64_OFF_Q + HY4_MQ64_Q_BYTES == HY4_MQ64_SMEM, "SWA MQ64 offsets must cover HY4_MQ64_SMEM exactly");

// Chunk iterations per thread for a 16-key tile: 16 * 72 = 1,152 chunks over 512 threads (at most 3; tid < 128 do 3,
// tid >= 128 do 2). The per-thread (jj, ch) coordinates are hoisted out of the tile loop and packed two per uint32
// (pk01 = entry0 | entry1 << 16, pk2 = entry2): scalar registers only, no indexed local array and no /72 or %72 in the
// hot loop.
constexpr int HY4_MQ64_CHUNK_ITERS = (HY4_MQ64_TILE*72 + 511) / 512;
__device__ __forceinline__ int hy4_mq64_chunk_niter(int tid) {
  return (HY4_MQ64_TILE*72 - 1 - tid) / 512 + 1;
}
__device__ __forceinline__ unsigned int hy4_mq64_pk_pick(uint32_t pk01, uint32_t pk2, int n){
  return (n == 0) ? (pk01 & 0xffffu) : ((n == 1) ? (pk01 >> 16) : pk2);
}
template <int NITER>
__device__ __forceinline__ void hy4_mq64_issue_tile(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, uint32_t pk01, uint32_t pk2,
  __half* sKbuf){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const size_t sbase = (size_t)s * (size_t)ring_stride * 576u;
  #pragma unroll
  for(int n=0; n<NITER; ++n){
    const unsigned int pk = hy4_mq64_pk_pick(pk01, pk2, n);
    const int jj = (int)(pk >> 8), ch = (int)(pk & 255u);
    const int idx = t*HY4_MQ64_TILE + jj;
    const bool valid = idx < nkeys;
    const void* src = (const void*)bf;
    if(valid){
      int v = lo_mod + idx;
      if(v >= ring_stride) v -= ring_stride;
      const size_t at = sbase + (size_t)v * 576u;
      src = (const void*)(bf + at + ch*8);
    }
    hy4_flash_cp_async16(sKbuf + hy4_sk_off(jj, ch), src, valid ? 16 : 0);
  }
  hy4_flash_cp_async_commit();
#else
  (void)bf; (void)s; (void)ring_stride; (void)lo_mod; (void)t; (void)nkeys; (void)pk01; (void)pk2; (void)sKbuf;
#endif
}
// Warp-uniform dispatch (tid < 128 is the first 4 warps): NITER = 3 for the lower quarter of the block, 2 above.
__device__ __forceinline__ void hy4_mq64_issue_tile_dispatch(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, int tid, uint32_t pk01, uint32_t pk2, __half* sKbuf){
  if(tid < 128) hy4_mq64_issue_tile<3>(bf, s, ring_stride, lo_mod, t, nkeys, pk01, pk2, sKbuf);
  else          hy4_mq64_issue_tile<2>(bf, s, ring_stride, lo_mod, t, nkeys, pk01, pk2, sKbuf);
}
// Synchronous fallback for pre-sm_80: copy the fp16 ring tile straight into `sKbuf`.
__device__ inline void hy4_mq64_stage_tile_sync(const __half* __restrict__ bf, int s, int ring_stride,
  int lo_mod, int t, int nkeys, int niter, uint32_t pk01, uint32_t pk2,
  __half* sKbuf){
  #pragma unroll
  for(int n=0; n<HY4_MQ64_CHUNK_ITERS; ++n){
    if(n >= niter) break;
    const unsigned int pk = hy4_mq64_pk_pick(pk01, pk2, n);
    const int jj = (int)(pk >> 8), ch = (int)(pk & 255u);
    const int idx = t*HY4_MQ64_TILE + jj;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if(idx < nkeys){
      int w = lo_mod + idx;
      if(w >= ring_stride) w -= ring_stride;
      const size_t at = ((size_t)s * (size_t)ring_stride + (size_t)w) * 576u;
      v = *reinterpret_cast<const uint4*>(bf + at + ch*8);
    }
    *reinterpret_cast<uint4*>(sKbuf + hy4_sk_off(jj, ch)) = v;
  }
}

// S partial of this warp's 9 k-steps for its 16 heads x all 16 keys of the tile, accumulated into two m16n8 tiles (keys
// 0..7 and 8..15) and stored into sPart[mt][kg][16][17] at columns n*8 + cc0. k-steps 0..3 come from the warp's qH
// registers, k-steps 4..8 from its sQ staging (one lane-major uint4 per step, conflict-free). The accumulation order per
// key is identical to hy4_mq_scores2 (MQ32), so every partial is bit-exact.
__device__ __forceinline__ void hy4_mq64_scores2(float* sPart, const __half* sKcur,
  const unsigned int (&qH)[HY4_MQ64_QH_REGS][4], const uint4* __restrict__ qsmem, int mt, int kg, int lane){
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  const int rr0 = lane >> 2, rr1 = rr0 + 8;
  const int cc0 = (lane & 3)*2;
  const unsigned smK = hy4_smem_addr(sKcur);
  float* dst = sPart + (mt*4 + kg)*HY4_SPART64_BLK; // [16][17], padded rows
  float accS[2][4];
  #pragma unroll
  for(int n=0; n<2; ++n){ accS[n][0]=0.0f; accS[n][1]=0.0f; accS[n][2]=0.0f; accS[n][3]=0.0f; }
  #pragma unroll
  for(int i=0; i<HY4_MQ64_QH_REGS; ++i){
    const int kk = (9*kg + i)*16;
    unsigned int b[4];
    hy4_mma_ldmatrix_x4_s(b, smK + 2u*(unsigned)hy4_sk_off(lrow, (kk + lcol) >> 3));
    const unsigned int bA[2] = {b[0], b[2]};   // keys 0..7
    const unsigned int bB[2] = {b[1], b[3]};   // keys 8..15
    hy4_mma_m16n8k16(accS[0], qH[i], bA);
    hy4_mma_m16n8k16(accS[1], qH[i], bB);
  }
  #pragma unroll
  for(int i=HY4_MQ64_QH_REGS; i<9; ++i){
    const int kk = (9*kg + i)*16;
    unsigned int b[4];
    hy4_mma_ldmatrix_x4_s(b, smK + 2u*(unsigned)hy4_sk_off(lrow, (kk + lcol) >> 3));
    const uint4 qv = qsmem[(i - HY4_MQ64_QH_REGS)*32 + lane];
    const unsigned int a[4] = {qv.x, qv.y, qv.z, qv.w};
    const unsigned int bA[2] = {b[0], b[2]};   // keys 0..7
    const unsigned int bB[2] = {b[1], b[3]};   // keys 8..15
    hy4_mma_m16n8k16(accS[0], a, bA);
    hy4_mma_m16n8k16(accS[1], a, bB);
  }
  #pragma unroll
  for(int n=0; n<2; ++n){
    const int col = n*8 + cc0;
    dst[rr0*HY4_SPART64_STRIDE + col]     = accS[n][0];
    dst[rr0*HY4_SPART64_STRIDE + col + 1] = accS[n][1];
    dst[rr1*HY4_SPART64_STRIDE + col]     = accS[n][2];
    dst[rr1*HY4_SPART64_STRIDE + col + 1] = accS[n][3];
  }
}

// Fused score sum, 1/16 scale, key mask and online softmax over 64 heads x 16 keys: 8 lanes per head, 2 keys each.
// Summation tree of each 8-lane head group: leaf pv[0]+pv[1], then shfl_xor (4,2,1). Writes single fp16 P into
// sP[4][16][24] and updates sM, sL, sSc for the head. The 8-lane head groups are aligned inside each warp (tid >> 3), so
// the shfl_xor steps stay within the group.
template <bool FULL_TILE>
__device__ __forceinline__ void hy4_mq64_softmax512(const float* sPart, __half* sP,
  float* sM, float* sL, float* sSc, int tid, int t, int nkeys){
  const int hh = tid >> 3;                        // head 0..63
  const int sub = tid & 7;                        // lane in the head's 8-lane group
  const int mt = hh >> 4, lh = hh & 15;
  const float* base = sPart + (mt*64 + lh)*HY4_SPART64_STRIDE; // kg 0 slot; kg stride HY4_SPART64_BLK floats
  float sc[2];
  #pragma unroll
  for(int q=0; q<2; ++q){
    const int j = sub*2 + q;
    float v = base[j] + base[HY4_SPART64_BLK + j];
    v += base[2*HY4_SPART64_BLK + j];
    v += base[3*HY4_SPART64_BLK + j];
    if constexpr (FULL_TILE) sc[q] = v*0.0625f;
    else sc[q] = (t*HY4_MQ64_TILE + j < nkeys) ? v*0.0625f : -1e30f;
  }
  float tmax = fmaxf(sc[0], sc[1]);
  #pragma unroll
  for(int off=4; off>0; off>>=1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
  const float mold = sM[hh];
  const float mnew = fmaxf(mold, tmax);
  float pv[2];
  __half* ph = sP + (mt*16 + lh)*HY4_SP64_STRIDE;
  #pragma unroll
  for(int q=0; q<2; ++q){
    const int j = sub*2 + q;
    if constexpr (FULL_TILE) pv[q] = expf(sc[q] - mnew);
    else {
      const bool valid = (t*HY4_MQ64_TILE + j) < nkeys;
      pv[q] = valid ? expf(sc[q] - mnew) : 0.0f;
    }
    ph[j] = HI(pv[q]);
  }
  float lsum = pv[0] + pv[1];
  #pragma unroll
  for(int off=4; off>0; off>>=1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
  if constexpr (FULL_TILE) { (void)t; (void)nkeys; }
  __syncwarp();
  if(sub == 0){
    const float scale = expf(mold - mnew);
    sM[hh] = mnew;
    sL[hh] = sL[hh]*scale + lsum;
    sSc[hh] = scale;
  }
  __syncwarp();
}

// O = O * sSc + P V for this warp's 16-head quarter and 128 V-columns (16 m16n8 tiles), all in registers. P is a single
// fp16 matrix [16][16] loaded with one ldmatrix.x4; V is [key][576] row-major so ldmatrix.x4.trans of the 16-key x 16-dim
// block gives {b[0],b[1]} for dims v0..v0+7 and {b[2],b[3]} for dims v0+8..v0+15 (B fragments, k over the 16 keys).
// The accumulation order per key matches hy4_mq_o_update8 (MQ32): 16 keys accumulated in order.
__device__ __forceinline__ void hy4_mq64_o_update16(float (&accO)[16][4], const __half* sKcur,
  const __half* sP, const float* sSc, int mt, int kg, int lane){
  const int rr0 = lane >> 2, rr1 = rr0 + 8;
  const float sc0 = sSc[mt*16 + rr0], sc1 = sSc[mt*16 + rr1];
  // Exact warp-uniform rescale skip: x * 1.0f is the IEEE identity, so skipping when every lane's row factor is 1.0f is
  // bit-exact (0 ULP).
  if(__any_sync(0xffffffffu, sc0 != 1.0f)){
    #pragma unroll
    for(int tt=0; tt<16; ++tt){ accO[tt][0] *= sc0; accO[tt][1] *= sc0; }
  }
  if(__any_sync(0xffffffffu, sc1 != 1.0f)){
    #pragma unroll
    for(int tt=0; tt<16; ++tt){ accO[tt][2] *= sc1; accO[tt][3] *= sc1; }
  }
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  const __half* p = sP + mt*16*HY4_SP64_STRIDE;
  const unsigned smK = hy4_smem_addr(sKcur);
  unsigned int a[4];
  hy4_mma_ldmatrix_x4_s(a, hy4_smem_addr(p + lrow*HY4_SP64_STRIDE + lcol));
  #pragma unroll
  for(int pair=0; pair<8; ++pair){
    const int v0 = 128*kg + 16*pair;
    unsigned int b[4];
    hy4_mma_ldmatrix_x4_trans_s(b, smK + 2u*(unsigned)hy4_sk_off(lrow, (v0 + lcol) >> 3));
    const unsigned int bA[2] = {b[0], b[1]};   // dims v0..v0+7
    const unsigned int bB[2] = {b[2], b[3]};   // dims v0+8..v0+15
    hy4_mma_m16n8k16(accO[2*pair], a, bA);
    hy4_mma_m16n8k16(accO[2*pair + 1], a, bB);
  }
}

// Query fragments of this warp: 9 k-steps of the 36 over 576 dims for the 16 heads of quarter mt, single fp16. k-steps
// 0..3 stay in qH registers; 4..8 are staged in this warp's sQ (uint4 per lane per step, lane-major, conflict-free).
// k-steps 0..31 read qlin (fp16: the prefill fp16 ql of hy4_mla_q16 — this kernel only runs under that predicate) with one
// 16-byte uint4 per lane per step; 32..35 are the rotated rope from q, cs, sn. Each k-step is staged in the warp's 512 B
// slice of sPart and loaded with ldmatrix.x4.
__device__ __forceinline__ void hy4_mq64_qload1(unsigned int (&qH)[HY4_MQ64_QH_REGS][4], uint4* __restrict__ qsmem,
  const __half* __restrict__ q, const __half* __restrict__ qlin,
  const float* __restrict__ cs, const float* __restrict__ sn,
  __half* buf, int r, int heads, int h0, int p, int mt, int kg, int lane){
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;
  const int kb = 9*kg;
  const int idx = lane*8;
  const int hh_q = mt*16 + (idx >> 4);
  const int k_q0 = idx & 15;
  const unsigned smBuf = hy4_smem_addr(buf);
  #pragma unroll
  for(int i=0; i<9; ++i){
    const int kt = kb + i;
    if(kt < 32){
      const __half* qp = qlin + (size_t)(r*heads + h0 + hh_q)*512 + kt*16 + k_q0;
      *reinterpret_cast<uint4*>(buf + idx) = __ldg(reinterpret_cast<const uint4*>(qp));
    } else {
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int ii = idx + e;
        const int hh = mt*16 + (ii >> 4);
        const int k = ii & 15;
        const int d = (kt - 32)*16 + k;            // rope dim 0..63
        const int j = d >> 1;
        const size_t qb = (size_t)(r*heads + h0 + hh)*256;
        const float a = FH(q[qb + 192 + 2*j]);
        const float b2 = FH(q[qb + 192 + 2*j + 1]);
        const float c = cs[p*32 + j], sv = sn[p*32 + j];
        const float v = (d & 1) ? (a*sv + b2*c) : (a*c - b2*sv);
        buf[ii] = hy4_flash_sat_h(v);
      }
    }
    __syncwarp();
    unsigned int fr[4];
    hy4_mma_ldmatrix_x4_s(fr, smBuf + 2u*(unsigned)(lrow*16 + lcol));
    __syncwarp();
    if(i < HY4_MQ64_QH_REGS){
      qH[i][0] = fr[0]; qH[i][1] = fr[1]; qH[i][2] = fr[2]; qH[i][3] = fr[3];
    } else {
      qsmem[(i - HY4_MQ64_QH_REGS)*32 + lane] = make_uint4(fr[0], fr[1], fr[2], fr[3]);
    }
  }
}

// Shared body of the M=64 SWA kernel (16 warps, 512 threads; BK=16, double-buffered sK, fp16 Q and P, fp32 S/softmax/
// O/sink). All smem is addressed as constant byte offsets from the dynamic-smem base so no derived pointer needs a
// persistent register across the tile loop.
__device__ __forceinline__ void hy4_mq64_body(
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, int rows, int heads, int window, int ring_stride){
  extern __shared__ __align__(256) unsigned char hy4_mq64_smem[];
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_MQ64_HEAD_BLK;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    for(int i=tid; i<HY4_MQ64_HEAD_BLK*512; i+=512) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    return;
  }

  const int mt = warp >> 2;          // 0..3 head quarter
  const int kg = warp & 3;           // 0..3 S k-steps [9*kg, 9*kg+9) and V columns [128*kg, 128*kg+128)
  unsigned int qH[HY4_MQ64_QH_REGS][4];
  {
    __half* buf = reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_PART) + warp*256;   // 512 B Q staging per warp
    uint4* qsmem = reinterpret_cast<uint4*>(hy4_mq64_smem + HY4_MQ64_OFF_Q) + warp*(HY4_MQ64_QOFF_STEPS*32);
    hy4_mq64_qload1(qH, qsmem, q, qlin, cs, sn, buf, r, heads, h0, p, mt, kg, lane);
  }

  float accO[16][4];
  #pragma unroll
  for(int tt=0; tt<16; ++tt){ accO[tt][0]=0.0f; accO[tt][1]=0.0f; accO[tt][2]=0.0f; accO[tt][3]=0.0f; }
  if(tid < HY4_MQ64_HEAD_BLK){
    reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_M)[tid] = -1e30f;
    reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_L)[tid] = 0.0f;
  }
  __syncthreads();

  const int lo = (p - window + 1) > 0 ? (p - window + 1) : 0;
  const int nkeys = p - lo + 1;
  const int ntiles = (nkeys + HY4_MQ64_TILE - 1) / HY4_MQ64_TILE;
  const int lo_mod = lo % ring_stride;
  unsigned int pk01v, pk2v;
  {
    const int ci0 = tid, ci1 = tid + 512;
    pk01v = (unsigned int)(((ci0/72) << 8) | (ci0 % 72)) | ((unsigned int)(((ci1/72) << 8) | (ci1 % 72)) << 16);
    const int ci2 = tid + 1024;
    pk2v = (tid < 128) ? (unsigned int)(((ci2/72) << 8) | (ci2 % 72)) : 0u;
  }
  const uint32_t pk01 = pk01v;
  const uint32_t pk2 = pk2v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if(ntiles > 0)
    hy4_mq64_issue_tile_dispatch(bf, s, ring_stride, lo_mod, 0, nkeys, tid, pk01, pk2,
      reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_K));
#endif
  for(int t=0; t<ntiles; ++t){
    const int cur = t & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Prefetch tile t+1 into the other buffer; wait_group 1 leaves it in flight while tile t is consumed.
    if(t + 1 < ntiles)
      hy4_mq64_issue_tile_dispatch(bf, s, ring_stride, lo_mod, t + 1, nkeys, tid, pk01, pk2,
        reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_K) + (cur ^ 1)*(HY4_MQ64_TILE*HY4_FLASH_LD));
    if(t + 1 < ntiles) hy4_flash_cp_async_wait1(); else hy4_flash_cp_async_wait0();
#else
    hy4_mq64_stage_tile_sync(bf, s, ring_stride, lo_mod, t, nkeys, hy4_mq64_chunk_niter(tid), pk01, pk2,
      reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_K) + cur*(HY4_MQ64_TILE*HY4_FLASH_LD));
#endif
    __syncthreads();
    // Recompute the tile base from the shared symbol at each use so no 64-bit sK pointer is live across the softmax.
    hy4_mq64_scores2(reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_PART),
      reinterpret_cast<const __half*>(hy4_mq64_smem + HY4_MQ64_OFF_K) + cur*(HY4_MQ64_TILE*HY4_FLASH_LD), qH,
      reinterpret_cast<const uint4*>(hy4_mq64_smem + HY4_MQ64_OFF_Q) + warp*(HY4_MQ64_QOFF_STEPS*32), mt, kg, lane);
    hy4_bar_sync(mt + 1, 128);   // quarter-scoped (mt == warp>>2 == tid>>7 == hh>>4): its 4 kg warps finish sPart before softmax reads it
    if(t*HY4_MQ64_TILE + HY4_MQ64_TILE <= nkeys)
      hy4_mq64_softmax512<true>(
        reinterpret_cast<const float*>(hy4_mq64_smem + HY4_MQ64_OFF_PART),
        reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_P),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_M),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_L),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_SC), tid, t, nkeys);
    else
      hy4_mq64_softmax512<false>(
        reinterpret_cast<const float*>(hy4_mq64_smem + HY4_MQ64_OFF_PART),
        reinterpret_cast<__half*>(hy4_mq64_smem + HY4_MQ64_OFF_P),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_M),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_L),
        reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_SC), tid, t, nkeys);
    hy4_bar_sync(mt + 1, 128);   // quarter-scoped: sP[mt] / sSc[mt*16..] visible to this quarter's O-update warps
    hy4_mq64_o_update16(accO,
      reinterpret_cast<const __half*>(hy4_mq64_smem + HY4_MQ64_OFF_K) + cur*(HY4_MQ64_TILE*HY4_FLASH_LD),
      reinterpret_cast<const __half*>(hy4_mq64_smem + HY4_MQ64_OFF_P),
      reinterpret_cast<const float*>(hy4_mq64_smem + HY4_MQ64_OFF_SC), mt, kg, lane);
    __syncthreads();
  }

  if(tid < HY4_MQ64_HEAD_BLK){
    const float sink = sinks[h0 + tid];
    const float mm = reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_M)[tid];
    const float ll = reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_L)[tid];
    const float gm = fmaxf(sink, mm);
    const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
    const float gnorm = expf(sink - gm) + ll*wsc;
    reinterpret_cast<float*>(hy4_mq64_smem + HY4_MQ64_OFF_SC)[tid] = wsc / fmaxf(gnorm, 1e-30f);
  }
  __syncthreads();
  {
    const int rr0 = lane >> 2, rr1 = rr0 + 8;
    const int cc0 = (lane & 3)*2;
    const int hrow = mt*16;
    const float* sSc = reinterpret_cast<const float*>(hy4_mq64_smem + HY4_MQ64_OFF_SC);
    const float f0 = sSc[hrow + rr0], f1 = sSc[hrow + rr1];
    #pragma unroll
    for(int tt=0; tt<16; ++tt){
      const int col = 128*kg + 8*tt + cc0;
      __half* out0 = ov + (size_t)(r*heads + h0 + hrow + rr0)*512 + col;
      __half* out1 = ov + (size_t)(r*heads + h0 + hrow + rr1)*512 + col;
      *reinterpret_cast<__half2*>(out0) = __halves2half2(HI(accO[tt][0]*f0), HI(accO[tt][1]*f0));
      *reinterpret_cast<__half2*>(out1) = __halves2half2(HI(accO[tt][2]*f1), HI(accO[tt][3]*f1));
    }
  }
}

__global__ void __launch_bounds__(512, 1) hy4_mla_swa_flash_mq64_kernel(
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const __half* __restrict__ bf, __half* __restrict__ ov, int rows, int heads, int window, int ring_stride){
  hy4_mq64_body(q, qlin, sinks, cs, sn, slots, pos, bf, ov, rows, heads, window, ring_stride);
}

// Once-per-device dynamic smem opt-in (exact HY4_MQ64_SMEM = 99,072 B) for the M=64 SWA kernel.
static cudaError_t hy4_mq64_set_smem_attr(){
  static std::atomic<bool> done{false};
  if(done.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_swa_flash_mq64_kernel),
    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_MQ64_SMEM);
  if(e != cudaSuccess) return e;
  done.store(true, std::memory_order_release);
  return cudaSuccess;
}

// Same contract as gb_hy4_mla_swa_flash (same guards, same ring rules). Dispatches the double-buffered M=64, BK=16,
// 512-thread MMA kernel first for prefill chunks (rows >= 16, heads % 64 == 0) on sm_80+, then the M=32, BK=32 kernel
// (rows >= 16, heads % 32 == 0, the fallback for heads == 32); otherwise the wave-5 static-smem WMMA kernel runs
// unchanged. All MMA kernels read the fp16 prefill ql (hy4_mla_q16); the WMMA fallback handles either layout through
// its q16 flag.
extern "C" cudaError_t gb_hy4_mla_swa_flash_wmma(const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* slots, const void* pos, const void* bf, void* ov, int rows, int heads, int window, int ring_stride, void* stream){
  if(rows <= 0 || heads <= 0 || heads % HY4_FLASH_HEADS != 0) return cudaErrorInvalidValue;
  if(window <= 0 || window > HY4_FLASH_MAX_WINDOW || ring_stride < window) return cudaErrorInvalidValue;
  if(bf == nullptr || (reinterpret_cast<uintptr_t>(bf) & 15u) != 0) return cudaErrorInvalidValue;
  if(rows >= 16 && (heads % HY4_MQ64_HEAD_BLK) == 0 && hy4_device_sm80_plus()){
    cudaError_t e = hy4_mq64_set_smem_attr();
    if(e != cudaSuccess) return e;
    dim3 grid(rows, heads / HY4_MQ64_HEAD_BLK);
    hy4_mla_swa_flash_mq64_kernel<<<grid, 512, HY4_MQ64_SMEM, (cudaStream_t)stream>>>(
      (const __half*)q,(const __half*)ql,(const float*)sinks,(const float*)cs,(const float*)sn,
      (const int*)slots,(const int*)pos,(const __half*)bf,(__half*)ov,rows,heads,window,ring_stride);
    return cudaGetLastError();
  }
  if(rows >= 16 && (heads % HY4_MQ_HEAD_BLK) == 0 && hy4_device_sm80_plus()){
    cudaError_t e = hy4_mq_set_smem_attr();
    if(e != cudaSuccess) return e;
    dim3 grid(rows, heads / HY4_MQ_HEAD_BLK);
    hy4_mla_swa_flash_mq_kernel<<<grid, 512, HY4_MQ_SMEM, (cudaStream_t)stream>>>(
      (const __half*)q,(const __half*)ql,(const float*)sinks,(const float*)cs,(const float*)sn,
      (const int*)slots,(const int*)pos,(const __half*)bf,(__half*)ov,rows,heads,window,ring_stride);
    return cudaGetLastError();
  }
  dim3 grid(rows, heads / HY4_FLASH_HEADS);
  hy4_mla_swa_flash_wmma_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,
    (const int*)slots,(const int*)pos,(const __half*)bf,(__half*)ov,nullptr,rows,heads,window,ring_stride,1,
    hy4_mla_q16(rows, heads) ? 1 : 0);
  return cudaGetLastError();
}

// ============================================================== SPARSE FLASH (wave 4)
// Shared-latent flash MLA for the sparse (q4) layers, one block per (row, 16-head group, key split). The 16 heads of a block
// share each gathered key, so a selected 400-byte q4 key is read and dequantised once per block, not once per head
// (hy4_mla_attn_kernel reads it once per head). Staging dequantises nib * fp16 scale (exact in f32) and rounds the product to
// fp16 with saturation; the 64 rope keys are copied as they are. S and O then run exactly as in hy4_mla_swa_flash_kernel.
// nsplit == 1 writes the normalised fp16 ov. nsplit > 1 writes unnormalised f32 partials [row][head][split][514] (512 O, m, l)
// for hy4_mla_sparse_merge_kernel. Dynamic smem: HY4_FLASH_SMEM (94400 B, opted in with cudaFuncSetAttribute).
__global__ void __launch_bounds__(256) hy4_mla_sparse_flash_kernel(
  const __half* __restrict__ q, const void* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const uint8_t* __restrict__ q4, const int* __restrict__ sel, const int* __restrict__ meta,
  __half* __restrict__ ov, float* __restrict__ partial, int rows, int heads, int cap, int sel_stride, int nsplit, int q16){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_FLASH_HEADS;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    // Neutral contribution: no keys (m = -1e30, l = 0) and a zero output.
    if(nsplit == 1){
      for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    } else {
      for(int i=tid; i<HY4_FLASH_HEADS*514; i+=256){
        const int hh = i / 514, c = i % 514;
        float* base = partial + ((size_t)(r*heads + h0 + hh)*nsplit + split)*514;
        base[c] = (c == 512) ? -1e30f : 0.0f;
      }
    }
    return;
  }
  extern __shared__ __align__(256) unsigned char hy4_sparse_smem[];
  __half* sQh = reinterpret_cast<__half*>(hy4_sparse_smem);            // [16][576] query, hi
  __half* sQl = sQh + HY4_FLASH_HEADS*HY4_FLASH_LD;                    // [16][576] query, lo
  __half* sK  = sQl + HY4_FLASH_HEADS*HY4_FLASH_LD;                    // [16][576] staged key tile
  float*  sO  = reinterpret_cast<float*>(sK + HY4_FLASH_HEADS*HY4_FLASH_LD); // [16][512] unnormalised O
  float*  sPart = sO + HY4_FLASH_HEADS*512;                            // [4][16][16] S partials (4 warps)
  float*  sS  = sPart + 4*HY4_FLASH_HEADS*HY4_FLASH_TILE;              // [16][16] scores, then P (fp32)
  __half* sPh = reinterpret_cast<__half*>(sS + HY4_FLASH_HEADS*HY4_FLASH_TILE);  // [16][16] P, hi
  __half* sPl = sPh + HY4_FLASH_HEADS*HY4_FLASH_TILE;                  // [16][16] P, lo
  float*  sM  = reinterpret_cast<float*>(sPl + HY4_FLASH_HEADS*HY4_FLASH_TILE);  // [16] running max
  float*  sL  = sM + HY4_FLASH_HEADS;                                  // [16] running sum
  float*  sSc = sL + HY4_FLASH_HEADS;                                  // [16] per-tile rescale

  // Query of the 16 heads, as in the SWA kernel: ql (fp32) and the rotated rope query, each split into fp16 hi + lo.
  for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256){
    const int hh = i >> 9;
    const int c = i & 511;
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + c], &sQl[hh*HY4_FLASH_LD + c], hy4_qlin_load(qlin, q16, (size_t)(r*heads + h0 + hh)*512 + c));
  }
  for(int i=tid; i<HY4_FLASH_HEADS*32; i+=256){
    const int hh = i >> 5;
    const int j = i & 31;
    const size_t qb = (size_t)(r*heads + h0 + hh)*256;
    float a = FH(q[qb + 192 + 2*j]);
    float b = FH(q[qb + 192 + 2*j + 1]);
    hy_rope(a, b, cs[p*32 + j], sn[p*32 + j]);
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + 512 + 2*j],     &sQl[hh*HY4_FLASH_LD + 512 + 2*j],     a);
    hy4_flash_split(&sQh[hh*HY4_FLASH_LD + 512 + 2*j + 1], &sQl[hh*HY4_FLASH_LD + 512 + 2*j + 1], b);
  }
  for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) sO[i] = 0.0f;
  if(tid < HY4_FLASH_HEADS){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  // Keys of this row: the selected list when meta flags it, else the dense prefix 0..p. This split walks tiles [t_begin, t_end).
  const bool use_sel = (sel != nullptr && meta != nullptr && meta[2*r] != 0);
  const int nkeys = use_sel ? meta[2*r + 1] : (p + 1);
  const int ntiles = (nkeys + HY4_FLASH_TILE - 1) / HY4_FLASH_TILE;
  const int tiles_per = (ntiles + nsplit - 1) / nsplit;
  const int t_begin = split * tiles_per;
  int t_end = t_begin + tiles_per;
  if(t_end > ntiles) t_end = ntiles;

  for(int t=t_begin; t<t_end; ++t){
    // (a) Stage 16 keys: latent nibbles dequantised to fp16 (saturating), rope copied. Keys past nkeys are zero.
    for(int i=tid; i<HY4_FLASH_TILE*64; i+=256){
      const int j = i >> 6, ch = i & 63;                  // key in tile, 8-dim chunk
      const int idx = t*HY4_FLASH_TILE + j;
      __half* dst = sK + j*HY4_FLASH_LD + ch*8;
      if(idx < nkeys){
        const int keypos = use_sel ? sel[(size_t)r*sel_stride + idx] : idx;
        const uint8_t* row = q4 + ((size_t)s*cap + keypos)*400u;
        const uint32_t nw = *reinterpret_cast<const uint32_t*>(row + ch*4);     // dims ch*8 .. ch*8+7, nibble e at bit 4e
        const float sc = __half2float(*reinterpret_cast<const __half*>(row + 256 + (ch>>3)*2));  // scale of dims c/64
        #pragma unroll
        for(int e=0; e<8; e++){
          int nib = (int)((nw >> (4*e)) & 15u);
          if(nib >= 8) nib -= 16;
          dst[e] = hy4_flash_sat_h((float)nib * sc);
        }
      } else {
        #pragma unroll
        for(int e=0; e<8; e++) dst[e] = __float2half_rn(0.0f);
      }
    }
    for(int i=tid; i<HY4_FLASH_TILE*8; i+=256){
      const int j = i >> 3, m = i & 7;                    // rope: 8 chunks of 8 fp16 per key
      const int idx = t*HY4_FLASH_TILE + j;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if(idx < nkeys){
        const int keypos = use_sel ? sel[(size_t)r*sel_stride + idx] : idx;
        const uint8_t* row = q4 + ((size_t)s*cap + keypos)*400u;
        v = *reinterpret_cast<const uint4*>(row + 272 + m*16);
      }
      *reinterpret_cast<uint4*>(sK + j*HY4_FLASH_LD + 512 + m*8) = v;
    }
    __syncthreads();

    // (b) S partials on tensor cores: warp w (w < 4) covers k-steps [9w, 9w+9) of the 36 that span the 576 dot product.
    if(warp < 4){
      wmma::fragment<wmma::accumulator,16,16,16,float> accS;
      wmma::fill_fragment(accS, 0.0f);
      for(int kt=warp*9; kt<warp*9+9; ++kt){
        const int kk = kt * 16;
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bK;
        wmma::load_matrix_sync(aH, sQh + kk, HY4_FLASH_LD);
        wmma::load_matrix_sync(aL, sQl + kk, HY4_FLASH_LD);
        wmma::load_matrix_sync(bK, sK + kk, HY4_FLASH_LD);
        wmma::mma_sync(accS, aH, bK, accS);
        wmma::mma_sync(accS, aL, bK, accS);
      }
      wmma::store_matrix_sync(sPart + warp*HY4_FLASH_HEADS*HY4_FLASH_TILE, accS, HY4_FLASH_TILE, wmma::mem_row_major);
    }
    __syncthreads();

    // (c) Scores: sum the four partials, scale by 1/sqrt(256), mask keys past nkeys.
    {
      const int hh = tid >> 4;
      const int j = tid & 15;
      const int idx = hh*HY4_FLASH_TILE + j;
      const float v = ((sPart[idx] + sPart[256+idx]) + sPart[512+idx]) + sPart[768+idx];
      sS[idx] = (t*HY4_FLASH_TILE + j < nkeys) ? v * 0.0625f : -1e30f;
    }
    __syncthreads();

    // (d) Online softmax, one thread per head.
    if(tid < HY4_FLASH_HEADS){
      const int hh = tid;
      float tmax = -1e30f;
      for(int j=0; j<HY4_FLASH_TILE; ++j) tmax = fmaxf(tmax, sS[hh*HY4_FLASH_TILE + j]);
      const float mold = sM[hh];
      const float mnew = fmaxf(mold, tmax);
      const float scale = expf(mold - mnew);
      float lsum = 0.0f;
      for(int j=0; j<HY4_FLASH_TILE; ++j){
        const float pv = (t*HY4_FLASH_TILE + j < nkeys) ? expf(sS[hh*HY4_FLASH_TILE + j] - mnew) : 0.0f;
        sS[hh*HY4_FLASH_TILE + j] = pv;
        lsum += pv;
      }
      sM[hh] = mnew;
      sL[hh] = sL[hh]*scale + lsum;
      sSc[hh] = scale;
    }
    __syncthreads();

    // (e) O = O * scale + P V on tensor cores. P is split hi + lo; V is the tile's 512 latent columns.
    for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) sO[i] *= sSc[i >> 9];
    if(tid < HY4_FLASH_HEADS*HY4_FLASH_TILE) hy4_flash_split(&sPh[tid], &sPl[tid], sS[tid]);
    __syncthreads();
    {
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
      wmma::load_matrix_sync(aH, sPh, HY4_FLASH_TILE);
      wmma::load_matrix_sync(aL, sPl, HY4_FLASH_TILE);
      for(int f=0; f<4; ++f){
        const int c0 = (warp*4 + f) * 16;   // 32 column fragments over the 512 latent columns, 4 per warp
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bV;
        wmma::load_matrix_sync(bV, sK + c0, HY4_FLASH_LD);
        wmma::fragment<wmma::accumulator,16,16,16,float> accO;
        wmma::load_matrix_sync(accO, sO + c0, 512, wmma::mem_row_major);
        wmma::mma_sync(accO, aH, bV, accO);
        wmma::mma_sync(accO, aL, bV, accO);
        wmma::store_matrix_sync(sO + c0, accO, 512, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  if(nsplit == 1){
    // Finalise as the SWA kernel does: the sink joins the denominator; ov = O * ws / max(gnorm, 1e-30).
    if(tid < HY4_FLASH_HEADS){
      const float sink = sinks[h0 + tid];
      const float mm = sM[tid];
      const float ll = sL[tid];
      const float gm = fmaxf(sink, mm);
      const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
      const float gnorm = expf(sink - gm) + ll*wsc;
      sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
    }
    __syncthreads();
    for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256) ov[(size_t)(r*heads+h0)*512 + i] = HI(sO[i] * sSc[i >> 9]);
  } else {
    for(int i=tid; i<HY4_FLASH_HEADS*512; i+=256){
      const int hh = i >> 9, c = i & 511;
      partial[((size_t)(r*heads + h0 + hh)*nsplit + split)*514 + c] = sO[i];
    }
    if(tid < HY4_FLASH_HEADS){
      float* base = partial + ((size_t)(r*heads + h0 + tid)*nsplit + split)*514;
      base[512] = sM[tid];
      base[513] = sL[tid];
    }
  }
}

// Combines the nsplit partials of each (row, head) into the normalised fp16 ov, with the sink in the denominator.
// Grid = (rows, heads), Block = 128.
__global__ void __launch_bounds__(128) hy4_mla_sparse_merge_kernel(
  const float* __restrict__ partial, const float* __restrict__ sinks, __half* __restrict__ ov, int heads, int nsplit){
  const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const size_t base = (size_t)(r*heads + h) * nsplit;
  const float sink = sinks[h];
  float mx = sink;
  for(int s=0; s<nsplit; ++s) mx = fmaxf(mx, partial[(base + s)*514 + 512]);
  float gnorm = expf(sink - mx);
  float ws[16];
  for(int s=0; s<nsplit; ++s){
    const float ms = partial[(base + s)*514 + 512];
    const float ls = partial[(base + s)*514 + 513];
    ws[s] = (ls > 0.0f) ? expf(ms - mx) : 0.0f;
    gnorm += ls * ws[s];
  }
  const float denom = fmaxf(gnorm, 1e-30f);
  for(int c=tid; c<512; c+=128){
    float acc = 0.0f;
    for(int s=0; s<nsplit; ++s) acc = fmaf(ws[s], partial[(base + s)*514 + c], acc);
    ov[(size_t)(r*heads + h)*512 + c] = HI(acc / denom);
  }
}

// SWA decode split: the wave-5 WMMA SWA kernel over `nsplit` key-tile splits (grid z), then the same merge kernel as the
// sparse split (sink in the denominator). Requires rows <= 8 when nsplit > 1 (the decode split scratch holds 8 rows),
// partial non-null for nsplit > 1, and the same guards as gb_hy4_mla_swa_flash_wmma. Writes normalized fp16 ov.
extern "C" cudaError_t gb_hy4_mla_swa_flash_wmma_split(const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* slots, const void* pos, const void* bf, void* ov, void* partial, int rows, int heads, int window, int ring_stride,
  int nsplit, void* stream){
  if(rows <= 0 || heads <= 0 || heads % HY4_FLASH_HEADS != 0) return cudaErrorInvalidValue;
  if(window <= 0 || window > HY4_FLASH_MAX_WINDOW || ring_stride < window) return cudaErrorInvalidValue;
  if(bf == nullptr || (reinterpret_cast<uintptr_t>(bf) & 15u) != 0) return cudaErrorInvalidValue;
  if(nsplit < 1 || nsplit > 16 || (nsplit > 1 && partial == nullptr)) return cudaErrorInvalidValue;
  if(nsplit > 1 && rows > 8) return cudaErrorInvalidValue;
  dim3 grid(rows, heads / HY4_FLASH_HEADS, nsplit);
  const int q16 = hy4_mla_q16(rows, heads) ? 1 : 0;
  hy4_mla_swa_flash_wmma_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,
    (const int*)slots,(const int*)pos,(const __half*)bf,(__half*)ov,(float*)partial,rows,heads,window,ring_stride,nsplit,q16);
  cudaError_t e = cudaGetLastError();
  if(e != cudaSuccess) return e;
  if(nsplit > 1){
    hy4_mla_sparse_merge_kernel<<<dim3(rows, heads), 128, 0, (cudaStream_t)stream>>>(
      (const float*)partial,(const float*)sinks,(__half*)ov,heads,nsplit);
  }
  return cudaGetLastError();
}

// Sparse (q4) flash attention over one chunk of query rows. Grid = (rows, heads/16, nsplit). Requires heads % 16 == 0,
// 1 <= nsplit <= 16 (partial required when nsplit > 1), nsplit > 1 only for rows <= 8 (the decode split scratch holds 8
// rows), and the q4/sel/meta arrays of the sparse layer. Output: fp16 ov.
extern "C" cudaError_t gb_hy4_mla_sparse_flash(const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* slots, const void* pos, const void* q4, const void* sel, const void* meta,
  void* ov, void* partial, int rows, int heads, int cap, int sel_stride, int nsplit, void* stream){
  if(rows <= 0 || heads <= 0 || heads % HY4_FLASH_HEADS != 0) return cudaErrorInvalidValue;
  if(q4 == nullptr || sel == nullptr || meta == nullptr || cap <= 0 || sel_stride <= 0) return cudaErrorInvalidValue;
  if(nsplit < 1 || nsplit > 16 || (nsplit > 1 && partial == nullptr)) return cudaErrorInvalidValue;
  if(nsplit > 1 && rows > 8) return cudaErrorInvalidValue;
  static std::atomic<bool> smem_attr_set{false};
  if(!smem_attr_set.load(std::memory_order_acquire)){
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_sparse_flash_kernel),
      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_FLASH_SMEM);
    if(e != cudaSuccess) return e;
    smem_attr_set.store(true, std::memory_order_release);
  }
  hy4_mla_sparse_flash_kernel<<<dim3(rows, heads / HY4_FLASH_HEADS, nsplit), 256, HY4_FLASH_SMEM, (cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,
    (const uint8_t*)q4,(const int*)sel,(const int*)meta,(__half*)ov,(float*)partial,rows,heads,cap,sel_stride,nsplit,
    hy4_mla_q16(rows, heads) ? 1 : 0);
  cudaError_t e = cudaGetLastError();
  if(e != cudaSuccess) return e;
  if(nsplit > 1){
    hy4_mla_sparse_merge_kernel<<<dim3(rows, heads), 128, 0, (cudaStream_t)stream>>>(
      (const float*)partial,(const float*)sinks,(__half*)ov,heads,nsplit);
  }
  return cudaGetLastError();
}

// ============================================================== SPARSE FLASH, WMMA, <= 48 KiB static smem (wave 6)
// Same contract and numerics as hy4_mla_sparse_flash_kernel (wave 4): latent nibbles dequantised to fp16 with saturation
// (nib * fp16 scale, rounded), rope copied as stored, fp16 hi/lo Q and P, fp32 softmax and O with the sink in the denominator,
// and nsplit > 1 partials merged by hy4_mla_sparse_merge_kernel. The schedule follows hy4_mla_swa_flash_wmma_kernel (wave 5):
// * Static smem 36,544 B: the tile, S partials and softmax state (27,840 B, as the SWA kernel) plus the staged selection
//   (HY4_SPARSE_V2_SEL_CAP = SELECTION_STRIDE = 2,176 ints, 8,704 B). Two blocks fit per SM. Wave 4 used 94,400 B of dynamic
//   smem, one block per SM. Q hi/lo and O live in registers; O is rescaled per tile in registers, not through shared memory.
// * S is split over 8 warps (5 or 4 of the 36 k-steps each). The 8 partials are summed in warp order.
// * One thread unpacks one uint4 of nibbles (32 dims, one fp16 scale) per tile. The 256 threads cover 16 keys x 512 latent dims
//   with one 16-byte global load each, instead of four dependent 4-byte loads per thread.
// * The selection of this split's keys is staged once per block, so a tile's key loads depend on no other global load.
//   Selections past HY4_SPARSE_V2_SEL_CAP entries are read from global memory.
#define HY4_SPARSE_V2_SEL_CAP 2176
#define HY4_SPARSE_V2_SMEM_BYTES (16*576*2 + 8*256*4 + 2*16*16*2 + 3*16*4 + HY4_SPARSE_V2_SEL_CAP*4)
static_assert(HY4_SPARSE_V2_SMEM_BYTES <= 49152, "sparse v2 static smem must fit the 48 KiB static limit");
static_assert(HY4_SPARSE_V2_SMEM_BYTES == 36544, "keep the layout comment above in sync");

// 32 nibbles (dims 32u .. 32u+31 of one key: word i holds dims 8i .. 8i+7 of the 32) times one fp16 scale. Each product is
// saturated and rounded to fp16 exactly as hy4_flash_sat_h((float)nib * scale) does, and the 32 halves are written as four 16-byte
// stores at dst (16-byte aligned). A nibble is two's complement: value = (nib ^ 8) - 8, the same as nib - 16 when nib >= 8.
// Wave 23 vectorized half2 dequant (the same exhaustively-proven path as hy4_sv3_unpack32_swz): for every finite fp16 scale
// with |sc| <= 8188 the half2 exponent trick (0x6400 magic, hsub2 1032.0h, hmul2) is 0-ULP bit-exact for all 16 nibble values;
// other scales (|sc| > 8188, inf, NaN) take the scalar saturating path.
__device__ __forceinline__ void hy4_sparse_unpack32(uint4 nb, __half sc_h, __half* dst){
  const unsigned int w[4] = {nb.x, nb.y, nb.z, nb.w};
  const float sc = __half2float(sc_h);
  if(fabsf(sc) <= 8188.0f){
    const unsigned int h1032_bits = 0x64086408u;
    const half2 h1032 = *reinterpret_cast<const half2*>(&h1032_bits);
    const half2 sc2 = __half2half2(sc_h);
    #pragma unroll
    for(int i=0;i<4;i++){
      unsigned int o[4];
      #pragma unroll
      for(int e=0;e<4;e++){
        const unsigned int b = (w[i] >> (8*e)) & 0xffu;
        const unsigned int p = (((b & 0x000fu) | ((b & 0x00f0u) << 12)) ^ 0x00080008u) | 0x64006400u;
        const half2 k = __hsub2(*reinterpret_cast<const half2*>(&p), h1032);
        const half2 r = __hmul2(k, sc2);
        o[e] = *reinterpret_cast<const unsigned int*>(&r);
      }
      *reinterpret_cast<uint4*>(dst + 8*i) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  } else {
    #pragma unroll
    for(int i=0;i<4;i++){
      unsigned int o[4];
      #pragma unroll
      for(int e=0;e<4;e++){
        const int va = (int)((w[i] >> (8*e)) & 15u);          // dim 8i + 2e
        const int vb = (int)((w[i] >> (8*e + 4)) & 15u);      // dim 8i + 2e + 1
        const __half ha = hy4_flash_sat_h((float)((va ^ 8) - 8) * sc);
        const __half hb = hy4_flash_sat_h((float)((vb ^ 8) - 8) * sc);
        o[e] = (unsigned int)__half_as_ushort(ha) | ((unsigned int)__half_as_ushort(hb) << 16);
      }
      *reinterpret_cast<uint4*>(dst + 8*i) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

// Position of key `idx` of the row: the selection, from sIdx when it was staged for this split and from global memory past the
// cap, or the dense index when the row has no selection.
__device__ __forceinline__ int hy4_sparse_keypos(const int* sIdx, const int* sel, bool use_sel, int r, int sel_stride, int key_base, int idx){
  if(!use_sel) return idx;
  const int local = idx - key_base;
  return (local < HY4_SPARSE_V2_SEL_CAP) ? sIdx[local] : sel[(size_t)r*sel_stride + idx];
}

__global__ void __launch_bounds__(256, 2) hy4_mla_sparse_flash_v2_kernel(
  const __half* __restrict__ q, const void* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const uint8_t* __restrict__ q4, const int* __restrict__ sel, const int* __restrict__ meta,
  __half* __restrict__ ov, float* __restrict__ partial, int rows, int heads, int cap, int sel_stride, int nsplit, int q16){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_FLASH_HEADS;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  const int active_heads = min(HY4_FLASH_HEADS, heads - h0);
  if(p < 0){
    // Neutral contribution: no keys (m = -1e30, l = 0) and a zero output.
    if(nsplit == 1){
      for(int i=tid; i<active_heads*512; i+=256) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    } else {
      for(int i=tid; i<active_heads*514; i+=256){
        const int hh = i / 514, c = i % 514;
        float* base = partial + ((size_t)(r*heads + h0 + hh)*nsplit + split)*514;
        base[c] = (c == 512) ? -1e30f : 0.0f;
      }
    }
    return;
  }
  __shared__ __align__(256) __half sK[HY4_FLASH_HEADS*HY4_FLASH_LD];                  // 18432 B: staged key tile [16][576]
  __shared__ __align__(256) float sPart[8*HY4_FLASH_HEADS*HY4_FLASH_TILE];            // 8192 B: S partials of the 8 warps; per-warp scratch
  __shared__ __align__(256) __half sPh[HY4_FLASH_HEADS*HY4_FLASH_TILE];               // 512 B: P hi [16][16]
  __shared__ __align__(256) __half sPl[HY4_FLASH_HEADS*HY4_FLASH_TILE];               // 512 B: P lo [16][16]
  __shared__ float sM[HY4_FLASH_HEADS], sL[HY4_FLASH_HEADS], sSc[HY4_FLASH_HEADS];    // 192 B: running max, sum, rescale
  __shared__ int sIdx[HY4_SPARSE_V2_SEL_CAP];                                         // 8704 B: selection of this split

  // Keys of this row: the selected list when meta flags it, else the dense prefix 0..p. This split walks tiles [t_begin, t_end).
  const bool use_sel = (sel != nullptr && meta != nullptr && meta[2*r] != 0);
  const int nkeys = use_sel ? meta[2*r + 1] : (p + 1);
  const int ntiles = (nkeys + HY4_FLASH_TILE - 1) / HY4_FLASH_TILE;
  const int tiles_per = (ntiles + nsplit - 1) / nsplit;
  const int t_begin = split * tiles_per;
  int t_end = t_begin + tiles_per;
  if(t_end > ntiles) t_end = ntiles;
  const int key_base = t_begin * HY4_FLASH_TILE;
  int key_end = t_end * HY4_FLASH_TILE;
  if(key_end > nkeys) key_end = nkeys;
  const int stage_n = (key_end > key_base) ? min(key_end - key_base, HY4_SPARSE_V2_SEL_CAP) : 0;
  if(use_sel){
    for(int i=tid; i<stage_n; i+=256) sIdx[i] = sel[(size_t)r*sel_stride + key_base + i];
  }

  // Query of this warp's k-steps of [ql | rope] for the 16 heads, split into fp16 hi and lo, held in registers (as in the SWA kernel).
  const int kb = hy4_swa_kb(warp), kn = hy4_swa_kn(warp);
  float* scr = sPart + warp*256;                  // this warp's 16x16 fp32 scratch (aliases its S partial)
  __half* bufH = reinterpret_cast<__half*>(scr);  // Q staging, hi (512 B) and lo (512 B)
  __half* bufL = bufH + 256;
  wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> qH[5], qL[5];
  #pragma unroll
  for(int i=0; i<5; ++i){
    if(i < kn){
      const int kt = kb + i;
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int hh = idx >> 4, k = idx & 15;
        float v = 0.0f;
        if(h0 + hh < heads){
          if(kt < 32){
            v = hy4_qlin_load(qlin, q16, (size_t)(r*heads + h0 + hh)*512 + kt*16 + k);
          } else {
            const int d = (kt - 32)*16 + k;            // rope dim 0..63
            const int j = d >> 1;
            const size_t qb = (size_t)(r*heads + h0 + hh)*256;
            const float a = FH(q[qb + 192 + 2*j]);
            const float b = FH(q[qb + 192 + 2*j + 1]);
            const float c = cs[p*32 + j], sv = sn[p*32 + j];
            v = (d & 1) ? (a*sv + b*c) : (a*c - b*sv);
          }
        }
        const float cl = fminf(fmaxf(v, -65504.0f), 65504.0f);
        const __half hi = __float2half_rn(cl);
        bufH[idx] = hi;
        bufL[idx] = __float2half_rn(cl - __half2float(hi));
      }
      __syncwarp();
      wmma::load_matrix_sync(qH[i], bufH, 16);
      wmma::load_matrix_sync(qL[i], bufL, 16);
      __syncwarp();
    }
  }

  wmma::fragment<wmma::accumulator,16,16,16,float> accO[4];
  #pragma unroll
  for(int f=0; f<4; ++f) wmma::fill_fragment(accO[f], 0.0f);
  if(tid < HY4_FLASH_HEADS){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  const int hh = tid >> 4;      // head of this thread in the softmax step
  const int j = tid & 15;       // key of this thread in the softmax step
  for(int t=t_begin; t<t_end; ++t){
    // (a) Stage 16 keys: latent nibbles dequantised to fp16 (one uint4 per thread), rope copied. Keys past nkeys are zero.
    {
      const int jj = tid >> 4, u = tid & 15;                       // key in tile, 32-dim chunk of the latent
      const int idx = t*HY4_FLASH_TILE + jj;
      __half* dst = sK + jj*HY4_FLASH_LD + 32*u;
      if(idx < nkeys){
        const int kp = hy4_sparse_keypos(sIdx, sel, use_sel, r, sel_stride, key_base, idx);
        const uint8_t* row = q4 + ((size_t)s*cap + kp)*400u;
        const uint4 nb = *reinterpret_cast<const uint4*>(row + 16*u);                   // dims 32u .. 32u+31
        const __half sc = *reinterpret_cast<const __half*>(row + 256 + 2*(u >> 1));    // scale of dims 64*(u>>1) ..
        hy4_sparse_unpack32(nb, sc, dst);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for(int i=0; i<4; i++) *reinterpret_cast<uint4*>(dst + 8*i) = z;
      }
    }
    if(tid < 128){
      const int jr = tid >> 3, m = tid & 7;                         // rope: 8 chunks of 8 fp16 per key
      const int idx = t*HY4_FLASH_TILE + jr;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if(idx < nkeys){
        const int kp = hy4_sparse_keypos(sIdx, sel, use_sel, r, sel_stride, key_base, idx);
        v = *reinterpret_cast<const uint4*>(q4 + ((size_t)s*cap + kp)*400u + 272 + 16*m);
      }
      *reinterpret_cast<uint4*>(sK + jr*HY4_FLASH_LD + 512 + 8*m) = v;
    }
    __syncthreads();

    // (b) S partial of this warp's k-steps: a hi and a lo product per k-step, stored to the warp's slot of sPart.
    {
      wmma::fragment<wmma::accumulator,16,16,16,float> accS;
      wmma::fill_fragment(accS, 0.0f);
      #pragma unroll
      for(int i=0; i<5; ++i){
        if(i < kn){
          wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bK;
          wmma::load_matrix_sync(bK, sK + (kb + i)*16, HY4_FLASH_LD);
          wmma::mma_sync(accS, qH[i], bK, accS);
          wmma::mma_sync(accS, qL[i], bK, accS);
        }
      }
      wmma::store_matrix_sync(sPart + warp*256, accS, 16, wmma::mem_row_major);
    }
    __syncthreads();

    // (c+d) Fused: sum the 8 partials in warp order, scale, mask, and run the online softmax for head hh, key j (16 lanes per head).
    {
      const int idx = hh*16 + j;
      float v = sPart[idx];
      #pragma unroll
      for(int w=1; w<8; ++w) v += sPart[w*256 + idx];
      const bool valid = (t*HY4_FLASH_TILE + j) < nkeys;
      const float sc = valid ? v * 0.0625f : -1e30f;
      float tmax = sc;
      #pragma unroll
      for(int off=8; off>0; off>>=1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
      const float mold = sM[hh];
      const float mnew = fmaxf(mold, tmax);
      const float pv = valid ? expf(sc - mnew) : 0.0f;
      float lsum = pv;
      #pragma unroll
      for(int off=8; off>0; off>>=1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
      const float scale = expf(mold - mnew);
      const __half phi = __float2half_rn(pv);
      sPh[idx] = phi;
      sPl[idx] = __float2half_rn(pv - __half2float(phi));
      // sM[hh] belongs to one warp. Every lane read it above, and the warp barrier orders the write by lane 0 after those reads.
      __syncwarp();
      if(j == 0){
        sM[hh] = mnew;
        sL[hh] = sL[hh]*scale + lsum;
        sSc[hh] = scale;
      }
      __syncwarp();
    }
    __syncthreads();

    // (e) O = O * scale + P V on tensor cores. Rescaled in registers through this warp's scratch when any scale is not 1.
    bool need = false;
    #pragma unroll
    for(int x=0; x<HY4_FLASH_HEADS; ++x) need |= (sSc[x] != 1.0f);
    if(need){
      #pragma unroll
      for(int f=0; f<4; ++f){
        wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for(int e=0; e<8; ++e){
          const int idx = lane*8 + e;
          scr[idx] *= sSc[idx >> 4];
        }
        __syncwarp();
        wmma::load_matrix_sync(accO[f], scr, 16, wmma::mem_row_major);
        __syncwarp();
      }
    }
    {
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> aH, aL;
      wmma::load_matrix_sync(aH, sPh, HY4_FLASH_TILE);
      wmma::load_matrix_sync(aL, sPl, HY4_FLASH_TILE);
      #pragma unroll
      for(int f=0; f<4; ++f){
        const int c0 = (warp*4 + f) * 16;     // 32 column fragments over the 512 latent columns, 4 per warp
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bV;
        wmma::load_matrix_sync(bV, sK + c0, HY4_FLASH_LD);
        wmma::mma_sync(accO[f], aH, bV, accO[f]);
        wmma::mma_sync(accO[f], aL, bV, accO[f]);
      }
    }
    __syncthreads();
  }

  if(nsplit == 1){
    // Finalise as the SWA kernel does: the sink joins the denominator; factor = wsc / max(gnorm, 1e-30), kept per head in sSc.
    if(tid < active_heads){
      const float sink = sinks[h0 + tid];
      const float mm = sM[tid];
      const float ll = sL[tid];
      const float gm = fmaxf(sink, mm);
      const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
      const float gnorm = expf(sink - gm) + ll*wsc;
      sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
    }
    __syncthreads();
    #pragma unroll
    for(int f=0; f<4; ++f){
      const int c0 = (warp*4 + f) * 16;
      wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int row = idx >> 4, col = idx & 15;
        if(h0 + row < heads){
          ov[(size_t)(r*heads + h0 + row)*512 + c0 + col] = HI(scr[idx] * sSc[row]);
        }
      }
      __syncwarp();
    }
  } else {
    // Unnormalised split partials for hy4_mla_sparse_merge_kernel: O [512] per head, then m and l.
    #pragma unroll
    for(int f=0; f<4; ++f){
      const int c0 = (warp*4 + f) * 16;
      wmma::store_matrix_sync(scr, accO[f], 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for(int e=0; e<8; ++e){
        const int idx = lane*8 + e;
        const int row = idx >> 4, col = idx & 15;
        if(h0 + row < heads){
          partial[((size_t)(r*heads + h0 + row)*nsplit + split)*514 + c0 + col] = scr[idx];
        }
      }
      __syncwarp();
    }
    if(tid < active_heads){
      float* base = partial + ((size_t)(r*heads + h0 + tid)*nsplit + split)*514;
      base[512] = sM[tid];
      base[513] = sL[tid];
    }
  }
}

// ============================================================== SPARSE FLASH, MMA m16n8k16, M=32 heads, BK=32 keys (wave 8)
// Same schedule as hy4_mla_swa_flash_mq_kernel (16 warps, 512 threads: mt = warp>>3, kh = (warp>>2)&1, kg = warp&3,
// vg = warp&7; single fp16 Q and P, fp32 S/softmax/O/sink, shared hy4_mq_qload1 / hy4_mq_scores2 / hy4_mq_softmax512 /
// hy4_mq_o_update8 helpers), over all 32 sparse heads and one staged key tile: grid (rows, heads/32, 1), so each gathered
// key is read and dequantised once per 32 heads. Same numerics as hy4_mla_sparse_flash_v2_kernel; nsplit == 1 only (the
// launcher falls back to wave 6 otherwise).
// Dynamic smem 91,008 B (cudaFuncSetAttribute, set once):
//   sK [32][576] fp16 36,864 | sPart [2][4][16][33] fp32 16,896 | sP [2][16][40] fp16 2,560 |
//   sIdx [2,176] int 8,704 | sM, sL, sSc [32] fp32 384 | sRaw [2][32][400] uint8 25,600 (double-buffered raw q4 staging).
#define HY4_SV3_RAW_ONE (HY4_MQ_TILE*400)
#define HY4_SPARSE_V3_SMEM (HY4_MQ_TILE*HY4_FLASH_LD*2 + 2*4*HY4_SPART_BLK*4 + 2*16*HY4_SP_STRIDE*2 + HY4_SPARSE_V2_SEL_CAP*4 + 3*HY4_MQ_HEAD_BLK*4 + 2*HY4_SV3_RAW_ONE)
static_assert(HY4_SPARSE_V3_SMEM == 91008, "keep the sparse v3 smem layout comment in sync");
static_assert(HY4_SPARSE_V3_SMEM <= 98000, "sparse v3 dynamic smem must stay under the 96 KiB opt-in used for 1 CTA/SM");

// Raw-q4 staging for sparse v3: one 400-byte key row is 25 uint4 (256 B nibbles + 16 B fp16 scales + 128 B rope). A 32-key
// tile is 800 uint4; cp.async.cg fetches it into the double-buffered sRaw area while the previous tile's S/softmax/O run, so
// the random HBM gather overlaps the tensor-core work instead of stalling it. Keys past nkeys are zero-filled (src_size 0),
// which unpacks to an all-zero key exactly like the direct path's zero branch. The per-thread (jj, ch) of the 800 uint4
// (i = tid + n * 512, at most 2 iterations) is computed once before the tile loop, so the hot loop has no /25 or %25.
constexpr int HY4_SV3_RAW_ITERS = (HY4_MQ_TILE*25 + 511) / 512;  // 2
__device__ __forceinline__ int hy4_sv3_raw_niter(int tid) {
  return (HY4_MQ_TILE*25 - 1 - tid) / 512 + 1;
}
__device__ inline void hy4_sv3_issue_raw(const uint8_t* __restrict__ q4, const int* sIdx, const int* __restrict__ sel,
  bool use_sel, int r, int sel_stride, int s, int cap, int t, int nkeys, int niter,
  const uint16_t (&pk)[HY4_SV3_RAW_ITERS], unsigned char* sRawbuf){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  #pragma unroll
  for(int n=0; n<HY4_SV3_RAW_ITERS; ++n){
    if(n >= niter) break;
    const int jj = pk[n] >> 8, ch = pk[n] & 255;
    const int idx = t*HY4_MQ_TILE + jj;
    const bool valid = idx < nkeys;
    const void* src = (const void*)q4;
    if(valid){
      const int kp = hy4_sparse_keypos(sIdx, sel, use_sel, r, sel_stride, 0, idx);
      src = (const void*)(q4 + ((size_t)s*(size_t)cap + (size_t)kp)*400u + ch*16);
    }
    hy4_flash_cp_async16(reinterpret_cast<__half*>(sRawbuf + jj*400 + ch*16), src, valid ? 16 : 0);
  }
  hy4_flash_cp_async_commit();
#else
  (void)q4; (void)sIdx; (void)sel; (void)use_sel; (void)r; (void)sel_stride; (void)s; (void)cap; (void)t;
  (void)nkeys; (void)niter; (void)pk; (void)sRawbuf;
#endif
}
// Synchronous raw staging for pre-sm_80 (v3 is only launched on sm_80+; kept so the kernel builds and runs on any arch).
__device__ inline void hy4_sv3_stage_raw_sync(const uint8_t* __restrict__ q4, const int* sIdx, const int* __restrict__ sel,
  bool use_sel, int r, int sel_stride, int s, int cap, int t, int nkeys, int niter,
  const uint16_t (&pk)[HY4_SV3_RAW_ITERS], unsigned char* sRawbuf){
  #pragma unroll
  for(int n=0; n<HY4_SV3_RAW_ITERS; ++n){
    if(n >= niter) break;
    const int jj = pk[n] >> 8, ch = pk[n] & 255;
    const int idx = t*HY4_MQ_TILE + jj;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if(idx < nkeys){
      const int kp = hy4_sparse_keypos(sIdx, sel, use_sel, r, sel_stride, 0, idx);
      v = *reinterpret_cast<const uint4*>(q4 + ((size_t)s*(size_t)cap + (size_t)kp)*400u + ch*16);
    }
    *reinterpret_cast<uint4*>(sRawbuf + jj*400 + ch*16) = v;
  }
}
// Swizzled counterpart of hy4_sparse_unpack32 for the wave-8 sK: the 32 halves (4 chunks) starting at chunk ch0 of key
// `row` are written to hy4_sk_off(row, ch0 + g) for g = 0..3, with the same nibble math and fp16 rounding.
// Vectorized half2 Q4 dequant (wave 23): each byte's two signed nibbles are decoded as a half2 1024-magic exponent
// (0x6400 + (v ^ 8), exact integers in [-8, +7] after subtracting 1032.0h) and scaled with one __hmul2. For every
// finite fp16 scale with |sc| <= 8188, the product is exact in fp32 (4-bit integer x 11-bit significand) and the half2
// multiply rounds identically to hy4_flash_sat_h((float)((v ^ 8) - 8) * sc), with no saturation possible (|8*sc| <= 65504).
// All 16 x 65,536 (nibble, fp16 scale) pairs were checked exhaustively against the scalar path; the rare |sc| > 8188 or
// non-finite scales (plus the 0 * inf case) take the original scalar saturating path, so the result is 0-ULP bit-exact
// for every fp16 scale bit pattern.
__device__ __forceinline__ void hy4_sv3_unpack32_swz(uint4 nb, __half sc_h, __half* sK, int row, int ch0){
  const unsigned int w[4] = {nb.x, nb.y, nb.z, nb.w};
  const float scf = __half2float(sc_h);
  if(fabsf(scf) <= 8188.0f){
    const unsigned int h1032_bits = 0x64086408u;
    const half2 h1032 = *reinterpret_cast<const half2*>(&h1032_bits);
    const half2 sc2 = __half2half2(sc_h);
    #pragma unroll
    for(int i=0;i<4;i++){
      unsigned int o[4];
      #pragma unroll
      for(int e=0;e<4;e++){
        const unsigned int b = (w[i] >> (8*e)) & 0xffu;
        const unsigned int p = (((b & 0x000fu) | ((b & 0x00f0u) << 12)) ^ 0x00080008u) | 0x64006400u;
        const half2 k = __hsub2(*reinterpret_cast<const half2*>(&p), h1032);
        const half2 r = __hmul2(k, sc2);
        o[e] = *reinterpret_cast<const unsigned int*>(&r);
      }
      *reinterpret_cast<uint4*>(sK + hy4_sk_off(row, ch0 + i)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  } else {
    #pragma unroll
    for(int i=0;i<4;i++){
      unsigned int o[4];
      #pragma unroll
      for(int e=0;e<4;e++){
        const int va = (int)((w[i] >> (8*e)) & 15u);
        const int vb = (int)((w[i] >> (8*e + 4)) & 15u);
        const __half ha = hy4_flash_sat_h((float)((va ^ 8) - 8) * scf);
        const __half hb = hy4_flash_sat_h((float)((vb ^ 8) - 8) * scf);
        o[e] = (unsigned int)__half_as_ushort(ha) | ((unsigned int)__half_as_ushort(hb) << 16);
      }
      *reinterpret_cast<uint4*>(sK + hy4_sk_off(row, ch0 + i)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}
// Unpack one staged raw tile from shared memory into `sK` [32][576] fp16 (XOR-swizzled chunks via hy4_sk_off) exactly
// as the direct path did from global memory.
// 32 keys x 16 chunks = 512 latent items (one per thread) and 32 keys x 8 rope chunks = 256 items (threads 0..255).
__device__ inline void hy4_sv3_unpack_raw(int tid, const unsigned char* sRawbuf, __half* sK){
  for(int i=tid; i<HY4_MQ_TILE*16; i+=512){
    const int jj = i >> 4, u = i & 15;          // key in tile, 32-dim chunk of the latent
    const unsigned char* row = sRawbuf + jj*400;
    const uint4 nb = *reinterpret_cast<const uint4*>(row + 16*u);                           // dims 32u .. 32u+31
    const __half sc_h = *reinterpret_cast<const __half*>(row + 256 + 2*(u >> 1));
    hy4_sv3_unpack32_swz(nb, sc_h, sK, jj, 4*u);  // 32 halves = 4 chunks starting at chunk 4u
  }
  for(int i=tid; i<HY4_MQ_TILE*8; i+=512){
    const int jr = i >> 3, m = i & 7;           // rope: 8 chunks of 8 fp16 per key at offset 272
    *reinterpret_cast<uint4*>(sK + hy4_sk_off(jr, 64 + m)) =
      *reinterpret_cast<const uint4*>(sRawbuf + jr*400 + 272 + 16*m);
  }
}

__global__ void __launch_bounds__(512, 1) hy4_mla_sparse_flash_v3_kernel(
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ slots, const int* __restrict__ pos,
  const uint8_t* __restrict__ q4, const int* __restrict__ sel, const int* __restrict__ meta,
  __half* __restrict__ ov, int rows, int heads, int cap, int sel_stride){
  const int r = blockIdx.x;
  const int h0 = blockIdx.y * HY4_MQ_HEAD_BLK;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  const int s = slots[r];
  if(p < 0){
    for(int i=tid; i<HY4_MQ_HEAD_BLK*512; i+=512) ov[(size_t)(r*heads+h0)*512 + i] = HI(0.0f);
    return;
  }
  extern __shared__ __align__(256) unsigned char hy4_sv3_smem[];
  __half* sK = reinterpret_cast<__half*>(hy4_sv3_smem);                        // [32][576]
  float* sPart = reinterpret_cast<float*>(sK + HY4_MQ_TILE*HY4_FLASH_LD);      // [2][4][16][33]
  __half* sP = reinterpret_cast<__half*>(sPart + 2*4*HY4_SPART_BLK);           // [2][16][40]
  int* sIdx = reinterpret_cast<int*>(sP + 2*16*HY4_SP_STRIDE);                 // [HY4_SPARSE_V2_SEL_CAP]
  float* sM = reinterpret_cast<float*>(sIdx + HY4_SPARSE_V2_SEL_CAP);          // [32]
  float* sL = sM + HY4_MQ_HEAD_BLK;
  float* sSc = sL + HY4_MQ_HEAD_BLK;
  unsigned char* sRaw = reinterpret_cast<unsigned char*>(sSc + HY4_MQ_HEAD_BLK); // [2][32][400] raw q4 staging

  // Keys of this row: the selected list when meta flags it, else the dense prefix 0..p. Sign-extended nibbles and rope
  // follow hy4_mla_sparse_flash_v2_kernel exactly.
  const bool use_sel = (sel != nullptr && meta != nullptr && meta[2*r] != 0);
  const int nkeys = use_sel ? meta[2*r + 1] : (p + 1);
  const int ntiles = (nkeys + HY4_MQ_TILE - 1) / HY4_MQ_TILE;
  if(use_sel){
    const int stage_n = min(nkeys, HY4_SPARSE_V2_SEL_CAP);
    for(int i=tid; i<stage_n; i+=512) sIdx[i] = sel[(size_t)r*sel_stride + i];
  }

  const int mt = warp >> 3;          // 0..1 head half
  const int kh = (warp >> 2) & 1;    // 0..1 key half (keys 0..15 vs 16..31)
  const int kg = warp & 3;           // 0..3 S k-steps [9*kg, 9*kg+9)
  const int vg = warp & 7;           // 0..7 V columns [64*vg, 64*vg+64)
  __half* buf = reinterpret_cast<__half*>(sPart) + warp*256;   // 512 B per warp Q staging (16 warps = 8 KiB)
  unsigned int qH[9][4];
  hy4_mq_qload1(qH, q, qlin, cs, sn, buf, r, heads, h0, p, mt, kg, lane);

  float accO[8][4];
  #pragma unroll
  for(int tt=0; tt<8; ++tt){ accO[tt][0]=0.0f; accO[tt][1]=0.0f; accO[tt][2]=0.0f; accO[tt][3]=0.0f; }
  if(tid < HY4_MQ_HEAD_BLK){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Prime tile 0's raw q4 rows into sRaw[0]; each tile prefetches the next into the other buffer while it is consumed.
  // The per-thread (jj, ch) of the tile's 800 uint4 are hoisted out of the tile loop (800 / 512 -> at most 2 iterations),
  // packed one uint16_t ((jj << 8) | ch) each so the pair stays in registers with no stack spill.
  const int raw_niter = hy4_sv3_raw_niter(tid);
  uint16_t raw_pk[HY4_SV3_RAW_ITERS];
  #pragma unroll
  for(int n=0; n<HY4_SV3_RAW_ITERS; ++n){
    const int ri = tid + n*512;
    const int jj = ri / 25, ch = ri % 25;
    raw_pk[n] = (uint16_t)((jj << 8) | ch);
  }
  if(ntiles > 0) hy4_sv3_issue_raw(q4, sIdx, sel, use_sel, r, sel_stride, s, cap, 0, nkeys, raw_niter, raw_pk, sRaw);
#else
  const int raw_niter = hy4_sv3_raw_niter(tid);
  uint16_t raw_pk[HY4_SV3_RAW_ITERS];
  #pragma unroll
  for(int n=0; n<HY4_SV3_RAW_ITERS; ++n){
    const int ri = tid + n*512;
    const int jj = ri / 25, ch = ri % 25;
    raw_pk[n] = (uint16_t)((jj << 8) | ch);
  }
#endif
  for(int t=0; t<ntiles; ++t){
    // (a) Wait for this tile's raw rows, immediately prefetch tile t+1 into the other sRaw buffer (overlaps the random HBM
    //     gather with this tile's unpack + S + softmax + O), then unpack this tile from fast shared memory into sK.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    hy4_flash_cp_async_wait0();
    __syncthreads();
    if(t + 1 < ntiles)
      hy4_sv3_issue_raw(q4, sIdx, sel, use_sel, r, sel_stride, s, cap, t + 1, nkeys, raw_niter, raw_pk,
        sRaw + ((t + 1) & 1)*HY4_SV3_RAW_ONE);
    hy4_sv3_unpack_raw(tid, sRaw + (t & 1)*HY4_SV3_RAW_ONE, sK);
#else
    hy4_sv3_stage_raw_sync(q4, sIdx, sel, use_sel, r, sel_stride, s, cap, t, nkeys, raw_niter, raw_pk, sRaw);
    __syncthreads();
    hy4_sv3_unpack_raw(tid, sRaw, sK);
#endif
    __syncthreads();
    hy4_mq_scores2(sPart, sK, qH, mt, kh, kg, lane);
    hy4_bar_sync(mt + 1, 256);   // half-scoped: this 256-thread half's 8 warps finish sPart before its own softmax reads it
    if(t*HY4_MQ_TILE + HY4_MQ_TILE <= nkeys)
      hy4_mq_softmax512<true>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    else
      hy4_mq_softmax512<false>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    hy4_bar_sync(mt + 1, 256);   // half-scoped: sP[mt] / sSc[mt*16..] visible to this half's O-update warps
    hy4_mq_o_update8(accO, sK, sP, sSc, mt, vg, lane);
    __syncthreads();
  }

  if(tid < HY4_MQ_HEAD_BLK){
    const float sink = sinks[h0 + tid];
    const float mm = sM[tid];
    const float ll = sL[tid];
    const float gm = fmaxf(sink, mm);
    const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
    const float gnorm = expf(sink - gm) + ll*wsc;
    sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
  }
  __syncthreads();
  {
    const int rr0 = lane >> 2, rr1 = rr0 + 8;
    const int cc0 = (lane & 3)*2;
    const int hrow = mt*16;
    const float f0 = sSc[hrow + rr0], f1 = sSc[hrow + rr1];
    #pragma unroll
    for(int tt=0; tt<8; ++tt){
      const int col = 64*vg + 8*tt + cc0;
      __half* out0 = ov + (size_t)(r*heads + h0 + hrow + rr0)*512 + col;
      __half* out1 = ov + (size_t)(r*heads + h0 + hrow + rr1)*512 + col;
      *reinterpret_cast<__half2*>(out0) = __halves2half2(HI(accO[tt][0]*f0), HI(accO[tt][1]*f0));
      *reinterpret_cast<__half2*>(out1) = __halves2half2(HI(accO[tt][2]*f1), HI(accO[tt][3]*f1));
    }
  }
}

// Once-per-device dynamic smem opt-in (exact HY4_SPARSE_V3_SMEM = 91,008 B) for the sparse v3 kernel.
static cudaError_t hy4_sparse_v3_set_smem_attr(){
  static std::atomic<bool> done{false};
  if(done.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_sparse_flash_v3_kernel),
    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_SPARSE_V3_SMEM);
  if(e != cudaSuccess) return e;
  done.store(true, std::memory_order_release);
  return cudaSuccess;
}

// Sparse (q4) flash attention, wave 6: the <= 48 KiB static-smem kernel. Same contract, guards and merge as gb_hy4_mla_sparse_flash
// (grid = (rows, heads/16, nsplit), 256 threads, nsplit > 1 only for rows <= 8). Static smem only: no cudaFuncSetAttribute.
// Wave 8: rows >= 16, heads % 32 == 0, nsplit == 1 on sm_80+ dispatches the M=32, BK=32, 512-thread MMA kernel instead.
extern "C" cudaError_t gb_hy4_mla_sparse_flash_v2(const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* slots, const void* pos, const void* q4, const void* sel, const void* meta,
  void* ov, void* partial, int rows, int heads, int cap, int sel_stride, int nsplit, void* stream){
  if(rows <= 0 || heads <= 0 || heads % 8 != 0) return cudaErrorInvalidValue;
  if(q4 == nullptr || sel == nullptr || meta == nullptr || cap <= 0 || sel_stride <= 0) return cudaErrorInvalidValue;
  if(nsplit < 1 || nsplit > 16 || (nsplit > 1 && partial == nullptr)) return cudaErrorInvalidValue;
  if(nsplit > 1 && rows > 8) return cudaErrorInvalidValue;
  if(rows >= 16 && (heads % HY4_MQ_HEAD_BLK) == 0 && nsplit == 1 && hy4_device_sm80_plus()){
    cudaError_t e = hy4_sparse_v3_set_smem_attr();
    if(e != cudaSuccess) return e;
    hy4_mla_sparse_flash_v3_kernel<<<dim3(rows, heads / HY4_MQ_HEAD_BLK, 1), 512, HY4_SPARSE_V3_SMEM, (cudaStream_t)stream>>>(
      (const __half*)q,(const __half*)ql,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,
      (const uint8_t*)q4,(const int*)sel,(const int*)meta,(__half*)ov,rows,heads,cap,sel_stride);
    return cudaGetLastError();
  }
  hy4_mla_sparse_flash_v2_kernel<<<dim3(rows, (heads + HY4_FLASH_HEADS - 1) / HY4_FLASH_HEADS, nsplit), 256, 0, (cudaStream_t)stream>>>(
    (const __half*)q,ql,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,
    (const uint8_t*)q4,(const int*)sel,(const int*)meta,(__half*)ov,(float*)partial,rows,heads,cap,sel_stride,nsplit,
    hy4_mla_q16(rows, heads) ? 1 : 0);
  cudaError_t e = cudaGetLastError();
  if(e != cudaSuccess) return e;
  if(nsplit > 1){
    hy4_mla_sparse_merge_kernel<<<dim3(rows, heads), 128, 0, (cudaStream_t)stream>>>(
      (const float*)partial,(const float*)sinks,(__half*)ov,heads,nsplit);
  }
  return cudaGetLastError();
}

// ============================================================== UVT GATE
// 64 rows x 64 output columns per block (4 warps), ov @ uvt then the sigmoid gate. uvt is read once per 64 rows (G3.3).
__global__ void __launch_bounds__(128) hy4_mla_uvt_gate_tc(const __half* ov, const __half* uvt, const __half* gate, const int* pos, __half* out, int rows, int heads){
  const int bm = blockIdx.y * 64;
  const int bn = blockIdx.x * 64;
  const int h = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  __shared__ __align__(256) __half sA[64*16];
  __shared__ __align__(256) __half sB[16*64];
  __shared__ __align__(256) float sC[4][4][16*16];
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[4];
  for(int mi=0; mi<4; ++mi) wmma::fill_fragment(acc[mi], 0.0f);
  for(int kt=0; kt<512; kt+=16){
    for(int idx=tid; idx<64*16; idx+=128){
      const int m = idx/16;
      const int k = idx%16;
      const int row = bm + m;
      sA[m*16+k] = (row < rows) ? ov[((row*heads+h)*512) + (kt+k)] : __float2half(0.0f);
    }
    for(int idx=tid; idx<16*64; idx+=128){
      const int k = idx/64;
      const int n = idx%64;
      sB[k*64+n] = uvt[(h*512 + (kt+k))*256 + (bn+n)];
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> fragB;
    wmma::load_matrix_sync(fragB, sB + warp*16, 64);
    for(int mi=0; mi<4; ++mi){
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> fragA;
      wmma::load_matrix_sync(fragA, sA + mi*16*16, 16);
      wmma::mma_sync(acc[mi], fragA, fragB, acc[mi]);
    }
    __syncthreads();
  }
  for(int mi=0; mi<4; ++mi) wmma::store_matrix_sync(sC[warp][mi], acc[mi], 16, wmma::mem_row_major);
  __syncthreads();
  for(int i=tid; i<64*64; i+=128){
    const int m = i/64;
    const int n = i%64;
    const int row = bm + m;
    if(row < rows){
      float val = sC[n/16][m/16][(m%16)*16 + (n%16)];
      const int posr = pos[row];
      if(posr < 0) val = 0.0f;
      else val = val * hy_sig(FH(gate[(row*heads+h)*256 + (bn+n)]));
      out[(row*heads+h)*256 + (bn+n)] = HI(val);
    }
  }
}

// Decode uvt gate (rows 1..=8), wave 16: 4 output columns per lane with uint2 (8-byte = 4 fp16) weight loads, matching
// the throughput geometry of hy4_mla_decode_uk_kernel (219 GB/s on GB10). Grid = (4, heads), block = 128 = 8 K-splits
// (ks = tid >> 4, 64 dims each) x 16 lanes; each lane owns 4 adjacent columns (col = blockIdx.x*64 + (tid & 15)*4), so
// a half-warp loads 16 x 8 B = 128 contiguous bytes per k (two half-warps read two k rows = two full 128 B lines per
// warp load). Each row's column math keeps the ascending k order inside its split and sums the 8 partials left to
// right (((p0+p1)+p2)...+p7), independent of ROWS, so every row is bit-identical at every row count (100% row-invariant
// across rows 1..=8). Fused sigmoid(gate), half2 store, pos < 0 -> 0.
// Smem union: sO[ROWS][512] float (ROWS*2 KiB) overlays sPart[8][ROWS][64] float (ROWS*2 KiB) -> 16 KiB at ROWS=8;
// 128 threads (4 warps) and 64-column-tile grid.x -> >= 3 blocks/SM by smem on sm_121.
template<int ROWS>
union Hy4DecodeUvtGateSmem { float sO[ROWS][512]; float sPart[8][ROWS][64]; };

template<int ROWS>
__global__ void __launch_bounds__(128) hy4_mla_uvt_gate_decode_kernel(
  const __half* __restrict__ ov, const __half* __restrict__ uvt, const __half* __restrict__ gate,
  const int* __restrict__ pos, __half* __restrict__ out, int heads){
  const int h = blockIdx.y;
  const int bn = blockIdx.x * 64;
  const int tid = threadIdx.x;
  const int ks = tid >> 4;        // K-split 0..7 (64 dims each)
  const int ln = tid & 15;        // 16 lanes x 4 columns = 64 columns per block
  const int c = bn + ln * 4;
  __shared__ __align__(16) Hy4DecodeUvtGateSmem<ROWS> sh;
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    const __half* src = ov + ((size_t)(r*heads + h)) * 512;
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(src) + tid);   // 128 threads x 4 halfs = 512 halfs
    __half2 h01, h23;
    *reinterpret_cast<unsigned int*>(&h01) = v.x;
    *reinterpret_cast<unsigned int*>(&h23) = v.y;
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    const int base = tid * 4;
    sh.sO[r][base + 0] = f01.x;
    sh.sO[r][base + 1] = f01.y;
    sh.sO[r][base + 2] = f23.x;
    sh.sO[r][base + 3] = f23.y;
  }
  __syncthreads();
  const int k0 = ks * 64;
  const __half* ubase = uvt + ((size_t)h*512 + k0)*256 + c;
  float acc[ROWS][4];
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  #pragma unroll 4
  for(int kk = 0; kk < 64; ++kk){
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ubase + (size_t)kk*256));
    __half2 w01, w23;
    *reinterpret_cast<unsigned int*>(&w01) = wv.x;
    *reinterpret_cast<unsigned int*>(&w23) = wv.y;
    const float w0 = FH(__low2half(w01)), w1 = FH(__high2half(w01));
    const float w2 = FH(__low2half(w23)), w3 = FH(__high2half(w23));
    #pragma unroll
    for(int r = 0; r < ROWS; ++r){
      const float o = sh.sO[r][k0 + kk];
      acc[r][0] = fmaf(o, w0, acc[r][0]);
      acc[r][1] = fmaf(o, w1, acc[r][1]);
      acc[r][2] = fmaf(o, w2, acc[r][2]);
      acc[r][3] = fmaf(o, w3, acc[r][3]);
    }
  }
  __syncthreads();   // all sO readers finish before sPart overwrites the union
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    sh.sPart[ks][r][ln*4 + 0] = acc[r][0];
    sh.sPart[ks][r][ln*4 + 1] = acc[r][1];
    sh.sPart[ks][r][ln*4 + 2] = acc[r][2];
    sh.sPart[ks][r][ln*4 + 3] = acc[r][3];
  }
  __syncthreads();
  for(int idx = tid; idx < ROWS * 32; idx += 128){
    const int r = idx >> 5;
    const int pair = idx & 31;          // 32 half2 pairs over the block's 64 columns
    const int c2 = pair * 2;
    const size_t o = (size_t)(r*heads + h)*256 + bn + c2;
    if(__ldg(pos + r) < 0){
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
    } else {
      float v0 = sh.sPart[0][r][c2];
      float v1 = sh.sPart[0][r][c2 + 1];
      #pragma unroll
      for(int s = 1; s < 8; ++s){
        v0 += sh.sPart[s][r][c2];
        v1 += sh.sPart[s][r][c2 + 1];
      }
      const unsigned int gw = __ldg(reinterpret_cast<const unsigned int*>(gate + o));
      __half2 gh;
      *reinterpret_cast<unsigned int*>(&gh) = gw;
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(
        v0 * hy_sig(FH(__low2half(gh))), v1 * hy_sig(FH(__high2half(gh))));
    }
  }
}

// Decode uvt (fp32 o_in), wave 16: 4 output columns per lane with uint2 (8-byte) weight loads, mirroring the
// hy4_mla_decode_uk_kernel geometry (grid = (2, heads), 128 threads = 4 K-splits x 32 lanes x 4 columns = 128 columns
// per block, 128 blocks for 64 heads -> 10.7 warps/SM). Per column the k order inside its split (ks*128..+127) and the
// fixed split sum ((p0+p1)+p2)+p3 are identical to hy4_mla_decode_uvt_kernel, and the template ROWS loop makes every row
// bit-identical at every row count 1..8 (100% row-invariant). Smem union: sO[ROWS][512] float (ROWS*2 KiB) overlays
// sPart[4][ROWS][128] float (ROWS*2 KiB) -> 16 KiB at ROWS=8.
template<int ROWS>
union Hy4DecodeUvtSmem { float sO[ROWS][512]; float sPart[4][ROWS][128]; };

template<int ROWS>
__global__ void __launch_bounds__(128) hy4_mla_decode_uvt_v2_kernel(
  const float* __restrict__ o_in, const __half* __restrict__ uvt, const __half* __restrict__ gate,
  const int* __restrict__ pos, const float* __restrict__ gnorm_in, __half* __restrict__ out, int heads){
  const int h = blockIdx.y;
  const int bn = blockIdx.x * 128;
  const int tid = threadIdx.x;
  const int ks = tid >> 5;         // K-split 0..3 (128 dims each)
  const int lane = tid & 31;       // 32 lanes x 4 columns = 128 columns per block
  const int c = bn + lane * 4;
  __shared__ __align__(16) Hy4DecodeUvtSmem<ROWS> sh;
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    const float* src = o_in + ((size_t)(r*heads + h)) * 512;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + tid);   // 128 threads x 4 floats = 512 floats
    const int base = tid * 4;
    sh.sO[r][base + 0] = v.x;
    sh.sO[r][base + 1] = v.y;
    sh.sO[r][base + 2] = v.z;
    sh.sO[r][base + 3] = v.w;
  }
  __syncthreads();
  const int k0 = ks * 128;
  const __half* ubase = uvt + ((size_t)h*512 + k0)*256 + c;
  float acc[ROWS][4];
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  #pragma unroll 4
  for(int kk = 0; kk < 128; ++kk){
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ubase + (size_t)kk*256));
    __half2 w01, w23;
    *reinterpret_cast<unsigned int*>(&w01) = wv.x;
    *reinterpret_cast<unsigned int*>(&w23) = wv.y;
    const float w0 = FH(__low2half(w01)), w1 = FH(__high2half(w01));
    const float w2 = FH(__low2half(w23)), w3 = FH(__high2half(w23));
    #pragma unroll
    for(int r = 0; r < ROWS; ++r){
      const float o = sh.sO[r][k0 + kk];
      acc[r][0] = fmaf(o, w0, acc[r][0]);
      acc[r][1] = fmaf(o, w1, acc[r][1]);
      acc[r][2] = fmaf(o, w2, acc[r][2]);
      acc[r][3] = fmaf(o, w3, acc[r][3]);
    }
  }
  __syncthreads();   // all sO readers finish before sPart overwrites the union
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    sh.sPart[ks][r][lane*4 + 0] = acc[r][0];
    sh.sPart[ks][r][lane*4 + 1] = acc[r][1];
    sh.sPart[ks][r][lane*4 + 2] = acc[r][2];
    sh.sPart[ks][r][lane*4 + 3] = acc[r][3];
  }
  __syncthreads();
  for(int idx = tid; idx < ROWS * 64; idx += 128){
    const int r = idx >> 6;
    const int pair = idx & 63;       // 64 half2 pairs over the block's 128 columns
    const int c2 = pair * 2;
    const size_t o = (size_t)(r*heads + h)*256 + bn + c2;
    if(__ldg(pos + r) < 0){
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
    } else {
      const float v0 = ((sh.sPart[0][r][c2]   + sh.sPart[1][r][c2])   + sh.sPart[2][r][c2])   + sh.sPart[3][r][c2];
      const float v1 = ((sh.sPart[0][r][c2+1] + sh.sPart[1][r][c2+1]) + sh.sPart[2][r][c2+1]) + sh.sPart[3][r][c2+1];
      const float denom = fmaxf(gnorm_in[r*heads + h], 1e-30f);
      const unsigned int gw = __ldg(reinterpret_cast<const unsigned int*>(gate + o));
      __half2 gh;
      *reinterpret_cast<unsigned int*>(&gh) = gw;
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(
        (v0 / denom) * hy_sig(FH(__low2half(gh))), (v1 / denom) * hy_sig(FH(__high2half(gh))));
    }
  }
}

extern "C" cudaError_t gb_hy4_mla_decode_uvt_fast(const void* o_in, const void* uvt, const void* gate, const void* pos,
  const void* gnorm_in, void* out, int rows, int heads, void* stream){
  if(rows <= 0) return cudaSuccess;
  if(rows > 8 || heads <= 0) return cudaErrorInvalidValue;
  const float* oin = (const float*)o_in;
  const __half* uvth = (const __half*)uvt;
  const __half* gateh = (const __half*)gate;
  const int* posi = (const int*)pos;
  const float* gnormf = (const float*)gnorm_in;
  __half* outh = (__half*)out;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 grid(2, heads);
  switch(rows){
    case 1: hy4_mla_decode_uvt_v2_kernel<1><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 2: hy4_mla_decode_uvt_v2_kernel<2><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 3: hy4_mla_decode_uvt_v2_kernel<3><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 4: hy4_mla_decode_uvt_v2_kernel<4><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 5: hy4_mla_decode_uvt_v2_kernel<5><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 6: hy4_mla_decode_uvt_v2_kernel<6><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 7: hy4_mla_decode_uvt_v2_kernel<7><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    case 8: hy4_mla_decode_uvt_v2_kernel<8><<<grid, 128, 0, st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template<int ROWS>
union Hy4DecodeUvtGateB300Smem { float sO[ROWS][512]; float sPart[16][ROWS][64]; };

template<int ROWS>
__global__ void __launch_bounds__(256) hy4_mla_uvt_gate_decode_b300_kernel(
  const __half* __restrict__ ov, const __half* __restrict__ uvt, const __half* __restrict__ gate,
  const int* __restrict__ pos, __half* __restrict__ out, int heads){
  const int h = blockIdx.y, bn = blockIdx.x * 64, tid = threadIdx.x;
  const int ks = tid >> 4, ln = tid & 15;
  const int c = bn + ln * 4;
  __shared__ __align__(16) Hy4DecodeUvtGateB300Smem<ROWS> sh;
  for(int idx = tid; idx < ROWS * 128; idx += 256){
    const int r = idx >> 7, g = idx & 127;
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(ov + ((size_t)(r*heads + h)) * 512) + g);
    __half2 h01, h23; *reinterpret_cast<unsigned int*>(&h01) = v.x; *reinterpret_cast<unsigned int*>(&h23) = v.y;
    const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
    sh.sO[r][g*4 + 0] = f01.x; sh.sO[r][g*4 + 1] = f01.y;
    sh.sO[r][g*4 + 2] = f23.x; sh.sO[r][g*4 + 3] = f23.y;
  }
  __syncthreads();
  const int k0 = ks * 32;
  const __half* ubase = uvt + ((size_t)h*512 + k0)*256 + c;
  float acc[ROWS][4];
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  #pragma unroll 4
  for(int kk = 0; kk < 32; ++kk){
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ubase + (size_t)kk*256));
    __half2 w01, w23; *reinterpret_cast<unsigned int*>(&w01) = wv.x; *reinterpret_cast<unsigned int*>(&w23) = wv.y;
    const float2 f01 = __half22float2(w01), f23 = __half22float2(w23);
    #pragma unroll
    for(int r = 0; r < ROWS; ++r){
      const float o = sh.sO[r][k0 + kk];
      acc[r][0] = fmaf(o, f01.x, acc[r][0]);
      acc[r][1] = fmaf(o, f01.y, acc[r][1]);
      acc[r][2] = fmaf(o, f23.x, acc[r][2]);
      acc[r][3] = fmaf(o, f23.y, acc[r][3]);
    }
  }
  __syncthreads();
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    *reinterpret_cast<float4*>(&sh.sPart[ks][r][ln*4]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  }
  __syncthreads();
  for(int idx = tid; idx < ROWS * 32; idx += 256){
    const int r = idx >> 5, c2 = (idx & 31) * 2;
    const size_t o = (size_t)(r*heads + h)*256 + bn + c2;
    if(__ldg(pos + r) < 0){
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
    } else {
      float v0 = sh.sPart[0][r][c2], v1 = sh.sPart[0][r][c2 + 1];
      #pragma unroll
      for(int s = 1; s < 16; ++s){ v0 += sh.sPart[s][r][c2]; v1 += sh.sPart[s][r][c2 + 1]; }
      const unsigned int gw = __ldg(reinterpret_cast<const unsigned int*>(gate + o));
      __half2 gh; *reinterpret_cast<unsigned int*>(&gh) = gw;
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(
        v0 * hy_sig(FH(__low2half(gh))), v1 * hy_sig(FH(__high2half(gh))));
    }
  }
}

// TP4/small-head B300 uvt_gate decode: CB=32 (grid = (8, heads) -> 64-128 CTAs for heads=8/16!), 128 threads (16 K-splits x 8 lanes),
// exact same 16 K-split sum order as hy4_mla_uvt_gate_decode_b300_kernel (0-ULP identical!).
template<int ROWS>
__global__ void __launch_bounds__(128) hy4_mla_uvt_gate_decode_b300_cb32_kernel(
  const __half* __restrict__ ov, const __half* __restrict__ uvt, const __half* __restrict__ gate,
  const int* __restrict__ pos, __half* __restrict__ out, int heads){
  const int tid = threadIdx.x;
  const int h = blockIdx.y;
  if(h >= heads) return;
  const int ks = tid >> 3;     // 0..15 K-splits (32 each = 512)
  const int ln = tid & 7;      // 0..7 lanes (4 cols each = 32 cols/CTA)
  const int bn = blockIdx.x * 32;
  const int c = bn + ln * 4;
  __shared__ __align__(16) union {
    float sO[ROWS][512];
    float sPart[16][ROWS][32];
  } sh;
  for(int idx = tid; idx < ROWS * 128; idx += 128){
    const int r = idx >> 7, g = idx & 127;
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(ov + ((size_t)(r*heads + h))*512) + g);
    __half2 h01, h23; *reinterpret_cast<unsigned int*>(&h01) = v.x; *reinterpret_cast<unsigned int*>(&h23) = v.y;
    const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
    sh.sO[r][g*4 + 0] = f01.x; sh.sO[r][g*4 + 1] = f01.y;
    sh.sO[r][g*4 + 2] = f23.x; sh.sO[r][g*4 + 3] = f23.y;
  }
  __syncthreads();
  const int k0 = ks * 32;
  const __half* ubase = uvt + ((size_t)h*512 + k0)*256 + c;
  float acc[ROWS][4];
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
  #pragma unroll 4
  for(int kk = 0; kk < 32; ++kk){
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(ubase + (size_t)kk*256));
    __half2 w01, w23; *reinterpret_cast<unsigned int*>(&w01) = wv.x; *reinterpret_cast<unsigned int*>(&w23) = wv.y;
    const float2 f01 = __half22float2(w01), f23 = __half22float2(w23);
    #pragma unroll
    for(int r = 0; r < ROWS; ++r){
      const float o = sh.sO[r][k0 + kk];
      acc[r][0] = fmaf(o, f01.x, acc[r][0]);
      acc[r][1] = fmaf(o, f01.y, acc[r][1]);
      acc[r][2] = fmaf(o, f23.x, acc[r][2]);
      acc[r][3] = fmaf(o, f23.y, acc[r][3]);
    }
  }
  __syncthreads();
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
    *reinterpret_cast<float4*>(&sh.sPart[ks][r][ln*4]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  }
  __syncthreads();
  for(int idx = tid; idx < ROWS * 16; idx += 128){
    const int r = idx >> 4, c2 = (idx & 15) * 2;
    const size_t o = (size_t)(r*heads + h)*256 + bn + c2;
    if(__ldg(pos + r) < 0){
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
    } else {
      float v0 = sh.sPart[0][r][c2], v1 = sh.sPart[0][r][c2 + 1];
      #pragma unroll
      for(int s = 1; s < 16; ++s){ v0 += sh.sPart[s][r][c2]; v1 += sh.sPart[s][r][c2 + 1]; }
      const unsigned int gw = __ldg(reinterpret_cast<const unsigned int*>(gate + o));
      __half2 gh; *reinterpret_cast<unsigned int*>(&gh) = gw;
      *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(
        v0 * hy_sig(FH(__low2half(gh))), v1 * hy_sig(FH(__high2half(gh))));
    }
  }
}

extern "C" cudaError_t gb_hy4_mla_uvt_gate(const void* ov, const void* uvt, const void* gate, const void* pos, void* out, int rows, int heads, void* stream){
  if(rows <= 0 || heads <= 0) return cudaErrorInvalidValue;
  cudaStream_t st = (cudaStream_t)stream;
  if(rows >= 9){
    dim3 grid(256/64, (rows+63)/64, heads);
    hy4_mla_uvt_gate_tc<<<grid, 128, 0, st>>>((const __half*)ov,(const __half*)uvt,(const __half*)gate,(const int*)pos,(__half*)out,rows,heads);
  } else if(gbx_cuda::is_sm_10x() && heads <= 16){
    dim3 grid(8, heads);
    const __half* o = (const __half*)ov;
    const __half* u = (const __half*)uvt;
    const __half* g = (const __half*)gate;
    const int* p = (const int*)pos;
    __half* y = (__half*)out;
    switch(rows){
      case 1: hy4_mla_uvt_gate_decode_b300_cb32_kernel<1><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 2: hy4_mla_uvt_gate_decode_b300_cb32_kernel<2><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 3: hy4_mla_uvt_gate_decode_b300_cb32_kernel<3><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 4: hy4_mla_uvt_gate_decode_b300_cb32_kernel<4><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 5: hy4_mla_uvt_gate_decode_b300_cb32_kernel<5><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 6: hy4_mla_uvt_gate_decode_b300_cb32_kernel<6><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 7: hy4_mla_uvt_gate_decode_b300_cb32_kernel<7><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 8: hy4_mla_uvt_gate_decode_b300_cb32_kernel<8><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      default: return cudaErrorInvalidValue;
    }
  } else if(gbx_cuda::is_sm_10x()){
    dim3 grid(4, heads);
    const __half* o = (const __half*)ov;
    const __half* u = (const __half*)uvt;
    const __half* g = (const __half*)gate;
    const int* p = (const int*)pos;
    __half* y = (__half*)out;
    switch(rows){
      case 1: hy4_mla_uvt_gate_decode_b300_kernel<1><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 2: hy4_mla_uvt_gate_decode_b300_kernel<2><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 3: hy4_mla_uvt_gate_decode_b300_kernel<3><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 4: hy4_mla_uvt_gate_decode_b300_kernel<4><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 5: hy4_mla_uvt_gate_decode_b300_kernel<5><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 6: hy4_mla_uvt_gate_decode_b300_kernel<6><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 7: hy4_mla_uvt_gate_decode_b300_kernel<7><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      case 8: hy4_mla_uvt_gate_decode_b300_kernel<8><<<grid, 256, 0, st>>>(o,u,g,p,y,heads); break;
      default: return cudaErrorInvalidValue;
    }
  } else {
    // Decode (rows 1..=8): vectorized split-K kernel, 64-column tiles (grid = (4, heads)), 128 threads, 100% row-invariant.
    dim3 grid(4, heads);
    const __half* o = (const __half*)ov;
    const __half* u = (const __half*)uvt;
    const __half* g = (const __half*)gate;
    const int* p = (const int*)pos;
    __half* y = (__half*)out;
    switch(rows){
      case 1: hy4_mla_uvt_gate_decode_kernel<1><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 2: hy4_mla_uvt_gate_decode_kernel<2><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 3: hy4_mla_uvt_gate_decode_kernel<3><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 4: hy4_mla_uvt_gate_decode_kernel<4><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 5: hy4_mla_uvt_gate_decode_kernel<5><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 6: hy4_mla_uvt_gate_decode_kernel<6><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 7: hy4_mla_uvt_gate_decode_kernel<7><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      case 8: hy4_mla_uvt_gate_decode_kernel<8><<<grid, 128, 0, st>>>(o,u,g,p,y,heads); break;
      default: return cudaErrorInvalidValue;
    }
  }
  return cudaGetLastError();
}

// 8-byte streaming store of two u32 (`st.global.cs.v2.u32`, the same PTX the `__stcs(uint2*, uint2)` intrinsic emits).
// The gate epilogue writes `out` once, so the cache-streaming hint lets the destination line skip the write-allocate
// read and avoids polluting L2 with data nobody re-reads.
__device__ inline void hy4_stcs_u32x2(void* ptr, unsigned int a, unsigned int b){
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n" :: "l"(ptr), "r"(a), "r"(b) : "memory");
#else
  *reinterpret_cast<uint2*>(ptr) = make_uint2(a, b);
#endif
}

// Prefill epilogue of gb_hy4_mla_uvt_gate_fast: 256 threads, four (row, head) tiles per block (64 threads each, one
// float4 = 4 columns per thread, so a 256-column row is covered with 64 threads). __ldg float4 tmp / uint2 gate (4
// halves = 8 B), hy_sig per element, uint2 streaming store. out = tmp * sigmoid(gate), zero when pos[row] < 0. 0-ULP
// identical to the scalar epilogue.
__global__ void __launch_bounds__(256) hy4_mla_gate_epilogue_kernel(const float* __restrict__ tmp, const __half* __restrict__ gate,
  const int* __restrict__ pos, __half* __restrict__ out, int heads){
  const int row = blockIdx.x;
  const int h = blockIdx.y*4 + ((int)threadIdx.x >> 6);
  if(h >= heads) return;
  const int c4 = (int)threadIdx.x & 63;                  // float4 index in the 256-column row (0..63)
  const size_t idx = (size_t)(row*heads + h)*256 + c4*4;
  if(__ldg(pos + row) < 0){
    hy4_stcs_u32x2(out + idx, 0u, 0u);
    return;
  }
  const float4 t = __ldg(reinterpret_cast<const float4*>(tmp + idx));
  const uint2 gw = __ldg(reinterpret_cast<const uint2*>(gate + idx));
  __half2 g01, g23;
  *reinterpret_cast<unsigned int*>(&g01) = gw.x;
  *reinterpret_cast<unsigned int*>(&g23) = gw.y;
  const __half2 o01 = __floats2half2_rn(t.x * hy_sig(FH(__low2half(g01))), t.y * hy_sig(FH(__high2half(g01))));
  const __half2 o23 = __floats2half2_rn(t.z * hy_sig(FH(__low2half(g23))), t.w * hy_sig(FH(__high2half(g23))));
  hy4_stcs_u32x2(out + idx, *reinterpret_cast<const unsigned int*>(&o01), *reinterpret_cast<const unsigned int*>(&o23));
}

// ============================================================== UVT GATE, fused w8 (wave 8, single-pass wave 26)
// Fused ov @ uvt + sigmoid(gate) for one head per CTA: BM=64 rows, BN=256 cols (the FULL output row in one block, grid x
// = 1), BK=32, 256 threads (8 warps = 4 row-groups x 2 col-halves; each warp computes 16 rows x 64 cols in EACH of the
// two 128-column halves = 2 x 8 m16n8 tiles = 64 fp32 accumulators). The ov tile (the 134 MB A-side read of the layer) is
// staged ONCE per K-stage and shared by both column halves (cn = 0, 1): the wave-8 kernel's 2-block grid read every
// ov[64][512] tile twice, this single-pass kernel reads it once and loads the full 256-column uvt B tile per stage.
// Double-buffered cp.async.cg ring: sA [2][64][40] fp16 10,240 B + sB [2][32][264] fp16 33,792 B = 44,032 B static smem,
// with __launch_bounds__(256, 2) so two CTAs still fit per SM (2 * (44,032 + 1,024) = 90,112 <= 101,376 B). Replaces the
// cuBLASLt uvt GEMM + 256-thread epilogue and its 33.5 MB f32 tmp round-trip for rows >= 16. Epilogue: __ldg half2 gate,
// multiply by hy_sig, zero when pos[row] < 0, skip row >= rows, half2 store to out. Ascending-K MMA order keeps every
// output element invariant to the chunk width, and every accumulator's k-order is identical to the 2-block wave-8 kernel
// (kt = 0..15 ascending, ks = 0..1 inside the stage), so the result is 0-ULP bit-identical to it.
#define HY4_UVTW8_BM 64
#define HY4_UVTW8_BN 256
#define HY4_UVTW8_BK 32
#define HY4_UVTW8_STAGES 2
#define HY4_UVTW8_SA_STRIDE 40
#define HY4_UVTW8_SB_STRIDE 264
#define HY4_UVTW8_SMEM (HY4_UVTW8_STAGES*HY4_UVTW8_BM*HY4_UVTW8_SA_STRIDE*2 + HY4_UVTW8_STAGES*HY4_UVTW8_BK*HY4_UVTW8_SB_STRIDE*2)
static_assert(HY4_UVTW8_SMEM == 44032, "keep the fused UVT gate smem layout in sync");
static_assert(HY4_UVTW8_SMEM <= 49152, "fused UVT gate smem must fit the 48 KiB static limit");
static_assert(2*(HY4_UVTW8_SMEM + 1024) <= 101376, "fused UVT gate smem must keep two CTAs per SM in the 101,376 B GB10 limit");

// Issue one BK=32 stage of A (ov rows bm..bm+63 x k) and B (uvt[h] rows k x all 256 cols) into sAs/sBs.
// A is [rows][heads][512] fp16: 64 rows x 4 16-byte chunks = 256 chunks, one per thread. B is uvt[h][512][256] row-major:
// 32 k rows x 32 16-byte chunks = 1,024 chunks, four per thread. Rows past `rows` are zero-filled via src_size = 0.
// sB rows are padded to 264 halves (528 B: 16-byte aligned, row * 528 mod 128 = row * 16 mod 128 -> 8 distinct 16-byte
// bank groups, the same conflict-free pattern as the 136-half stride of the 128-column wave-8 kernel).
__device__ __forceinline__ void hy4_uvt_issue_stage(const __half* __restrict__ ov, const __half* __restrict__ uvt,
  int rows, int heads, int h, int bm, int kt, int tid, __half* sAs, __half* sBs){
  const int kbase = kt * HY4_UVTW8_BK;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  {
    const int m = tid >> 2, ch = tid & 3;
    const int row = bm + m;
    const bool valid = row < rows;
    const void* src = (const void*)ov;
    if(valid) src = (const void*)(ov + (size_t)(row*heads + h)*512 + kbase + ch*8);
    hy4_flash_cp_async16(sAs + m*HY4_UVTW8_SA_STRIDE + ch*8, src, valid ? 16 : 0);
  }
  #pragma unroll
  for(int n=0; n<4; ++n){
    const int i = tid + n*256;
    const int kk = i >> 5, ch = i & 31;
    const void* src = (const void*)(uvt + ((size_t)h*512 + (kbase + kk))*256 + ch*8);
    hy4_flash_cp_async16(sBs + kk*HY4_UVTW8_SB_STRIDE + ch*8, src, 16);
  }
  hy4_flash_cp_async_commit();
#else
  {
    const int m = tid >> 2, ch = tid & 3;
    const int row = bm + m;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if(row < rows) v = *reinterpret_cast<const uint4*>(ov + (size_t)(row*heads + h)*512 + kbase + ch*8);
    *reinterpret_cast<uint4*>(sAs + m*HY4_UVTW8_SA_STRIDE + ch*8) = v;
  }
  #pragma unroll
  for(int n=0; n<4; ++n){
    const int i = tid + n*256;
    const int kk = i >> 5, ch = i & 31;
    *reinterpret_cast<uint4*>(sBs + kk*HY4_UVTW8_SB_STRIDE + ch*8) =
      *reinterpret_cast<const uint4*>(uvt + ((size_t)h*512 + (kbase + kk))*256 + ch*8);
  }
#endif
}

__global__ void __launch_bounds__(256, 2) hy4_mla_uvt_gate_w8_kernel(
  const __half* __restrict__ ov, const __half* __restrict__ uvt, const __half* __restrict__ gate,
  const int* __restrict__ pos, __half* __restrict__ out, int rows, int heads){
  const int bm = blockIdx.x * HY4_UVTW8_BM;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ __align__(256) __half sA[HY4_UVTW8_STAGES][HY4_UVTW8_BM][HY4_UVTW8_SA_STRIDE];
  __shared__ __align__(256) __half sB[HY4_UVTW8_STAGES][HY4_UVTW8_BK][HY4_UVTW8_SB_STRIDE];
  const int rm = warp >> 1;          // 0..3 row group (16 rows of the 64-row tile)
  const int cnw = warp & 1;          // 0..1 column half inside each 128-column half (64 cols)
  const int lrow = ((lane>>3)&1)*8 + (lane&7);
  const int lcol = (lane>>4)*8;

  float acc[2][8][4];
  #pragma unroll
  for(int cnl=0; cnl<2; ++cnl)
    #pragma unroll
    for(int tt=0; tt<8; ++tt){ acc[cnl][tt][0]=0.0f; acc[cnl][tt][1]=0.0f; acc[cnl][tt][2]=0.0f; acc[cnl][tt][3]=0.0f; }

  hy4_uvt_issue_stage(ov, uvt, rows, heads, h, bm, 0, tid, &sA[0][0][0], &sB[0][0][0]);
  constexpr int kSteps = 512 / HY4_UVTW8_BK;   // 16 stages
  for(int kt=0; kt<kSteps; ++kt){
    const int stage = kt & 1;
    if(kt + 1 < kSteps){
      const int ns = (kt + 1) & 1;
      hy4_uvt_issue_stage(ov, uvt, rows, heads, h, bm, kt + 1, tid, &sA[ns][0][0], &sB[ns][0][0]);
      hy4_flash_cp_async_wait1();
    } else {
      hy4_flash_cp_async_wait0();
    }
    __syncthreads();
    const __half* sAs = &sA[stage][0][0];
    const __half* sBs = &sB[stage][0][0];
    #pragma unroll
    for(int ks=0; ks<2; ++ks){
      unsigned int a[4];
      hy4_mma_ldmatrix_x4(a, sAs + (16*rm + lrow)*HY4_UVTW8_SA_STRIDE + ks*16 + lcol);
      #pragma unroll
      for(int cnl=0; cnl<2; ++cnl){
        #pragma unroll
        for(int pair=0; pair<4; ++pair){
          const int n0 = 128*cnl + 64*cnw + 16*pair;
          unsigned int b[4];
          hy4_mma_ldmatrix_x4_trans(b, sBs + (ks*16 + lrow)*HY4_UVTW8_SB_STRIDE + n0 + lcol);
          const unsigned int bA[2] = {b[0], b[1]};   // cols n0..n0+7
          const unsigned int bB[2] = {b[2], b[3]};   // cols n0+8..n0+15
          hy4_mma_m16n8k16(acc[cnl][2*pair], a, bA);
          hy4_mma_m16n8k16(acc[cnl][2*pair + 1], a, bB);
        }
      }
    }
    __syncthreads();   // stage kt&1 is reused by the issue at iteration kt+1
  }

  const int rr0 = lane >> 2;
  const int cc0 = (lane & 3)*2;
  const int row0 = bm + 16*rm + rr0;
  const int row1 = row0 + 8;
  const bool r0in = row0 < rows, r1in = row1 < rows;
  const bool r0on = r0in && (__ldg(pos + row0) >= 0);
  const bool r1on = r1in && (__ldg(pos + row1) >= 0);
  #pragma unroll
  for(int cnl=0; cnl<2; ++cnl){
    #pragma unroll
    for(int tt=0; tt<8; ++tt){
      const int c = 128*cnl + 64*cnw + 8*tt + cc0;
      if(r0in){
        const size_t o = (size_t)(row0*heads + h)*256 + c;
        if(r0on){
          const __half2 g = __ldg(reinterpret_cast<const __half2*>(gate + o));
          const float v0 = acc[cnl][tt][0] * hy_sig(FH(__low2half(g)));
          const float v1 = acc[cnl][tt][1] * hy_sig(FH(__high2half(g)));
          *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(v0, v1);
        } else {
          *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
        }
      }
      if(r1in){
        const size_t o = (size_t)(row1*heads + h)*256 + c;
        if(r1on){
          const __half2 g = __ldg(reinterpret_cast<const __half2*>(gate + o));
          const float v0 = acc[cnl][tt][2] * hy_sig(FH(__low2half(g)));
          const float v1 = acc[cnl][tt][3] * hy_sig(FH(__high2half(g)));
          *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(v0, v1);
        } else {
          *reinterpret_cast<__half2*>(out + o) = __floats2half2_rn(0.0f, 0.0f);
        }
      }
    }
  }
}

extern "C" cudaError_t gb_hy4_mla_uvt_gate_fast(const void* ov, const void* uvt, const void* gate, const void* pos,
  void* out, int rows, int heads, void* tmp_f32, void* stream){
  // Prefill (rows >= 16 on sm_80+): the fused w8 kernel (ov @ uvt + sigmoid gate in one pass, no f32 tmp round-trip).
  // Wave 15 proved it lifts 4K prefill by +55.3 tok/s (1,169.9 -> 1,225.2) and 16K prefill by +16.3 tok/s
  // (1,267.4 -> 1,283.7). The unfused pinned cuBLASLt GEMM + half2 epilogue stays as the fallback for pre-sm_80:
  //   column-major, per head h: A = uvt[h] 256 x 512 ld 256 stride 512*256; B = ov[., h, .] 512 x rows ld heads*512
  //   stride 512; C = tmp[., h, .] 256 x rows ld heads*256 stride 256; C = A * B.
  // On Datacenter Blackwell (sm_100 / sm_103), tcgen05 strided-batched cuBLASLt is ~4x faster than the
  // legacy mma.sync w8 kernel at prefill widths (400us -> ~95us at M=4096, heads=64).
  if(rows >= 16 && tmp_f32 != nullptr && gbx_cuda::is_sm_10x()){
    if(hy4_lt_strided_gemm(stream, kHy4LtUvt, heads, rows, uvt, ov, tmp_f32)){
      hy4_mla_gate_epilogue_kernel<<<dim3(rows, (heads + 3)/4), 256, 0, (cudaStream_t)stream>>>(
        (const float*)tmp_f32,(const __half*)gate,(const int*)pos,(__half*)out,heads);
      return cudaGetLastError();
    }
  }
  if(rows >= 16 && hy4_device_sm80_plus()){
    dim3 grid((rows + HY4_UVTW8_BM - 1) / HY4_UVTW8_BM, heads);
    hy4_mla_uvt_gate_w8_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
      (const __half*)ov,(const __half*)uvt,(const __half*)gate,(const int*)pos,(__half*)out,rows,heads);
    return cudaGetLastError();
  }
  if(rows >= 16 && tmp_f32 != nullptr){
    if(hy4_lt_strided_gemm(stream, kHy4LtUvt, heads, rows, uvt, ov, tmp_f32)){
      hy4_mla_gate_epilogue_kernel<<<dim3(rows, (heads + 3)/4), 256, 0, (cudaStream_t)stream>>>(
        (const float*)tmp_f32,(const __half*)gate,(const int*)pos,(__half*)out,heads);
      return cudaGetLastError();
    }
  }
  return gb_hy4_mla_uvt_gate(ov, uvt, gate, pos, out, rows, heads, stream);
}


// ==============================================================================
// B300 (sm_10x) 1-shot Q4 -> FP16 KV unpack + double-buffered FP16-KV sparse_v3
// 0-ULP bit-identical to hy4_mla_sparse_flash_v3_kernel.
// ==============================================================================
__global__ void hy4_sv3_unpack_q4_kv_f16_kernel(const uint8_t* __restrict__ q4_slot, __half* __restrict__ k_f16, int nkv){
  const int k0 = blockIdx.x * 8;
  const int tid = threadIdx.x;
  if(tid < 128){
    const int j = tid >> 4, u = tid & 15;
    const int k = k0 + j;
    if(k < nkv){
      const uint8_t* row = q4_slot + (size_t)k * 400;
      const uint4 nb = *reinterpret_cast<const uint4*>(row + 16 * u);
      const __half sc_h = *reinterpret_cast<const __half*>(row + 256 + 2 * (u >> 1));
      const float scf = FH(sc_h);
      const unsigned int w[4] = {nb.x, nb.y, nb.z, nb.w};
      __half* dst = k_f16 + (size_t)k * 576 + 32 * u;
      #pragma unroll
      for(int i = 0; i < 4; ++i){
        unsigned int o[4];
        #pragma unroll
        for(int e = 0; e < 4; ++e){
          const unsigned int b = (w[i] >> (8 * e)) & 0xffu;
          const int va = (int)(b & 0xfu), vb = (int)(b >> 4);
          const __half ha = hy4_flash_sat_h((float)((va ^ 8) - 8) * scf);
          const __half hb = hy4_flash_sat_h((float)((vb ^ 8) - 8) * scf);
          o[e] = (unsigned int)__half_as_ushort(ha) | ((unsigned int)__half_as_ushort(hb) << 16);
        }
        *reinterpret_cast<uint4*>(dst + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  } else if(tid < 192){
    const int idx = tid - 128;
    const int j = idx >> 3, m = idx & 7;
    const int k = k0 + j;
    if(k < nkv){
      const uint8_t* row = q4_slot + (size_t)k * 400;
      *reinterpret_cast<uint4*>(k_f16 + (size_t)k * 576 + 512 + 8 * m) =
        *reinterpret_cast<const uint4*>(row + 272 + 16 * m);
    }
  }
}

static constexpr size_t HY4_SV3_F16_SMEM =
  (size_t)(2 * HY4_MQ_TILE * HY4_FLASH_LD) * sizeof(__half) +
  (size_t)(2 * 4 * HY4_SPART_BLK) * sizeof(float) +
  (size_t)(2 * 16 * HY4_SP_STRIDE) * sizeof(__half) +
  (size_t)HY4_SPARSE_V2_SEL_CAP * sizeof(int) +
  (size_t)(3 * HY4_MQ_HEAD_BLK) * sizeof(float);

__global__ void __launch_bounds__(512, 1) hy4_mla_sparse_flash_v3_f16kv_kernel(
  const __half* __restrict__ q, const __half* __restrict__ qlin, const float* __restrict__ sinks,
  const float* __restrict__ cs, const float* __restrict__ sn, const int* __restrict__ pos,
  const __half* __restrict__ k_f16, const int* __restrict__ sel, const int* __restrict__ meta,
  __half* __restrict__ ov, int rows, int heads, int nkv, int sel_stride){
  const int r = blockIdx.x, h0 = blockIdx.y * HY4_MQ_HEAD_BLK, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  if(r >= rows || h0 >= heads) return;
  const int p = pos[r];
  if(p < 0){
    for(int i = tid; i < HY4_MQ_HEAD_BLK * 512; i += 512) ov[(size_t)(r*heads + h0)*512 + i] = HI(0.0f);
    return;
  }
  extern __shared__ __align__(256) unsigned char smem[];
  __half* sK0 = reinterpret_cast<__half*>(smem);
  float* sPart = reinterpret_cast<float*>(sK0 + 2 * HY4_MQ_TILE * HY4_FLASH_LD);
  __half* sP = reinterpret_cast<__half*>(sPart + 2 * 4 * HY4_SPART_BLK);
  int* sIdx = reinterpret_cast<int*>(sP + 2 * 16 * HY4_SP_STRIDE);
  float* sM = reinterpret_cast<float*>(sIdx + HY4_SPARSE_V2_SEL_CAP);
  float* sL = sM + HY4_MQ_HEAD_BLK;
  float* sSc = sL + HY4_MQ_HEAD_BLK;

  const bool use_sel = (sel != nullptr && meta != nullptr && meta[2*r] != 0);
  const int nkeys = use_sel ? meta[2*r + 1] : (p + 1);
  const int ntiles = (nkeys + HY4_MQ_TILE - 1) / HY4_MQ_TILE;
  if(use_sel){
    const int stage_n = min(nkeys, HY4_SPARSE_V2_SEL_CAP);
    for(int i = tid; i < stage_n; i += 512) sIdx[i] = sel[(size_t)r*sel_stride + i];
  }
  const int mt = warp >> 3, kh = (warp >> 2) & 1, kg = warp & 3, vg = warp & 7;
  __half* buf = reinterpret_cast<__half*>(sPart) + warp * 256;
  unsigned int qH[9][4];
  hy4_mq_qload1(qH, q, qlin, cs, sn, buf, r, heads, h0, p, mt, kg, lane);

  float accO[8][4];
  #pragma unroll
  for(int tt = 0; tt < 8; ++tt){ accO[tt][0]=0.0f; accO[tt][1]=0.0f; accO[tt][2]=0.0f; accO[tt][3]=0.0f; }
  if(tid < HY4_MQ_HEAD_BLK){ sM[tid] = -1e30f; sL[tid] = 0.0f; }
  __syncthreads();

  uint16_t pk[5];
  #pragma unroll
  for(int it = 0; it < 5; ++it){
    const int ci = tid + it * 512;
    pk[it] = (ci < 2304) ? (uint16_t)(((ci / 72) << 8) | (ci % 72)) : 0xffffu;
  }
  auto issue_f16 = [&](int t, __half* dstK){
    const int kbase = t * HY4_MQ_TILE;
    #pragma unroll
    for(int it = 0; it < 5; ++it){
      if(it == 4 && tid >= 256) break;
      const int jj = pk[it] >> 8, ch = pk[it] & 0xff;
      const int idx = kbase + jj;
      bool ok = idx < nkeys;
      int kv_i = 0;
      if(ok){
        kv_i = use_sel ? (idx < HY4_SPARSE_V2_SEL_CAP ? sIdx[idx] : sel[(size_t)r*sel_stride + idx]) : idx;
        ok = (kv_i >= 0 && kv_i < nkv);
      }
      const unsigned sm = hy4_smem_addr(dstK + hy4_sk_off(jj, ch));
      const void* src = k_f16 + (size_t)(ok ? kv_i : 0) * 576 + ch * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if(ok) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(src));
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sm), "l"(src));
#else
      *reinterpret_cast<uint4*>(dstK + hy4_sk_off(jj, ch)) = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0,0,0,0);
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
  };

  if(ntiles > 0) issue_f16(0, sK0);
  for(int t = 0; t < ntiles; ++t){
    const int cur = t & 1;
    if(t + 1 < ntiles) issue_f16(t + 1, sK0 + (cur ^ 1) * HY4_MQ_TILE * HY4_FLASH_LD);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if(t + 1 < ntiles) hy4_flash_cp_async_wait1(); else hy4_flash_cp_async_wait0();
#endif
    __syncthreads();
    const __half* sK = sK0 + cur * HY4_MQ_TILE * HY4_FLASH_LD;
    hy4_mq_scores2(sPart, sK, qH, mt, kh, kg, lane);
    hy4_bar_sync(mt + 1, 256);
    if(t * HY4_MQ_TILE + HY4_MQ_TILE <= nkeys)
      hy4_mq_softmax512<true>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    else
      hy4_mq_softmax512<false>(sPart, sP, sM, sL, sSc, tid, t, nkeys);
    hy4_bar_sync(mt + 1, 256);
    hy4_mq_o_update8(accO, sK, sP, sSc, mt, vg, lane);
    __syncthreads();
  }

  if(tid < HY4_MQ_HEAD_BLK){
    const float sink = sinks[h0 + tid], mm = sM[tid], ll = sL[tid];
    const float gm = fmaxf(sink, mm);
    const float wsc = (ll > 0.0f) ? expf(mm - gm) : 0.0f;
    const float gnorm = expf(sink - gm) + ll * wsc;
    sSc[tid] = wsc / fmaxf(gnorm, 1e-30f);
  }
  __syncthreads();
  {
    const int rr0 = lane >> 2, rr1 = rr0 + 8, cc0 = (lane & 3) * 2, hrow = mt * 16;
    const float f0 = sSc[hrow + rr0], f1 = sSc[hrow + rr1];
    #pragma unroll
    for(int tt = 0; tt < 8; ++tt){
      const int col = 64 * vg + 8 * tt + cc0;
      __half* out0 = ov + (size_t)(r*heads + h0 + hrow + rr0)*512 + col;
      __half* out1 = ov + (size_t)(r*heads + h0 + hrow + rr1)*512 + col;
      *reinterpret_cast<__half2*>(out0) = __halves2half2(HI(accO[tt][0]*f0), HI(accO[tt][1]*f0));
      *reinterpret_cast<__half2*>(out1) = __halves2half2(HI(accO[tt][2]*f1), HI(accO[tt][3]*f1));
    }
  }
}

static cudaError_t hy4_sv3_f16_set_smem_attr(){
  static std::atomic<bool> done{false};
  if(done.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(hy4_mla_sparse_flash_v3_f16kv_kernel),
    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HY4_SV3_F16_SMEM);
  if(e != cudaSuccess) return e;
  done.store(true, std::memory_order_release);
  return cudaSuccess;
}

extern "C" cudaError_t gb_hy4_mla_sparse_flash_v3_f16kv(
  const void* q, const void* ql, const void* sinks, const void* cs, const void* sn,
  const void* pos, const void* q4, const void* sel, const void* meta,
  void* ov, void* k_f16_ws, int rows, int heads, int cap, int sel_stride, int slot, int nkv, void* stream){
  if(rows <= 0 || heads <= 0 || (heads % HY4_MQ_HEAD_BLK) != 0 || nkv <= 0 || nkv > cap || slot < 0)
    return cudaErrorInvalidValue;
  if(!q || !ql || !sinks || !cs || !sn || !pos || !q4 || !sel || !meta || !ov || !k_f16_ws)
    return cudaErrorInvalidValue;
  cudaError_t e = hy4_sv3_f16_set_smem_attr();
  if(e != cudaSuccess) return e;
  cudaStream_t st = (cudaStream_t)stream;
  const uint8_t* q4_slot = (const uint8_t*)q4 + (size_t)slot * cap * 400;
  hy4_sv3_unpack_q4_kv_f16_kernel<<<(nkv + 7) / 8, 256, 0, st>>>(q4_slot, (__half*)k_f16_ws, nkv);
  hy4_mla_sparse_flash_v3_f16kv_kernel<<<dim3(rows, heads / HY4_MQ_HEAD_BLK, 1), 512, HY4_SV3_F16_SMEM, st>>>(
    (const __half*)q, (const __half*)ql, (const float*)sinks, (const float*)cs, (const float*)sn,
    (const int*)pos, (const __half*)k_f16_ws, (const int*)sel, (const int*)meta,
    (__half*)ov, rows, heads, nkv, sel_stride);
  return cudaGetLastError();
}

extern "C" cudaError_t gb_hy4_lt_prewarm(void* stream){
  if(!gbx_cuda::is_sm_10x()) return cudaSuccess;
  cudaFuncAttributes attr = {};
  (void)cudaFuncGetAttributes(&attr, hy4_mla_uk_kernel_tc<true>);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_uk_kernel_tc<false>);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_swa_flash_mq64_kernel);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_sparse_flash_v3_kernel);
  (void)cudaFuncGetAttributes(&attr, hy4_sv3_unpack_q4_kv_f16_kernel);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_sparse_flash_v3_f16kv_kernel);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_uvt_gate_tc);
  (void)cudaFuncGetAttributes(&attr, hy4_mla_gate_epilogue_kernel);
  Hy4LtThread& th = hy4_lt_thread();
  const int kinds[3] = {kHy4LtUk, kHy4LtUkF16, kHy4LtUvt};
  const int hs[2] = {32, 64};
  for(int k : kinds) for(int h : hs) (void)hy4_lt_plan(th, k, h);
  void* tmp = nullptr;
  const size_t a_off = 0, b_off = 14ULL << 20, c_off = 16ULL << 20, tot = 20ULL << 20;
  if(cudaMalloc(&tmp, tot) == cudaSuccess){
    cudaStream_t st = (cudaStream_t)stream;
    (void)cudaMemsetAsync(tmp, 0, tot, st);
    unsigned char* p = static_cast<unsigned char*>(tmp);
    for(int k : kinds) for(int h : hs)
      (void)hy4_lt_strided_gemm(stream, k, h, 16, p + a_off, p + b_off, p + c_off);
    (void)cudaStreamSynchronize(st);
    (void)cudaFree(tmp);
  }
  return cudaSuccess;
}
