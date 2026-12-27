// HY4-Flash geometry-specific helpers. One warp per (row, head) keeps every
// row independent; all arithmetic that affects routing, residuals and norms is FP32.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include "cuda_caps.cuh"

#define HY4_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) return (int)e; } while(0)
#define HI __float2half_rn
#define HB __float2bfloat16_rn
#define FH __half2float
#define FB __bfloat162float

__device__ inline float hy_sig(float x){ return 1.0f/(1.0f+expf(-x)); }
__device__ inline float hy_wsum(float x, int lane){
  for(int d=16;d;d>>=1) x+=__shfl_down_sync(0xffffffffu,x,d);
  return __shfl_sync(0xffffffffu,x,0);
}
__device__ inline float hy_wmax(float x, int lane){
  for(int d=16;d;d>>=1) x=fmaxf(x,__shfl_down_sync(0xffffffffu,x,d));
  return __shfl_sync(0xffffffffu,x,0);
}
__device__ inline void hy_rope(float &a,float &b,float c,float s){ float x=a; a=x*c-b*s; b=x*s+b*c; }

// 4 x __half packed as one 64-bit (uint2) load/store. The pointer must be 8-byte aligned (the callers check
// alignment and fall back to scalar loads otherwise). __half22float2 / __floats2half2_rn are the exact per-element
// conversions FH / HI, so the values are bit-identical to the scalar form.
__device__ __forceinline__ void hy4_ld4_half(const __half* p, float (&v)[4]){
 const uint2 u=__ldg(reinterpret_cast<const uint2*>(p));
 const float2 a=__half22float2(*reinterpret_cast<const __half2*>(&u.x));
 const float2 b=__half22float2(*reinterpret_cast<const __half2*>(&u.y));
 v[0]=a.x; v[1]=a.y; v[2]=b.x; v[3]=b.y;
}
__device__ __forceinline__ void hy4_st4_half(__half* p, const float (&v)[4]){
 const __half2 a=__floats2half2_rn(v[0],v[1]), b=__floats2half2_rn(v[2],v[3]);
 uint2 u;
 u.x=*reinterpret_cast<const uint32_t*>(&a);
 u.y=*reinterpret_cast<const uint32_t*>(&b);
 *reinterpret_cast<uint2*>(p)=u;
}

// SWA ring storage: pre-convert to fp16 at write time. Round fp32 -> bf16 -> fp32, clamp to the fp16 finite range and
// round to fp16 (nearest even): the exact value the old bf16 ring + hy4_flash_bf16x8_to_h conversion produced.
__device__ inline __half hy4_bf16_sat_h(float v){
  const float f = FB(HB(v));
  return __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

extern "C" __global__ void hy4_kv_write_kernel(
 const __half *kv,const float *norm,const float *cs,const float *sn,
 const int *slots,const int *pos,uint8_t *q4,__half *bf,
 int rows,int cap,int window,int ring_stride){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
int p=pos[r],s=slots[r]; if(p<0||p>=cap) return;
__shared__ float red[8];
// Stage the 512 latent halves once into smem with coalesced half2 (uint32) loads; every later read of kv[r*576+0..511]
// sees the exact same bits as the global load, and the second global read of the row is eliminated.
__shared__ __align__(16) __half sKv[512];
const __half* kvr = kv + (size_t)r * 576;
const bool kv_vec = ((reinterpret_cast<uintptr_t>(kvr) & 3u) == 0);
if(kv_vec){
 for(int i=tid;i<256;i+=blockDim.x)
  reinterpret_cast<unsigned*>(sKv)[i]=__ldg(reinterpret_cast<const unsigned*>(kvr)+i);
}else{
 for(int i=tid;i<512;i+=blockDim.x) sKv[i]=kvr[i];
}
__syncthreads();
float sumsq=0;
// Same per-thread ascending order (tid, tid+256) and the same 8-warp tree as legacy -> 0-ULP bit-identical.
for(int i=tid;i<512;i+=blockDim.x){ float x=FH(sKv[i]); sumsq += x*x; }
for(int d=16;d;d>>=1) sumsq += __shfl_down_sync(0xffffffffu,sumsq,d);
if((tid&31)==0) red[tid>>5]=sumsq;
__syncthreads();
if(tid==0){ float v=red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]; red[0]=v; }
__syncthreads();
float rs=rsqrtf(red[0]/512.0f+1e-5f);
if(q4){
 uint8_t *dst=q4+((size_t)s*cap+p)*400;
 int g=tid>>5;
 int lane=tid&31;
 const int kb=g*64+2*lane;
 const float2 kf=__half22float2(*reinterpret_cast<const __half2*>(&sKv[kb]));
 const bool nvec=((reinterpret_cast<uintptr_t>(norm) & 7u)==0);
 float n0,n1;
 if(nvec){ const float2 nf=*reinterpret_cast<const float2*>(norm+kb); n0=nf.x; n1=nf.y; }
 else { n0=norm[kb]; n1=norm[kb+1]; }
 float v0=kf.x*rs*n0;
 float v1=kf.y*rs*n1;
 float mx=hy_wmax(fmaxf(fabsf(v0),fabsf(v1)),lane);
 float sc=mx/7.0f; if(sc==0.0f) sc=1.0f;
 if(lane==0) ((__half*)(dst+256))[g]=HI(sc);
 int a=__float2int_rn(fmaxf(-8.0f,fminf(7.0f,v0/sc)));
 int b=__float2int_rn(fmaxf(-8.0f,fminf(7.0f,v1/sc)));
 dst[g*32+lane]=((a&15)|((b&15)<<4));
 if(tid<32){
   float ra=FH(kvr[512+2*tid]);
   float rb=FH(kvr[512+2*tid+1]);
   hy_rope(ra,rb,cs[p*32+tid],sn[p*32+tid]);
   ((__half*)(dst+272))[2*tid]=HI(ra);
   ((__half*)(dst+272))[2*tid+1]=HI(rb);
 }
}else{
 // SWA ring (F1): a slot holds ring_stride = window + MAX_ROWS rows, so no row of a multi-row batch overwrites a
 // position that an earlier row of the same batch still reads. Full-cap layers pass ring_stride = cap and index p.
 size_t at = ((size_t)s * (size_t)ring_stride + (window > 0 ? (size_t)(p % ring_stride) : (size_t)p)) * 576;
 // Pair-adjacent elements 2*tid, 2*tid+1: each element keeps the exact legacy formula (FH(kv)*rs*norm), and the
 // two results are written as one half2 (4-byte) store when the destination is 4-byte aligned.
 const bool bf_vec = ((reinterpret_cast<uintptr_t>(bf + at) & 3u) == 0);
 for(int pair=tid; pair<256; pair+=blockDim.x){
   const int i0=pair*2, i1=i0+1;
   const float v0=FH(sKv[i0])*rs*norm[i0];
   const float v1=FH(sKv[i1])*rs*norm[i1];
   const __half h0=hy4_bf16_sat_h(v0);
   const __half h1=hy4_bf16_sat_h(v1);
   if(bf_vec){
     const __half2 hh=__halves2half2(h0,h1);
     *reinterpret_cast<unsigned*>(bf + at + i0)=*reinterpret_cast<const unsigned*>(&hh);
   }else{
     bf[at+i0]=h0; bf[at+i1]=h1;
   }
 }
 if(tid<32){
   float a=FH(kvr[512+2*tid]);
   float b=FH(kvr[512+2*tid+1]);
   hy_rope(a,b,cs[p*32+tid],sn[p*32+tid]);
   bf[at+512+2*tid]=hy4_bf16_sat_h(a);
   bf[at+512+2*tid+1]=hy4_bf16_sat_h(b);
 }
}
}

__device__ inline float hy_latent(const uint8_t *row,int c){
int nib=(row[c/2]>>((c&1)*4))&15; if(nib>=8)nib-=16;
return nib*FH(((__half*)(row+256))[c/64]);
}
__device__ inline float hy_key(const uint8_t *q4,const __half *bf,size_t at,int c){
return q4?hy_latent(q4+at,c):FH(bf[at+c]);
}
__device__ inline float hy_rope_key(const uint8_t *q4,const __half *bf,size_t at,int j){
return q4?FH(((__half*)(q4+at+272))[j]):FH(bf[at+512+j]);
}

extern "C" __global__ void hy4_mla_kernel(
 const __half *q,const __half *uk,const __half *uvt,const __half *gate,const float *sinks,
 const float *cs,const float *sn,const int *slots,const int *pos,
 const uint8_t *q4,const __half *bf,const int *sel,const int *meta,
 __half *out,int rows,int heads,int cap,int window,int sel_stride,int ring_stride){
int r=blockIdx.x,h=blockIdx.y,tid=threadIdx.x;
if(r>=rows||h>=heads||tid>=256) return;
int warp=tid>>5, lane=tid&31;
int p=pos[r],s=slots[r];
if(p<0){ out[(r*heads+h)*256+tid]=HI(0); return; }
__shared__ float ql[512],qr[64];
__shared__ float sh_m[8],sh_norm[8],sh_ov[8*512];
const __half* q_row = q + (size_t)(r*heads+h)*256;
for(int c=tid;c<512;c+=256){
 float a=0.0f;
 const __half* uk_col = uk + (size_t)h*192*512 + c;
 for(int d=0;d<192;d++) a=fmaf(FH(q_row[d]),FH(uk_col[d*512]),a);
 ql[c]=a;
}
if(warp==0){
 float a=FH(q_row[192+2*lane]);
 float b=FH(q_row[192+2*lane+1]);
 hy_rope(a,b,cs[p*32+lane],sn[p*32+lane]);
 qr[2*lane]=a;
 qr[2*lane+1]=b;
}
__syncthreads();
float my_ov[16];
#pragma unroll
for(int k=0;k<16;k++) my_ov[k]=0.0f;
float m=-1e30f, norm=0.0f;
int lo=window>0?max(0,p-window+1):0;
bool use_sel=(sel&&meta&&meta[2*r]);
int nkeys=use_sel?meta[2*r+1]:(p-lo+1);
size_t s_ring=(size_t)ring_stride; // SWA ring stride (F1); full-cap layers pass cap
for(int idx=warp;idx<nkeys;idx+=8){
 int keypos=use_sel?sel[r*sel_stride+idx]:(lo+idx);
 size_t at=q4?((size_t)s*cap+keypos)*400:((size_t)s*s_ring+(size_t)(window>0?keypos%ring_stride:keypos))*576;
 float kv_reg[16];
 float part=0.0f;
 #pragma unroll
 for(int k=0;k<16;k++){
  int c=lane+32*k;
  float kv=hy_key(q4,bf,at,c);
  kv_reg[k]=kv;
  part=fmaf(ql[c],kv,part);
 }
 part=fmaf(qr[2*lane],   hy_rope_key(q4,bf,at,2*lane),   part);
 part=fmaf(qr[2*lane+1], hy_rope_key(q4,bf,at,2*lane+1), part);
 float score=hy_wsum(part,lane)*0.0625f;
 float nm=fmaxf(m,score);
 float rescale=expf(m-nm);
 float ev=expf(score-nm);
 norm=norm*rescale+ev;
 m=nm;
 #pragma unroll
 for(int k=0;k<16;k++) my_ov[k]=fmaf(ev,kv_reg[k],my_ov[k]*rescale);
}
if(lane==0){ sh_m[warp]=m; sh_norm[warp]=norm; }
#pragma unroll
for(int k=0;k<16;k++) sh_ov[warp*512+lane+32*k]=my_ov[k];
__syncthreads();
float gm=sinks[h];
#pragma unroll
for(int w=0;w<8;w++) gm=fmaxf(gm,sh_m[w]);
float gnorm=expf(sinks[h]-gm);
float w_scale[8];
#pragma unroll
for(int w=0;w<8;w++){
 float ws=(sh_norm[w]>0.0f)?expf(sh_m[w]-gm):0.0f;
 w_scale[w]=ws;
 gnorm+=sh_norm[w]*ws;
}
for(int c=tid;c<512;c+=256){
 float acc=0.0f;
 #pragma unroll
 for(int w=0;w<8;w++) acc=fmaf(w_scale[w],sh_ov[w*512+c],acc);
 ql[c]=acc;
}
__syncthreads();
float a=0.0f;
const __half* uvt_col = uvt + (size_t)h*512*256 + tid;
for(int c=0;c<512;c++) a=fmaf(ql[c],FH(uvt_col[c*256]),a);
a/=fmaxf(gnorm,1e-30f);
a*=hy_sig(FH(gate[(r*heads+h)*256+tid]));
out[(r*heads+h)*256+tid]=HI(a);
}

// 0-ULP row-invariant multi-row decode chain (rows 1..=8): shared-uk projection, shared-KV attention, shared-uvt epilogue.
// Every row produces the same bits at every row count: the shared-uk projection and the shared-uvt epilogue use a fixed
// K-split order (independent of ROWS), attention keeps the per-warp online softmax key order (idx = 8*t + warp) and the
// 8-warp merge order (w = 0..7). `rows = 1` serial decode and `rows = 8` verify therefore agree 0-ULP per row; rows 2..8
// share weight and KV reads.
// Compile-time ROWS: `acc[ROWS]` lives entirely in registers (STACK: 0, no local-memory traffic). A runtime `rows`
// bound made every inner-loop `acc[r]` a local-memory load/store (STACK: 32, 4.6x slower).
// 2-warp K-split occupancy: 64 threads = 2 warps (`ks = tid >> 5`, `lane = tid & 31`) x 32 lane pairs = 64 columns
// per block (`c = blockIdx.x*64 + 2*lane`, two adjacent columns per thread), grid x = 8 covering 512 output columns.
// Each thread accumulates 96 of the 192 d terms (d = ks*96 .. ks*96+95) for both of its columns into registers; one
// 4-byte half2 weight load per k covers the pair and stays coalesced across the warp (32 x 4 B = 128 B), so each
// column's ascending k fmaf chain is the legacy chain (0-ULP bit-identical). Grid 8 x heads = 256 blocks on 32-head
// layers and 512 on 64-head layers (vs 64/128 before) spreads the 48 SMs evenly; shared partials sPart[2][ROWS][64]
// (<= 4 KiB) plus sQ[ROWS][192] (<= 3 KiB) keep ~7 KiB per CTA.
// The two partials are summed as `p0 + p1` in a fixed ks order that depends only on ks, never on ROWS, so every row
// count (serial rows = 1, verify rows = 2..8) produces the same bits for a row: 100% row-invariant, 0-ULP drafted == serial.
template<int ROWS>
__global__ void hy4_mla_decode_uk_kernel(
 const __half *q,const __half *uk,float *ql,int heads){
int tid=threadIdx.x,h=blockIdx.y;
if(h>=heads||tid>=64) return;
int ks=tid>>5,lane=tid&31;
int c=blockIdx.x*64+lane*2;
__shared__ __half sQ[ROWS][192];
#pragma unroll
for(int r=0;r<ROWS;r++){
 const __half* q_row=q+((size_t)(r*heads+h))*256;
 for(int d=tid;d<192;d+=64) sQ[r][d]=q_row[d];
}
__syncthreads();
float acc[ROWS][2];
#pragma unroll
for(int r=0;r<ROWS;r++){ acc[r][0]=0.0f; acc[r][1]=0.0f; }
const __half* uk_h=uk+(size_t)h*192*512+c;
const int d0=ks*96;
#pragma unroll 4
for(int k=0;k<96;k++){
 const unsigned wv=__ldg(reinterpret_cast<const unsigned*>(uk_h+(size_t)(d0+k)*512));
 __half2 wh;
 *reinterpret_cast<unsigned int*>(&wh)=wv;
 const float w0=FH(__low2half(wh)), w1=FH(__high2half(wh));
 #pragma unroll
 for(int r=0;r<ROWS;r++){
  const float qv=FH(sQ[r][d0+k]);
  acc[r][0]=fmaf(qv,w0,acc[r][0]);
  acc[r][1]=fmaf(qv,w1,acc[r][1]);
 }
}
__shared__ float sPart[2][ROWS][64];
#pragma unroll
for(int r=0;r<ROWS;r++){
 sPart[ks][r][lane*2+0]=acc[r][0];
 sPart[ks][r][lane*2+1]=acc[r][1];
}
__syncthreads();
if(ks==0){
 #pragma unroll
 for(int r=0;r<ROWS;r++){
  ql[((size_t)(r*heads+h))*512+c+0]=sPart[0][r][lane*2+0]+sPart[1][r][lane*2+0];
  ql[((size_t)(r*heads+h))*512+c+1]=sPart[0][r][lane*2+1]+sPart[1][r][lane*2+1];
 }
}
}

__device__ inline void hy4_mla_decode_key(
 const uint8_t *row,bool is_q4,const float *sql,const float *sqr,int lane,
 float *my_ov,float &m,float &l){
float kv_reg[16];
float part=0.0f;
#pragma unroll
for(int k=0;k<16;k++){
 int c=lane+32*k;
 float kv=is_q4?hy_latent(row,c):FH(((__half*)row)[c]);
 kv_reg[k]=kv;
 part=fmaf(sql[c],kv,part);
}
part=fmaf(sqr[2*lane],   is_q4?FH(((__half*)(row+272))[2*lane])   :FH(((__half*)row)[512+2*lane]),   part);
part=fmaf(sqr[2*lane+1], is_q4?FH(((__half*)(row+272))[2*lane+1]) :FH(((__half*)row)[512+2*lane+1]), part);
float score=hy_wsum(part,lane)*0.0625f;
float nm=fmaxf(m,score);
float rescale=expf(m-nm);
float ev=expf(score-nm);
l=l*rescale+ev;
m=nm;
#pragma unroll
for(int k=0;k<16;k++) my_ov[k]=fmaf(ev,kv_reg[k],my_ov[k]*rescale);
}

// Compile-time R (rows per CTA): R = 1 handles SWA (window > 0) and small sparse verify batches; R = 2 fuses two
// dense-prefix sparse rows that share the same slot/lo so one staged KV tile serves both. Templating on R lets the
// R = 1 specialization drop the 2nd ql/rope tile and the 2nd output accumulator: static smem falls from 23,168 B to
// 16,448 B and registers from ~95 to ~52 (4 CTAs/SM = 32 warps/SM instead of 2 CTAs/SM = 16 warps/SM), with no
// runtime R clamping or `rr` bound checks. Per-row math and merge order (idx = 8*t + warp, merge w = 0..7) are
// identical for R = 1 and R = 2, so both specializations are 0-ULP bit-identical per row.
template<int R>
struct Hy4DecodeStageT { float sQl[R][512]; float sQr[R][64]; uint8_t sK[R][8][1152]; };
template<int R>
union Hy4DecodeSmemT { Hy4DecodeStageT<R> stage; float shOv[8][512]; };

template<int R>
__global__ void hy4_mla_decode_attn_kernel(
 const __half *q,const float *ql_in,const float *sinks,
 const float *cs,const float *sn,const int *slots,const int *pos,
 const uint8_t *q4,const __half *bf,const int *sel,const int *meta,
 float *o_out,float *gnorm_out,
 int rows,int heads,int cap,int window,int sel_stride,int ring_stride){
int h=blockIdx.y,tid=threadIdx.x;
if(h>=heads||tid>=256) return;
int warp=tid>>5,lane=tid&31;
int r0=blockIdx.x*R;
if(r0>=rows) return;
__shared__ __align__(16) Hy4DecodeSmemT<R> u;
__shared__ float sM[R][8];
__shared__ float sL[R][8];
int rr_r[R],rr_p[R],rr_s[R],rr_lo[R],rr_nkeys[R],rr_nt[R];
bool rr_valid[R],rr_active[R],rr_use_sel[R];
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=r0+rr;
 bool valid=(r<rows);
 rr_r[rr]=r; rr_valid[rr]=valid;
 int p=valid?pos[r]:-1;
 rr_p[rr]=p;
 bool active=valid&&(p>=0);
 rr_active[rr]=active;
 int s=active?slots[r]:0;
 rr_s[rr]=s;
 int lo=(window>0&&active)?((p-window+1>0)?(p-window+1):0):0;
 rr_lo[rr]=lo;
 bool use_sel=(active&&sel!=nullptr&&meta!=nullptr&&meta[2*r]!=0);
 rr_use_sel[rr]=use_sel;
 int nkeys=0;
 if(active) nkeys=use_sel?meta[2*r+1]:(p-lo+1);
 rr_nkeys[rr]=nkeys;
 rr_nt[rr]=(nkeys>0)?((nkeys+7)/8):0;
}
bool share=false;
if constexpr (R==2)
 share=rr_active[0]&&rr_active[1]&&!rr_use_sel[0]&&!rr_use_sel[1]&&(rr_s[0]==rr_s[1])&&(rr_lo[0]==rr_lo[1]);
// Load each active row's ql (from the uk kernel) and rope query into shared before any o_out write (ql_in may alias
// o_out: each CTA owns disjoint (row, head) slices, so reading its own slices first is safe).
#pragma unroll
for(int rr=0;rr<R;rr++){
 if(!rr_active[rr]) continue;
 int r=rr_r[rr],p=rr_p[rr];
 const float* qrow=ql_in+((size_t)(r*heads+h))*512;
 for(int c=tid;c<512;c+=256) u.stage.sQl[rr][c]=qrow[c];
 if(warp==0){
  const __half* q_row=q+((size_t)(r*heads+h))*256;
  float a=FH(q_row[192+2*lane]);
  float b=FH(q_row[192+2*lane+1]);
  hy_rope(a,b,cs[p*32+lane],sn[p*32+lane]);
  u.stage.sQr[rr][2*lane]=a;
  u.stage.sQr[rr][2*lane+1]=b;
 }
}
__syncthreads();
float my_ov[R][16];
float m[R],l[R];
#pragma unroll
for(int rr=0;rr<R;rr++){
 #pragma unroll
 for(int k=0;k<16;k++) my_ov[rr][k]=0.0f;
 m[rr]=-1e30f; l[rr]=0.0f;
}
int nt_max=rr_nt[0];
if constexpr (R==2)
 if(rr_nt[1]>nt_max) nt_max=rr_nt[1];
const bool is_q4=(q4!=nullptr);
const int nvec=is_q4?25:72;
const size_t s_ring=(size_t)ring_stride;
for(int t=0;t<nt_max;t++){
 // Stage the 8-key tile (keys idx = 8*t + 0..7). When both rows are dense on the same slot/lo, one staged tile
 // serves both rows (2x less KV traffic); otherwise each row gets its own tile buffer.
 bool shared_tile=false;
 if constexpr (R==2){
  if(share){
   shared_tile=true;
   int idx=8*t+warp;
   if(idx<rr_nkeys[0]||idx<rr_nkeys[1]){
    int keypos=rr_lo[0]+idx;
    const uint8_t* src;
    if(is_q4) src=q4+((size_t)rr_s[0]*(size_t)cap+keypos)*400;
    else {
     size_t at=((size_t)rr_s[0]*s_ring+(size_t)(window>0?(keypos%ring_stride):keypos))*576;
     src=(const uint8_t*)bf+at*2;
    }
    uint4* dst=(uint4*)u.stage.sK[0][warp];
    const uint4* s4=(const uint4*)src;
    for(int j=lane;j<nvec;j+=32) dst[j]=s4[j];
   }
  }
 }
 if(!shared_tile){
  #pragma unroll
  for(int rr=0;rr<R;rr++){
   if(!rr_active[rr]||t>=rr_nt[rr]) continue;
   int idx=8*t+warp;
   if(idx>=rr_nkeys[rr]) continue;
   int keypos=rr_use_sel[rr]?sel[(size_t)rr_r[rr]*sel_stride+idx]:(rr_lo[rr]+idx);
   const uint8_t* src;
   if(is_q4) src=q4+((size_t)rr_s[rr]*(size_t)cap+keypos)*400;
   else {
    size_t at=((size_t)rr_s[rr]*s_ring+(size_t)(window>0?(keypos%ring_stride):keypos))*576;
    src=(const uint8_t*)bf+at*2;
   }
   uint4* dst=(uint4*)u.stage.sK[rr][warp];
   const uint4* s4=(const uint4*)src;
   for(int j=lane;j<nvec;j+=32) dst[j]=s4[j];
  }
 }
 __syncthreads();
 if(shared_tile){
  int idx=8*t+warp;
  #pragma unroll
  for(int rr=0;rr<2;rr++){
   if(idx<rr_nkeys[rr])
    hy4_mla_decode_key(u.stage.sK[0][warp],is_q4,u.stage.sQl[rr],u.stage.sQr[rr],lane,my_ov[rr],m[rr],l[rr]);
  }
 }else{
  #pragma unroll
  for(int rr=0;rr<R;rr++){
   if(!rr_active[rr]||t>=rr_nt[rr]) continue;
   int idx=8*t+warp;
   if(idx<rr_nkeys[rr])
    hy4_mla_decode_key(u.stage.sK[rr][warp],is_q4,u.stage.sQl[rr],u.stage.sQr[rr],lane,my_ov[rr],m[rr],l[rr]);
  }
 }
 if(t+1<nt_max) __syncthreads();
}
#pragma unroll
for(int rr=0;rr<R;rr++){
 if(!rr_active[rr]) continue;
 if(lane==0){ sM[rr][warp]=m[rr]; sL[rr][warp]=l[rr]; }
}
__syncthreads();
#pragma unroll
for(int rr=0;rr<R;rr++){
 if(rr_valid[rr]){
  if(!rr_active[rr]){
   for(int c=tid;c<512;c+=256) o_out[((size_t)(rr_r[rr]*heads+h))*512+c]=0.0f;
   if(tid==0) gnorm_out[rr_r[rr]*heads+h]=1.0f;
  }else{
   float gm=sinks[h];
   #pragma unroll
   for(int w=0;w<8;w++) gm=fmaxf(gm,sM[rr][w]);
   float gnorm=expf(sinks[h]-gm);
   float w_scale[8];
   #pragma unroll
   for(int w=0;w<8;w++){
    float ws=(sL[rr][w]>0.0f)?expf(sM[rr][w]-gm):0.0f;
    w_scale[w]=ws;
    gnorm+=sL[rr][w]*ws;
   }
   #pragma unroll
   for(int k=0;k<16;k++) u.shOv[warp][lane+32*k]=my_ov[rr][k];
   __syncthreads();
   for(int c=tid;c<512;c+=256){
    float acc=0.0f;
    #pragma unroll
    for(int w=0;w<8;w++) acc=fmaf(w_scale[w],u.shOv[w][c],acc);
    o_out[((size_t)(rr_r[rr]*heads+h))*512+c]=acc;
   }
   if(tid==0) gnorm_out[rr_r[rr]*heads+h]=gnorm;
  }
 }
 if constexpr (R==2)
  if(rr==0) __syncthreads();
}
}

// Compile-time ROWS: `acc[ROWS]` and `sO[ROWS][512]` are sized per specialization so ptxas keeps the accumulators in
// registers (STACK: 0).
// 4-warp K-split occupancy: 256 threads = 64 output columns (`col = tid & 63`) x 4 K-splits (`ks = tid >> 6`), each
// accumulating 128 of the 512 c terms (c = ks*128 .. ks*128+127) into registers. sPart[4][ROWS][64] (<= 8 KiB)
// plus sO[ROWS][512] (<= 16 KiB) keep <= 24 KiB per CTA, so 256 CTAs x 8 warps = 42.7 warps/SM across 48 SMs
// (4x the old 10.7 warps/SM). sO loads 4x faster with 256 threads. The four partials are summed as
// ((p0 + p1) + p2) + p3 in a fixed ks order that depends only on ks, never on ROWS, so every row count
// (serial rows = 1, verify rows = 2..8) produces the same bits for a row: 100% row-invariant, 0-ULP drafted == serial.
template<int ROWS>
__global__ void hy4_mla_decode_uvt_kernel(
 const float *o_in,const __half *uvt,const __half *gate,const int *pos,const float *gnorm_in,
 __half *out,int heads){
int tid=threadIdx.x,h=blockIdx.y;
if(h>=heads||tid>=256) return;
int ks=tid>>6,col=tid&63;
int outc=blockIdx.x*64+col;
__shared__ float sO[ROWS][512];
#pragma unroll
for(int r=0;r<ROWS;r++){
 const float* src=o_in+((size_t)(r*heads+h))*512;
 for(int c=tid;c<512;c+=256) sO[r][c]=src[c];
}
__syncthreads();
float acc[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++) acc[r]=0.0f;
const __half* uvt_h=uvt+((size_t)h*512*256)+outc;
const int c0=ks*128;
#pragma unroll 4
for(int k=0;k<128;k++){
 float w=FH(__ldg(uvt_h+(size_t)(c0+k)*256));
 #pragma unroll
 for(int r=0;r<ROWS;r++) acc[r]=fmaf(sO[r][c0+k],w,acc[r]);
}
__shared__ float sPart[4][ROWS][64];
#pragma unroll
for(int r=0;r<ROWS;r++) sPart[ks][r][col]=acc[r];
__syncthreads();
if(ks==0){
 #pragma unroll
 for(int r=0;r<ROWS;r++){
  size_t oi=((size_t)(r*heads+h))*256+outc;
  if(pos[r]<0){
   out[oi]=HI(0.0f);
  }else{
   float a=((sPart[0][r][col]+sPart[1][r][col])+sPart[2][r][col])+sPart[3][r][col];
   a/=fmaxf(gnorm_in[r*heads+h],1e-30f);
   a*=hy_sig(FH(gate[oi]));
   out[oi]=HI(a);
  }
 }
}
}

extern "C" __global__ void hy4_post_kernel(__half*x,const float*w,int rows,int heads){
int r=blockIdx.x,h=blockIdx.y; if(r>=rows||h>=heads) return;
int lane=threadIdx.x; if(lane>=32) return;
float ms=0;
for(int i=lane;i<256;i+=32){float a=FH(x[(r*heads+h)*256+i]);ms+=a*a;}
ms=hy_wsum(ms,lane);
float rs=rsqrtf(ms/256.0f+1e-5f);
for(int i=lane;i<256;i+=32){x[(r*heads+h)*256+i]=HI(FH(x[(r*heads+h)*256+i])*rs*w[h*256+i]);}
}

extern "C" __global__ void hy4_rms_kernel(const __half*x,const float*w,__half*y,int n,int dim,float eps){
int r=blockIdx.x; if(r>=n) return;
int tid=threadIdx.x;
__shared__ float red[8];
// Vector path (dim <= 4096, dim % 8 == 0, 16-byte aligned row): stage the row ONCE into smem with uint4 loads, then
// run the exact legacy ascending-`tid + blockDim.x*k` sum and the exact legacy per-element write formula reading
// x from sX (eliminates the 2nd global read of x) with 4-half coalesced stores. Values are exact half copies, so
// the bits are 0-ULP identical to the scalar path. Generic scalar fallback for dim > 4096 or unaligned rows.
__shared__ __align__(16) __half sX[4096];
const __half* xr = x + (size_t)r * dim;
__half* yr = y + (size_t)r * dim;
const bool vec = (dim > 0) && (dim <= 4096) && ((dim & 7) == 0) &&
                 ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
float ms=0;
if(vec){
 const int n8=dim>>3;
 for(int i=tid;i<n8;i+=blockDim.x)
  reinterpret_cast<uint4*>(sX)[i]=reinterpret_cast<const uint4*>(xr)[i];
 __syncthreads();
 for(int i=tid;i<dim;i+=blockDim.x){float a=FH(sX[i]);ms+=a*a;}
}else{
 for(int i=tid;i<dim;i+=blockDim.x){float a=FH(xr[i]);ms+=a*a;}
}
for(int d=16;d;d>>=1) ms+=__shfl_down_sync(0xffffffffu,ms,d);
if((tid&31)==0) red[tid>>5]=ms;
__syncthreads();
if(tid<8){ ms=red[tid]; for(int d=4;d;d>>=1) ms+=__shfl_down_sync(0xff,ms,d); if(tid==0) red[0]=ms;}
__syncthreads();
ms=red[0];
ms=rsqrtf(ms/dim+eps);
if(vec){
 const int n4=dim>>2;
 for(int i4=tid;i4<n4;i4+=blockDim.x){
  const int i=i4<<2;
  const __half h0=HI(FH(sX[i+0])*ms*w[i+0]);
  const __half h1=HI(FH(sX[i+1])*ms*w[i+1]);
  const __half h2=HI(FH(sX[i+2])*ms*w[i+2]);
  const __half h3=HI(FH(sX[i+3])*ms*w[i+3]);
  const __half2 p01=__halves2half2(h0,h1);
  const __half2 p23=__halves2half2(h2,h3);
  uint2 u;
  u.x=*reinterpret_cast<const unsigned*>(&p01);
  u.y=*reinterpret_cast<const unsigned*>(&p23);
  *reinterpret_cast<uint2*>(yr+i)=u;
 }
}else{
 for(int i=tid;i<dim;i+=blockDim.x) yr[i]=HI(FH(xr[i])*ms*w[i]);
}
}

extern "C" __global__ void hy4_embed_f16_kernel(const __nv_bfloat16*t,const int*ids,__half*out,int rows,int hidden,int vocab){
int r=blockIdx.x; if(r>=rows) return;
int id=ids[r];
int tid=threadIdx.x;
for(int i=tid;i<hidden;i+=blockDim.x) out[r*hidden+i]=(id>=0&&id<vocab)?HI(FB(t[id*hidden+i])):HI(0);
}

extern "C" __global__ void hy4_add_f16_kernel(const __half*a,const __half*b,__half*out,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=HI(FH(a[i])+FH(b[i]));}

// DFly2.1 slot scale on the device: out[i] = f16(f32(x[i]) * f32(slot_scale[slot])). The low-rank vector and its
// scaled copy are fp16 (the linear's output); slot_scale is the checkpoint's bf16 per-slot scale. The product of an
// fp16 and a bf16 value is exact in fp32 (11 + 8 significand bits fit 24), so this rounds to fp16 exactly once and
// reproduces the old host f64 multiply-and-round bit for bit. Capture-safe: one block of 128 threads, no host sync.
extern "C" __global__ void hy4_scale_by_slot_kernel(const __half*x,const __nv_bfloat16*slot_scale,__half*out,int n,int slot){
int i=blockIdx.x*blockDim.x+threadIdx.x;
if(i>=n) return;
out[i]=HI(FH(x[i])*FB(slot_scale[slot]));
}

extern "C" __global__ void hy4_add_f32_kernel(const float*a,const float*b,float*out,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=a[i]+b[i];}

extern "C" __global__ void hy4_init_kernel(const __nv_bfloat16*e,float*x,int rows,int hidden){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
for(int idx=tid; idx<4*hidden; idx+=blockDim.x){
 int c=idx/hidden; int i=idx%hidden;
 x[(r*4+c)*hidden+i]=FB(e[r*hidden+i]);
}
}

extern "C" __global__ void hy4_ihc_kernel(const float*x,const float*fn,const float*base,const float*scale,const float*norm,__half*out,float*post,int rows,int hidden,float rms_eps,float hc_eps){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
int hs=4*hidden;
const float*xr=x+(size_t)r*hs;
// Cache the row's stream vector in dynamic shared memory once (hidden <= 3072 fits 49,152 B; the launcher opts the
// kernel into 50,176 B). Every pass below reads this copy instead of global memory; values are exact f32 copies.
extern __shared__ __align__(16) float s_x[];
bool use_smem=(hs>0&&hs<=12288&&((uintptr_t)xr&15u)==0);
if(use_smem){
 const int n4=hs>>2;
 for(int i=tid;i<n4;i+=blockDim.x)
  ((float4*)s_x)[i]=((const float4*)xr)[i];
}
const float* src=use_smem?s_x:xr;
__shared__ float sh[8][9];
__shared__ float sh2[8];
__syncthreads();
// ms
float ms=0;
for(int i=tid;i<hs;i+=blockDim.x){float v=src[i]; ms+=v*v;}
// 8 dots
float dots[8]; for(int c=0;c<8;c++) dots[c]=0;
for(int i=tid;i<hs;i+=blockDim.x){
 float xv=src[i];
 for(int c=0;c<8;c++) dots[c]=fmaf(fn[c*hs+i], xv, dots[c]);
}
// One warp reduction per quantity into sh[warp][0..8], then one barrier and the exact 8-warp tree
// ((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7)): identical association to the legacy serial block reductions.
{
 float v=ms;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh[tid>>5][0]=v;
}
for(int c=0;c<8;c++){
 float v=dots[c];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh[tid>>5][1+c]=v;
}
__syncthreads();
float tot[9];
#pragma unroll
for(int k=0;k<9;k++){
 float a0=(sh[0][k]+sh[4][k])+(sh[2][k]+sh[6][k]);
 float a1=(sh[1][k]+sh[5][k])+(sh[3][k]+sh[7][k]);
 tot[k]=a0+a1;
}
ms=tot[0];
float rs=rsqrtf(ms/hs+rms_eps);
float dd[8];
for(int c=0;c<8;c++) dd[c]=tot[1+c];
float s0=scale[0], s1=scale[1];
float pre[4];
for(int c=0;c<4;c++){
 float a=dd[c]*rs*s0+base[c];
 float b=dd[4+c]*rs*s1+base[4+c];
 pre[c]=hy_sig(a)+hc_eps;
 post[r*4+c]=2.0f*hy_sig(b)+hc_eps;
}
// ms2
float ms2=0;
for(int i=tid;i<hidden;i+=blockDim.x){
 float a=0; for(int c=0;c<4;c++) a=fmaf(pre[c], src[c*hidden+i], a);
 ms2+=a*a;
}
{
 float v=ms2;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh2[tid>>5]=v;
}
__syncthreads();
{
 float a0=(sh2[0]+sh2[4])+(sh2[2]+sh2[6]);
 float a1=(sh2[1]+sh2[5])+(sh2[3]+sh2[7]);
 ms2=a0+a1;
}
float rs2=rsqrtf(ms2/hidden+1e-5f);
for(int i=tid;i<hidden;i+=blockDim.x){
 float a=0; for(int c=0;c<4;c++) a=fmaf(pre[c], src[c*hidden+i], a);
 out[r*hidden+i]=HI(a*rs2*norm[i]);
}
}

// R=4 row-tiled iHC (hidden == 3072, hs == 12288, rows >= 4): one CTA handles up to 4 rows, so `fn` (8 x hs = 384 KiB)
// is read once per 4 rows instead of once per row, and the 4-stream mix `a` is written to dynamic smem (sMix[4][3072],
// 49,152 B) so the 4 streams of `x` are read twice per row, not three times. Every per-row sum uses the same thread
// stride (256), the same ascending i order, the same `ms += v*v` / `fmaf(fn, xv, dots)` expressions and the same
// warp + 8-warp tree association ((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7)) as hy4_ihc_kernel, so each row's post, ms2,
// rs2 and output are 0-ULP bit-identical to the legacy kernel.
// Static smem: sh[4][8][9] (1,152 B) + sh2[4][8] (128 B) = 1,280 B; with dynamic 49,152 B the CTA needs 50,432 B,
// which fits twice in a 101,376 B SM (2 CTAs/SM) when the launcher opts into 50,176 B dynamic smem.
extern "C" __global__ void hy4_ihc_tiled4_kernel(const float*x,const float*fn,const float*base,const float*scale,const float*norm,__half*out,float*post,int rows,int hidden,float rms_eps,float hc_eps){
int b=blockIdx.x*4, tid=threadIdx.x;
int hs=4*hidden;
extern __shared__ __align__(16) float sMix[]; // [4][hidden]
__shared__ float sh[4][8][9];
__shared__ float sh2[4][8];
// Pass 1: ms + 8 projection dots per row, reading fn once and each xr once.
float ms[4];
float dots[4][8];
#pragma unroll
for(int rr=0;rr<4;rr++){
 ms[rr]=0.0f;
 #pragma unroll
 for(int c=0;c<8;c++) dots[rr][c]=0.0f;
}
for(int i=tid;i<hs;i+=256){
 float fv[8];
 #pragma unroll
 for(int c=0;c<8;c++) fv[c]=fn[(size_t)c*hs+i];
 #pragma unroll
 for(int rr=0;rr<4;rr++){
  int r=b+rr; if(r>=rows) continue;
  float xv=x[(size_t)r*hs+i];
  ms[rr]+=xv*xv;
  #pragma unroll
  for(int c=0;c<8;c++) dots[rr][c]=fmaf(fv[c],xv,dots[rr][c]);
 }
}
// Warp reduction per (row, quantity) into sh[rr][warp][0..8].
#pragma unroll
for(int rr=0;rr<4;rr++){
 float v=ms[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh[rr][tid>>5][0]=v;
 #pragma unroll
 for(int c=0;c<8;c++){
  float dv=dots[rr][c];
  for(int d=16;d;d>>=1) dv+=__shfl_down_sync(0xffffffffu,dv,d);
  if((tid&31)==0) sh[rr][tid>>5][1+c]=dv;
 }
}
__syncthreads();
// Exact 8-warp tree per row, then pre/post for that row.
float pre[4][4];
#pragma unroll
for(int rr=0;rr<4;rr++){
 int r=b+rr;
 float tot[9];
 #pragma unroll
 for(int k=0;k<9;k++){
  float a0=(sh[rr][0][k]+sh[rr][4][k])+(sh[rr][2][k]+sh[rr][6][k]);
  float a1=(sh[rr][1][k]+sh[rr][5][k])+(sh[rr][3][k]+sh[rr][7][k]);
  tot[k]=a0+a1;
 }
 float rs=rsqrtf(tot[0]/hs+rms_eps);
 float s0=scale[0], s1=scale[1];
 #pragma unroll
 for(int c=0;c<4;c++){
  float a=tot[1+c]*rs*s0+base[c];
  float bb=tot[5+c]*rs*s1+base[4+c];
  pre[rr][c]=hy_sig(a)+hc_eps;
  if(r<rows) post[r*4+c]=2.0f*hy_sig(bb)+hc_eps;
 }
}
// Pass 2: 4-stream mix into sMix (one read of each xr stream), and ms2.
float ms2[4];
#pragma unroll
for(int rr=0;rr<4;rr++) ms2[rr]=0.0f;
for(int i=tid;i<hidden;i+=256){
 #pragma unroll
 for(int rr=0;rr<4;rr++){
  int r=b+rr; if(r>=rows) continue;
  const float* xr=x+(size_t)r*hs;
  float a=0.0f;
  #pragma unroll
  for(int c=0;c<4;c++) a=fmaf(pre[rr][c], xr[c*hidden+i], a);
  sMix[rr*hidden+i]=a;
  ms2[rr]+=a*a;
 }
}
#pragma unroll
for(int rr=0;rr<4;rr++){
 float v=ms2[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh2[rr][tid>>5]=v;
}
__syncthreads();
#pragma unroll
for(int rr=0;rr<4;rr++){
 int r=b+rr;
 if(r>=rows) continue;
 float a0=(sh2[rr][0]+sh2[rr][4])+(sh2[rr][2]+sh2[rr][6]);
 float a1=(sh2[rr][1]+sh2[rr][5])+(sh2[rr][3]+sh2[rr][7]);
 float rs2=rsqrtf((a0+a1)/hidden+1e-5f);
 for(int i=tid;i<hidden;i+=256)
  out[r*hidden+i]=HI(sMix[rr*hidden+i]*rs2*norm[i]);
}
}

// Fused iHC accumulate + mix for prefill (hidden == 3072): one CTA handles R = 4 consecutive rows with zero dynamic shared memory
// (2 CTAs/SM, <= 128 registers/thread, STACK: 0). Pass 1 reads x, y and the previous post, writes x' = fmaf(post[c], FH(y), x) to
// global x once, and computes the same ms / 8 projection dots as hy4_ihc_tiled4_kernel over that x'. Pass 2 reads x' back from
// x[...]: hidden == 3072 is a multiple of 256, so the element (r, c*hidden + i) a thread reads in pass 2 is the exact element that
// same thread wrote in pass 1 (no cross-thread hazard, no extra barrier, L1-hot). It mixes the four x' streams with the new pre,
// reduces ms2 and writes the normalised out; x is never re-read from DRAM. The same fmaf, thread stride (256), ascending i order,
// dot expressions and warp + 8-warp tree association ((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7)) as hy4_ihc_accum_fast_kernel followed by
// hy4_ihc_tiled4_kernel, so x, out and post are 0-ULP bit-identical to that pair. post is read into registers before the barrier
// that precedes its overwrite, so one buffer serves as both the previous and the new post. Static smem: sh[R][8][9] (1,152 B) +
// sh2[R][8] (128 B) = 1,280 B at R = 4; dynamic 0 B. Every array index is a compile-time-unrolled constant except the stream select
// below, which is an explicit ternary over constant indices so `pp` is never dynamically indexed (STACK: 0).
template <int R>
__global__ void __launch_bounds__(256, 2) hy4_ihc_accum_mix_kernel(float*x,const __half*y,float*post,const float*fn,const float*base,const float*scale,const float*norm,__half*out,int rows,int hidden,float rms_eps,float hc_eps){
const int b=blockIdx.x*R, tid=threadIdx.x;
const int hs=4*hidden;
__shared__ float sh[R][8][9];
__shared__ float sh2[R][8];
float pp[R][4];
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=b+rr;
 #pragma unroll
 for(int c=0;c<4;c++) pp[rr][c]=(r<rows)?post[r*4+c]:0.0f;
}
float ms[R];
float dots[R][8];
#pragma unroll
for(int rr=0;rr<R;rr++){
 ms[rr]=0.0f;
 #pragma unroll
 for(int c=0;c<8;c++) dots[rr][c]=0.0f;
}
for(int i=tid;i<hs;i+=256){
 const int st=(i>=3*hidden)?3:((i>=2*hidden)?2:((i>=hidden)?1:0));
 const int j=i-st*hidden;
 float fv[8];
 #pragma unroll
 for(int c=0;c<8;c++) fv[c]=fn[(size_t)c*hs+i];
 #pragma unroll
 for(int rr=0;rr<R;rr++){
  int r=b+rr; if(r>=rows) continue;
  const float pr=(st==0)?pp[rr][0]:((st==1)?pp[rr][1]:((st==2)?pp[rr][2]:pp[rr][3]));
  float xv=fmaf(pr,FH(y[(size_t)r*hidden+j]),x[(size_t)r*hs+i]);
  x[(size_t)r*hs+i]=xv;
  ms[rr]+=xv*xv;
  #pragma unroll
  for(int c=0;c<8;c++) dots[rr][c]=fmaf(fv[c],xv,dots[rr][c]);
 }
}
// Warp reduction per (row, quantity) into sh[rr][warp][0..8].
#pragma unroll
for(int rr=0;rr<R;rr++){
 float v=ms[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh[rr][tid>>5][0]=v;
 #pragma unroll
 for(int c=0;c<8;c++){
  float dv=dots[rr][c];
  for(int d=16;d;d>>=1) dv+=__shfl_down_sync(0xffffffffu,dv,d);
  if((tid&31)==0) sh[rr][tid>>5][1+c]=dv;
 }
}
__syncthreads();
// Exact 8-warp tree per row, then pre/post for that row.
float pre[R][4];
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=b+rr;
 float tot[9];
 #pragma unroll
 for(int k=0;k<9;k++){
  float a0=(sh[rr][0][k]+sh[rr][4][k])+(sh[rr][2][k]+sh[rr][6][k]);
  float a1=(sh[rr][1][k]+sh[rr][5][k])+(sh[rr][3][k]+sh[rr][7][k]);
  tot[k]=a0+a1;
 }
 float rs=rsqrtf(tot[0]/hs+rms_eps);
 float s0=scale[0], s1=scale[1];
 #pragma unroll
 for(int c=0;c<4;c++){
  float a=tot[1+c]*rs*s0+base[c];
  float bb=tot[5+c]*rs*s1+base[4+c];
  pre[rr][c]=hy_sig(a)+hc_eps;
  if(r<rows) post[r*4+c]=2.0f*hy_sig(bb)+hc_eps;
 }
}
// Pass 2: read x' back from global x and mix the four streams with the new pre, and ms2.
float ms2[R];
#pragma unroll
for(int rr=0;rr<R;rr++) ms2[rr]=0.0f;
for(int i=tid;i<hidden;i+=256){
 #pragma unroll
 for(int rr=0;rr<R;rr++){
  int r=b+rr; if(r>=rows) continue;
  float a=0.0f;
  #pragma unroll
  for(int c=0;c<4;c++) a=fmaf(pre[rr][c],x[(size_t)r*hs+c*hidden+i],a);
  ms2[rr]+=a*a;
 }
}
#pragma unroll
for(int rr=0;rr<R;rr++){
 float v=ms2[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh2[rr][tid>>5]=v;
}
__syncthreads();
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=b+rr;
 if(r>=rows) continue;
 float a0=(sh2[rr][0]+sh2[rr][4])+(sh2[rr][2]+sh2[rr][6]);
 float a1=(sh2[rr][1]+sh2[rr][5])+(sh2[rr][3]+sh2[rr][7]);
 float rs2=rsqrtf((a0+a1)/hidden+1e-5f);
 for(int i=tid;i<hidden;i+=256){
  float a=0.0f;
  #pragma unroll
  for(int c=0;c<4;c++) a=fmaf(pre[rr][c],x[(size_t)r*hs+c*hidden+i],a);
  out[r*hidden+i]=HI(a*rs2*norm[i]);
 }
}
}

// Vectorized (float4 LDG/STG, 64-bit half4 y/out) Fused iHC accumulate + mix for hidden == 3072 (caller checks
// hidden == 3072 and 16-byte alignment of x/fn/norm, 8-byte alignment of y/out; otherwise hy4_ihc_accum_mix_kernel<4>
// is used). One CTA handles R = 8 consecutive rows: every coalesced 16-byte fn load is shared by all 8 rows, halving
// hc_fn traffic per layer vs R = 4, and Pass 1/Pass 2 read/write x as 128-bit float4. hidden == 3072 -> hs/4 = 3072
// float4s = 4 streams x 768 (h4 = hidden/4 = 768), so for each stream st a thread visits k = tid, tid+256, tid+512:
// the exact same (r, st, k) float4 it writes in Pass 1 is the one it reads back in Pass 2 (no cross-thread hazard,
// no extra barrier). Register budget at R = 8: dots[8][8] (64) + xc[8] float4 (32) + ms[8] (8) + fv (4) + ~10
// address/loop regs ~= 118 <= 128 (`__launch_bounds__(256, 2)` -> 2 CTAs/SM), static smem sh[8][8][9] (2,304 B) +
// sh2[8][8] (256 B) = 2,560 B, STACK: 0 (all array indices are compile-time constants after unrolling). The 4-wide
// float4 accumulation changes the per-thread FP32 summation association vs the scalar kernel (<= 1 ULP), but is
// fully deterministic and row-invariant and chunk-invariant: every row's result depends only on its own 3,072 float4
// inputs and the fixed 8-warp tree reduction ((w0+w4)+(w2+w6)) + ((w1+w5)+(w3+w7)).
template <int R>
__global__ void __launch_bounds__(256, 2) hy4_ihc_accum_mix_vec_kernel(float*x,const __half*y,float*post,const float*fn,const float*base,const float*scale,const float*norm,__half*out,int rows,int hidden,float rms_eps,float hc_eps){
const int b=blockIdx.x*R, tid=threadIdx.x;
const int h4=hidden>>2;
const int hs=4*hidden;
const int hs4=hs>>2;
__shared__ float sh[R][8][9];
__shared__ float sh2[R][8];
float4* x4=reinterpret_cast<float4*>(x);
const float4* fn4=reinterpret_cast<const float4*>(fn);
float ms[R];
float dots[R][8];
#pragma unroll
for(int rr=0;rr<R;rr++){
 ms[rr]=0.0f;
 #pragma unroll
 for(int c=0;c<8;c++) dots[rr][c]=0.0f;
}
// Pass 1: st in 0..3, k in [0, h4) float4 chunks (3 per thread for hidden 3072). fn is loaded once per (st, k) and
// shared across all R rows. p = previous post[r*4+st]; read directly (uniform, L1-broadcast) before the barrier
// that precedes the overwrite of post.
#pragma unroll
for(int st=0;st<4;st++){
 const size_t so4=(size_t)st*h4;
 for(int k=tid;k<h4;k+=256){
  const size_t v4=so4+(size_t)k;
  float4 xc[R];
  #pragma unroll
  for(int rr=0;rr<R;rr++){
   const int r=b+rr;
   if(r<rows){
    const size_t xo=(size_t)r*hs4+v4;
    float4 xv=x4[xo];
    float yf[4];
    hy4_ld4_half(y+(size_t)r*hidden+4*(size_t)k,yf);
    const float p=post[r*4+st];
    xv.x=fmaf(p,yf[0],xv.x);
    xv.y=fmaf(p,yf[1],xv.y);
    xv.z=fmaf(p,yf[2],xv.z);
    xv.w=fmaf(p,yf[3],xv.w);
    x4[xo]=xv;
    ms[rr]=fmaf(xv.x,xv.x,ms[rr]);
    ms[rr]=fmaf(xv.y,xv.y,ms[rr]);
    ms[rr]=fmaf(xv.z,xv.z,ms[rr]);
    ms[rr]=fmaf(xv.w,xv.w,ms[rr]);
    xc[rr]=xv;
   }else{
    xc[rr]=make_float4(0.0f,0.0f,0.0f,0.0f);
   }
  }
  #pragma unroll
  for(int c=0;c<8;c++){
   const float4 fv=__ldg(&fn4[(size_t)c*hs4+v4]);
   #pragma unroll
   for(int rr=0;rr<R;rr++){
    if(b+rr<rows){
     float d=dots[rr][c];
     d=fmaf(fv.x,xc[rr].x,d);
     d=fmaf(fv.y,xc[rr].y,d);
     d=fmaf(fv.z,xc[rr].z,d);
     d=fmaf(fv.w,xc[rr].w,d);
     dots[rr][c]=d;
    }
   }
  }
 }
}
// Warp reduction per (row, quantity) into sh[rr][warp][0..8].
#pragma unroll
for(int rr=0;rr<R;rr++){
 float v=ms[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh[rr][tid>>5][0]=v;
 #pragma unroll
 for(int c=0;c<8;c++){
  float dv=dots[rr][c];
  for(int d=16;d;d>>=1) dv+=__shfl_down_sync(0xffffffffu,dv,d);
  if((tid&31)==0) sh[rr][tid>>5][1+c]=dv;
 }
}
__syncthreads();
// Exact 8-warp tree per row, then pre/post for that row.
float pre[R][4];
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=b+rr;
 float tot[9];
 #pragma unroll
 for(int k=0;k<9;k++){
  float a0=(sh[rr][0][k]+sh[rr][4][k])+(sh[rr][2][k]+sh[rr][6][k]);
  float a1=(sh[rr][1][k]+sh[rr][5][k])+(sh[rr][3][k]+sh[rr][7][k]);
  tot[k]=a0+a1;
 }
 float rs=rsqrtf(tot[0]/hs+rms_eps);
 float s0=scale[0], s1=scale[1];
 #pragma unroll
 for(int c=0;c<4;c++){
  float a=tot[1+c]*rs*s0+base[c];
  float bb=tot[5+c]*rs*s1+base[4+c];
  pre[rr][c]=hy_sig(a)+hc_eps;
  if(r<rows) post[r*4+c]=2.0f*hy_sig(bb)+hc_eps;
 }
}
// Pass 2: read x' back as float4 (L1-hot; same thread wrote it) and mix the four streams with the new pre, and ms2.
float ms2[R];
#pragma unroll
for(int rr=0;rr<R;rr++) ms2[rr]=0.0f;
for(int k=tid;k<h4;k+=256){
 #pragma unroll
 for(int rr=0;rr<R;rr++){
  const int r=b+rr; if(r>=rows) continue;
  float4 a=make_float4(0.0f,0.0f,0.0f,0.0f);
  #pragma unroll
  for(int c=0;c<4;c++){
   const float4 xv=x4[(size_t)r*hs4+(size_t)c*h4+(size_t)k];
   a.x=fmaf(pre[rr][c],xv.x,a.x);
   a.y=fmaf(pre[rr][c],xv.y,a.y);
   a.z=fmaf(pre[rr][c],xv.z,a.z);
   a.w=fmaf(pre[rr][c],xv.w,a.w);
  }
  ms2[rr]=fmaf(a.x,a.x,ms2[rr]);
  ms2[rr]=fmaf(a.y,a.y,ms2[rr]);
  ms2[rr]=fmaf(a.z,a.z,ms2[rr]);
  ms2[rr]=fmaf(a.w,a.w,ms2[rr]);
 }
}
#pragma unroll
for(int rr=0;rr<R;rr++){
 float v=ms2[rr];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) sh2[rr][tid>>5]=v;
}
__syncthreads();
const float4* norm4=reinterpret_cast<const float4*>(norm);
#pragma unroll
for(int rr=0;rr<R;rr++){
 int r=b+rr;
 if(r>=rows) continue;
 float a0=(sh2[rr][0]+sh2[rr][4])+(sh2[rr][2]+sh2[rr][6]);
 float a1=(sh2[rr][1]+sh2[rr][5])+(sh2[rr][3]+sh2[rr][7]);
 float rs2=rsqrtf((a0+a1)/hidden+1e-5f);
 for(int k=tid;k<h4;k+=256){
  float4 a=make_float4(0.0f,0.0f,0.0f,0.0f);
  #pragma unroll
  for(int c=0;c<4;c++){
   const float4 xv=x4[(size_t)r*hs4+(size_t)c*h4+(size_t)k];
   a.x=fmaf(pre[rr][c],xv.x,a.x);
   a.y=fmaf(pre[rr][c],xv.y,a.y);
   a.z=fmaf(pre[rr][c],xv.z,a.z);
   a.w=fmaf(pre[rr][c],xv.w,a.w);
  }
  const float4 nv=__ldg(&norm4[k]);
  float o[4];
  o[0]=(a.x*rs2)*nv.x;
  o[1]=(a.y*rs2)*nv.y;
  o[2]=(a.z*rs2)*nv.z;
  o[3]=(a.w*rs2)*nv.w;
  hy4_st4_half(out+(size_t)r*hidden+4*(size_t)k,o);
 }
}
}

extern "C" __global__ void hy4_ihc_accum_kernel(float*x,const __half*y,const float*post,int rows,int hidden){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
for(int idx=tid; idx<4*hidden; idx+=blockDim.x){
 int c=idx/hidden; int i=idx%hidden;
 x[(r*4+c)*hidden+i]=fmaf(post[r*4+c],FH(y[r*hidden+i]),x[(r*4+c)*hidden+i]);
}
}

extern "C" __global__ void hy4_head_kernel(const float*x,const float*fn,const float*base,const float*scale,const float*norm,__half*out,int rows,int hidden,float rms_eps,float hc_eps){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
int hs=4*hidden;
const float*xr=x+r*hs;
__shared__ float red[8];
float ms=0;
for(int i=tid;i<hs;i+=blockDim.x){float v=xr[i]; ms+=v*v;}
for(int d=16;d;d>>=1) ms+=__shfl_down_sync(0xffffffffu,ms,d);
if((tid&31)==0) red[tid>>5]=ms;
__syncthreads();
if(tid<8){ ms=red[tid]; for(int d=4;d;d>>=1) ms+=__shfl_down_sync(0xff,ms,d); if(tid==0) red[0]=ms;}
__syncthreads();
ms=red[0];
__syncthreads();
float rs=rsqrtf(ms/hs+rms_eps);
// 4 dots over hs for each c
float dots[4]; for(int c=0;c<4;c++) dots[c]=0;
for(int i=tid;i<hs;i+=blockDim.x){
 float xv=xr[i];
 for(int c=0;c<4;c++) dots[c]=fmaf(fn[c*hs+i], xv, dots[c]);
}
float dd[4];
for(int c=0;c<4;c++){
 float v=dots[c];
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 dd[c]=red[0];
 __syncthreads();
}
float s0=scale[0];
float p[4];
for(int c=0;c<4;c++) p[c]=hy_sig(dd[c]*rs*s0+base[c])+hc_eps;
// ms2
float ms2=0;
for(int i=tid;i<hidden;i+=blockDim.x){
 float a=0; for(int c=0;c<4;c++) a=fmaf(p[c], xr[c*hidden+i], a);
 ms2+=a*a;
}
{
 float v=ms2;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 ms2=red[0];
}
float rs2=rsqrtf(ms2/hidden+1e-5f);
for(int i=tid;i<hidden;i+=blockDim.x){
 float a=0; for(int c=0;c<4;c++) a=fmaf(p[c], xr[c*hidden+i], a);
 out[r*hidden+i]=HI(a*rs2*norm[i]);
}
}

extern "C" __global__ void hy4_swiglu_kernel(const __half*g,const __half*u,__half*out,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float a=FH(g[i]),b=FH(u[i]);out[i]=HI(a/(1.0f+expf(-a))*b);}

// out = rms_norm(a + b) * norm, vectorized: float4 loads on a, b, norm and 64-bit half4 stores, ONE read of a and b
// (each thread caches up to 3 float4 chunks = 12 floats per operand in registers, 24 registers for hidden <= 3072).
// Caller checks hidden % 4 == 0, 16-byte alignment of a/b/norm and 8-byte alignment of out; otherwise
// hy4_combine_kernel is used. Per-thread FP32 summation order changes by <= 1 ULP vs the scalar kernel, but is fully
// deterministic and row-invariant (each row's result depends only on its own 3,072-float inputs and the fixed
// 8-warp tree reduction).
extern "C" __global__ void hy4_combine_vec_kernel(const float*a,const float*b,const float*norm,__half*out,int rows,int hidden,float eps){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
__shared__ float red[8];
const int h4=hidden>>2;
const float4* a4=reinterpret_cast<const float4*>(a);
const float4* b4=reinterpret_cast<const float4*>(b);
const float4* n4=reinterpret_cast<const float4*>(norm);
float4 av[3], bv[3];
float ms=0.0f;
#pragma unroll
for(int m=0;m<3;m++){
 const int k=tid+m*256;
 if(k<h4){
  av[m]=__ldg(&a4[(size_t)r*h4+k]);
  bv[m]=__ldg(&b4[(size_t)r*h4+k]);
  const float x0=av[m].x+bv[m].x, x1=av[m].y+bv[m].y, x2=av[m].z+bv[m].z, x3=av[m].w+bv[m].w;
  ms=fmaf(x0,x0,ms);
  ms=fmaf(x1,x1,ms);
  ms=fmaf(x2,x2,ms);
  ms=fmaf(x3,x3,ms);
 }
}
for(int d=16;d;d>>=1) ms+=__shfl_down_sync(0xffffffffu,ms,d);
if((tid&31)==0) red[tid>>5]=ms;
__syncthreads();
if(tid<8){ ms=red[tid]; for(int d=4;d;d>>=1) ms+=__shfl_down_sync(0xff,ms,d); if(tid==0) red[0]=ms;}
__syncthreads();
ms=red[0];
float rs=rsqrtf(ms/hidden+eps);
#pragma unroll
for(int m=0;m<3;m++){
 const int k=tid+m*256;
 if(k<h4){
  const float4 nv=__ldg(&n4[k]);
  float o[4];
  o[0]=((av[m].x+bv[m].x)*rs)*nv.x;
  o[1]=((av[m].y+bv[m].y)*rs)*nv.y;
  o[2]=((av[m].z+bv[m].z)*rs)*nv.z;
  o[3]=((av[m].w+bv[m].w)*rs)*nv.w;
  hy4_st4_half(out+(size_t)r*hidden+4*(size_t)k,o);
 }
}
}

// out = rms_norm(a + b) * norm in ONE read of a and b: each thread caches its up-to-12 (a, b) pairs in registers
// (Hy4.1 hidden 1536 = 6 pairs = 12 registers/thread; Hy4.0 hidden 3072 = 12 pairs), accumulates the row mean square,
// then rescales and writes from the cached values. 0-ULP identical to the two-pass version (same i order, same expression).
extern "C" __global__ void hy4_combine_kernel(const float*a,const float*b,const float*norm,__half*out,int rows,int hidden,float eps){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
__shared__ float red[8];
float av[12], bv[12];
float ms=0;
if(hidden<=12*256){
 #pragma unroll
 for(int k=0;k<12;k++){
  const int i=tid+k*256;
  if(i<hidden){
   av[k]=a[r*hidden+i]; bv[k]=b[r*hidden+i];
   const float xv=av[k]+bv[k];
   ms+=xv*xv;
  }
 }
 for(int d=16;d;d>>=1) ms+=__shfl_down_sync(0xffffffffu,ms,d);
 if((tid&31)==0) red[tid>>5]=ms;
 __syncthreads();
 if(tid<8){ ms=red[tid]; for(int d=4;d;d>>=1) ms+=__shfl_down_sync(0xff,ms,d); if(tid==0) red[0]=ms;}
 __syncthreads();
 ms=red[0];
 float rs=rsqrtf(ms/hidden+eps);
 #pragma unroll
 for(int k=0;k<12;k++){
  const int i=tid+k*256;
  if(i<hidden) out[r*hidden+i]=HI((av[k]+bv[k])*rs*norm[i]);
 }
 return;
}
for(int i=tid;i<hidden;i+=blockDim.x){float x=a[r*hidden+i]+b[r*hidden+i];ms+=x*x;}
for(int d=16;d;d>>=1) ms+=__shfl_down_sync(0xffffffffu,ms,d);
if((tid&31)==0) red[tid>>5]=ms;
__syncthreads();
if(tid<8){ ms=red[tid]; for(int d=4;d;d>>=1) ms+=__shfl_down_sync(0xff,ms,d); if(tid==0) red[0]=ms;}
__syncthreads();
ms=red[0];
float rs=rsqrtf(ms/hidden+eps);
for(int i=tid;i<hidden;i+=blockDim.x) out[r*hidden+i]=HI((a[r*hidden+i]+b[r*hidden+i])*rs*norm[i]);
}

extern "C" __global__ void hy4_cast_kernel(const float*x,__half*y,size_t n){size_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=HI(x[i]);}

extern "C" __global__ void hy4_topk_kernel(const float*x,int*ids,float*vals,int rows,int vocab,int count){
int r=blockIdx.x; if(r>=rows) return;
const float*row=x+(size_t)r*vocab;
int*idrow=ids+r*count; float*valrow=vals+r*count;
int tid=threadIdx.x;
__shared__ float sval[256]; __shared__ int sid[256];
for(int k=0;k<count;k++){
 float bestv=-__int_as_float(0x7f800000); int besti=-1;
 for(int j=tid;j<vocab;j+=blockDim.x){
  float v=row[j];
  bool used=false; for(int q=0;q<k;q++) if(idrow[q]==j) used=true;
  if(!used && (besti<0 || v>bestv)){besti=j;bestv=v;}
 }
 sval[tid]=bestv; sid[tid]=besti;
 __syncthreads();
 for(int stride=128;stride>0;stride>>=1){
  if(tid<stride){
   if(sval[tid+stride] > sval[tid]){ sval[tid]=sval[tid+stride]; sid[tid]=sid[tid+stride];}
  }
  __syncthreads();
 }
 if(tid==0){ idrow[k]=sid[0]; valrow[k]=sval[0];}
 __syncthreads();
}
}

extern "C" __global__ void hy4_dfly_residual_kernel(const __half*a,const __half*z,__half*h,__half*carry,int rows,int hidden){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
for(int i=tid;i<hidden;i+=blockDim.x){float v=FH(a[r*hidden+i])+FH(z[r*hidden+i]);carry[r*hidden+i]=HI(v);h[r*hidden+i]=HI(v);}
}

extern "C" __global__ void hy4_fusion_kernel(__half*e,const __half*f,const __nv_bfloat16*gate,int hidden){
for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<hidden;i+=blockDim.x*gridDim.x) e[i]=HI(FH(e[i])+FH(f[i])*FB(gate[i]));
}

extern "C" __global__ void hy4_engram_kernel(float*x,const __half*m,const __nv_bfloat16*kw,const __nv_bfloat16*kb,const __nv_bfloat16*vw,const __nv_bfloat16*vb,const float*nk,const float*nq,const __nv_bfloat16*pre,const __nv_bfloat16*per,const int*alive,int rows,int hidden){
int r=blockIdx.x,c=blockIdx.y; if(r>=rows||c>=4) return; if(!alive[r]) return;
int tid=threadIdx.x;
__shared__ float red[8];
float my_key[12], my_val[12];
float msq=0,msk=0,msv=0;
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden){ my_key[k]=0; my_val[k]=0; continue;}
 float a=FB(kb[c*hidden+i]), v=FB(vb[i]);
 for(int j=0;j<1536;j++){ a=fmaf(FH(m[r*1536+j]), FB(kw[(c*hidden+i)*1536+j]), a); v=fmaf(FH(m[r*1536+j]), FB(vw[i*1536+j]), v);}
 my_key[k]=a; my_val[k]=v;
 msq += x[(r*4+c)*hidden+i]*x[(r*4+c)*hidden+i];
 msk += a*a;
 msv += v*v;
}
// reduce msq
{
 float v=msq;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msq=red[0];
 __syncthreads();
}
// reduce msk
{
 float v=msk;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msk=red[0];
 __syncthreads();
}
// reduce msv
{
 float v=msv;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msv=red[0];
 __syncthreads();
}
float rk=rsqrtf(msk/hidden+1e-5f), rq=rsqrtf(msq/hidden+1e-5f), rv=rsqrtf(msv/hidden+1e-5f);
// partial dot
float pdot=0;
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden) continue;
 pdot += my_key[k]*rk*nk[c*hidden+i]*x[(r*4+c)*hidden+i]*rq*nq[c*hidden+i];
}
{
 float v=pdot;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 pdot=red[0];
}
float dot=pdot*rsqrtf((float)hidden);
float gate=hy_sig(copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot));
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden) continue;
 float v=my_val[k]*rv*FB(pre[i]);
 x[(r*4+c)*hidden+i]+=v*(gate+FB(per[c*hidden+i]));
}
}

extern "C" __global__ void hy4_idx_prev_save_legacy_kernel(const int*slots,const __half*current,__half*prev_current){
int s0=slots[0]; int c=threadIdx.x; if(c>=128) return;
for(int j=0;j<4;j++) prev_current[(s0*4+j)*128+c]=current[(s0*4+j)*128+c];
}

extern "C" __global__ void hy4_index_write_kernel(const __half*x,const __half*tw,const __half*tn,const float*gw,const float*vw,const float*kn,const float*ape,const int*slots,const int*pos,const float*cs,const float*sn,__half*current,__nv_bfloat16*pool,int rows,int hidden,int cap,__half*verify_cur){
int r=blockIdx.x; if(r>=rows) return;
int c=threadIdx.x; if(c>=128) return;
int s=slots[r], p=pos[r], member=p&3;
if (p < 0 || p >= cap) return;
__shared__ float red[4];
__shared__ float sh_pool[128];
float a=0;
for(int j=0;j<hidden;j++) a=fmaf(FH(x[r*hidden+j]), FH(tw[c*hidden+j]), a);
float ms=a*a;
for(int d=16;d;d>>=1) ms += __shfl_down_sync(0xffffffffu, ms, d);
if((c&31)==0) red[c>>5]=ms;
__syncthreads();
if(c==0){ float v=red[0]+red[1]+red[2]+red[3]; red[0]=v; }
__syncthreads();
float rs=rsqrtf(red[0]/128.0f+1e-5f);
__half vproj=HI(a*rs*FH(tn[c]));
current[(s*4+member)*128+c]=vproj;
if(verify_cur) verify_cur[(size_t)r*128+c]=vproj; // this row's projection, for a speculative rollback (F2)
__syncthreads();
if(member!=3) return;
int group=p/4;
float gates[4], vals[4];
float mx=-__int_as_float(0x7f800000);
for(int j=0;j<4;j++){
 float g=0, v=0;
 for(int d=0;d<128;d++){
  float kd=FH(current[(s*4+j)*128+d]);
  g=fmaf(kd, gw[c*128+d], g);
  v=fmaf(kd, vw[c*128+d], v);
 }
 g += ape[j*128+c];
 gates[j]=g; vals[j]=v; mx=fmaxf(mx,g);
}
float sum=0;
for(int j=0;j<4;j++){ gates[j]=expf(gates[j]-mx); sum+=gates[j]; }
float pooled_c=0;
for(int j=0;j<4;j++) pooled_c += gates[j]/sum*vals[j];
sh_pool[c]=pooled_c;
float pm=pooled_c*pooled_c;
for(int d=16;d;d>>=1) pm += __shfl_down_sync(0xffffffffu, pm, d);
if((c&31)==0) red[c>>5]=pm;
__syncthreads();
if(c==0){ float v=red[0]+red[1]+red[2]+red[3]; red[0]=v; }
__syncthreads();
float pr=rsqrtf(red[0]/128.0f+1e-5f);
__syncthreads();
int gpos=group*4;
size_t base=((size_t)s*((cap+3)/4)+group)*128;
if(c<64){
 pool[base+c]=HB(sh_pool[c]*pr*kn[c]);
}
if(c>=64 && c<96){
 int j=c-64;
 int c0=64+2*j;
 int c1=c0+1;
 float a=sh_pool[c0]*pr*kn[c0];
 float b=sh_pool[c1]*pr*kn[c1];
 hy_rope(a,b,cs[gpos*32+j],sn[gpos*32+j]);
 pool[base+c0]=HB(a);
 pool[base+c1]=HB(b);
}
}

extern "C" __global__ void hy4_index_select_kernel(const __half*qr,const __half*qw,const __half*x,const __half*hw,const __nv_bfloat16*pool,const float*cs,const float*sn,const int*slots,const int*pos,float*scores,int*indices,int*meta,int rows,int hidden,int cap){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x; if(tid>=256) return;
int p=pos[r], s=slots[r], groups=p/4;
__shared__ float sh_w[16];
__shared__ float sh_q[16*128];
__shared__ float bval[256];
__shared__ int bid[256];
__shared__ int sh_count;
if(tid==0) meta[2*r]= (p<2048)?0:1;
if(p<2048){
 if(tid==0) meta[2*r+1]=0;
 return;
}
if(tid==0) meta[2*r]=1;
if(tid<16){
 int h=tid;
 float a=0;
 for(int j=0;j<hidden;j++) a=fmaf(FH(x[r*hidden+j]), FH(hw[h*hidden+j]), a);
 sh_w[h]=a*0.0220970869f;
}
for(int m=0;m<8;m++){
 int idx=tid + 256*m;
 if(idx >= 16*128) break;
 int h=idx>>7;
 int c=idx&127;
 float a=0;
 for(int j=0;j<1024;j++) a=fmaf(FH(qr[r*1024+j]), FH(qw[(h*128+c)*1024+j]), a);
 sh_q[idx]=a;
}
__syncthreads();
for(int t=0;t<2;t++){
 int pair=tid*2 + t;
 if(pair >= 512) break;
 int h=pair>>5;
 int j=pair&31;
 int c0=64 + 2*j;
 int base=h*128;
 float a=sh_q[base+c0];
 float b=sh_q[base+c0+1];
 hy_rope(a,b,cs[p*32+j],sn[p*32+j]);
 sh_q[base+c0]=a;
 sh_q[base+c0+1]=b;
}
__syncthreads();
for(int m=0;m<8;m++){
 int idx=tid + 256*m;
 if(idx >= 16*128) break;
 sh_q[idx]=fmaxf(sh_q[idx],0.0f);
}
__syncthreads();
for(int g=tid; g<groups; g+=256){
 float total=0;
 for(int h=0;h<16;h++){
  float dot=0;
  int base=h*128;
  size_t pbase=((size_t)s*((cap+3)/4)+g)*128;
  for(int c=0;c<128;c++) dot += sh_q[base+c] * FB(pool[pbase+c]);
  total += sh_w[h]*dot;
 }
 scores[r*((cap+3)/4)+g]=total;
}
__syncthreads();
if(tid==0){
 sh_count=0;
 for(int j=p&3;j>=0;j--) indices[r*2176 + sh_count++]=p-j;
}
__syncthreads();
for(int rank=0; rank<511 && rank<groups; rank++){
 float bestv=-__int_as_float(0x7f800000);
 int besti=-1;
 for(int g=tid; g<groups; g+=256){
  float v=scores[r*((cap+3)/4)+g];
  if(v > bestv){ bestv=v; besti=g; }
 }
 bval[tid]=bestv; bid[tid]=besti;
 __syncthreads();
 for(int stride=128; stride>0; stride>>=1){
  if(tid < stride){
   if(bval[tid+stride] > bval[tid]){ bval[tid]=bval[tid+stride]; bid[tid]=bid[tid+stride]; }
  }
  __syncthreads();
 }
 int best=bid[0];
 if(best < 0) break;
 if(tid==0){
  scores[r*((cap+3)/4)+best] = -__int_as_float(0x7f800000);
  for(int j=0;j<4 && sh_count<2048;j++) indices[r*2176 + sh_count++]=best*4+j;
 }
 __syncthreads();
}
if(tid==0) meta[2*r+1]=sh_count;
}

extern "C" __global__ void hy4_extend_kernel(const int*src_i,const int*src_m,int*dst_i,int*dst_m,const int*pos,int rows){
int r=blockIdx.x,tid=threadIdx.x; if(r>=rows)return;
int enabled=src_m[0],count=src_m[1];
for(int j=tid;j<count;j+=256) dst_i[r*2176+j]=src_i[j];
if(tid==0){
 int c=count;
 for(int p=pos[r];c<2048&&p>pos[0];p--) dst_i[r*2176+c++]=p;
 dst_m[2*r]=enabled; dst_m[2*r+1]=c;
}
}

extern "C" cudaError_t gb_hy4_index_write(const void*x,const void*tw,const void*tn,const void*gw,const void*vw,const void*kn,const void*ape,const void*slots,const void*pos,const void*cs,const void*sn,void*current,void*pool,void*prev_current,void*verify_cur,int rows,int hidden,int cap,void*stream){
 if((prev_current==nullptr)!=(verify_cur==nullptr) || (verify_cur && rows>16)) return cudaErrorInvalidValue; // rollback pair; <= DECODE_MOE_ROWS verified rows (F2)
 if(prev_current) hy4_idx_prev_save_legacy_kernel<<<1,128,0,(cudaStream_t)stream>>>((const int*)slots,(const __half*)current,(__half*)prev_current);
 hy4_index_write_kernel<<<rows,128,0,(cudaStream_t)stream>>>((const __half*)x,(const __half*)tw,(const __half*)tn,(const float*)gw,(const float*)vw,(const float*)kn,(const float*)ape,(const int*)slots,(const int*)pos,(const float*)cs,(const float*)sn,(__half*)current,(__nv_bfloat16*)pool,rows,hidden,cap,(__half*)verify_cur);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_index_select(const void*qr,const void*qw,const void*x,const void*hw,const void*pool,const void*cs,const void*sn,const void*slots,const void*pos,void*scores,void*indices,void*meta,int rows,int hidden,int cap,void*stream){hy4_index_select_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __half*)qr,(const __half*)qw,(const __half*)x,(const __half*)hw,(const __nv_bfloat16*)pool,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,(float*)scores,(int*)indices,(int*)meta,rows,hidden,cap);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_extend(const void*src_i,const void*src_m,void*dst_i,void*dst_m,const void*pos,int rows,void*stream){hy4_extend_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const int*)src_i,(const int*)src_m,(int*)dst_i,(int*)dst_m,(const int*)pos,rows);return cudaGetLastError();}

extern "C" cudaError_t gb_hy4_kv_write(const void*kv,const void*norm,const void*cs,const void*sn,const void*slots,const void*pos,void*q4,void*bf,int rows,int cap,int window,int ring_stride,void*stream){
 if(ring_stride<=0 || (window>0 && ring_stride<window+rows)) return cudaErrorInvalidValue; // ring = window + batch rows at least (F1)
 hy4_kv_write_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __half*)kv,(const float*)norm,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,(uint8_t*)q4,(__half*)bf,rows,cap,window,ring_stride);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_mla(const void*q,const void*uk,const void*uvt,const void*gate,const void*sinks,const void*cs,const void*sn,const void*slots,const void*pos,const void*q4,const void*bf,const void*sel,const void*meta,void*out,int rows,int heads,int cap,int window,int sel_stride,int ring_stride,void*stream){
 if(ring_stride<=0 || (window>0 && ring_stride<window)) return cudaErrorInvalidValue;
 hy4_mla_kernel<<<dim3(rows,heads),256,0,(cudaStream_t)stream>>>((const __half*)q,(const __half*)uk,(const __half*)uvt,(const __half*)gate,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,(const uint8_t*)q4,(const __half*)bf,(const int*)sel,(const int*)meta,(__half*)out,rows,heads,cap,window,sel_stride,ring_stride);return cudaGetLastError();}
template<int ROWS>
__global__ void __launch_bounds__(256) hy4_mla_decode_uk_b300_kernel(
 const __half* __restrict__ q, const __half* __restrict__ uk, float* __restrict__ ql, int heads){
 constexpr int KS = 8, LANES = 32, CB = 128, K_PER = 24;
 const int tid = threadIdx.x, h = blockIdx.y;
 if(h >= heads) return;
 const int ks = tid >> 5, ln = tid & 31;
 const int bn = blockIdx.x * CB;
 const int c = bn + ln * 4;
 __shared__ __align__(16) float sQ[ROWS][192];
 for(int idx = tid; idx < ROWS * 48; idx += 256){
  const int r = idx / 48, g = idx % 48;
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)(r * heads + h)) * 256) + g);
  __half2 h01, h23; *reinterpret_cast<unsigned*>(&h01) = v.x; *reinterpret_cast<unsigned*>(&h23) = v.y;
  const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
  sQ[r][g * 4 + 0] = f01.x; sQ[r][g * 4 + 1] = f01.y;
  sQ[r][g * 4 + 2] = f23.x; sQ[r][g * 4 + 3] = f23.y;
 }
 __syncthreads();
 float acc[ROWS][4];
 #pragma unroll
 for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
 const int d0 = ks * K_PER;
 const __half* uk_h = uk + ((size_t)h * 192 + d0) * 512 + c;
 #pragma unroll 4
 for(int k = 0; k < K_PER; ++k){
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(uk_h + (size_t)k * 512));
  __half2 w01, w23; *reinterpret_cast<unsigned*>(&w01) = wv.x; *reinterpret_cast<unsigned*>(&w23) = wv.y;
  const float2 f01 = __half22float2(w01), f23 = __half22float2(w23);
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
   const float qv = sQ[r][d0 + k];
   acc[r][0] = fmaf(qv, f01.x, acc[r][0]);
   acc[r][1] = fmaf(qv, f01.y, acc[r][1]);
   acc[r][2] = fmaf(qv, f23.x, acc[r][2]);
   acc[r][3] = fmaf(qv, f23.y, acc[r][3]);
  }
 }
 __shared__ __align__(16) float sPart[KS][ROWS][CB];
 #pragma unroll
 for(int r = 0; r < ROWS; ++r){
  *reinterpret_cast<float4*>(&sPart[ks][r][ln * 4]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
 }
 __syncthreads();
 for(int idx = tid; idx < ROWS * LANES; idx += 256){
  const int r = idx >> 5, l = idx & 31;
  float4 s = *reinterpret_cast<const float4*>(&sPart[0][r][l * 4]);
  #pragma unroll
  for(int k = 1; k < KS; ++k){
   const float4 p = *reinterpret_cast<const float4*>(&sPart[k][r][l * 4]);
   s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
  }
  *reinterpret_cast<float4*>(ql + ((size_t)(r * heads + h)) * 512 + bn + l * 4) = s;
 }
}

// TP4/small-head B300 uk decode: CB=64 (grid = (8, heads) -> 64-128 CTAs for heads=8/16!), 128 threads (8 K-splits x 16 lanes),
// exact same 8 K-split sum order as hy4_mla_decode_uk_b300_kernel (0-ULP identical!).
template<int ROWS>
__global__ void __launch_bounds__(128) hy4_mla_decode_uk_b300_cb64_kernel(
 const __half* __restrict__ q, const __half* __restrict__ uk, float* __restrict__ ql, int heads){
 constexpr int KS = 8, LANES = 16, CB = 64, K_PER = 24;
 const int tid = threadIdx.x, h = blockIdx.y;
 if(h >= heads) return;
 const int ks = tid >> 4, ln = tid & 15;
 const int bn = blockIdx.x * CB;
 const int c = bn + ln * 4;
 __shared__ __align__(16) float sQ[ROWS][192];
 for(int idx = tid; idx < ROWS * 48; idx += 128){
  const int r = idx / 48, g = idx % 48;
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)(r * heads + h)) * 256) + g);
  __half2 h01, h23; *reinterpret_cast<unsigned*>(&h01) = v.x; *reinterpret_cast<unsigned*>(&h23) = v.y;
  const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
  sQ[r][g * 4 + 0] = f01.x; sQ[r][g * 4 + 1] = f01.y;
  sQ[r][g * 4 + 2] = f23.x; sQ[r][g * 4 + 3] = f23.y;
 }
 __syncthreads();
 float acc[ROWS][4];
 #pragma unroll
 for(int r = 0; r < ROWS; ++r){ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }
 const int d0 = ks * K_PER;
 const __half* uk_h = uk + ((size_t)h * 192 + d0) * 512 + c;
 #pragma unroll 4
 for(int k = 0; k < K_PER; ++k){
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(uk_h + (size_t)k * 512));
  __half2 w01, w23; *reinterpret_cast<unsigned*>(&w01) = wv.x; *reinterpret_cast<unsigned*>(&w23) = wv.y;
  const float2 f01 = __half22float2(w01), f23 = __half22float2(w23);
  #pragma unroll
  for(int r = 0; r < ROWS; ++r){
   const float qv = sQ[r][d0 + k];
   acc[r][0] = fmaf(qv, f01.x, acc[r][0]);
   acc[r][1] = fmaf(qv, f01.y, acc[r][1]);
   acc[r][2] = fmaf(qv, f23.x, acc[r][2]);
   acc[r][3] = fmaf(qv, f23.y, acc[r][3]);
  }
 }
 __shared__ __align__(16) float sPart[KS][ROWS][CB];
 #pragma unroll
 for(int r = 0; r < ROWS; ++r){
  *reinterpret_cast<float4*>(&sPart[ks][r][ln * 4]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
 }
 __syncthreads();
 for(int idx = tid; idx < ROWS * LANES; idx += 128){
  const int r = idx >> 4, l = idx & 15;
  float4 s = *reinterpret_cast<const float4*>(&sPart[0][r][l * 4]);
  #pragma unroll
  for(int k = 1; k < KS; ++k){
   const float4 p = *reinterpret_cast<const float4*>(&sPart[k][r][l * 4]);
   s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
  }
  *reinterpret_cast<float4*>(ql + ((size_t)(r * heads + h)) * 512 + bn + l * 4) = s;
 }
}

extern "C" cudaError_t gb_hy4_mla_decode_uk(const void*q,const void*uk,void*ql,int rows,int heads,void*stream){
 if(rows<=0) return cudaSuccess;
 if(rows>8||heads<=0) return cudaErrorInvalidValue;
 const __half*qh=(const __half*)q; const __half*ukh=(const __half*)uk; float*qlf=(float*)ql;
 cudaStream_t st=(cudaStream_t)stream;
 if(gbx_cuda::is_sm_10x()){
  if(heads<=16){
   switch(rows){
    case 1: hy4_mla_decode_uk_b300_cb64_kernel<1><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 2: hy4_mla_decode_uk_b300_cb64_kernel<2><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 3: hy4_mla_decode_uk_b300_cb64_kernel<3><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 4: hy4_mla_decode_uk_b300_cb64_kernel<4><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 5: hy4_mla_decode_uk_b300_cb64_kernel<5><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 6: hy4_mla_decode_uk_b300_cb64_kernel<6><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 7: hy4_mla_decode_uk_b300_cb64_kernel<7><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    case 8: hy4_mla_decode_uk_b300_cb64_kernel<8><<<dim3(8,heads),128,0,st>>>(qh,ukh,qlf,heads); break;
    default: return cudaErrorInvalidValue;
   }
   return cudaGetLastError();
  }
  switch(rows){
   case 1: hy4_mla_decode_uk_b300_kernel<1><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 2: hy4_mla_decode_uk_b300_kernel<2><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 3: hy4_mla_decode_uk_b300_kernel<3><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 4: hy4_mla_decode_uk_b300_kernel<4><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 5: hy4_mla_decode_uk_b300_kernel<5><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 6: hy4_mla_decode_uk_b300_kernel<6><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 7: hy4_mla_decode_uk_b300_kernel<7><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   case 8: hy4_mla_decode_uk_b300_kernel<8><<<dim3(4,heads),256,0,st>>>(qh,ukh,qlf,heads); break;
   default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
 }
 switch(rows){
  case 1: hy4_mla_decode_uk_kernel<1><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 2: hy4_mla_decode_uk_kernel<2><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 3: hy4_mla_decode_uk_kernel<3><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 4: hy4_mla_decode_uk_kernel<4><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 5: hy4_mla_decode_uk_kernel<5><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 6: hy4_mla_decode_uk_kernel<6><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 7: hy4_mla_decode_uk_kernel<7><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  case 8: hy4_mla_decode_uk_kernel<8><<<dim3(8,heads),64,0,st>>>(qh,ukh,qlf,heads); break;
  default: return cudaErrorInvalidValue;
 }
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_mla_decode_attn(const void*q,const void*ql,const void*sinks,const void*cs,const void*sn,const void*slots,const void*pos,const void*q4,const void*bf,const void*sel,const void*meta,void*o_out,void*gnorm_out,int rows,int heads,int cap,int window,int sel_stride,int ring_stride,void*stream){
 if(rows<=0) return cudaSuccess;
 if(rows>8||heads<=0||ring_stride<=0||(window>0&&ring_stride<window)) return cudaErrorInvalidValue;
 // R = 1 for SWA (window > 0, where consecutive verify tokens have different `lo` so tiles are never shared) and for
 // small sparse batches (rows * heads <= 128): cuts smem (23,168 -> 16,448 B) and regs (~95 -> ~52), doubling CTA
 // count and occupancy. R = 2 only for sparse (window == 0) large batches, where a shared dense-prefix tile halves
 // KV traffic. Both are 0-ULP identical per row.
 const bool r1=(window>0)||(rows*heads<=128);
 cudaStream_t st=(cudaStream_t)stream;
 if(r1){
  hy4_mla_decode_attn_kernel<1><<<dim3(rows,heads),256,0,st>>>((const __half*)q,(const float*)ql,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,(const uint8_t*)q4,(const __half*)bf,(const int*)sel,(const int*)meta,(float*)o_out,(float*)gnorm_out,rows,heads,cap,window,sel_stride,ring_stride);
  }else{
  hy4_mla_decode_attn_kernel<2><<<dim3((rows+1)/2,heads),256,0,st>>>((const __half*)q,(const float*)ql,(const float*)sinks,(const float*)cs,(const float*)sn,(const int*)slots,(const int*)pos,(const uint8_t*)q4,(const __half*)bf,(const int*)sel,(const int*)meta,(float*)o_out,(float*)gnorm_out,rows,heads,cap,window,sel_stride,ring_stride);
 }
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_mla_decode_uvt(const void*o_in,const void*uvt,const void*gate,const void*pos,const void*gnorm_in,void*out,int rows,int heads,void*stream){
 if(rows<=0) return cudaSuccess;
 if(rows>8||heads<=0) return cudaErrorInvalidValue;
 const float*oin=(const float*)o_in; const __half*uvth=(const __half*)uvt; const __half*gateh=(const __half*)gate;
 const int*posi=(const int*)pos; const float*gnormf=(const float*)gnorm_in; __half*outh=(__half*)out;
 cudaStream_t st=(cudaStream_t)stream;
 switch(rows){
  case 1: hy4_mla_decode_uvt_kernel<1><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 2: hy4_mla_decode_uvt_kernel<2><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 3: hy4_mla_decode_uvt_kernel<3><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 4: hy4_mla_decode_uvt_kernel<4><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 5: hy4_mla_decode_uvt_kernel<5><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 6: hy4_mla_decode_uvt_kernel<6><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 7: hy4_mla_decode_uvt_kernel<7><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  case 8: hy4_mla_decode_uvt_kernel<8><<<dim3(4,heads),256,0,st>>>(oin,uvth,gateh,posi,gnormf,outh,heads); break;
  default: return cudaErrorInvalidValue;
 }
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_post(void*x,const void*w,int rows,int heads,void*stream){hy4_post_kernel<<<dim3(rows,heads),32,0,(cudaStream_t)stream>>>((__half*)x,(const float*)w,rows,heads);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_rmsnorm(const void*x,const void*w,void*y,int n,int dim,float eps,void*stream){hy4_rms_kernel<<<n,256,0,(cudaStream_t)stream>>>((const __half*)x,(const float*)w,(__half*)y,n,dim,eps);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_embed_f16(const void*t,const void*ids,void*out,int rows,int hidden,int vocab,void*stream){hy4_embed_f16_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)t,(const int*)ids,(__half*)out,rows,hidden,vocab);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_add_f16(const void*a,const void*b,void*out,size_t n,void*stream){hy4_add_f16_kernel<<<((n+255)/256),256,0,(cudaStream_t)stream>>>((const __half*)a,(const __half*)b,(__half*)out,n);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_scale_bf16_by_slot(const void*x,const void*slot_scale,void*out,int n,int slot,void*stream){if(n<=0||slot<0) return cudaErrorInvalidValue; hy4_scale_by_slot_kernel<<<((n+127)/128),128,0,(cudaStream_t)stream>>>((const __half*)x,(const __nv_bfloat16*)slot_scale,(__half*)out,n,slot);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_add_f32(const void*a,const void*b,void*out,size_t n,void*stream){hy4_add_f32_kernel<<<((n+255)/256),256,0,(cudaStream_t)stream>>>((const float*)a,(const float*)b,(float*)out,n);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_init(const void*e,void*x,int rows,int hidden,void*stream){hy4_init_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)e,(float*)x,rows,hidden);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_ihc(const void*x,const void*fn,const void*base,const void*scale,const void*norm,void*out,void*post,int rows,int hidden,float re,float he,void*stream){
 if(rows<=0) return cudaSuccess;
 const int hs=4*hidden;
 // rows >= 4 at hidden == 3072 (hs == 12288): R=4 row-tiled kernel shares the 384 KiB fn read and the xr reads across
 // 4 rows. Static smem is 1,280 B (sh[4][8][9] + sh2[4][8]) and dynamic is 49,152 B (sMix[4][3072]) = 50,432 B.
 if(rows>=4 && hidden==3072){
  const int dyn4=(int)(4*(size_t)hidden*sizeof(float));
  if(dyn4+1280>48*1024){
   static bool tiled_attr_set=false; // idempotent; a host race sets the same value twice
   if(!tiled_attr_set){
    cudaError_t e=cudaFuncSetAttribute(hy4_ihc_tiled4_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,50176);
    if(e!=cudaSuccess) return e;
    tiled_attr_set=true;
   }
  }
  hy4_ihc_tiled4_kernel<<<(rows+3)/4,256,dyn4,(cudaStream_t)stream>>>((const float*)x,(const float*)fn,(const float*)base,(const float*)scale,(const float*)norm,(__half*)out,(float*)post,rows,hidden,re,he);
  return cudaGetLastError();
 }
 const bool cache=(hidden>0)&&(hs<=12288)&&((reinterpret_cast<uintptr_t>(x)&15u)==0);
 const int dyn=cache?(int)(hs*sizeof(float)):0;
 // Static smem below is 320 B (sh[8][9] + sh2[8]); opt in past the 48 KiB default when the cached row is added.
 if(dyn+320>48*1024){
  static bool attr_set=false; // idempotent; a host race sets the same value twice
  if(!attr_set){
   cudaError_t e=cudaFuncSetAttribute(hy4_ihc_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,50176);
   if(e!=cudaSuccess) return e;
   attr_set=true;
  }
 }
 hy4_ihc_kernel<<<rows,256,dyn,(cudaStream_t)stream>>>((const float*)x,(const float*)fn,(const float*)base,(const float*)scale,(const float*)norm,(__half*)out,(float*)post,rows,hidden,re,he);
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_ihc_accum(void*x,const void*y,const void*post,int rows,int hidden,void*stream){hy4_ihc_accum_kernel<<<rows,256,0,(cudaStream_t)stream>>>((float*)x,(const __half*)y,(const float*)post,rows,hidden);return cudaGetLastError();}
// Fused accumulate + mix (hy4_ihc_accum_mix_vec_kernel<4> when aligned, scalar hy4_ihc_accum_mix_kernel<4> fallback):
// hidden == 3072 only, rows >= 1. Vector path: grid ceil(rows / 4), 256 threads, 0 dynamic smem -> R = 4
// rows/CTA avoids the R = 8 STACK:96 spill while keeping 16-byte float4 LDG/STG on x/fn/norm and 64-bit half4 on y/out, 2 CTAs/SM, STACK:0.
extern "C" cudaError_t gb_hy4_ihc_accum_mix(void*x,const void*y,void*post,const void*fn,const void*base,const void*scale,const void*norm,void*out,int rows,int hidden,float re,float he,void*stream){
 if(rows<=0) return cudaSuccess;
 if(hidden!=3072) return cudaErrorInvalidValue;
 const bool vec=((reinterpret_cast<uintptr_t>(x)&15u)==0)&&((reinterpret_cast<uintptr_t>(fn)&15u)==0)&&((reinterpret_cast<uintptr_t>(norm)&15u)==0)&&((reinterpret_cast<uintptr_t>(y)&7u)==0)&&((reinterpret_cast<uintptr_t>(out)&7u)==0);
 if(vec){
  hy4_ihc_accum_mix_vec_kernel<4><<<(unsigned)((rows+3)/4),256,0,(cudaStream_t)stream>>>((float*)x,(const __half*)y,(float*)post,(const float*)fn,(const float*)base,(const float*)scale,(const float*)norm,(__half*)out,rows,hidden,re,he);
 }else{
  hy4_ihc_accum_mix_kernel<4><<<(unsigned)((rows+3)/4),256,0,(cudaStream_t)stream>>>((float*)x,(const __half*)y,(float*)post,(const float*)fn,(const float*)base,(const float*)scale,(const float*)norm,(__half*)out,rows,hidden,re,he);
 }
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_head(const void*x,const void*fn,const void*base,const void*scale,const void*norm,void*out,int rows,int hidden,float re,float he,void*stream){hy4_head_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const float*)x,(const float*)fn,(const float*)base,(const float*)scale,(const float*)norm,(__half*)out,rows,hidden,re,he);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_swiglu(const void*g,const void*u,void*out,size_t n,void*stream){hy4_swiglu_kernel<<<((n+255)/256),256,0,(cudaStream_t)stream>>>((const __half*)g,(const __half*)u,(__half*)out,n);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_combine(const void*a,const void*b,const void*norm,void*out,int rows,int hidden,float eps,void*stream){
 if(rows>0&&(hidden&3)==0&&hidden<=3072&&((reinterpret_cast<uintptr_t>(a)&15u)==0)&&((reinterpret_cast<uintptr_t>(b)&15u)==0)&&((reinterpret_cast<uintptr_t>(norm)&15u)==0)&&((reinterpret_cast<uintptr_t>(out)&7u)==0)){
  hy4_combine_vec_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const float*)a,(const float*)b,(const float*)norm,(__half*)out,rows,hidden,eps);
 }else{
  hy4_combine_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const float*)a,(const float*)b,(const float*)norm,(__half*)out,rows,hidden,eps);
 }
 return cudaGetLastError();
}
extern "C" cudaError_t gb_hy4_cast(const void*x,void*y,size_t n,void*stream){hy4_cast_kernel<<<((n+255)/256),256,0,(cudaStream_t)stream>>>((const float*)x,(__half*)y,n);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_topk(const void*x,void*ids,void*vals,int rows,int vocab,int count,void*stream){hy4_topk_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const float*)x,(int*)ids,(float*)vals,rows,vocab,count);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_dfly_residual(const void*a,const void*z,void*h,void*carry,int rows,int hidden,void*stream){hy4_dfly_residual_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __half*)a,(const __half*)z,(__half*)h,(__half*)carry,rows,hidden);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_fusion(void*e,const void*f,const void*gate,int hidden,void*stream){hy4_fusion_kernel<<<1,256,0,(cudaStream_t)stream>>>((__half*)e,(const __half*)f,(const __nv_bfloat16*)gate,hidden);return cudaGetLastError();}
extern "C" cudaError_t gb_hy4_engram(void*x,const void*m,const void*kw,const void*kb,const void*vw,const void*vb,const void*nk,const void*nq,const void*pre,const void*per,const void*alive,int rows,int hidden,void*stream){hy4_engram_kernel<<<dim3(rows,4),256,0,(cudaStream_t)stream>>>((float*)x,(const __half*)m,(const __nv_bfloat16*)kw,(const __nv_bfloat16*)kb,(const __nv_bfloat16*)vw,(const __nv_bfloat16*)vb,(const float*)nk,(const float*)nq,(const __nv_bfloat16*)pre,(const __nv_bfloat16*)per,(const int*)alive,rows,hidden);return cudaGetLastError();}

extern "C" __global__ void hy4_route_select_kernel(const __half*logits,const float*bias,int*pick,float*wts,float scale,int rows,int n_group,int topk_group,int topk){
int r=blockIdx.x; if(r>=rows) return;
int tid=threadIdx.x;
const int NUM_EXPERTS=512;
int group_size=NUM_EXPERTS/n_group;
// shared
__shared__ float s_sig[512];
__shared__ float s_choice[512];
__shared__ float s_gscore[64];
__shared__ int s_gmask[64];
__shared__ float s_sval[256];
__shared__ int s_sid[256];
// compute sig/choice
for(int e=tid; e<NUM_EXPERTS; e+=blockDim.x){ float l=FH(logits[r*NUM_EXPERTS+e]); float sg=hy_sig(l); s_sig[e]=sg; s_choice[e]=sg+bias[e]; }
__syncthreads();
if (topk_group < n_group) {
 if (tid == 0) {
  for (int g = 0; g < n_group; g++) {
   float m1 = -1e30f, m2 = -1e30f;
   for (int e = g * group_size; e < (g + 1) * group_size; e++) {
    float v = s_choice[e];
    if (v > m1) { m2 = m1; m1 = v; }
    else if (v > m2) { m2 = v; }
   }
   s_gscore[g] = m1 + m2;
   s_gmask[g] = 0;
  }
  for (int t = 0; t < topk_group; t++) {
   int best = -1; float bv = -1e30f;
   for (int g = 0; g < n_group; g++) if (!s_gmask[g] && (best < 0 || s_gscore[g] > bv)) { best = g; bv = s_gscore[g]; }
   if (best >= 0) s_gmask[best] = 1;
  }
 }
 __syncthreads();
 for (int e = tid; e < NUM_EXPERTS; e += blockDim.x) {
  int g = e / group_size;
  s_choice[e] = s_gmask[g] ? s_choice[e] : -1e30f;
 }
 __syncthreads();
}
// pick topk
int* prow=pick+r*topk;
for(int k=0;k<topk;k++){
 float bestv=-1e30f; int besti=-1;
 for(int e=tid; e<NUM_EXPERTS; e+=blockDim.x){
  float v=s_choice[e];
  bool used=false; for(int q=0;q<k;q++) if(prow[q]==e) used=true;
  if(!used && (besti<0 || v>bestv)){besti=e;bestv=v;}
 }
 s_sval[tid]=bestv; s_sid[tid]=besti;
 __syncthreads();
 for(int stride=128;stride>0;stride>>=1){
  if(tid<stride){
   if(s_sval[tid+stride] > s_sval[tid]){ s_sval[tid]=s_sval[tid+stride]; s_sid[tid]=s_sid[tid+stride];}
  }
  __syncthreads();
 }
 if(tid==0){ prow[k]=s_sid[0]; }
 __syncthreads();
}
// weights
if(tid==0){
 float sum=0;
 for(int k=0;k<topk;k++){ int e=prow[k]; if(e>=0) sum += s_sig[e]; }
 float inv=1.0f/(sum+1e-20f);
 for(int k=0;k<topk;k++){ int e=prow[k]; float w=0; if(e>=0) w=(s_sig[e]*inv)*scale; wts[r*topk+k]=w; }
}
}

extern "C" cudaError_t gb_hy4_route_select(const void*logits,const void*bias,void*pick,void*wts,float scale,int rows,int n_group,int topk_group,int topk,void*stream){
 hy4_route_select_kernel<<<rows,256,0,(cudaStream_t)stream>>>((const __half*)logits,(const float*)bias,(int*)pick,(float*)wts,scale,rows,n_group,topk_group,topk);
 return cudaGetLastError();
}

extern "C" __global__ void hy4_engram_epilogue_kernel(float*x,const float*eng_k,const float*eng_v,const __nv_bfloat16*kb,const __nv_bfloat16*vb,const float*nk,const float*nq,const __nv_bfloat16*pre,const __nv_bfloat16*per,const int*alive,int rows,int hidden){
int r=blockIdx.x,c=blockIdx.y; if(r>=rows||c>=4) return; if(!alive[r]) return;
int tid=threadIdx.x;
__shared__ float red[8];
float my_key[12], my_val[12];
float msq=0,msk=0,msv=0;
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden){ my_key[k]=0; my_val[k]=0; continue;}
 float key=eng_k[(r*4+c)*hidden+i];
 float val=eng_v[r*hidden+i]+FB(vb[i]);
 float kbv=FB(kb[c*hidden+i]);
 // key already includes bias from GEMM? GEMM y = x @ w^T, no bias; add bias here
 key += kbv;
 my_key[k]=key; my_val[k]=val;
 msq += x[(r*4+c)*hidden+i]*x[(r*4+c)*hidden+i];
 msk += key*key;
 msv += val*val;
}
// reduce msq
{
 float v=msq;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msq=red[0];
 __syncthreads();
}
// reduce msk
{
 float v=msk;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msk=red[0];
 __syncthreads();
}
// reduce msv
{
 float v=msv;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 msv=red[0];
 __syncthreads();
}
float rk=rsqrtf(msk/hidden+1e-5f), rq=rsqrtf(msq/hidden+1e-5f), rv=rsqrtf(msv/hidden+1e-5f);
float pdot=0;
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden) continue;
 pdot += my_key[k]*rk*nk[c*hidden+i]*x[(r*4+c)*hidden+i]*rq*nq[c*hidden+i];
}
{
 float v=pdot;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
 if((tid&31)==0) red[tid>>5]=v;
 __syncthreads();
 if(tid<8){ v=red[tid]; for(int d=4;d;d>>=1) v+=__shfl_down_sync(0xff,v,d); if(tid==0) red[0]=v;}
 __syncthreads();
 pdot=red[0];
}
float dot=pdot*rsqrtf((float)hidden);
float gate=hy_sig(copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot));
for(int k=0;k<12;k++){
 int i=tid+k*256;
 if(i>=hidden) continue;
 float v=my_val[k]*rv*FB(pre[i]);
 x[(r*4+c)*hidden+i]+=v*(gate+FB(per[c*hidden+i]));
}
}

extern "C" cudaError_t gb_hy4_engram_epilogue(void*x,const void*eng_k,const void*eng_v,const void*kb,const void*vb,const void*nk,const void*nq,const void*pre,const void*per,const void*alive,int rows,int hidden,void*stream){
 hy4_engram_epilogue_kernel<<<dim3(rows,4),256,0,(cudaStream_t)stream>>>((float*)x,(const float*)eng_k,(const float*)eng_v,(const __nv_bfloat16*)kb,(const __nv_bfloat16*)vb,(const float*)nk,(const float*)nq,(const __nv_bfloat16*)pre,(const __nv_bfloat16*)per,(const int*)alive,rows,hidden);
 return cudaGetLastError();
}

// GPU-resident Engram gather + E4M3 dequant + BF16 round + per-head RMSNorm -> F16.
// Bit-for-bit equivalent to Rust `engram::dequant_row` + `engram::normalise_engram_bf16`.
__device__ __forceinline__ float hy4_e4m3_to_f32(uint8_t bits) {
    const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
    const int exp = (int)((bits >> 3) & 0x0Fu);
    const int man = (int)(bits & 0x07u);
    if (exp == 0) {
        return sign * ((float)man * 0.125f * 0.015625f);
    }
    if (exp == 15 && man == 7) {
        return __int_as_float(0x7fc00000);
    }
    const float mant = 1.0f + (float)man * 0.125f;
    return sign * ldexpf(mant, exp - 7);
}

__device__ __forceinline__ uint16_t hy4_f32_to_bf16_rn(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x0040u);
    const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding) >> 16);
}

extern "C" __global__ void hy4_engram_gather_norm_kernel(
    const uint8_t* __restrict__ table_q,
    const void* __restrict__ table_scale,
    int scale_is_f32,
    const float* __restrict__ gammas,
    const uint32_t* __restrict__ row_ids,
    __half* __restrict__ out_f16,
    int rows) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x;  // 0..95 (3 warps)
    if (r >= rows || h >= 16 || j >= 96) return;

    const uint32_t rid = row_ids[(size_t)r * 16 + h];
    float scale;
    if (scale_is_f32) {
        scale = static_cast<const float*>(table_scale)[rid];
    } else {
        const uint16_t sb = static_cast<const uint16_t*>(table_scale)[rid];
        scale = __uint_as_float((uint32_t)sb << 16);
    }
    const uint8_t q = table_q[(size_t)rid * 96 + j];
    const uint16_t bf = hy4_f32_to_bf16_rn(hy4_e4m3_to_f32(q) * scale);
    const float x = __uint_as_float((uint32_t)bf << 16);

    float sq = x * x;
    const int lane = j & 31;
    const int warp = j >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
    __shared__ float wsum[3];
    if (lane == 0) wsum[warp] = sq;
    __syncthreads();
    const float ms = (wsum[0] + wsum[1] + wsum[2]) / 96.0f;
    const float rstd = 1.0f / sqrtf(ms + 1.1920929e-7f);
    const float y = x * rstd * gammas[h * 96 + j];
    out_f16[((size_t)r * 16 + h) * 96 + j] = __float2half_rn(y);
}

extern "C" cudaError_t gb_hy4_engram_gather_norm(
    const void* table_q, const void* table_scale, int scale_is_f32,
    const void* gammas, const void* row_ids, void* out_f16, int rows, void* stream) {
    if (rows <= 0) return cudaSuccess;
    hy4_engram_gather_norm_kernel<<<dim3((unsigned)rows, 16), 96, 0, (cudaStream_t)stream>>>(
        static_cast<const uint8_t*>(table_q), table_scale, scale_is_f32,
        static_cast<const float*>(gammas), static_cast<const uint32_t*>(row_ids),
        static_cast<__half*>(out_f16), rows);
    return cudaGetLastError();
}
