//! Geometry-specific HY4-Flash kernels (4-stream iHC, Q4/SWA MLA and Engram).
#![allow(clippy::too_many_arguments)]

use crate::rt::{CudaError, Stream};
use std::ffi::c_void;
use std::os::raw::{c_float, c_int};
type Result<T> = std::result::Result<T, CudaError>;

crate::launchers! {
    pub fn gb_hy4_index_write(x:*const c_void,tw:*const c_void,tn:*const c_void,gw:*const c_void,vw:*const c_void,kn:*const c_void,ape:*const c_void,slots:*const c_void,pos:*const c_void,cs:*const c_void,sn:*const c_void,current:*mut c_void,pool:*mut c_void,prev_current:*mut c_void,verify_cur:*mut c_void,rows:c_int,hidden:c_int,cap:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_route_select(logits:*const c_void,bias:*const c_void,pick:*mut c_void,wts:*mut c_void,scale:c_float,rows:c_int,n_group:c_int,topk_group:c_int,topk:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_route_select_fast(logits:*const c_void,bias:*const c_void,pick:*mut c_void,wts:*mut c_void,scale:c_float,rows:c_int,n_group:c_int,topk_group:c_int,topk:c_int,stream:*mut c_void)->c_int;
    /// Fused decode selection (`hy4_route_select_fast_kernel` arithmetic) + fp32->fp16 weights in one launch; ungrouped, E = 512, topk <= 16.
    pub fn gb_hy4_route_select_fused(logits:*const c_void,bias:*const c_void,pick:*mut c_void,wts:*mut c_void,wts16:*mut c_void,scale:c_float,rows:c_int,n_group:c_int,topk_group:c_int,topk:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_index_select(qr:*const c_void,qw:*const c_void,x:*const c_void,hw:*const c_void,pool:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,scores:*mut c_void,indices:*mut c_void,meta:*mut c_void,rows:c_int,hidden:c_int,cap:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_index_write_fast(x:*const c_void,tw:*const c_void,tn:*const c_void,gw:*const c_void,vw:*const c_void,kn:*const c_void,ape:*const c_void,slots:*const c_void,pos:*const c_void,cs:*const c_void,sn:*const c_void,idx_cur:*mut c_void,current:*mut c_void,pool:*mut c_void,prev_current:*mut c_void,verify_cur:*mut c_void,proj:*mut c_void,rows:c_int,hidden:c_int,cap:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_index_rollback_replay(prev_current:*const c_void,verify_cur:*const c_void,current:*mut c_void,slot:c_int,first_pos:c_int,keep:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_index_select_fast(qr:*const c_void,qw:*const c_void,x:*const c_void,hw:*const c_void,pool:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,idx_q:*mut c_void,scores:*mut c_void,indices:*mut c_void,meta:*mut c_void,rows:c_int,hidden:c_int,cap:c_int,score_tc:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_extend(src_i:*const c_void,src_m:*const c_void,dst_i:*mut c_void,dst_m:*mut c_void,pos:*const c_void,rows:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_extend_dfly(src_i:*const c_void,src_m:*const c_void,dst_i:*mut c_void,dst_m:*mut c_void,pos:*const c_void,rows:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_argmax_f32(logits:*const c_void,tmp_vals:*mut c_void,tmp_ids:*mut c_void,out_id:*mut c_void,vocab:c_int,stream:*mut c_void)->c_int;
    /// Wave 15: fused gated `add_f32` + `argmax_f32` (one launch; `tmp_ids[128]` is the self-resetting block counter).
    pub fn gb_hy4_add_argmax_f32_gated(base:*const c_void,delta:*const c_void,tmp_vals:*mut c_void,tmp_ids:*mut c_void,out_id:*mut c_void,vocab:c_int,active:*const c_void,stream:*mut c_void)->c_int;
    /// Wave 15: DFly2.1 device gate scratch init (`active = 1`, `cum_prod = 1.0`).
    pub fn gb_hy4_dfly_gate_init(gate:*mut c_void,stream:*mut c_void)->c_int;
    /// Wave 15: update the device gate after one step's confidence write (`cum_mode != 0` is Cum, else Cond).
    pub fn gb_hy4_dfly_gate_step(probs:*const c_void,step:c_int,thresh:c_float,cum_mode:c_int,gate:*mut c_void,stream:*mut c_void)->c_int;
    pub fn gb_hy4_post(x:*mut c_void,w:*const c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_kv_write(kv:*const c_void,norm:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*mut c_void,bf:*mut c_void,rows:c_int,cap:c_int,window:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla(q:*const c_void,uk:*const c_void,uvt:*const c_void,gate:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*const c_void,bf:*const c_void,sel:*const c_void,meta:*const c_void,out:*mut c_void,rows:c_int,heads:c_int,cap:c_int,window:c_int,sel_stride:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_uk(q:*const c_void,uk:*const c_void,ql:*mut c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_attn(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*const c_void,bf:*const c_void,sel:*const c_void,meta:*const c_void,ov:*mut c_void,rows:c_int,heads:c_int,cap:c_int,window:c_int,sel_stride:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_uvt_gate(ov:*const c_void,uvt:*const c_void,gate:*const c_void,pos:*const c_void,out:*mut c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    /// 0-ULP decode chain (rows 1..=8): shared-`uk` projection over all rows.
    pub fn gb_hy4_mla_decode_uk(q:*const c_void,uk:*const c_void,ql:*mut c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    /// 0-ULP decode chain (rows 1..=8): shared-KV attention; writes unnormalised f32 `o_out` and `gnorm_out`.
    pub fn gb_hy4_mla_decode_attn(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*const c_void,bf:*const c_void,sel:*const c_void,meta:*const c_void,o_out:*mut c_void,gnorm_out:*mut c_void,rows:c_int,heads:c_int,cap:c_int,window:c_int,sel_stride:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    /// 0-ULP decode chain (rows 1..=8): shared-`uvt` projection, `gnorm` divide and sigmoid gate.
    pub fn gb_hy4_mla_decode_uvt(o_in:*const c_void,uvt:*const c_void,gate:*const c_void,pos:*const c_void,gnorm_in:*const c_void,out:*mut c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    /// Wave 16: 4-column uint2-load variant of `gb_hy4_mla_decode_uvt` (same math, same 4-split order, row-invariant).
    pub fn gb_hy4_mla_decode_uvt_fast(o_in:*const c_void,uvt:*const c_void,gate:*const c_void,pos:*const c_void,gnorm_in:*const c_void,out:*mut c_void,rows:c_int,heads:c_int,stream:*mut c_void)->c_int;
    /// Prefill `gb_hy4_mla_uvt_gate` (rows >= 128): cuBLAS strided-batched GEMM into `tmp_f32` then the gate epilogue; falls back otherwise.
    pub fn gb_hy4_mla_uvt_gate_fast(ov:*const c_void,uvt:*const c_void,gate:*const c_void,pos:*const c_void,out:*mut c_void,rows:c_int,heads:c_int,tmp_f32:*mut c_void,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_swa_flash(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,bf:*const c_void,ov:*mut c_void,rows:c_int,heads:c_int,window:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_swa_flash_wmma(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,bf:*const c_void,ov:*mut c_void,rows:c_int,heads:c_int,window:c_int,ring_stride:c_int,stream:*mut c_void)->c_int;
    /// Decode split of the wave-5 WMMA SWA flash: `nsplit` key-tile splits merged by `hy4_mla_sparse_merge_kernel` (rows <= 8).
    pub fn gb_hy4_mla_swa_flash_wmma_split(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,bf:*const c_void,ov:*mut c_void,partial:*mut c_void,rows:c_int,heads:c_int,window:c_int,ring_stride:c_int,nsplit:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_sparse_flash(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*const c_void,sel:*const c_void,meta:*const c_void,ov:*mut c_void,partial:*mut c_void,rows:c_int,heads:c_int,cap:c_int,sel_stride:c_int,nsplit:c_int,stream:*mut c_void)->c_int;
    /// Wave 6: `gb_hy4_mla_sparse_flash` with <= 48 KiB static smem (`hy4_mla_sparse_flash_v2_kernel`). Same arguments and guards.
    pub fn gb_hy4_mla_sparse_flash_v2(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,slots:*const c_void,pos:*const c_void,q4:*const c_void,sel:*const c_void,meta:*const c_void,ov:*mut c_void,partial:*mut c_void,rows:c_int,heads:c_int,cap:c_int,sel_stride:c_int,nsplit:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_rmsnorm(x:*const c_void,w:*const c_void,y:*mut c_void,n:c_int,dim:c_int,eps:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_embed_f16(t:*const c_void,ids:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,vocab:c_int,stream:*mut c_void)->c_int;
    /// Wave 15: `gb_hy4_embed_f16` with a nullable active gate word checked before any read.
    pub fn gb_hy4_embed_f16_gated(t:*const c_void,ids:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,vocab:c_int,active:*const c_void,stream:*mut c_void)->c_int;
    pub fn gb_hy4_add_f16(a:*const c_void,b:*const c_void,out:*mut c_void,n:usize,stream:*mut c_void)->c_int;
    /// `out[i] = f16(f32(x[i]) * f32(slot_scale[slot]))`: the DFly2.1 slot scale on the device (capture-safe, no host sync).
    pub fn gb_hy4_scale_bf16_by_slot(x:*const c_void,slot_scale:*const c_void,out:*mut c_void,n:c_int,slot:c_int,stream:*mut c_void)->c_int;
    /// `out[i] = a[i] + b[i]` over fp32 logits (in place when `out == a`).
    pub fn gb_hy4_add_f32(a:*const c_void,b:*const c_void,out:*mut c_void,n:usize,stream:*mut c_void)->c_int;
    pub fn gb_hy4_init(e:*const c_void,x:*mut c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_ihc(x:*const c_void,fn_:*const c_void,base:*const c_void,scale:*const c_void,norm:*const c_void,out:*mut c_void,post:*mut c_void,rows:c_int,hidden:c_int,re:c_float,he:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_ihc_accum(x:*mut c_void,y:*const c_void,post:*const c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_ihc_fast(x:*const c_void,fn_:*const c_void,base:*const c_void,scale:*const c_void,norm:*const c_void,out:*mut c_void,post:*mut c_void,part:*mut c_void,rows:c_int,hidden:c_int,re:c_float,he:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_ihc_accum_fast(x:*mut c_void,y:*const c_void,post:*const c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    /// Fused accum + stage 1 partial moments for decode batches: bit-identical to `gb_hy4_ihc_accum_fast` then `hy4_ihc_part_kernel`.
    pub fn gb_hy4_ihc_accum_part(x:*mut c_void,y:*const c_void,post:*const c_void,fn_:*const c_void,part:*mut c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    /// Stage 2 of `gb_hy4_ihc_fast` alone (the apply kernel), for callers that ran `gb_hy4_ihc_accum_part` for stage 1.
    pub fn gb_hy4_ihc_apply_only(x:*const c_void,base:*const c_void,scale:*const c_void,norm:*const c_void,part:*const c_void,out:*mut c_void,post:*mut c_void,rows:c_int,hidden:c_int,re:c_float,he:c_float,stream:*mut c_void)->c_int;
    /// Fused prefill accum + mix (hidden == 3072): bit-identical to `gb_hy4_ihc_accum_fast` then `gb_hy4_ihc`.
    pub fn gb_hy4_ihc_accum_mix(x:*mut c_void,y:*const c_void,post:*mut c_void,fn_:*const c_void,base:*const c_void,scale:*const c_void,norm:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,re:c_float,he:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_head(x:*const c_void,fn_:*const c_void,base:*const c_void,scale:*const c_void,norm:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,re:c_float,he:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_swiglu(g:*const c_void,u:*const c_void,out:*mut c_void,n:usize,stream:*mut c_void)->c_int;
    pub fn gb_hy4_combine(a:*const c_void,b:*const c_void,norm:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,eps:c_float,stream:*mut c_void)->c_int;
    pub fn gb_hy4_cast(x:*const c_void,y:*mut c_void,n:usize,stream:*mut c_void)->c_int;
    pub fn gb_hy4_topk(x:*const c_void,ids:*mut c_void,vals:*mut c_void,rows:c_int,vocab:c_int,count:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_topk_fast(x:*const c_void,ids:*mut c_void,vals:*mut c_void,part_vals:*mut c_void,part_ids:*mut c_void,rows:c_int,vocab:c_int,count:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_dfly_residual(a:*const c_void,z:*const c_void,h:*mut c_void,carry:*mut c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_fusion(e:*mut c_void,f:*const c_void,gate:*const c_void,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_engram(x:*mut c_void,m:*const c_void,kw:*const c_void,kb:*const c_void,vw:*const c_void,vb:*const c_void,nk:*const c_void,nq:*const c_void,pre:*const c_void,per:*const c_void,alive:*const c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_engram_epilogue(x:*mut c_void,eng_k:*const c_void,eng_v:*const c_void,kb:*const c_void,vb:*const c_void,nk:*const c_void,nq:*const c_void,pre:*const c_void,per:*const c_void,alive:*const c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_engram_gather_norm(table_q:*const c_void,table_scale:*const c_void,scale_is_f32:c_int,gammas:*const c_void,row_ids:*const c_void,out_f16:*mut c_void,rows:c_int,stream:*mut c_void)->c_int;
    /// `out [rows] = sigmoid(h [rows, hidden] . w [hidden] + b)`: the DFly confidence head over fp16 trunk rows (wave 5).
    pub fn gb_hy4_dfly_conf(h:*const c_void,w:*const c_void,b:*const c_void,out:*mut c_void,rows:c_int,hidden:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_mla_sparse_flash_v3_f16kv(q:*const c_void,ql:*const c_void,sinks:*const c_void,cs:*const c_void,sn:*const c_void,pos:*const c_void,q4:*const c_void,sel:*const c_void,meta:*const c_void,ov:*mut c_void,k_f16_ws:*mut c_void,rows:c_int,heads:c_int,cap:c_int,sel_stride:c_int,slot:c_int,nkv:c_int,stream:*mut c_void)->c_int;
    pub fn gb_hy4_lt_prewarm(stream:*mut c_void)->c_int;
    pub fn gb_exl3_prefill_prewarm(stream:*mut c_void)->c_int;
    pub fn gb_bf16_lt_prewarm(stream:*mut c_void)->c_int;
    pub fn gb_b300_moe_pf_prewarm(stream:*mut c_void)->c_int;
}

#[inline]
unsafe fn done(code: c_int, _stream: &Stream) -> Result<()> {
    CudaError::check(code)
}

pub unsafe fn index_write(
    x: *const u8,
    tw: *const u8,
    tn: *const u8,
    gw: *const u8,
    vw: *const u8,
    kn: *const u8,
    ape: *const u8,
    slots: *const u8,
    pos: *const u8,
    cs: *const u8,
    sn: *const u8,
    current: *mut u8,
    pool: *mut u8,
    prev_current: *mut u8,
    verify_cur: *mut u8,
    rows: i32,
    hidden: i32,
    cap: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_index_write(
            x.cast(),
            tw.cast(),
            tn.cast(),
            gw.cast(),
            vw.cast(),
            kn.cast(),
            ape.cast(),
            slots.cast(),
            pos.cast(),
            cs.cast(),
            sn.cast(),
            current.cast(),
            pool.cast(),
            prev_current.cast(),
            verify_cur.cast(),
            rows,
            hidden,
            cap,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn route_select(
    logits: *const u8,
    bias: *const u8,
    pick: *mut u8,
    wts: *mut u8,
    scale: f32,
    rows: i32,
    n_group: i32,
    topk_group: i32,
    topk: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_route_select(
            logits.cast(),
            bias.cast(),
            pick.cast(),
            wts.cast(),
            scale,
            rows,
            n_group,
            topk_group,
            topk,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn route_select_fast(
    logits: *const u8,
    bias: *const u8,
    pick: *mut u8,
    wts: *mut u8,
    scale: f32,
    rows: i32,
    n_group: i32,
    topk_group: i32,
    topk: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_route_select_fast(
            logits.cast(),
            bias.cast(),
            pick.cast(),
            wts.cast(),
            scale,
            rows,
            n_group,
            topk_group,
            topk,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn route_select_fused(
    logits: *const u8,
    bias: *const u8,
    pick: *mut u8,
    wts: *mut u8,
    wts16: *mut u8,
    scale: f32,
    rows: i32,
    n_group: i32,
    topk_group: i32,
    topk: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_route_select_fused(
            logits.cast(),
            bias.cast(),
            pick.cast(),
            wts.cast(),
            wts16.cast(),
            scale,
            rows,
            n_group,
            topk_group,
            topk,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn index_select(
    qr: *const u8,
    qw: *const u8,
    x: *const u8,
    hw: *const u8,
    pool: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    scores: *mut u8,
    indices: *mut u8,
    meta: *mut u8,
    rows: i32,
    hidden: i32,
    cap: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_index_select(
            qr.cast(),
            qw.cast(),
            x.cast(),
            hw.cast(),
            pool.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            scores.cast(),
            indices.cast(),
            meta.cast(),
            rows,
            hidden,
            cap,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn index_write_fast(
    x: *const u8,
    tw: *const u8,
    tn: *const u8,
    gw: *const u8,
    vw: *const u8,
    kn: *const u8,
    ape: *const u8,
    slots: *const u8,
    pos: *const u8,
    cs: *const u8,
    sn: *const u8,
    idx_cur: *mut u8,
    current: *mut u8,
    pool: *mut u8,
    prev_current: *mut u8,
    verify_cur: *mut u8,
    proj: *mut u8,
    rows: i32,
    hidden: i32,
    cap: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_index_write_fast(
            x.cast(),
            tw.cast(),
            tn.cast(),
            gw.cast(),
            vw.cast(),
            kn.cast(),
            ape.cast(),
            slots.cast(),
            pos.cast(),
            cs.cast(),
            sn.cast(),
            idx_cur.cast(),
            current.cast(),
            pool.cast(),
            prev_current.cast(),
            verify_cur.cast(),
            proj.cast(),
            rows,
            hidden,
            cap,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn index_rollback_replay(
    prev_current: *const u8,
    verify_cur: *const u8,
    current: *mut u8,
    slot: i32,
    first_pos: i32,
    keep: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_index_rollback_replay(prev_current.cast(), verify_cur.cast(), current.cast(), slot, first_pos, keep, stream.raw()),
        stream,
    )
}
pub unsafe fn index_select_fast(
    qr: *const u8,
    qw: *const u8,
    x: *const u8,
    hw: *const u8,
    pool: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    idx_q: *mut u8,
    scores: *mut u8,
    indices: *mut u8,
    meta: *mut u8,
    rows: i32,
    hidden: i32,
    cap: i32,
    score_tc: bool,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_index_select_fast(
            qr.cast(),
            qw.cast(),
            x.cast(),
            hw.cast(),
            pool.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            idx_q.cast(),
            scores.cast(),
            indices.cast(),
            meta.cast(),
            rows,
            hidden,
            cap,
            score_tc as c_int,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn extend(
    src_i: *const u8,
    src_m: *const u8,
    dst_i: *mut u8,
    dst_m: *mut u8,
    pos: *const u8,
    rows: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_extend(src_i.cast(), src_m.cast(), dst_i.cast(), dst_m.cast(), pos.cast(), rows, stream.raw()), stream)
}
pub unsafe fn extend_dfly(
    src_i: *const u8,
    src_m: *const u8,
    dst_i: *mut u8,
    dst_m: *mut u8,
    pos: *const u8,
    rows: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_extend_dfly(src_i.cast(), src_m.cast(), dst_i.cast(), dst_m.cast(), pos.cast(), rows, stream.raw()), stream)
}
pub unsafe fn argmax_f32(
    logits: *const u8,
    tmp_vals: *mut u8,
    tmp_ids: *mut u8,
    out_id: *mut u8,
    vocab: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_argmax_f32(logits.cast(), tmp_vals.cast(), tmp_ids.cast(), out_id.cast(), vocab, stream.raw()), stream)
}
/// Fused gated `add_f32` + `argmax_f32`: `out_id = argmax_j (base[j] + delta[j])` in one launch without writing the
/// sum back, 0-ULP and tie-identical to the two-kernel path. `active` is nullable; when it reads 0 the launch is a
/// no-op (both the sum and argmax are skipped, and the stage-1 counter is left at 0).
pub unsafe fn add_argmax_f32_gated(
    base: *const u8,
    delta: *const u8,
    tmp_vals: *mut u8,
    tmp_ids: *mut u8,
    out_id: *mut u8,
    vocab: i32,
    active: *const u8,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_add_argmax_f32_gated(
            base.cast(),
            delta.cast(),
            tmp_vals.cast(),
            tmp_ids.cast(),
            out_id.cast(),
            vocab,
            active.cast(),
            stream.raw(),
        ),
        stream,
    )
}
/// Reset the 16-byte DFly2.1 device gate (`active = 1`, `cum_prod = 1.0`).
pub unsafe fn dfly_gate_init(gate: *mut u8, stream: &Stream) -> Result<()> {
    done(gb_hy4_dfly_gate_init(gate.cast(), stream.raw()), stream)
}
/// Update the DFly2.1 device gate from one step's confidence probability (`cum_mode != 0` is Cum, else Cond).
pub unsafe fn dfly_gate_step(
    probs: *const u8,
    step: i32,
    thresh: f32,
    cum_mode: i32,
    gate: *mut u8,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_dfly_gate_step(probs.cast(), step, thresh, cum_mode, gate.cast(), stream.raw()), stream)
}
pub unsafe fn post_norm(x: *mut u8, w: *const u8, rows: i32, heads: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_post(x.cast(), w.cast(), rows, heads, stream.raw()), stream)
}

pub unsafe fn kv_write(
    kv: *const u8,
    norm: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *mut u8,
    bf: *mut u8,
    rows: i32,
    cap: i32,
    window: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_kv_write(
            kv.cast(),
            norm.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            bf.cast(),
            rows,
            cap,
            window,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn mla(
    q: *const u8,
    uk: *const u8,
    uvt: *const u8,
    gate: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *const u8,
    bf: *const u8,
    sel: *const u8,
    meta: *const u8,
    out: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    window: i32,
    sel_stride: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla(
            q.cast(),
            uk.cast(),
            uvt.cast(),
            gate.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            bf.cast(),
            sel.cast(),
            meta.cast(),
            out.cast(),
            rows,
            heads,
            cap,
            window,
            sel_stride,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn mla_uk(q: *const u8, uk: *const u8, ql: *mut u8, rows: i32, heads: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_mla_uk(q.cast(), uk.cast(), ql.cast(), rows, heads, stream.raw()), stream)
}
pub unsafe fn mla_attn(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *const u8,
    bf: *const u8,
    sel: *const u8,
    meta: *const u8,
    ov: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    window: i32,
    sel_stride: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_attn(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            bf.cast(),
            sel.cast(),
            meta.cast(),
            ov.cast(),
            rows,
            heads,
            cap,
            window,
            sel_stride,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn mla_uvt_gate(
    ov: *const u8,
    uvt: *const u8,
    gate: *const u8,
    pos: *const u8,
    out: *mut u8,
    rows: i32,
    heads: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_mla_uvt_gate(ov.cast(), uvt.cast(), gate.cast(), pos.cast(), out.cast(), rows, heads, stream.raw()), stream)
}
/// 0-ULP bit-exact multi-row decode chain (rows 1..=8): shared-`uk` projection over every row in one pass.
///
/// # Safety
/// `q` is `rows x heads x 256` fp16, `uk` is `heads x 192 x 512` fp16, `ql` is `rows x heads x 512` fp32.
pub unsafe fn mla_decode_uk(q: *const u8, uk: *const u8, ql: *mut u8, rows: i32, heads: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_mla_decode_uk(q.cast(), uk.cast(), ql.cast(), rows, heads, stream.raw()), stream)
}
/// 0-ULP bit-exact multi-row decode chain (rows 1..=8): attention that writes unnormalised fp32 `o_out` and `gnorm_out`.
/// `ql_in` may alias `o_out` (`s.mla_ql`): each CTA reads its own disjoint `(row, head)` slices into shared memory before
/// writing them back.
///
/// # Safety
/// Same pointer contract as [`mla_attn`], plus `gnorm_out` holds `rows x heads` fp32 values.
pub unsafe fn mla_decode_attn(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *const u8,
    bf: *const u8,
    sel: *const u8,
    meta: *const u8,
    o_out: *mut u8,
    gnorm_out: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    window: i32,
    sel_stride: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_decode_attn(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            bf.cast(),
            sel.cast(),
            meta.cast(),
            o_out.cast(),
            gnorm_out.cast(),
            rows,
            heads,
            cap,
            window,
            sel_stride,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
/// 0-ULP bit-exact multi-row decode chain (rows 1..=8): shared-`uvt` projection, `gnorm` divide and sigmoid gate.
///
/// # Safety
/// `o_in` is `rows x heads x 512` fp32, `gnorm_in` is `rows x heads` fp32, `uvt` is `heads x 512 x 256` fp16, `gate` is
/// `rows x heads x 256` fp16, `pos` is `rows` i32, `out` is `rows x heads x 256` fp16.
pub unsafe fn mla_decode_uvt(
    o_in: *const u8,
    uvt: *const u8,
    gate: *const u8,
    pos: *const u8,
    gnorm_in: *const u8,
    out: *mut u8,
    rows: i32,
    heads: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_decode_uvt(
            o_in.cast(),
            uvt.cast(),
            gate.cast(),
            pos.cast(),
            gnorm_in.cast(),
            out.cast(),
            rows,
            heads,
            stream.raw(),
        ),
        stream,
    )
}
/// Wave 16: throughput variant of [`mla_decode_uvt`] (same contract, same per-column k order and 4-split sum; 4 columns
/// per lane with 8-byte uint2 weight loads). 0-ULP identical per row and row-invariant across rows 1..=8.
///
/// # Safety
/// Same pointer contract as [`mla_decode_uvt`].
pub unsafe fn mla_decode_uvt_fast(
    o_in: *const u8,
    uvt: *const u8,
    gate: *const u8,
    pos: *const u8,
    gnorm_in: *const u8,
    out: *mut u8,
    rows: i32,
    heads: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_decode_uvt_fast(
            o_in.cast(),
            uvt.cast(),
            gate.cast(),
            pos.cast(),
            gnorm_in.cast(),
            out.cast(),
            rows,
            heads,
            stream.raw(),
        ),
        stream,
    )
}
/// Prefill `mla_uvt_gate` (a chunk of at least 128 rows): fused WMMA (default) or cuBLAS strided-batched GEMM over the
/// Prefill `uvt` + sigmoid-gate projection: runs the fused Tensor Core `hy4_mla_uvt_gate_w8_kernel` on `sm_80+`
/// when `rows >= 16`, falling back to pinned cuBLASLt into `tmp_f32` (`[rows][heads][256]` fp32 scratch) + epilogue
/// or [`gb_hy4_mla_uvt_gate`] when `rows < 16`, `tmp_f32` is null, or cuBLAS is unavailable.
///
/// # Safety
/// Every pointer is a live device allocation sized for the chunk; `tmp_f32` must hold at least `rows * heads * 256` fp32 values.
pub unsafe fn mla_uvt_gate_fast(
    ov: *const u8,
    uvt: *const u8,
    gate: *const u8,
    pos: *const u8,
    out: *mut u8,
    rows: i32,
    heads: i32,
    tmp_f32: *mut u8,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_uvt_gate_fast(
            ov.cast(),
            uvt.cast(),
            gate.cast(),
            pos.cast(),
            out.cast(),
            rows,
            heads,
            tmp_f32.cast(),
            stream.raw(),
        ),
        stream,
    )
}
/// Shared-latent SWA flash attention (G3.2) over one chunk: `ql` comes from [`mla_uk`], `ov` feeds [`mla_uvt_gate`].
/// The C side refuses `heads % 16 != 0`, `window` outside 1..=512, `ring_stride < window`, and a `bf` ring that is not
/// 16-byte aligned (cudaErrorInvalidValue); callers gate on `model::swa_flash_eligible` first.
///
/// # Safety
/// Every pointer is a live device allocation sized for the chunk: `q`, `ql` and `ov` by `rows x heads`, `slots` and `pos`
/// by `rows`, `bf` by `ring_stride` entries per slot.
pub unsafe fn mla_swa_flash(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    bf: *const u8,
    ov: *mut u8,
    rows: i32,
    heads: i32,
    window: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_swa_flash(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            bf.cast(),
            ov.cast(),
            rows,
            heads,
            window,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
/// Wave 5: the WMMA SWA flash with <= 48 KiB static smem (`hy4_mla_swa_flash_wmma_kernel`), same contract as [`mla_swa_flash`].
/// `model` routes SWA chunks here by default.
///
/// # Safety
/// Same pointer contract as [`mla_swa_flash`].
pub unsafe fn mla_swa_flash_wmma(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    bf: *const u8,
    ov: *mut u8,
    rows: i32,
    heads: i32,
    window: i32,
    ring_stride: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_swa_flash_wmma(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            bf.cast(),
            ov.cast(),
            rows,
            heads,
            window,
            ring_stride,
            stream.raw(),
        ),
        stream,
    )
}
/// Decode split of the WMMA SWA flash (`nsplit` key-tile splits, `rows <= 8`): same contract as [`mla_swa_flash_wmma`],
/// plus `partial` (`rows x heads x nsplit x 514` fp32 entries) for the split merge. A constant `nsplit` keeps the
/// result row-invariant across row counts.
///
/// # Safety
/// Same pointer contract as [`mla_swa_flash_wmma`], plus `partial` sized as above when `nsplit > 1`.
pub unsafe fn mla_swa_flash_wmma_split(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    bf: *const u8,
    ov: *mut u8,
    partial: *mut u8,
    rows: i32,
    heads: i32,
    window: i32,
    ring_stride: i32,
    nsplit: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_swa_flash_wmma_split(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            bf.cast(),
            ov.cast(),
            partial.cast(),
            rows,
            heads,
            window,
            ring_stride,
            nsplit,
            stream.raw(),
        ),
        stream,
    )
}
/// Sparse (q4) flash attention (wave 4) over one chunk: `ql` from [`mla_uk`], `ov` feeds [`mla_uvt_gate`]. `nsplit == 1`
/// writes `ov` directly; `nsplit > 1` writes f32 partials into `partial` (`rows x heads x nsplit x 514` 4-byte entries) and
/// merges them into `ov`. The C side refuses `heads % 16 != 0`, `nsplit` outside 1..=16, a missing `partial` for
/// `nsplit > 1`, and null `q4`/`sel`/`meta` (cudaErrorInvalidValue).
///
/// # Safety
/// Every pointer is a live device allocation sized for the chunk: `q`, `ql` and `ov` by `rows x heads`, `slots` and `pos` by
/// `rows`, `q4` by `slots x cap x 400` bytes, `sel` by `rows x sel_stride`, `meta` by `rows x 2`.
pub unsafe fn mla_sparse_flash(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *const u8,
    sel: *const u8,
    meta: *const u8,
    ov: *mut u8,
    partial: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    sel_stride: i32,
    nsplit: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_sparse_flash(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            sel.cast(),
            meta.cast(),
            ov.cast(),
            partial.cast(),
            rows,
            heads,
            cap,
            sel_stride,
            nsplit,
            stream.raw(),
        ),
        stream,
    )
}

/// Wave 6: the sparse flash with <= 48 KiB static smem (`hy4_mla_sparse_flash_v2_kernel`), same contract as [`mla_sparse_flash`].
/// `model` routes the sparse chunks and the decode split here by default.
///
/// # Safety
/// Same pointer contract as [`mla_sparse_flash`].
pub unsafe fn mla_sparse_flash_v2(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    slots: *const u8,
    pos: *const u8,
    q4: *const u8,
    sel: *const u8,
    meta: *const u8,
    ov: *mut u8,
    partial: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    sel_stride: i32,
    nsplit: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_sparse_flash_v2(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            slots.cast(),
            pos.cast(),
            q4.cast(),
            sel.cast(),
            meta.cast(),
            ov.cast(),
            partial.cast(),
            rows,
            heads,
            cap,
            sel_stride,
            nsplit,
            stream.raw(),
        ),
        stream,
    )
}

pub unsafe fn rmsnorm(x: *const u8, w: *const u8, y: *mut u8, n: i32, dim: i32, eps: f32, stream: &Stream) -> Result<()> {
    done(gb_hy4_rmsnorm(x.cast(), w.cast(), y.cast(), n, dim, eps, stream.raw()), stream)
}
pub unsafe fn embed_f16(
    t: *const u8,
    ids: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    vocab: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_embed_f16(t.cast(), ids.cast(), out.cast(), rows, hidden, vocab, stream.raw()), stream)
}
/// As [`embed_f16`], with a nullable device gate word checked before any id or table read.
pub unsafe fn embed_f16_gated(
    t: *const u8,
    ids: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    vocab: i32,
    active: *const u8,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_embed_f16_gated(t.cast(), ids.cast(), out.cast(), rows, hidden, vocab, active.cast(), stream.raw()), stream)
}
pub unsafe fn add_f16(a: *const u8, b: *const u8, out: *mut u8, n: usize, stream: &Stream) -> Result<()> {
    done(gb_hy4_add_f16(a.cast(), b.cast(), out.cast(), n, stream.raw()), stream)
}
/// `out[i] = f16(f32(x[i]) * f32(slot_scale[slot]))` for the DFly2.1 low-rank vector and its slot scale: fp16 in and out,
/// bf16 slot scale, one rounding to fp16, asynchronous on `stream` and CUDA-graph capture safe.
pub unsafe fn scale_bf16_by_slot(
    x: *const u8,
    slot_scale: *const u8,
    out: *mut u8,
    n: i32,
    slot: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_scale_bf16_by_slot(x.cast(), slot_scale.cast(), out.cast(), n, slot, stream.raw()), stream)
}
/// `out[i] = a[i] + b[i]` over fp32 logits, asynchronous on `stream` and capture safe; `out` may alias `a`.
pub unsafe fn add_f32(a: *const u8, b: *const u8, out: *mut u8, n: usize, stream: &Stream) -> Result<()> {
    done(gb_hy4_add_f32(a.cast(), b.cast(), out.cast(), n, stream.raw()), stream)
}
pub unsafe fn init_streams(e: *const u8, x: *mut u8, rows: i32, hidden: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_init(e.cast(), x.cast(), rows, hidden, stream.raw()), stream)
}
pub unsafe fn ihc(
    x: *const u8,
    fn_: *const u8,
    base: *const u8,
    scale: *const u8,
    norm: *const u8,
    out: *mut u8,
    post: *mut u8,
    rows: i32,
    hidden: i32,
    re: f32,
    he: f32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_ihc(
            x.cast(),
            fn_.cast(),
            base.cast(),
            scale.cast(),
            norm.cast(),
            out.cast(),
            post.cast(),
            rows,
            hidden,
            re,
            he,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn ihc_accum(x: *mut u8, y: *const u8, post: *const u8, rows: i32, hidden: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_ihc_accum(x.cast(), y.cast(), post.cast(), rows, hidden, stream.raw()), stream)
}
/// Two-stage multi-SM iHC mix: same outputs as [`ihc`] up to f32 summation order.
///
/// # Safety
/// Same as [`ihc`], and `part` must hold `DECODE_MOE_ROWS * 32 * 16` 4-byte entries.
pub unsafe fn ihc_fast(
    x: *const u8,
    fn_: *const u8,
    base: *const u8,
    scale: *const u8,
    norm: *const u8,
    out: *mut u8,
    post: *mut u8,
    part: *mut u8,
    rows: i32,
    hidden: i32,
    re: f32,
    he: f32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_ihc_fast(
            x.cast(),
            fn_.cast(),
            base.cast(),
            scale.cast(),
            norm.cast(),
            out.cast(),
            post.cast(),
            part.cast(),
            rows,
            hidden,
            re,
            he,
            stream.raw(),
        ),
        stream,
    )
}
/// Multi-SM accumulate: bit-identical to [`ihc_accum`].
///
/// # Safety
/// Same as [`ihc_accum`].
pub unsafe fn ihc_accum_fast(x: *mut u8, y: *const u8, post: *const u8, rows: i32, hidden: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_ihc_accum_fast(x.cast(), y.cast(), post.cast(), rows, hidden, stream.raw()), stream)
}
/// Fused accumulate + stage 1 (see [`gb_hy4_ihc_accum_part`]): `x` is updated in place and `part` holds the same partial
/// moments as the part kernel run on the updated `x`.
///
/// # Safety
/// Same as [`ihc_accum_fast`], and `part` must hold `DECODE_MOE_ROWS * 32 * 16` 4-byte entries; `fn_` is the `8 x 4 * hidden` projection.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ihc_accum_part(
    x: *mut u8,
    y: *const u8,
    post: *const u8,
    fn_: *const u8,
    part: *mut u8,
    rows: i32,
    hidden: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_ihc_accum_part(x.cast(), y.cast(), post.cast(), fn_.cast(), part.cast(), rows, hidden, stream.raw()), stream)
}
/// Stage 2 of [`ihc_fast`] alone, for callers that ran [`ihc_accum_part`] for stage 1.
///
/// # Safety
/// Same as [`ihc_fast`] without `fn_`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ihc_apply_only(
    x: *const u8,
    base: *const u8,
    scale: *const u8,
    norm: *const u8,
    part: *const u8,
    out: *mut u8,
    post: *mut u8,
    rows: i32,
    hidden: i32,
    re: f32,
    he: f32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_ihc_apply_only(
            x.cast(),
            base.cast(),
            scale.cast(),
            norm.cast(),
            part.cast(),
            out.cast(),
            post.cast(),
            rows,
            hidden,
            re,
            he,
            stream.raw(),
        ),
        stream,
    )
}
/// Fused prefill accumulate + mix (hidden == 3072): writes the updated streams to `x`, the normalised output to `out` and
/// the new `post` into `post` (which also held the previous post on entry). Bit-identical to [`ihc_accum_fast`] then [`ihc`].
///
/// # Safety
/// Same as [`ihc`], with `y` the sub-layer output (`rows x hidden` fp16) and `post` the iHC post vector (`rows x 4` f32).
#[allow(clippy::too_many_arguments)]
pub unsafe fn ihc_accum_mix(
    x: *mut u8,
    y: *const u8,
    post: *mut u8,
    fn_: *const u8,
    base: *const u8,
    scale: *const u8,
    norm: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    re: f32,
    he: f32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_ihc_accum_mix(
            x.cast(),
            y.cast(),
            post.cast(),
            fn_.cast(),
            base.cast(),
            scale.cast(),
            norm.cast(),
            out.cast(),
            rows,
            hidden,
            re,
            he,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn head(
    x: *const u8,
    fn_: *const u8,
    base: *const u8,
    scale: *const u8,
    norm: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    re: f32,
    he: f32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_head(x.cast(), fn_.cast(), base.cast(), scale.cast(), norm.cast(), out.cast(), rows, hidden, re, he, stream.raw()),
        stream,
    )
}
pub unsafe fn swiglu(g: *const u8, u: *const u8, out: *mut u8, n: usize, stream: &Stream) -> Result<()> {
    done(gb_hy4_swiglu(g.cast(), u.cast(), out.cast(), n, stream.raw()), stream)
}
pub unsafe fn combine(
    a: *const u8,
    b: *const u8,
    norm: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_combine(a.cast(), b.cast(), norm.cast(), out.cast(), rows, hidden, eps, stream.raw()), stream)
}
pub unsafe fn cast_f32_f16(x: *const u8, y: *mut u8, n: usize, stream: &Stream) -> Result<()> {
    done(gb_hy4_cast(x.cast(), y.cast(), n, stream.raw()), stream)
}
pub unsafe fn topk_f32(
    x: *const u8,
    ids: *mut u8,
    vals: *mut u8,
    rows: i32,
    vocab: i32,
    count: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_topk(x.cast(), ids.cast(), vals.cast(), rows, vocab, count, stream.raw()), stream)
}
/// Two-stage exact top-k: same ids and values as [`topk_f32`]. Exact ties resolve in the legacy tree's
/// order, so the output matches [`topk_f32`] including ties. `part_vals`/`part_ids` each hold `DECODE_MOE_ROWS * 64 * 64`
/// 4-byte entries.
///
/// # Safety
/// Same as [`topk_f32`], and `part_vals`/`part_ids` must each hold `DECODE_MOE_ROWS * 64 * 64` 4-byte entries.
pub unsafe fn topk_f32_fast(
    x: *const u8,
    ids: *mut u8,
    vals: *mut u8,
    part_vals: *mut u8,
    part_ids: *mut u8,
    rows: i32,
    vocab: i32,
    count: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_topk_fast(x.cast(), ids.cast(), vals.cast(), part_vals.cast(), part_ids.cast(), rows, vocab, count, stream.raw()),
        stream,
    )
}
pub unsafe fn dfly_residual(
    a: *const u8,
    z: *const u8,
    h: *mut u8,
    carry: *mut u8,
    rows: i32,
    hidden: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_dfly_residual(a.cast(), z.cast(), h.cast(), carry.cast(), rows, hidden, stream.raw()), stream)
}
pub unsafe fn fusion(e: *mut u8, f: *const u8, gate: *const u8, hidden: i32, stream: &Stream) -> Result<()> {
    done(gb_hy4_fusion(e.cast(), f.cast(), gate.cast(), hidden, stream.raw()), stream)
}
pub unsafe fn engram(
    x: *mut u8,
    m: *const u8,
    kw: *const u8,
    kb: *const u8,
    vw: *const u8,
    vb: *const u8,
    nk: *const u8,
    nq: *const u8,
    pre: *const u8,
    per: *const u8,
    alive: *const u8,
    rows: i32,
    hidden: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_engram(
            x.cast(),
            m.cast(),
            kw.cast(),
            kb.cast(),
            vw.cast(),
            vb.cast(),
            nk.cast(),
            nq.cast(),
            pre.cast(),
            per.cast(),
            alive.cast(),
            rows,
            hidden,
            stream.raw(),
        ),
        stream,
    )
}
pub unsafe fn engram_epilogue(
    x: *mut u8,
    eng_k: *const u8,
    eng_v: *const u8,
    kb: *const u8,
    vb: *const u8,
    nk: *const u8,
    nq: *const u8,
    pre: *const u8,
    per: *const u8,
    alive: *const u8,
    rows: i32,
    hidden: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_engram_epilogue(
            x.cast(),
            eng_k.cast(),
            eng_v.cast(),
            kb.cast(),
            vb.cast(),
            nk.cast(),
            nq.cast(),
            pre.cast(),
            per.cast(),
            alive.cast(),
            rows,
            hidden,
            stream.raw(),
        ),
        stream,
    )
}
/// `out [rows] = sigmoid(h [rows, hidden] . w + b)` for the DFly confidence head (`h` fp16, `w` and `b` bf16, `out` f32). Asynchronous on `stream`.
/// GPU-resident Engram gather + E4M3 dequant + BF16 round + per-head RMSNorm -> F16 (0-ULP to CPU dequant + normalise).
#[allow(clippy::too_many_arguments)]
pub unsafe fn engram_gather_norm(
    table_q: *const u8,
    table_scale: *const u8,
    scale_is_f32: bool,
    gammas: *const u8,
    row_ids: *const u8,
    out_f16: *mut u8,
    rows: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_engram_gather_norm(
            table_q.cast(),
            table_scale.cast(),
            i32::from(scale_is_f32),
            gammas.cast(),
            row_ids.cast(),
            out_f16.cast(),
            rows,
            stream.raw(),
        ),
        stream,
    )
}

pub unsafe fn dfly_conf(
    h: *const u8,
    w: *const u8,
    b: *const u8,
    out: *mut u8,
    rows: i32,
    hidden: i32,
    stream: &Stream,
) -> Result<()> {
    done(gb_hy4_dfly_conf(h.cast(), w.cast(), b.cast(), out.cast(), rows, hidden, stream.raw()), stream)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn mla_sparse_flash_v3_f16kv(
    q: *const u8,
    ql: *const u8,
    sinks: *const u8,
    cs: *const u8,
    sn: *const u8,
    pos: *const u8,
    q4: *const u8,
    sel: *const u8,
    meta: *const u8,
    ov: *mut u8,
    k_f16_ws: *mut u8,
    rows: i32,
    heads: i32,
    cap: i32,
    sel_stride: i32,
    slot: i32,
    nkv: i32,
    stream: &Stream,
) -> Result<()> {
    done(
        gb_hy4_mla_sparse_flash_v3_f16kv(
            q.cast(),
            ql.cast(),
            sinks.cast(),
            cs.cast(),
            sn.cast(),
            pos.cast(),
            q4.cast(),
            sel.cast(),
            meta.cast(),
            ov.cast(),
            k_f16_ws.cast(),
            rows,
            heads,
            cap,
            sel_stride,
            slot,
            nkv,
            stream.raw(),
        ),
        stream,
    )
}

/// Pre-warm Blackwell (sm_10x) cublasLt handles & plans at boot so the first prefill pays no lazy JIT/heuristic spike.
pub fn prewarm_b300(stream: &Stream) {
    if !crate::rt::device_is_integrated() && matches!(crate::rt::compute_capability(), Some((10, 0 | 3))) {
        unsafe {
            let _ = gb_hy4_lt_prewarm(stream.raw());
            let _ = gb_exl3_prefill_prewarm(stream.raw());
            let _ = gb_bf16_lt_prewarm(stream.raw());
            let _ = gb_b300_moe_pf_prewarm(stream.raw());
        }
    }
}
