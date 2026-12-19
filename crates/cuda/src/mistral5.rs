//! CUDA wrappers for Mistral 5 Flash (`csrc/mistral5.cu`) + EXL3 3-bit Mul1 MoE dispatch
//! reusing `gb_nm2_gemmk` (`csrc/nemotron_moe.cu`).
#![allow(clippy::too_many_arguments)]

use crate::nemotron_moe::Proj;
use crate::rt::{CudaError, DevBuf, Stream};

pub const M5_EXPERTS: usize = 512;
pub const M5_TOP_K: usize = 10;
pub const M5_LATENT_DIM: usize = 1536;
pub const M5_EXPERT_HIDDEN: usize = 7168;
pub const M5_CLAMP_SCALE: f32 = 16.0;
pub const M5_ROUTED_SCALE: f32 = 3.16;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_embed_wide(
            tokens: *const c_void, emb: *const c_void, out: *mut c_void,
            rows: i32, hidden: i32, num_streams: i32, vocab: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_wide_read_norm(
            streams: *const c_void, read_logit: *const c_void, norm_w: *const c_void, out: *mut c_void,
            rows: i32, hidden: i32, num_streams: i32, eps: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_wide_write(
            streams: *mut c_void, update: *const c_void, update2: *const c_void,
            write_logit: *const c_void, retention_logit: *const c_void,
            rows: i32, hidden: i32, num_streams: i32, max_forget: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_rmsnorm_bf16(
            x: *const c_void, w: *const c_void, out: *mut c_void,
            rows: i32, dim: i32, eps: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_layernorm_bf16(
            x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void,
            rows: i32, dim: i32, eps: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_bf16_to_f32(src: *const c_void, dst: *mut c_void, n: usize, stream: *mut c_void) -> i32;
        pub fn gb_m5_f32_to_bf16(src: *const c_void, dst: *mut c_void, n: usize, stream: *mut c_void) -> i32;
        pub fn gb_m5_clamped_relu2_bf16(x: *mut c_void, n: usize, clamp_scale: f32, stream: *mut c_void) -> i32;
        pub fn gb_m5_clamped_relu2_f32(x: *mut c_void, n: usize, clamp_scale: f32, stream: *mut c_void) -> i32;
        pub fn gb_m5_bf16_linear(
            x: *const c_void, w: *const c_void, y: *mut c_void,
            m: i32, k: i32, n: i32, y_f32: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_gdp_conv_silu(
            x: *const c_void, conv_w: *const c_void, conv_state: *mut c_void, out_f32: *mut c_void,
            rows: i32, channels: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_gdp_recurrence(
            q_all: *const c_void, k_all: *const c_void, v_all: *const c_void,
            beta_all: *const c_void, decay_all: *const c_void,
            a_log: *const c_void, dt_bias: *const c_void,
            o_gate_all: *const c_void, o_norm_w: *const c_void,
            state_global: *mut c_void, out_bf16: *mut c_void,
            rows: i32, n_heads: i32, eps: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_kv_write(
            k_in: *const c_void, v_in: *const c_void, idx_k_in: *const c_void,
            k_cache: *mut c_void, v_cache: *mut c_void, idx_k_cache: *mut c_void,
            pos: i32, pos_dev: *const c_void, rows: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_indexer_topk(
            idx_q: *const c_void, idx_w: *const c_void, idx_k_cache: *const c_void,
            scores_scratch: *mut c_void, topk_idx: *mut c_void,
            pos: i32, pos_dev: *const c_void, max_seq_cap: i32, rows: i32, topk: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_mqa_attn(
            q: *const c_void, k_cache: *const c_void, v_cache: *const c_void, topk_idx: *const c_void,
            out: *mut c_void, split_buf: *mut c_void, pos: i32, pos_dev: *const c_void, rows: i32, n_heads: i32, topk: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_pack_fused_reduce(
            mixer_bf16: *const c_void, routed_f32: *const c_void, fused_f32: *mut c_void,
            n_mixer: i32, n_routed: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_unpack_fused_reduce(
            fused_f32: *const c_void, mixer_bf16: *mut c_void, routed_bf16: *mut c_void,
            n_mixer: i32, n_routed: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_split4_bf16(
            src: *const c_void,
            dst0: *mut c_void, n0: i32, dst1: *mut c_void, n1: i32,
            dst2: *mut c_void, n2: i32, dst3: *mut c_void, n3: i32,
            rows: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_zero_u32(dst: *mut c_void, n: i32, stream: *mut c_void) -> i32;
        pub fn gb_m5_add_bf16_inplace(dst: *mut c_void, add: *const c_void, n: i32, stream: *mut c_void) -> i32;
        pub fn gb_m5_split2_bf16(
            src: *const c_void,
            dst0: *mut c_void, n0: i32, dst1: *mut c_void, n1: i32,
            rows: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_router_select_bucket(
            logits: *const c_void, bias: *const c_void, scale: f32,
            rows: i32, cap: i32, owned_lo: i32, owned_hi: i32,
            pick: *mut c_void, wts: *mut c_void, cnt: *mut c_void,
            lists: *mut c_void, active: *mut c_void, nact: *mut c_void, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_moe_combine_owned(
            y: *const c_void, pick: *const c_void, wts: *const c_void, out: *mut c_void,
            rows: i32, n_dim: i32, owned_lo: i32, owned_hi: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_topk_f32(
            logits: *const c_void, out_ids: *mut c_void, out_vals: *mut c_void, out_lse: *mut c_void,
            rows: i32, vocab: i32, k: i32, id_offset: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_pack_topk_pairs(
            ids: *const c_void, vals: *const c_void, dst_pairs: *mut c_void,
            dst_offset_pairs: i32, total: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_concat2_bf16(
            a: *const c_void, b: *const c_void, out: *mut c_void,
            rows: i32, dim_a: i32, dim_b: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_gdp_conv_silu_snaps(
            x: *const c_void, conv_w: *const c_void, conv_state: *mut c_void, out_f32: *mut c_void,
            snap0: *mut c_void, snap1: *mut c_void, snap2: *mut c_void,
            rows: i32, channels: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_gdp_recurrence_snaps(
            q_all: *const c_void, k_all: *const c_void, v_all: *const c_void,
            beta_all: *const c_void, decay_all: *const c_void,
            a_log: *const c_void, dt_bias: *const c_void,
            o_gate_all: *const c_void, o_norm_w: *const c_void,
            state_global: *mut c_void, out_bf16: *mut c_void,
            snap0: *mut c_void, snap1: *mut c_void, snap2: *mut c_void,
            rows: i32, n_heads: i32, eps: f32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_argmax_bf16(
            logits_bf16: *const c_void, scratch_ids: *mut c_void, scratch_vals: *mut c_void,
            out_id: *mut c_void, out_val: *mut c_void, vocab: i32, id_offset: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_mtp_chain_advance(
            topk_ids: *const c_void, tok_id_dst: *mut c_void, pos_dev: *mut c_void, draft_out: *mut c_void,
            step_idx: i32, advance_state: i32, x_norm: *const c_void, mtp_h_in: *mut c_void, h: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_merge_topk(
            gathered_pairs: *const c_void, out_ids: *mut c_void, out_vals: *mut c_void,
            rows: i32, k: i32, ranks: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_nm2_gemmk(
            src: *const c_void, div: i32, ksrc: i32, lists: *const c_void, cnt: *const c_void,
            active: *const c_void, nact: *const c_void, fixed: i32, lcap: i32, tab: *const c_void,
            zgroups: i32, k: i32, n: i32, sl: i32, partial: *mut c_void, cap: i32, out: *mut c_void,
            relu2: i32, add: *const c_void, tickets: *mut c_void, npass: i32, s: *mut c_void,
        ) -> i32;
    }
}

pub fn embed_wide(
    tokens: &DevBuf,
    emb: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    hidden: usize,
    num_streams: usize,
    vocab: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_embed_wide(
            tokens.ptr(),
            emb.ptr(),
            out.ptr(),
            rows as i32,
            hidden as i32,
            num_streams as i32,
            vocab as i32,
            st.raw(),
        ))
    }
}

pub fn wide_read_norm(
    streams: &DevBuf,
    read_logit: &DevBuf,
    norm_w: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    hidden: usize,
    num_streams: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_wide_read_norm(
            streams.ptr(),
            read_logit.ptr(),
            norm_w.ptr(),
            out.ptr(),
            rows as i32,
            hidden as i32,
            num_streams as i32,
            eps,
            st.raw(),
        ))
    }
}

pub fn wide_write(
    streams: &mut DevBuf,
    update: &DevBuf,
    update2: Option<&DevBuf>,
    write_logit: &DevBuf,
    retention_logit: &DevBuf,
    rows: usize,
    hidden: usize,
    num_streams: usize,
    max_forget: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let u2 = update2.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    unsafe {
        CudaError::check(ffi::gb_m5_wide_write(
            streams.ptr(),
            update.ptr(),
            u2,
            write_logit.ptr(),
            retention_logit.ptr(),
            rows as i32,
            hidden as i32,
            num_streams as i32,
            max_forget,
            st.raw(),
        ))
    }
}

pub fn rmsnorm_bf16(
    x: &DevBuf,
    w: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_rmsnorm_bf16(x.ptr(), w.ptr(), out.ptr(), rows as i32, dim as i32, eps, st.raw())) }
}

pub fn layernorm_bf16(
    x: &DevBuf,
    w: &DevBuf,
    b: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_layernorm_bf16(x.ptr(), w.ptr(), b.ptr(), out.ptr(), rows as i32, dim as i32, eps, st.raw()))
    }
}

pub fn bf16_to_f32(src: &DevBuf, dst: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_bf16_to_f32(src.ptr(), dst.ptr(), n, st.raw())) }
}

pub fn f32_to_bf16(src: &DevBuf, dst: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_f32_to_bf16(src.ptr(), dst.ptr(), n, st.raw())) }
}

pub fn clamped_relu2_bf16(x: &mut DevBuf, n: usize, clamp_scale: f32, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_clamped_relu2_bf16(x.ptr(), n, clamp_scale, st.raw())) }
}

pub fn clamped_relu2_f32(x: &mut DevBuf, n: usize, clamp_scale: f32, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_clamped_relu2_f32(x.ptr(), n, clamp_scale, st.raw())) }
}

pub fn bf16_linear(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    y_f32: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_bf16_linear(
            x.ptr(),
            w.ptr(),
            y.ptr(),
            m as i32,
            k as i32,
            n as i32,
            i32::from(y_f32),
            st.raw(),
        ))
    }
}

pub fn gdp_conv_silu(
    x: &DevBuf,
    conv_w: &DevBuf,
    conv_state: &mut DevBuf,
    out_f32: &mut DevBuf,
    rows: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_gdp_conv_silu(
            x.ptr(),
            conv_w.ptr(),
            conv_state.ptr(),
            out_f32.ptr(),
            rows as i32,
            channels as i32,
            st.raw(),
        ))
    }
}

pub fn gdp_recurrence(
    q_all: &DevBuf,
    k_all: &DevBuf,
    v_all: &DevBuf,
    beta_all: &DevBuf,
    decay_all: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    o_gate_all: &DevBuf,
    o_norm_w: &DevBuf,
    state_global: &mut DevBuf,
    out_bf16: &mut DevBuf,
    rows: usize,
    n_heads: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_gdp_recurrence(
            q_all.ptr(),
            k_all.ptr(),
            v_all.ptr(),
            beta_all.ptr(),
            decay_all.ptr(),
            a_log.ptr(),
            dt_bias.ptr(),
            o_gate_all.ptr(),
            o_norm_w.ptr(),
            state_global.ptr(),
            out_bf16.ptr(),
            rows as i32,
            n_heads as i32,
            eps,
            st.raw(),
        ))
    }
}

pub fn kv_write(
    k_in: &DevBuf,
    v_in: &DevBuf,
    idx_k_in: Option<&DevBuf>,
    k_cache: &mut DevBuf,
    v_cache: &mut DevBuf,
    idx_k_cache: Option<&mut DevBuf>,
    pos: usize,
    pos_dev: Option<&DevBuf>,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let ik_in = idx_k_in.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    let ik_c = idx_k_cache.map_or(core::ptr::null_mut(), |b| b.ptr());
    let pd = pos_dev.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    unsafe {
        CudaError::check(ffi::gb_m5_kv_write(
            k_in.ptr(),
            v_in.ptr(),
            ik_in,
            k_cache.ptr(),
            v_cache.ptr(),
            ik_c,
            pos as i32,
            pd,
            rows as i32,
            st.raw(),
        ))
    }
}

pub fn indexer_topk(
    idx_q: &DevBuf,
    idx_w: &DevBuf,
    idx_k_cache: &DevBuf,
    scores_scratch: &mut DevBuf,
    topk_idx: &mut DevBuf,
    pos: usize,
    pos_dev: Option<&DevBuf>,
    max_seq_cap: usize,
    rows: usize,
    topk: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let pd = pos_dev.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    unsafe {
        CudaError::check(ffi::gb_m5_indexer_topk(
            idx_q.ptr(),
            idx_w.ptr(),
            idx_k_cache.ptr(),
            scores_scratch.ptr(),
            topk_idx.ptr(),
            pos as i32,
            pd,
            max_seq_cap as i32,
            rows as i32,
            topk as i32,
            st.raw(),
        ))
    }
}

pub fn mqa_attn(
    q: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    topk_idx: Option<&DevBuf>,
    out: &mut DevBuf,
    split_buf: Option<&mut DevBuf>,
    pos: usize,
    pos_dev: Option<&DevBuf>,
    rows: usize,
    n_heads: usize,
    topk: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let tk = topk_idx.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    let sb = split_buf.map_or(core::ptr::null_mut(), |b| b.ptr());
    let pd = pos_dev.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void);
    unsafe {
        CudaError::check(ffi::gb_m5_mqa_attn(
            q.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            tk,
            out.ptr(),
            sb,
            pos as i32,
            pd,
            rows as i32,
            n_heads as i32,
            topk as i32,
            st.raw(),
        ))
    }
}

pub fn pack_fused_reduce(
    mixer_bf16: &DevBuf,
    routed_f32: &DevBuf,
    fused_f32: &mut DevBuf,
    n_mixer: usize,
    n_routed: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_pack_fused_reduce(
            mixer_bf16.ptr(),
            routed_f32.ptr(),
            fused_f32.ptr(),
            n_mixer as i32,
            n_routed as i32,
            st.raw(),
        ))
    }
}

pub fn unpack_fused_reduce(
    fused_f32: &DevBuf,
    mixer_bf16: &mut DevBuf,
    routed_bf16: &mut DevBuf,
    n_mixer: usize,
    n_routed: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_unpack_fused_reduce(
            fused_f32.ptr(),
            mixer_bf16.ptr(),
            routed_bf16.ptr(),
            n_mixer as i32,
            n_routed as i32,
            st.raw(),
        ))
    }
}

pub fn split4_bf16(
    src: &DevBuf,
    dst0: &mut DevBuf,
    n0: usize,
    dst1: &mut DevBuf,
    n1: usize,
    dst2: &mut DevBuf,
    n2: usize,
    dst3: &mut DevBuf,
    n3: usize,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_split4_bf16(
            src.ptr(),
            dst0.ptr(),
            n0 as i32,
            dst1.ptr(),
            n1 as i32,
            dst2.ptr(),
            n2 as i32,
            dst3.ptr(),
            n3 as i32,
            rows as i32,
            st.raw(),
        ))
    }
}

pub fn zero_u32(dst: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_zero_u32(dst.ptr(), n as i32, st.raw())) }
}

pub fn concat2_bf16(
    a: &DevBuf,
    b: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    dim_a: usize,
    dim_b: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_concat2_bf16(a.ptr(), b.ptr(), out.ptr(), rows as i32, dim_a as i32, dim_b as i32, st.raw()))
    }
}

pub fn add_bf16_inplace(dst: &mut DevBuf, add: &DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    unsafe { CudaError::check(ffi::gb_m5_add_bf16_inplace(dst.ptr(), add.ptr(), n as i32, st.raw())) }
}

pub fn split2_bf16(
    src: &DevBuf,
    dst0: &mut DevBuf,
    n0: usize,
    dst1: &mut DevBuf,
    n1: usize,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_split2_bf16(src.ptr(), dst0.ptr(), n0 as i32, dst1.ptr(), n1 as i32, rows as i32, st.raw()))
    }
}

pub fn topk_f32(
    logits: &DevBuf,
    out_ids: &mut DevBuf,
    out_vals: &mut DevBuf,
    out_lse: Option<&mut DevBuf>,
    rows: usize,
    vocab: usize,
    k: usize,
    id_offset: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let lse = out_lse.map_or(core::ptr::null_mut(), |b| b.ptr());
    unsafe {
        CudaError::check(ffi::gb_m5_topk_f32(
            logits.ptr(),
            out_ids.ptr(),
            out_vals.ptr(),
            lse,
            rows as i32,
            vocab as i32,
            k as i32,
            id_offset as i32,
            st.raw(),
        ))
    }
}

pub fn pack_topk_pairs(
    ids: &DevBuf,
    vals: &DevBuf,
    dst_pairs: &mut DevBuf,
    dst_offset_pairs: usize,
    total: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_pack_topk_pairs(
            ids.ptr(),
            vals.ptr(),
            dst_pairs.ptr(),
            dst_offset_pairs as i32,
            total as i32,
            st.raw(),
        ))
    }
}

pub fn merge_topk(
    gathered_pairs: &DevBuf,
    out_ids: &mut DevBuf,
    out_vals: &mut DevBuf,
    rows: usize,
    k: usize,
    ranks: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_merge_topk(
            gathered_pairs.ptr(),
            out_ids.ptr(),
            out_vals.ptr(),
            rows as i32,
            k as i32,
            ranks as i32,
            st.raw(),
        ))
    }
}

/// Mirror of `NmProj` (56 bytes, `csrc/nemotron_moe.cu`) so we can pass 512-expert EXL3 tables to `gb_nm2_gemmk`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NmProjDesc {
    w: u64,
    suh: u64,
    svh: u64,
    bias: u64,
    cb: u64,
    fmt: i32,
    twice: i32,
    k: i32,
    n: i32,
}

const FMT_EXL3: i32 = 0;
const FMT_BF16: i32 = 1;
const FMT_ABSENT: i32 = 2;
const FMT_F16: i32 = 3;

fn cb_idx(cb: gb_exl3::Codebook) -> i32 {
    match cb {
        gb_exl3::Codebook::Inst3 => 0,
        gb_exl3::Codebook::Mcg => 1,
        gb_exl3::Codebook::Mul1 => 2,
    }
}

/// Device-side table of 512 EXL3 projections (for w1 or w2 of one Mistral 5 Flash MoE layer).
pub struct M5ExpertTable {
    _owners: Vec<Proj>,
    pub tab: DevBuf,
}

impl M5ExpertTable {
    pub fn new(experts: Vec<Proj>, k: usize, n: usize) -> Result<Self, CudaError> {
        if experts.len() != M5_EXPERTS {
            return Err(CudaError(1));
        }
        let mut descs = Vec::with_capacity(M5_EXPERTS);
        for p in &experts {
            let desc = match p {
                Proj::Exl3 { k: pk, n: pn, bits, codebook, trellis, suh, svh, bias } => {
                    assert_eq!(*pk, k);
                    assert_eq!(*pn, n);
                    NmProjDesc {
                        w: trellis.ptr() as u64,
                        suh: suh.ptr() as u64,
                        svh: svh.ptr() as u64,
                        bias: bias.as_ref().map_or(0, |b| b.ptr() as u64),
                        cb: 0, // gb_nm2_gemmk computes Mul1 inline
                        fmt: FMT_EXL3 | (cb_idx(*codebook) << 4),
                        twice: bits.twice() as i32,
                        k: *pk as i32,
                        n: *pn as i32,
                    }
                }
                Proj::Bf16 { k: pk, n: pn, w } => {
                    NmProjDesc { w: w.ptr() as u64, fmt: FMT_BF16, k: *pk as i32, n: *pn as i32, ..Default::default() }
                }
                Proj::F16 { k: pk, n: pn, w } => {
                    NmProjDesc { w: w.ptr() as u64, fmt: FMT_F16, k: *pk as i32, n: *pn as i32, ..Default::default() }
                }
                Proj::Absent => NmProjDesc { fmt: FMT_ABSENT, k: k as i32, n: n as i32, ..Default::default() },
            };
            descs.push(desc);
        }
        let tab = DevBuf::from_slice(&descs)?;
        Ok(Self { _owners: experts, tab })
    }
}

/// Reusable scratch buffers for Mistral 5 Flash routed MoE (up to `max_rows` tokens).
pub struct M5MoeScratch {
    pub max_rows: usize,
    pub logits: DevBuf,  // [max_rows, 512] f32
    pub pick: DevBuf,    // [max_rows, 10] i32
    pub wts: DevBuf,     // [max_rows, 10] f32
    pub cnt: DevBuf,     // [512] i32
    pub lists: DevBuf,   // [512, max_rows] i32
    pub active: DevBuf,  // [512] i32
    pub nact: DevBuf,    // [1] i32
    pub lat_f32: DevBuf, // [max_rows, 1536] f32
    pub h_mid: DevBuf,   // [max_rows * 10, 7168] f32
    pub y_exp: DevBuf,   // [max_rows * 10, 1536] f32
    pub partial: DevBuf, // [max_rows * 10 * 8, 7168] f32 (S=8 slices max)
    pub tickets: DevBuf, // [512 * 56 * npass] u32
    pub npass: usize,
    pub routed_f32: DevBuf, // [max_rows, 1536] f32
}

impl M5MoeScratch {
    pub fn new(max_rows: usize) -> Result<Self, CudaError> {
        let max_p = max_rows * M5_TOP_K;
        let npass = max_rows.div_ceil(8).max(1);
        let max_slices = 8usize;
        let tickets_len = M5_EXPERTS * (M5_EXPERT_HIDDEN / 128) * npass;
        Ok(Self {
            max_rows,
            logits: DevBuf::alloc(max_rows * M5_EXPERTS * 4)?,
            pick: DevBuf::alloc(max_p * 4)?,
            wts: DevBuf::alloc(max_p * 4)?,
            cnt: DevBuf::alloc(M5_EXPERTS * 4)?,
            lists: DevBuf::alloc(M5_EXPERTS * max_rows * 4)?,
            active: DevBuf::alloc(M5_EXPERTS * 4)?,
            nact: DevBuf::alloc(4)?,
            lat_f32: DevBuf::alloc(max_rows * M5_LATENT_DIM * 4)?,
            h_mid: DevBuf::alloc(max_p * M5_EXPERT_HIDDEN * 4)?,
            y_exp: DevBuf::alloc(max_p * M5_LATENT_DIM * 4)?,
            partial: DevBuf::alloc(max_p * max_slices * M5_EXPERT_HIDDEN * 4)?,
            tickets: DevBuf::zeroed(tickets_len * 4)?,
            npass,
            routed_f32: DevBuf::alloc(max_rows * M5_LATENT_DIM * 4)?,
        })
    }

    /// Run owned routed experts [owned_lo, owned_hi) on `lat_bf16` [rows, 1536], producing partial sum in `self.routed_f32` [rows, 1536] F32.
    pub fn forward_owned(
        &mut self,
        x_sc_bf16: &DevBuf, // [rows, 5632] BF16
        lat_bf16: &DevBuf,  // [rows, 1536] BF16
        gate_bf16: &DevBuf, // [512, 5632] BF16
        bias_f32: &DevBuf,  // [512] F32
        w1: &M5ExpertTable,
        w2: &M5ExpertTable,
        rows: usize,
        hidden: usize,
        owned_lo: usize,
        owned_hi: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if rows == 0 || rows > self.max_rows {
            return Err(CudaError(1));
        }
        let p_rows = rows * M5_TOP_K;
        let zgroups = p_rows.min(M5_EXPERTS);

        // 1. Router logits [rows, 512] F32 = x_sc @ gate^T
        bf16_linear(x_sc_bf16, gate_bf16, &mut self.logits, rows, hidden, M5_EXPERTS, true, st)?;

        // 2. Top-10 logit-space bias + normalized sigmoid * 3.16 + owned bucketing
        unsafe {
            CudaError::check(ffi::gb_m5_router_select_bucket(
                self.logits.ptr(),
                bias_f32.ptr(),
                M5_ROUTED_SCALE,
                rows as i32,
                rows as i32,
                owned_lo as i32,
                owned_hi as i32,
                self.pick.ptr(),
                self.wts.ptr(),
                self.cnt.ptr(),
                self.lists.ptr(),
                self.active.ptr(),
                self.nact.ptr(),
                st.raw(),
            ))?;
        }

        // 3. Cast lat_bf16 -> lat_f32 [rows, 1536]
        bf16_to_f32(lat_bf16, &mut self.lat_f32, rows * M5_LATENT_DIM, st)?;

        // 4. W1: [1536 -> 7168], EXL3 3-bit Mul1 via gb_nm2_gemmk (S=4 since 1536/16=96, 96%4==0; div=10)
        // Zero only the active ticket slice for `rows` so decode (rows=1) zeroes 114 KB instead of 3.67 MB!
        let npass_cur = rows.div_ceil(8).max(1);
        let tickets_cur = M5_EXPERTS * (M5_EXPERT_HIDDEN / 128) * npass_cur;
        zero_u32(&mut self.tickets, tickets_cur, st)?;
        unsafe {
            CudaError::check(ffi::gb_nm2_gemmk(
                self.lat_f32.ptr(),
                M5_TOP_K as i32,
                M5_LATENT_DIM as i32,
                self.lists.ptr(),
                self.cnt.ptr(),
                self.active.ptr(),
                self.nact.ptr(),
                0,
                rows as i32,
                w1.tab.ptr(),
                zgroups as i32,
                M5_LATENT_DIM as i32,
                M5_EXPERT_HIDDEN as i32,
                4,
                self.partial.ptr(),
                p_rows as i32,
                self.h_mid.ptr(),
                0,
                core::ptr::null(),
                self.tickets.ptr(),
                npass_cur as i32,
                st.raw(),
            ))?;
        }

        // 5. Clamped ReLU^2(16.0) in-place on h_mid [rows*10, 7168]
        clamped_relu2_f32(&mut self.h_mid, p_rows * M5_EXPERT_HIDDEN, M5_CLAMP_SCALE, st)?;

        // 6. W2: [7168 -> 1536], EXL3 3-bit Mul1 via gb_nm2_gemmk (S=8 since 7168/16=448, 448%8==0; div=1)
        zero_u32(&mut self.tickets, tickets_cur, st)?;
        unsafe {
            CudaError::check(ffi::gb_nm2_gemmk(
                self.h_mid.ptr(),
                1,
                M5_EXPERT_HIDDEN as i32,
                self.lists.ptr(),
                self.cnt.ptr(),
                self.active.ptr(),
                self.nact.ptr(),
                0,
                rows as i32,
                w2.tab.ptr(),
                zgroups as i32,
                M5_EXPERT_HIDDEN as i32,
                M5_LATENT_DIM as i32,
                8,
                self.partial.ptr(),
                p_rows as i32,
                self.y_exp.ptr(),
                0,
                core::ptr::null(),
                self.tickets.ptr(),
                npass_cur as i32,
                st.raw(),
            ))?;
        }

        // 7. Combine owned expert slots -> routed_f32 [rows, 1536] F32
        unsafe {
            CudaError::check(ffi::gb_m5_moe_combine_owned(
                self.y_exp.ptr(),
                self.pick.ptr(),
                self.wts.ptr(),
                self.routed_f32.ptr(),
                rows as i32,
                M5_LATENT_DIM as i32,
                owned_lo as i32,
                owned_hi as i32,
                st.raw(),
            ))?;
        }
        Ok(())
    }
}

#[cfg(all(test, not(gb_no_cuda)))]
mod tests {
    use super::*;

    fn f2bf(x: f32) -> u16 {
        let u = x.to_bits();
        let lsb = (u >> 16) & 1;
        let rounded = u.wrapping_add(0x7fff + lsb);
        (rounded >> 16) as u16
    }

    fn bf2f(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn wide_residual_and_clamped_relu2_oracle() {
        if !crate::device_available() {
            return;
        }
        let st = Stream::new().unwrap();
        let rows = 2usize;
        let hidden = 64usize;
        let s_host: Vec<u16> = (0..rows * 3 * hidden).map(|i| f2bf(((i as f32) * 0.031 - 1.7).sin())).collect();
        let rlogit: Vec<u16> = [0.2f32, -0.5, 0.9].iter().map(|&v| f2bf(v)).collect();
        let nw: Vec<u16> = (0..hidden).map(|i| f2bf(0.8 + 0.01 * i as f32)).collect();
        let wlogit: Vec<u16> = [-4.5f32, -4.4, -4.6].iter().map(|&v| f2bf(v)).collect();
        let retlogit: Vec<u16> = [4.0f32, 4.1, 3.9].iter().map(|&v| f2bf(v)).collect();

        let mut d_s = DevBuf::from_slice(&s_host).unwrap();
        let d_rl = DevBuf::from_slice(&rlogit).unwrap();
        let d_nw = DevBuf::from_slice(&nw).unwrap();
        let d_wl = DevBuf::from_slice(&wlogit).unwrap();
        let d_ret = DevBuf::from_slice(&retlogit).unwrap();
        let mut d_out = DevBuf::alloc(rows * hidden * 2).unwrap();

        wide_read_norm(&d_s, &d_rl, &d_nw, &mut d_out, rows, hidden, 3, 1e-5, &st).unwrap();
        st.sync().unwrap();
        let got: Vec<u16> = d_out.to_vec().unwrap();

        // CPU oracle
        let u: Vec<f32> = rlogit.iter().map(|&b| bf2f(f2bf(1.0 / (1.0 + (-bf2f(b)).exp())))).collect();
        for r in 0..rows {
            let mut mixed = vec![0.0f32; hidden];
            let mut sq = 0.0f32;
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for s in 0..3 {
                    acc += bf2f(s_host[(r * 3 + s) * hidden + h]) * u[s];
                }
                mixed[h] = bf2f(f2bf(acc));
                sq += mixed[h] * mixed[h];
            }
            let inv = (sq / hidden as f32 + 1e-5).sqrt().recip();
            for h in 0..hidden {
                let exp = bf2f(f2bf(mixed[h] * inv * bf2f(nw[h])));
                let g = bf2f(got[r * hidden + h]);
                assert!((g - exp).abs() <= 1e-2, "wide_read_norm mismatch r={r} h={h}: got={g} exp={exp}");
            }
        }

        // Write + clamped_relu2 check
        let upd = d_out;
        wide_write(&mut d_s, &upd, None, &d_wl, &d_ret, rows, hidden, 3, 0.1, &st).unwrap();
        let mut d_act = DevBuf::from_slice(&[-5.0f32, 0.0, 2.0, 20.0, 100.0]).unwrap();
        clamped_relu2_f32(&mut d_act, 5, 16.0, &st).unwrap();
        st.sync().unwrap();
        let act: Vec<f32> = d_act.to_vec().unwrap();
        assert_eq!(act[0], 0.0);
        assert_eq!(act[1], 0.0);
        let exp4 = bf2f(f2bf(16.0 * (100.0f32 / 16.0).tanh())).powi(2);
        assert!((act[4] - exp4).abs() < 1e-3, "clamped_relu2 got={} exp={}", act[4], exp4);
    }

    #[test]
    fn gdp_conv_and_recurrence_oracle() {
        if !crate::device_available() {
            return;
        }
        let st = Stream::new().unwrap();
        let rows = 3usize;
        let n_heads = 2usize;
        let q_ch = n_heads * 128;
        let k_ch = n_heads * 3 * 128;
        let v_ch = n_heads * 3 * 64;

        let mk_bf = |n: usize, seed: f32| -> Vec<u16> { (0..n).map(|i| f2bf(((i as f32) * 0.07 + seed).sin() * 0.5)).collect() };
        let q_in = mk_bf(rows * q_ch, 1.0);
        let k_in = mk_bf(rows * k_ch, 2.0);
        let v_in = mk_bf(rows * v_ch, 3.0);
        let qw = mk_bf(q_ch * 4, 0.1);
        let kw = mk_bf(k_ch * 4, 0.2);
        let vw = mk_bf(v_ch * 4, 0.3);
        let beta = mk_bf(rows * n_heads * 3, 0.4);
        let decay = mk_bf(rows * n_heads, 0.5);
        let a_log: Vec<u16> = (0..n_heads).map(|i| f2bf(-0.5 + 0.1 * i as f32)).collect();
        let dt_bias: Vec<u16> = (0..n_heads).map(|i| f2bf(0.2 + 0.05 * i as f32)).collect();
        let ogate = mk_bf(rows * n_heads * 64, 0.6);
        let onorm: Vec<u16> = (0..n_heads * 64).map(|_| f2bf(1.0)).collect();

        let d_qi = DevBuf::from_slice(&q_in).unwrap();
        let d_ki = DevBuf::from_slice(&k_in).unwrap();
        let d_vi = DevBuf::from_slice(&v_in).unwrap();
        let d_qw = DevBuf::from_slice(&qw).unwrap();
        let d_kw = DevBuf::from_slice(&kw).unwrap();
        let d_vw = DevBuf::from_slice(&vw).unwrap();
        let mut d_qcs = DevBuf::zeroed(q_ch * 3 * 2).unwrap();
        let mut d_kcs = DevBuf::zeroed(k_ch * 3 * 2).unwrap();
        let mut d_vcs = DevBuf::zeroed(v_ch * 3 * 2).unwrap();
        let mut d_qf = DevBuf::alloc(rows * q_ch * 4).unwrap();
        let mut d_kf = DevBuf::alloc(rows * k_ch * 4).unwrap();
        let mut d_vf = DevBuf::alloc(rows * v_ch * 4).unwrap();

        gdp_conv_silu(&d_qi, &d_qw, &mut d_qcs, &mut d_qf, rows, q_ch, &st).unwrap();
        gdp_conv_silu(&d_ki, &d_kw, &mut d_kcs, &mut d_kf, rows, k_ch, &st).unwrap();
        gdp_conv_silu(&d_vi, &d_vw, &mut d_vcs, &mut d_vf, rows, v_ch, &st).unwrap();

        let d_beta = DevBuf::from_slice(&beta).unwrap();
        let d_dec = DevBuf::from_slice(&decay).unwrap();
        let d_alog = DevBuf::from_slice(&a_log).unwrap();
        let d_dtb = DevBuf::from_slice(&dt_bias).unwrap();
        let d_og = DevBuf::from_slice(&ogate).unwrap();
        let d_on = DevBuf::from_slice(&onorm).unwrap();
        let mut d_state = DevBuf::zeroed(n_heads * 64 * 128 * 4).unwrap();
        let mut d_out = DevBuf::alloc(rows * n_heads * 64 * 2).unwrap();

        gdp_recurrence(
            &d_qf,
            &d_kf,
            &d_vf,
            &d_beta,
            &d_dec,
            &d_alog,
            &d_dtb,
            &d_og,
            &d_on,
            &mut d_state,
            &mut d_out,
            rows,
            n_heads,
            1e-5,
            &st,
        )
        .unwrap();
        st.sync().unwrap();

        let qf: Vec<f32> = d_qf.to_vec().unwrap();
        let kf: Vec<f32> = d_kf.to_vec().unwrap();
        let vf: Vec<f32> = d_vf.to_vec().unwrap();
        let got: Vec<u16> = d_out.to_vec().unwrap();

        // CPU oracle for recurrence on the conv outputs
        let mut state = vec![0.0f32; n_heads * 64 * 128];
        let mut max_diff = 0.0f32;
        for h in 0..n_heads {
            let ae = bf2f(a_log[h]).exp();
            let dtb = bf2f(dt_bias[h]);
            for t in 0..rows {
                let q = &qf[(t * n_heads + h) * 128..(t * n_heads + h + 1) * 128];
                let qn = (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let q: Vec<f32> = q.iter().map(|x| x / qn).collect();
                let xdec = bf2f(decay[t * n_heads + h]) + dtb;
                let sp = if xdec > 20.0 { xdec } else { xdec.exp().ln_1p() };
                let g = (-ae * sp).max(-20.0).exp();
                for v in &mut state[h * 64 * 128..(h + 1) * 64 * 128] {
                    *v *= g;
                }
                for j in 0..3 {
                    let kk = &kf[((t * n_heads + h) * 3 + j) * 128..((t * n_heads + h) * 3 + j + 1) * 128];
                    let kn = (kk.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                    let kk: Vec<f32> = kk.iter().map(|x| x / kn).collect();
                    let vv = &vf[((t * n_heads + h) * 3 + j) * 64..((t * n_heads + h) * 3 + j + 1) * 64];
                    let b = 1.0 / (1.0 + (-bf2f(beta[(t * n_heads + h) * 3 + j])).exp());
                    for r in 0..64 {
                        let row = &mut state[(h * 64 + r) * 128..(h * 64 + r + 1) * 128];
                        let dot: f32 = row.iter().zip(&kk).map(|(a, c)| a * c).sum();
                        let upd = (vv[r] - dot) * b;
                        for c in 0..128 {
                            row[c] += upd * kk[c];
                        }
                    }
                }
                let mut o = [0.0f32; 64];
                for r in 0..64 {
                    let row = &state[(h * 64 + r) * 128..(h * 64 + r + 1) * 128];
                    let qdot: f32 = row.iter().zip(&q).map(|(a, c)| a * c).sum();
                    let og = bf2f(ogate[(t * n_heads + h) * 64 + r]);
                    let sg = og / (1.0 + (-og).exp());
                    o[r] = bf2f(f2bf(qdot * (128.0f32).sqrt().recip())) * sg;
                }
                let sq: f32 = o.iter().map(|x| x * x).sum();
                let inv = (sq / 64.0 + 1e-5).sqrt().recip();
                for r in 0..64 {
                    let exp = bf2f(f2bf(o[r] * inv));
                    let gval = bf2f(got[(t * n_heads + h) * 64 + r]);
                    max_diff = max_diff.max((gval - exp).abs());
                }
            }
        }
        assert!(max_diff < 1e-2, "gdp_recurrence max_diff={max_diff}");
    }

    #[test]
    fn mqa_sparse_indexer_and_router_tp2_oracle() {
        if !crate::device_available() {
            return;
        }
        let st = Stream::new().unwrap();

        // Test sparse indexer top-k + MQA attention (seq=40, topk=8)
        let seq = 40usize;
        let topk = 8usize;
        let k_c: Vec<u16> = (0..seq * 256).map(|i| f2bf(((i as f32) * 0.013).sin())).collect();
        let v_c: Vec<u16> = (0..seq * 256).map(|i| f2bf(((i as f32) * 0.017).cos())).collect();
        let ik_c: Vec<u16> = (0..seq * 128).map(|i| f2bf(((i as f32) * 0.023).sin())).collect();
        let q: Vec<u16> = (0..32 * 256).map(|i| f2bf(((i as f32) * 0.019).cos())).collect();
        let iq: Vec<u16> = (0..8 * 128).map(|i| f2bf(((i as f32) * 0.029).sin())).collect();
        let iw: Vec<u16> = (0..8).map(|i| f2bf(0.5 + 0.1 * i as f32)).collect();

        let d_kc = DevBuf::from_slice(&k_c).unwrap();
        let d_vc = DevBuf::from_slice(&v_c).unwrap();
        let d_ikc = DevBuf::from_slice(&ik_c).unwrap();
        let d_q = DevBuf::from_slice(&q).unwrap();
        let d_iq = DevBuf::from_slice(&iq).unwrap();
        let d_iw = DevBuf::from_slice(&iw).unwrap();
        let mut d_sc = DevBuf::alloc(seq * 4).unwrap();
        let mut d_tk = DevBuf::alloc(topk * 4).unwrap();
        let mut d_out = DevBuf::alloc(32 * 256 * 2).unwrap();

        let mut d_split = DevBuf::alloc(32 * 16 * 258 * 4).unwrap();
        indexer_topk(&d_iq, &d_iw, &d_ikc, &mut d_sc, &mut d_tk, seq - 1, None, seq, 1, topk, &st).unwrap();
        mqa_attn(&d_q, &d_kc, &d_vc, Some(&d_tk), &mut d_out, Some(&mut d_split), seq - 1, None, 1, 32, topk, &st).unwrap();
        st.sync().unwrap();

        let tk_gpu: Vec<i32> = d_tk.to_vec().unwrap();
        let mut scores_cpu = vec![0.0f32; seq];
        for s in 0..seq {
            let mut tot = 0.0f32;
            for h in 0..8 {
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += bf2f(iq[h * 128 + d]) * bf2f(ik_c[s * 128 + d]);
                }
                if dot > 0.0 {
                    tot += bf2f(iw[h]) * 0.03125 * dot;
                }
            }
            scores_cpu[s] = tot;
        }
        let mut order: Vec<usize> = (0..seq).collect();
        order.sort_by(|&a, &b| scores_cpu[b].total_cmp(&scores_cpu[a]).then_with(|| a.cmp(&b)));
        let mut exp_set: Vec<i32> = order[..topk].iter().map(|&x| x as i32).collect();
        exp_set.sort();
        assert_eq!(tk_gpu, exp_set, "indexer top-k mismatch or unsorted");

        // Test TP2 router split: owned [0..256) + [256..512) must sum to full [0..512)
        let logits: Vec<f32> = (0..M5_EXPERTS).map(|e| ((e as f32) * 0.13).sin() * 2.0).collect();
        let bias: Vec<f32> = (0..M5_EXPERTS).map(|e| ((e as f32) * 0.07).cos() * 0.3).collect();
        let d_lg = DevBuf::from_slice(&logits).unwrap();
        let d_bi = DevBuf::from_slice(&bias).unwrap();
        let pick = DevBuf::alloc(10 * 4).unwrap();
        let wts = DevBuf::alloc(10 * 4).unwrap();
        let cnt = DevBuf::alloc(512 * 4).unwrap();
        let lists = DevBuf::alloc(512 * 4).unwrap();
        let active = DevBuf::alloc(512 * 4).unwrap();
        let nact = DevBuf::alloc(4).unwrap();

        unsafe {
            CudaError::check(ffi::gb_m5_router_select_bucket(
                d_lg.ptr(),
                d_bi.ptr(),
                M5_ROUTED_SCALE,
                1,
                1,
                0,
                256,
                pick.ptr(),
                wts.ptr(),
                cnt.ptr(),
                lists.ptr(),
                active.ptr(),
                nact.ptr(),
                st.raw(),
            ))
            .unwrap();
        }
        st.sync().unwrap();
        let n0: Vec<i32> = nact.to_vec().unwrap();
        unsafe {
            CudaError::check(ffi::gb_m5_router_select_bucket(
                d_lg.ptr(),
                d_bi.ptr(),
                M5_ROUTED_SCALE,
                1,
                1,
                256,
                512,
                pick.ptr(),
                wts.ptr(),
                cnt.ptr(),
                lists.ptr(),
                active.ptr(),
                nact.ptr(),
                st.raw(),
            ))
            .unwrap();
        }
        st.sync().unwrap();
        let n1: Vec<i32> = nact.to_vec().unwrap();
        assert_eq!(n0[0] + n1[0], 10, "TP2 owned expert counts must sum to top-10");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_conv_silu_snaps(
    x: &DevBuf,
    conv_w: &DevBuf,
    conv_state: &mut DevBuf,
    out_f32: &mut DevBuf,
    s0: *mut core::ffi::c_void,
    s1: *mut core::ffi::c_void,
    s2: *mut core::ffi::c_void,
    rows: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_gdp_conv_silu_snaps(
            x.ptr(),
            conv_w.ptr(),
            conv_state.ptr(),
            out_f32.ptr(),
            s0,
            s1,
            s2,
            rows as i32,
            channels as i32,
            st.raw(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_recurrence_snaps(
    q_all: &DevBuf,
    k_all: &DevBuf,
    v_all: &DevBuf,
    beta_all: &DevBuf,
    decay_all: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    o_gate_all: &DevBuf,
    o_norm_w: &DevBuf,
    state_global: &mut DevBuf,
    out_bf16: &mut DevBuf,
    s0: *mut core::ffi::c_void,
    s1: *mut core::ffi::c_void,
    s2: *mut core::ffi::c_void,
    rows: usize,
    n_heads: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_gdp_recurrence_snaps(
            q_all.ptr(),
            k_all.ptr(),
            v_all.ptr(),
            beta_all.ptr(),
            decay_all.ptr(),
            a_log.ptr(),
            dt_bias.ptr(),
            o_gate_all.ptr(),
            o_norm_w.ptr(),
            state_global.ptr(),
            out_bf16.ptr(),
            s0,
            s1,
            s2,
            rows as i32,
            n_heads as i32,
            eps,
            st.raw(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mtp_chain_advance(
    topk_ids: &DevBuf,
    tok_id_dst: &mut DevBuf,
    pos_dev: &mut DevBuf,
    draft_out: &mut DevBuf,
    step_idx: usize,
    advance_state: bool,
    x_norm: &DevBuf,
    mtp_h_in: &mut DevBuf,
    h: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_mtp_chain_advance(
            topk_ids.ptr(),
            tok_id_dst.ptr(),
            pos_dev.ptr(),
            draft_out.ptr(),
            step_idx as i32,
            if advance_state { 1 } else { 0 },
            x_norm.ptr(),
            mtp_h_in.ptr(),
            h as i32,
            st.raw(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn argmax_bf16(
    logits_bf16: &DevBuf,
    scratch_ids: &mut DevBuf,
    scratch_vals: &mut DevBuf,
    out_id: &mut DevBuf,
    out_val: &mut DevBuf,
    vocab: usize,
    id_offset: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        CudaError::check(ffi::gb_m5_argmax_bf16(
            logits_bf16.ptr(),
            scratch_ids.ptr(),
            scratch_vals.ptr(),
            out_id.ptr(),
            out_val.ptr(),
            vocab as i32,
            id_offset as i32,
            st.raw(),
        ))
    }
}
