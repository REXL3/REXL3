//! Ling-owned FrostMoE decode (`csrc/ling_fmoe.cu`): bit-identical to [`fmoe::forward`] on every input, with the
//! group-limited router caching each lane's 16 sigmoid/biased scores in registers (1x `expf` per expert instead of the
//! legacy 9x reload), the router GEMV fused into the route launch on the Ling-3.1 shape ([`forward_with_router`]:
//! one 32-CTA launch writes the fp32 logits and routes, then gate/up and down), and the 4-CTA/SM
//! `ling_gate_up_kernel` whose atomic counters (like `ling_down_kernel`'s) self-reset, so no zero-fill launches are
//! needed. Used by `bailing_moe_v3` for decode/verify windows (trunk and the L72 MTP drafter).
#![allow(clippy::too_many_arguments)]

use crate::fmoe::{GroupRoute, LogitsDtype, Shape, SwigluLimit};
use crate::fn_moe::ExpertTables;
use crate::rt::{CudaError, DevBuf, Stream};

/// Refuses a buffer smaller than what a launch touches, before anything is queued (`CudaError(1)`, as an invalid value).
fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("{what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_ling_fmoe_workspace_bytes(max_tokens: i32, top_k: i32, h: i32, i: i32, kc: i32) -> usize;
        pub fn gb_ling_fmoe_forward(
            x: *const c_void, logits: *const c_void, logits_f32: i32, shared_gate: *const c_void,
            g_t: *const u64, g_su: *const u64, g_sv: *const u64,
            u_t: *const u64, u_su: *const u64, u_sv: *const u64,
            d_t: *const u64, d_su: *const u64, d_sv: *const u64,
            ktab: *const i32, out: *mut c_void,
            t: i32, ne: i32, top_k: i32, h: i32, i: i32, kc: i32, max_tokens: i32,
            ws: *mut c_void, stream: *mut c_void,
            expert_bias: *const f32, n_group: i32, topk_group: i32,
            routed_limit: f32, shared_limit: f32, routed_scaling: f32, post_silu: i32,
        ) -> i32;
        pub fn gb_ling_fmoe_forward_with_router(
            x: *const c_void, router_w: *const c_void, logits: *mut c_void, shared_gate: *const c_void,
            g_t: *const u64, g_su: *const u64, g_sv: *const u64,
            u_t: *const u64, u_su: *const u64, u_sv: *const u64,
            d_t: *const u64, d_su: *const u64, d_sv: *const u64,
            ktab: *const i32, out: *mut c_void,
            t: i32, ne: i32, top_k: i32, h: i32, i: i32, kc: i32, max_tokens: i32,
            ws: *mut c_void, stream: *mut c_void,
            expert_bias: *const f32, n_group: i32, topk_group: i32,
            routed_limit: f32, shared_limit: f32, routed_scaling: f32, post_silu: i32,
            hidden: *const c_void, norm_w: *const f32, norm_out: *mut c_void, eps: f32,
            suh_p0: *const c_void, xh_p0: *mut c_void,
            suh_p1: *const c_void, xh_p1: *mut c_void,
            suh_p2: *const c_void, xh_p2: *mut c_void,
        ) -> i32;
        pub fn gb_ling_fmoep_workspace_bytes(max_tokens: i32, top_k: i32, ne: i32, h: i32, i: i32) -> usize;
        pub fn gb_ling_fmoep_fp8_workspace_bytes(max_tokens: i32, top_k: i32, ne: i32, h: i32, i: i32) -> usize;
        pub fn gb_ling_fmoep_forward_with_epilogue(
            x: *const c_void, logits: *const c_void, logits_f32: i32, shared_gate: *const c_void,
            g_t: *const u64, g_su: *const u64, g_sv: *const u64,
            u_t: *const u64, u_su: *const u64, u_sv: *const u64,
            d_t: *const u64, d_su: *const u64, d_sv: *const u64,
            ktab: *const i32, out: *mut c_void,
            t: i32, ne: i32, top_k: i32, h: i32, i: i32, max_tokens: i32,
            ws: *mut c_void, stream: *mut c_void,
            expert_bias: *const f32, n_group: i32, topk_group: i32,
            routed_limit: f32, shared_limit: f32, routed_scaling: f32, post_silu: i32,
            hidden: *const c_void, norm_w: *const f32, norm_out: *mut c_void, eps: f32,
            next_suh: *const c_void, next_xh: *mut c_void,
        ) -> i32;
        pub fn gb_ling_fmoep_forward_with_epilogue_sz(
            x: *const c_void, logits: *const c_void, logits_f32: i32, shared_gate: *const c_void,
            g_t: *const u64, g_su: *const u64, g_sv: *const u64,
            u_t: *const u64, u_su: *const u64, u_sv: *const u64,
            d_t: *const u64, d_su: *const u64, d_sv: *const u64,
            ktab: *const i32, out: *mut c_void,
            t: i32, ne: i32, top_k: i32, h: i32, i: i32, max_tokens: i32,
            ws: *mut c_void, ws_bytes: usize, stream: *mut c_void,
            expert_bias: *const f32, n_group: i32, topk_group: i32,
            routed_limit: f32, shared_limit: f32, routed_scaling: f32, post_silu: i32,
            hidden: *const c_void, norm_w: *const f32, norm_out: *mut c_void, eps: f32,
            next_suh: *const c_void, next_xh: *mut c_void,
        ) -> i32;
    }
}

/// Workspace bytes for up to `max_tokens` rows a call (the same layout as [`fmoe::workspace_bytes`]).
pub fn workspace_bytes(max_tokens: usize, top_k: usize, h: usize, i: usize, kc: usize) -> usize {
    unsafe { ffi::gb_ling_fmoe_workspace_bytes(max_tokens as i32, top_k as i32, h as i32, i as i32, kc as i32) }
}

/// The C ABI `logits_f32` flag (mirrors `fmoe::LogitsDtype::code`, which is private to `fmoe`).
fn logits_ffi_code(ld: LogitsDtype) -> i32 {
    match ld {
        LogitsDtype::Bf16 => 0,
        LogitsDtype::F32 => 1,
    }
}

/// One MoE layer for `shape.t` rows: route (top-k softmax of `logits` `[t, ne]` of `ld` — bf16, or fp32 for
/// Ling-3.1's `router_dtype = "fp32"`; shared expert weighted by sigmoid(`shared_gate` bf16 `[t]`)), every expert
/// run once for all rows that picked it, `out` bf16 `[t, h]`. Bit-identical to [`fmoe::forward`] with the same
/// arguments. `gr` (`None`: legacy softmax) and `limits` select the group-limited noaux_tc router and the SwiGLU
/// clamps. `shared_gate` `Some` runs the shared expert (entry `NE`) inside the grouped MoE; `None` queues a
/// routed-only call (`shared_gate == nullptr`, `KT = top_k` entries a row, no shared entry: the caller has already
/// run the shared expert separately), the same null-gate contract `csrc/ling_fmoe.cu` supports on prefill.
pub fn forward_opt(
    x: &DevBuf,
    logits: &DevBuf,
    ld: LogitsDtype,
    shared_gate: Option<&DevBuf>,
    tb: &ExpertTables<'_>,
    out: &mut DevBuf,
    shape: Shape,
    gr: Option<GroupRoute<'_>>,
    limits: SwigluLimit,
    post_silu: bool,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let Shape { t, ne, top_k, h, i, kc, max_tokens } = shape;
    if t == 0 || t > max_tokens {
        eprintln!("rexl3 level=error launch contract: ling fmoe rows {t} outside 1..={max_tokens}");
        return Err(CudaError(1));
    }
    need(x, t * h * 2, "ling fmoe x")?;
    need(logits, t * ne * ld.size(), "ling fmoe logits")?;
    if let Some(sg) = shared_gate {
        need(sg, t * 2, "ling fmoe shared gate")?;
    }
    tb.check(ne + 1, "ling fmoe")?;
    need(out, t * h * 2, "ling fmoe out")?;
    let op = out.ptr();
    need(ws, workspace_bytes(max_tokens, top_k, h, i, kc), "ling fmoe workspace")?;
    let wp = ws.ptr();
    let [gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv] = tb.ptrs();
    let (bias_ptr, n_group, topk_group) = match gr {
        Some(g) => (g.expert_bias.map_or(core::ptr::null(), |b| b.ptr() as *const f32), g.n_group as i32, g.topk_group as i32),
        None => (core::ptr::null(), 0, 0),
    };
    let rc = unsafe {
        ffi::gb_ling_fmoe_forward(
            x.ptr(),
            logits.ptr(),
            logits_ffi_code(ld),
            shared_gate.map_or(core::ptr::null(), |g| g.ptr()),
            gt,
            gsu,
            gsv,
            ut,
            usu,
            usv,
            dt,
            dsu,
            dsv,
            tb.ktab.ptr() as *const i32,
            op,
            t as i32,
            ne as i32,
            top_k as i32,
            h as i32,
            i as i32,
            kc as i32,
            max_tokens as i32,
            wp,
            st.raw(),
            bias_ptr,
            n_group,
            topk_group,
            limits.routed,
            limits.shared,
            gr.map_or(0.0, |g| g.scale),
            post_silu as i32,
        )
    };
    CudaError::check(rc)
}

/// [`forward_opt`] with the shared expert inside the grouped MoE (`Some(shared_gate)`).
pub fn forward(
    x: &DevBuf,
    logits: &DevBuf,
    ld: LogitsDtype,
    shared_gate: &DevBuf,
    tb: &ExpertTables<'_>,
    out: &mut DevBuf,
    shape: Shape,
    gr: Option<GroupRoute<'_>>,
    limits: SwigluLimit,
    post_silu: bool,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    forward_opt(x, logits, ld, Some(shared_gate), tb, out, shape, gr, limits, post_silu, ws, st)
}

/// The post-MoE fused epilogue of [`forward_with_router`]: the down kernel's last finishing warp runs the residual
/// add (`hidden + out`) + the next layer's input norm (`norm_w` -> `norm_out`) + the next consumer's rotation
/// (`prerot`: the next KDA triple, MLA pair, or the lm_head single), replacing the separate
/// `norm_rot_in_{triple,pair,single}` launch. Only valid on the fused-router Ling-3.1 decode shape (see
/// [`forward_with_router`]).
pub struct FmoeEpilogue<'a> {
    pub hidden: &'a DevBuf,
    pub norm_w: &'a DevBuf,
    pub norm_out: &'a mut DevBuf,
    pub eps: f32,
    pub prerot: crate::ling_kda_proj_fused::Prerot<'a>,
}

/// Decode MoE with the router GEMV fused into the route launch (Ling-3.1 shapes only): when group routing, fp32
/// logits, `t <= 16`, `h == 4096` and `ne == 512`, the router logits are computed AND routed in one launch
/// (`gb_ling_fmoe_forward_with_router`), then gate/up and down — 3 launches instead of 4. The `logits` buffer is an
/// output on that path (same bits as [`ling_kda_proj_fused::bf16_linear_f32`]); on any other shape it must already
/// hold the logits (the caller computed them), and the two-launch path runs. Bit-identical to [`forward`] on every
/// input. `epilogue` (when given) additionally fuses the post-MoE residual add + next input norm + next consumer's
/// rotation into the down kernel; it requires the fused-router shape (an error otherwise). `shared_gate` `Some`
/// runs the shared expert (entry `NE`) inside the grouped MoE; `None` queues a routed-only call
/// (`shared_gate == nullptr`, `KT = top_k` entries a row, the caller runs the shared expert separately on the dense
/// 48-SM kernels), the same null-gate contract `csrc/ling_fmoe.cu` supports on prefill.
pub fn forward_with_router_opt(
    x: &DevBuf,
    router: &DevBuf,
    logits: &mut DevBuf,
    ld: LogitsDtype,
    shared_gate: Option<&DevBuf>,
    tb: &ExpertTables<'_>,
    out: &mut DevBuf,
    shape: Shape,
    gr: Option<GroupRoute<'_>>,
    limits: SwigluLimit,
    post_silu: bool,
    ws: &mut DevBuf,
    st: &Stream,
    epilogue: Option<FmoeEpilogue<'_>>,
) -> Result<(), CudaError> {
    let Shape { t, ne, top_k, h, i, kc, max_tokens } = shape;
    if t == 0 || t > max_tokens {
        eprintln!("rexl3 level=error launch contract: ling fmoe rows {t} outside 1..={max_tokens}");
        return Err(CudaError(1));
    }
    need(x, t * h * 2, "ling fmoe x")?;
    need(router, ne * h * 2, "ling fmoe router")?;
    need(logits, t * ne * ld.size(), "ling fmoe logits")?;
    if let Some(sg) = shared_gate {
        need(sg, t * 2, "ling fmoe shared gate")?;
    }
    tb.check(ne + 1, "ling fmoe")?;
    need(out, t * h * 2, "ling fmoe out")?;
    need(ws, workspace_bytes(max_tokens, top_k, h, i, kc), "ling fmoe workspace")?;
    if let Some(e) = &epilogue {
        need(e.hidden, t * h * 2, "ling fmoe epilogue hidden")?;
        need(e.norm_w, h * 4, "ling fmoe epilogue norm_w")?;
        need(e.norm_out, t * h * 2, "ling fmoe epilogue norm_out")?;
        if let Some(x0) = &e.prerot.xh0 {
            need(x0, t * h * 2, "ling fmoe epilogue xh0")?;
        }
        if let Some(x1) = &e.prerot.xh1 {
            need(x1, t * h * 2, "ling fmoe epilogue xh1")?;
        }
        if let Some(x2) = &e.prerot.xh2 {
            need(x2, t * h * 2, "ling fmoe epilogue xh2")?;
        }
    }
    let fused = ld == LogitsDtype::F32
        && t <= 32
        && h == 4096
        && ne == 512
        && gr.as_ref().map_or(false, |g| g.expert_bias.is_some() && g.n_group >= 2 && g.topk_group >= 1);
    if epilogue.is_some() && !fused {
        return Err(CudaError(1));
    }
    let (bias_ptr, n_group, topk_group, scale) = match gr {
        Some(g) => {
            (g.expert_bias.map_or(core::ptr::null(), |b| b.ptr() as *const f32), g.n_group as i32, g.topk_group as i32, g.scale)
        }
        None => (core::ptr::null(), 0, 0, 0.0),
    };
    let [gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv] = tb.ptrs();
    if !fused {
        crate::ling_kda_proj_fused::bf16_linear_f32(x, router, logits, t, h, ne, st)?;
    }
    let op = out.ptr();
    let wp = ws.ptr();
    let (hid, nw, no, eps_v) = match &epilogue {
        Some(e) => (e.hidden.ptr(), e.norm_w.ptr() as *const f32, e.norm_out.ptr(), e.eps),
        None => (core::ptr::null_mut(), core::ptr::null(), core::ptr::null_mut(), 0.0),
    };
    let (s0, x0) = match &epilogue {
        Some(e) => (
            e.prerot.suh0.map_or(core::ptr::null(), |d| d.ptr()),
            e.prerot.xh0.as_ref().map_or(core::ptr::null_mut(), |d| d.ptr()),
        ),
        None => (core::ptr::null(), core::ptr::null_mut()),
    };
    let (s1, x1) = match &epilogue {
        Some(e) => (
            e.prerot.suh1.map_or(core::ptr::null(), |d| d.ptr()),
            e.prerot.xh1.as_ref().map_or(core::ptr::null_mut(), |d| d.ptr()),
        ),
        None => (core::ptr::null(), core::ptr::null_mut()),
    };
    let (s2, x2) = match &epilogue {
        Some(e) => (
            e.prerot.suh2.map_or(core::ptr::null(), |d| d.ptr()),
            e.prerot.xh2.as_ref().map_or(core::ptr::null_mut(), |d| d.ptr()),
        ),
        None => (core::ptr::null(), core::ptr::null_mut()),
    };
    let rc = if fused {
        unsafe {
            ffi::gb_ling_fmoe_forward_with_router(
                x.ptr(),
                router.ptr(),
                logits.ptr() as *mut core::ffi::c_void,
                shared_gate.map_or(core::ptr::null(), |g| g.ptr()),
                gt,
                gsu,
                gsv,
                ut,
                usu,
                usv,
                dt,
                dsu,
                dsv,
                tb.ktab.ptr() as *const i32,
                op,
                t as i32,
                ne as i32,
                top_k as i32,
                h as i32,
                i as i32,
                kc as i32,
                max_tokens as i32,
                wp,
                st.raw(),
                bias_ptr,
                n_group,
                topk_group,
                limits.routed,
                limits.shared,
                scale,
                post_silu as i32,
                hid,
                nw,
                no,
                eps_v,
                s0,
                x0,
                s1,
                x1,
                s2,
                x2,
            )
        }
    } else {
        unsafe {
            ffi::gb_ling_fmoe_forward(
                x.ptr(),
                logits.ptr(),
                logits_ffi_code(ld),
                shared_gate.map_or(core::ptr::null(), |g| g.ptr()),
                gt,
                gsu,
                gsv,
                ut,
                usu,
                usv,
                dt,
                dsu,
                dsv,
                tb.ktab.ptr() as *const i32,
                op,
                t as i32,
                ne as i32,
                top_k as i32,
                h as i32,
                i as i32,
                kc as i32,
                max_tokens as i32,
                wp,
                st.raw(),
                bias_ptr,
                n_group,
                topk_group,
                limits.routed,
                limits.shared,
                scale,
                post_silu as i32,
            )
        }
    };
    CudaError::check(rc)
}

/// [`forward_with_router_opt`] with the shared expert inside the grouped MoE (`Some(shared_gate)`).
pub fn forward_with_router(
    x: &DevBuf,
    router: &DevBuf,
    logits: &mut DevBuf,
    ld: LogitsDtype,
    shared_gate: &DevBuf,
    tb: &ExpertTables<'_>,
    out: &mut DevBuf,
    shape: Shape,
    gr: Option<GroupRoute<'_>>,
    limits: SwigluLimit,
    post_silu: bool,
    ws: &mut DevBuf,
    st: &Stream,
    epilogue: Option<FmoeEpilogue<'_>>,
) -> Result<(), CudaError> {
    forward_with_router_opt(x, router, logits, ld, Some(shared_gate), tb, out, shape, gr, limits, post_silu, ws, st, epilogue)
}

/// Workspace bytes for up to `max_tokens` rows of a prefill call (the same layout as [`fmoe::prefill_workspace_bytes`]).
pub fn prefill_workspace_bytes(max_tokens: usize, top_k: usize, ne: usize, h: usize, i: usize) -> usize {
    unsafe { ffi::gb_ling_fmoep_workspace_bytes(max_tokens as i32, top_k as i32, ne as i32, h as i32, i as i32) }
}

/// Tokens a prefill tile (mirrors `PT` in `csrc/ling_fmoe.cu`).
const PREFILL_PT: usize = 80;

fn prefill_al256(v: usize) -> usize {
    (v + 255) & !255
}

fn prefill_max_tiles(entries: usize, nex: usize) -> usize {
    let upper = (entries + PREFILL_PT - 1) / PREFILL_PT + nex;
    if entries < upper {
        entries
    } else {
        upper
    }
}

/// `(name, offset, size)` of every sub-buffer in `csrc/ling_fmoe.cu`'s `pws_bind_fp8`, and the total bytes.
fn prefill_fp8_layout(t: usize, top_k: usize, e: usize, h: usize, i: usize) -> (usize, Vec<(&'static str, usize, usize)>) {
    let nex = e + 1;
    let emax = t * (top_k + 1);
    let mt = prefill_max_tiles(emax, nex);
    let mut parts: Vec<(&'static str, usize, usize)> = Vec::new();
    let mut o = 0usize;
    {
        let mut take = |name: &'static str, bytes: usize| {
            parts.push((name, o, bytes));
            o += prefill_al256(bytes);
        };
        take("hdr", 16);
        take("cnt", nex * 4);
        take("cur", nex * 4);
        take("eoff", nex * 4);
        take("t_exp", mt * 4);
        take("t_p0", mt * 4);
        take("t_n", mt * 4);
        take("ent_exp", emax * 4);
        take("ent_w", emax * 4);
        take("s_tok", emax * 4);
        take("s_exp", emax * 4);
        take("e_pos", emax * 4);
        take("xd", emax * i * 2);
        let xr_tot =
            prefill_al256(emax * 2 * h) + prefill_al256(emax * 2 * 4) + prefill_al256(emax * i) + prefill_al256(emax * 4);
        take("xr/xr8+xr_scale+xd8+xd_scale", xr_tot);
        let xr_block_off = o - prefill_al256(xr_tot);
        // `y` (bf16 [emax][h] = emax * h * 2 bytes) aliases `xr8` (emax * 2 * h bytes): same size and 100% lifetime-
        // disjoint (xr8 is dead after the gate/up kernel; y is only written by the down kernel), so it adds no bytes.
        assert!(emax * h * 2 <= prefill_al256(emax * 2 * h));
        parts.push(("y", xr_block_off, emax * h * 2));
    }
    // the FP8 carve-outs inside the xr block (fragment 1: xr8 at 0, then each 256-aligned)
    let xr_off = parts.iter().find(|p| p.0.starts_with("xr/")).map_or(0, |p| p.1);
    let mut xo = xr_off;
    for (name, bytes) in [("xr8", emax * 2 * h), ("xr_scale", emax * 2 * 4), ("xd8", emax * i), ("xd_scale", emax * 4)] {
        parts.push((name, xo, bytes));
        xo += prefill_al256(bytes);
    }
    (o, parts)
}

/// Bytes of the compact FP8 prefill workspace (`pws_bind_fp8` in `csrc/ling_fmoe.cu`, matching it byte for byte),
/// for up to `t` rows of a prefill call on `e` routed experts (`top_k` of them a token, plus the shared expert),
/// hidden `h`, intermediate `i`. The FP8 prefill path stores `xr` as e4m3 (`1 B/elem`) and `y` as bf16 (`2 B/elem`)
/// aliased onto the `xr8` slot (same `2 E H` bytes, lifetime-disjoint: `xr8` is dead after gate/up and `y` is only
/// written by the down kernel), so it needs `~2 P H + P I` (xr carve-outs) + `P H` (`y` bf16) fewer bytes than
/// [`prefill_workspace_bytes`] (`P = t * (top_k + 1)`, the max routed+shared entries): 858,341,376 B (~818.6 MiB)
/// saved at `(4096, 8, 512, 4096, 1280)`. Pass the buffer to [`prefill_with_epilogue`]; the launcher refuses it with
/// `cudaErrorInvalidValue` when the fp16 path is forced (`REXL3_LING_FMOE_PREFILL_FP8=0`).
pub fn prefill_fp8_workspace_bytes(t: usize, top_k: usize, e: usize, h: usize, i: usize) -> usize {
    if t < 1 || top_k < 1 || e < 1 {
        return 0;
    }
    prefill_fp8_layout(t, top_k, e, h, i).0
}

/// The legacy `p_layout` total in Rust (used only by tests in a no-CUDA stub build, where the C query returns 0).
#[cfg(test)]
fn prefill_legacy_workspace_bytes_test(t: usize, top_k: usize, e: usize, h: usize, i: usize) -> usize {
    let nex = e + 1;
    let emax = t * (top_k + 1);
    let mt = prefill_max_tiles(emax, nex);
    let mut o = 0usize;
    for bytes in [
        16,
        nex * 4,
        nex * 4,
        nex * 4,
        mt * 4,
        mt * 4,
        mt * 4,
        emax * 4,
        emax * 4,
        emax * 4,
        emax * 4,
        emax * 4,
        emax * i * 2,
        emax * 2 * h * 2,
        emax * h * 4,
    ] {
        o += prefill_al256(bytes);
    }
    o
}

// Prefill / decode tuning switches read by `csrc/ling_fmoe.cu` (environment variables, parsed once per process):
//   REXL3_LING_FMOE_PREFILL_FP8=0  opt out of the FP8 (e4m3 m16n8k32) prefill path (default ON for sm_89+), running
//                                  the larger fp16 workspace; the FP8 path binds the compact layout
//                                  (`prefill_fp8_workspace_bytes`) and also fits inside a `prefill_workspace_bytes` one
//   REXL3_LING_FMOE_SHUF=0         per-tile weight loads instead of the coalesced warp-shuffle loader (decode K2 = 2, 3, 4)
//   REXL3_LING_FMOE_KC=<n>         decode gate/up split-K override (n <= KC, divides H / 128; needs up to 160 KiB
//                                  dynamic smem at H = 4096 for n = 2)
//   REXL3_LING_FMOE_UNIQUE_STATS=1 opt-in diagnostic: logs the mean unique group count U (hdr[0]) every 500 calls
//                                  (skipped while the stream is capturing a CUDA graph)
//   REXL3_LING_FMOE_OPT=0          reverts every decode lever, REXL3_LING_FMOE_EVICT=1 turns on L2::evict_first
//   REXL3_LING_FMOE_V2_PREF2=0     roll back the LOW8 (T <= 8) SHUF (K2 = 2, 3, 4) decode kernels (gate/up and down)
//                                  from the 2-tile trellis prefetch lookahead to the 1-tile pipeline (default ON)

/// The post-MoE fused epilogue of [`prefill_with_epilogue`]: the combine launch's last pass runs the residual add
/// (`hidden + out`) + the next layer's input norm (`norm_w` -> `norm_out`) with the exact `glue::add_rmsnorm` math,
/// replacing the separate launch. `hidden_out` aliases `hidden` (the add is in place, exactly like
/// `glue::add_rmsnorm`'s `h_out`). `next_suh`/`next_xh`, when both given, additionally fuse the next layer's first
/// projection input rotation into the combine epilogue (the exact `gb_glm_p2_rotate` math on the normed row into
/// `next_xh` fp16 `[t, h]`), so that projection's P2 GEMM skips its rotate launch.
pub struct PrefillEpilogue<'a> {
    pub hidden: &'a DevBuf,
    pub norm_w: &'a DevBuf,
    pub norm_out: &'a mut DevBuf,
    pub eps: f32,
    pub next_suh: Option<&'a DevBuf>,
    pub next_xh: Option<&'a mut DevBuf>,
}

/// Prefill MoE with the scan+scatter and combine+add_rmsnorm fusions (`gb_ling_fmoep_forward_with_epilogue`):
/// bit-identical to [`fmoe::prefill`] + `glue::add_rmsnorm` with the same arguments on the fp16 path
/// (`REXL3_LING_FMOE_PREFILL_FP8=0` or a pre-sm_89 build), two launches fewer per call. On sm_89+ the default FP8
/// (e4m3) prefill path is ~3-4% relative L2 off the fp16 one (e4m3 activation rows + e4m3 weights, m16n8k32 MMA).
/// `shared_gate` `Some` runs the shared expert (entry `NE`) weighted by sigmoid(gate) inside the grouped MoE; `None`
/// queues a routed-only call (`shared_gate == nullptr`, the caller has already folded the shared expert into the
/// residual `epilogue.hidden`), which needs a `csrc/ling_fmoe.cu` launcher that accepts a null gate (when it does
/// not the call returns `cudaErrorInvalidValue` before launching anything). `epilogue` (when given) additionally
/// fuses the post-MoE residual add + next input norm into the combine launch; on any other shape the standalone
/// combine launch runs (still with the scan+scatter fusion). Falls back through the caller when the fused shape is
/// unavailable (an error is returned).
pub fn prefill_with_epilogue(
    x: &DevBuf,
    logits: &DevBuf,
    ld: LogitsDtype,
    shared_gate: Option<&DevBuf>,
    tb: &ExpertTables<'_>,
    out: &mut DevBuf,
    shape: Shape,
    gr: Option<GroupRoute<'_>>,
    limits: SwigluLimit,
    post_silu: bool,
    ws: &mut DevBuf,
    st: &Stream,
    epilogue: Option<PrefillEpilogue<'_>>,
) -> Result<(), CudaError> {
    let Shape { t, ne, top_k, h, i, max_tokens, .. } = shape;
    if t == 0 || t > max_tokens {
        eprintln!("rexl3 level=error launch contract: ling fmoe prefill rows {t} outside 1..={max_tokens}");
        return Err(CudaError(1));
    }
    need(x, t * h * 2, "ling fmoe prefill x")?;
    need(logits, t * ne * ld.size(), "ling fmoe prefill logits")?;
    if let Some(sg) = shared_gate {
        need(sg, t * 2, "ling fmoe prefill shared gate")?;
    }
    tb.check(ne + 1, "ling fmoe prefill")?;
    need(out, t * h * 2, "ling fmoe prefill out")?;
    let op = out.ptr();
    // The compact FP8 layout is the smaller of the two; the launcher's `_sz` entry point enforces the exact
    // requirement for whichever path (FP8 or fp16) actually runs.
    let min_ws =
        prefill_fp8_workspace_bytes(max_tokens, top_k, ne, h, i).min(prefill_workspace_bytes(max_tokens, top_k, ne, h, i));
    need(ws, min_ws, "ling fmoe prefill workspace")?;
    let wp = ws.ptr();
    if let Some(e) = &epilogue {
        need(e.hidden, t * h * 2, "ling fmoe prefill epilogue hidden")?;
        need(e.norm_w, h * 4, "ling fmoe prefill epilogue norm_w")?;
        need(e.norm_out, t * h * 2, "ling fmoe prefill epilogue norm_out")?;
        if let Some(s) = &e.next_suh {
            need(s, h * 2, "ling fmoe prefill epilogue next_suh")?;
        }
        if let Some(x) = &e.next_xh {
            need(x, t * h * 2, "ling fmoe prefill epilogue next_xh")?;
        }
    }
    let [gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv] = tb.ptrs();
    let (bias_ptr, n_group, topk_group) = match gr {
        Some(g) => (g.expert_bias.map_or(core::ptr::null(), |b| b.ptr() as *const f32), g.n_group as i32, g.topk_group as i32),
        None => (core::ptr::null(), 0, 0),
    };
    let (hid, nw, no, eps_v) = match &epilogue {
        Some(e) => (e.hidden.ptr(), e.norm_w.ptr() as *const f32, e.norm_out.ptr(), e.eps),
        None => (core::ptr::null_mut(), core::ptr::null(), core::ptr::null_mut(), 0.0),
    };
    let (nsuh, nxh) = match &epilogue {
        Some(e) => {
            (e.next_suh.map_or(core::ptr::null(), |s| s.ptr()), e.next_xh.as_ref().map_or(core::ptr::null_mut(), |x| x.ptr()))
        }
        None => (core::ptr::null(), core::ptr::null_mut()),
    };
    let rc = unsafe {
        ffi::gb_ling_fmoep_forward_with_epilogue_sz(
            x.ptr(),
            logits.ptr(),
            logits_ffi_code(ld),
            shared_gate.map_or(core::ptr::null(), |g| g.ptr()),
            gt,
            gsu,
            gsv,
            ut,
            usu,
            usv,
            dt,
            dsu,
            dsv,
            tb.ktab.ptr() as *const i32,
            op,
            t as i32,
            ne as i32,
            top_k as i32,
            h as i32,
            i as i32,
            max_tokens as i32,
            wp,
            ws.bytes(),
            st.raw(),
            bias_ptr,
            n_group,
            topk_group,
            limits.routed,
            limits.shared,
            gr.map_or(0.0, |g| g.scale),
            post_silu as i32,
            hid,
            nw,
            no,
            eps_v,
            nsuh,
            nxh,
        )
    };
    CudaError::check(rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_opt_skips_the_shared_gate_contract_when_none() {
        let z = |b: usize| DevBuf::zeroed_pageable_view(b.max(1)).unwrap();
        let (ne, top_k, h, i, kc, t) = (512usize, 8usize, 4096usize, 1280usize, 1usize, 1usize);
        let x = z(t * h * 2);
        let mut logits = z(t * ne * 4);
        let router = z(ne * h * 2);
        let mut out = z(t * h * 2);
        let mut moe_out = z(t * h * 2);
        let mut ws = z(1 << 20);
        let bias = z(ne * 4);
        // 1 byte: smaller than the `t * 2` bf16 shared gates the contract requires
        let tiny_gate = z(1);
        let tabs: Vec<DevBuf> = (0..9).map(|_| z((ne + 1) * 8)).collect();
        let ktab = z((ne + 1) * 12);
        let tb = ExpertTables {
            g_t: &tabs[0],
            g_su: &tabs[1],
            g_sv: &tabs[2],
            u_t: &tabs[3],
            u_su: &tabs[4],
            u_sv: &tabs[5],
            d_t: &tabs[6],
            d_su: &tabs[7],
            d_sv: &tabs[8],
            ktab: &ktab,
        };
        let shape = Shape { t, ne, top_k, h, i, kc, max_tokens: t };
        let gr = Some(GroupRoute { expert_bias: Some(&bias), n_group: 8, topk_group: 4, scale: 1.0 });
        let limits = SwigluLimit { routed: 0.0, shared: 0.0 };
        // A stub build cannot create a stream; the tests only reach the contract check (for `Some`) or the stub
        // launcher (for `None`, gated below), so a null handle is never used on a device.
        let st: Stream = unsafe { core::mem::zeroed() };
        let ld = LogitsDtype::F32;
        // `Some` of a 1-byte buffer is refused by the Rust contract check before any launch
        let e =
            forward_opt(&x, &logits, ld, Some(&tiny_gate), &tb, &mut out, shape, gr, limits, false, &mut ws, &st).unwrap_err();
        assert_eq!(e.0, 1, "forward_opt (two-launch path): the shared-gate contract still runs for Some");
        let e = forward_with_router_opt(
            &x,
            &router,
            &mut logits,
            ld,
            Some(&tiny_gate),
            &tb,
            &mut out,
            shape,
            gr,
            limits,
            false,
            &mut ws,
            &st,
            None,
        )
        .unwrap_err();
        assert_eq!(e.0, 1, "forward_with_router_opt (fused path): the shared-gate contract still runs for Some");
        // `None` passes the contract check and reaches the C launcher with a null shared gate; a stub build has
        // no device, so the launcher's cudaErrorNoDevice (100) comes back
        #[cfg(gb_no_cuda)]
        {
            let e = forward_opt(&x, &logits, ld, None, &tb, &mut out, shape, gr, limits, false, &mut ws, &st).unwrap_err();
            assert_eq!(e.0, 100, "null shared gate reached gb_ling_fmoe_forward");
            let e = forward_with_router_opt(
                &x,
                &router,
                &mut logits,
                ld,
                None,
                &tb,
                &mut moe_out,
                shape,
                gr,
                limits,
                false,
                &mut ws,
                &st,
                None,
            )
            .unwrap_err();
            assert_eq!(e.0, 100, "null shared gate reached gb_ling_fmoe_forward_with_router");
        }
        #[cfg(not(gb_no_cuda))]
        {
            let _ = &mut moe_out;
            let _ = &mut logits;
            let _ = ld;
        }
    }

    #[test]
    fn fp8_prefill_workspace_matches_the_compact_layout_and_saves_818_mib_at_chunk_4096() {
        // Ling-3.3-Flash prefill shapes: 512 routed + 1 shared expert, top-k 8, H = 4096, I = 1280.
        for (t, saved) in [(1024usize, 214_585_344usize), (2048, 429_170_688), (4096, 858_341_376)] {
            let fp8 = prefill_fp8_workspace_bytes(t, 8, 512, 4096, 1280);
            // `fmoe::prefill_workspace_bytes` goes through the C `p_layout` query; in a no-CUDA stub build that
            // returns 0, so compare against the same formula mirrored in Rust.
            let legacy = crate::fmoe::prefill_workspace_bytes(t, 8, 512, 4096, 1280);
            let legacy = if legacy == 0 { prefill_legacy_workspace_bytes_test(t, 8, 512, 4096, 1280) } else { legacy };
            assert_eq!(fp8, prefill_fp8_layout(t, 8, 512, 4096, 1280).0);
            assert_eq!(legacy, prefill_legacy_workspace_bytes_test(t, 8, 512, 4096, 1280));
            assert_eq!(legacy - fp8, saved, "t = {t}: exact compact-layout savings");
            assert_eq!(fp8 % 256, 0, "t = {t}: total is 256-aligned");
        }
        // Every sub-buffer stays inside the total at 256-aligned offsets, no overlap, and the xr carve-outs tile
        // the xr block exactly (matching pws_bind_fp8 in csrc/ling_fmoe.cu). `y` aliases `xr8` (same offset and
        // size; checked below), so it is excluded from the top-level tiling walk and from the carve-out set.
        let (total, parts) = prefill_fp8_layout(4096, 8, 512, 4096, 1280);
        assert_eq!(total, 444_746_752, "compact total at chunk = 4096 (y aliased onto xr8)");
        let mut ends: Vec<(usize, usize, &'static str)> = parts
            .iter()
            .filter(|p| !matches!(p.0, "xr8" | "xr_scale" | "xd8" | "xd_scale" | "y"))
            .map(|&(name, off, size)| (off, off + prefill_al256(size), name))
            .collect();
        ends.sort_by_key(|&(off, _, _)| off);
        let mut cursor = 0usize;
        for &(off, end, name) in &ends {
            assert_eq!(off % 256, 0, "{name}: 256-aligned offset");
            assert!(off >= cursor, "{name}: overlaps the previous buffer ({off} < {cursor})");
            assert!(end <= total, "{name}: ends past the total ({end} > {total})");
            cursor = end;
        }
        assert_eq!(cursor, total, "the top-level buffers tile the workspace exactly");
        let xr = parts.iter().find(|p| p.0.starts_with("xr/")).copied().unwrap();
        let carve: Vec<_> = parts.iter().filter(|p| matches!(p.0, "xr8" | "xr_scale" | "xd8" | "xd_scale")).collect();
        assert_eq!(carve.len(), 4);
        assert_eq!(carve[0].1, xr.1);
        for w in carve.windows(2) {
            assert_eq!(w[0].1 + prefill_al256(w[0].2), w[1].1, "{} -> {}", w[0].0, w[1].0);
        }
        let last = carve[3];
        assert_eq!(last.1 + prefill_al256(last.2), xr.1 + xr.2, "xd_scale fills the xr block");
        // The y buffer holds exactly bf16 [emax][H] = 2 * E * H bytes, aliased at xr8's offset (xr8 is also
        // 2 * E * H bytes), and overlaps no other sub-buffer besides xr8.
        let y = parts.iter().find(|p| p.0 == "y").copied().unwrap();
        let xr8 = parts.iter().find(|p| p.0 == "xr8").copied().unwrap();
        assert_eq!(y.1, xr8.1, "y aliases xr8 at the same offset");
        assert_eq!(y.2, xr8.2, "y is exactly xr8's size (2 * E * H bytes)");
        assert_eq!(y.2, 4096 * 9 * 4096 * 2);
        assert_eq!(y.1 % 256, 0, "aliased y/xr8 is 256-aligned");
        for &(name, off, size) in parts.iter().filter(|p| !matches!(p.0, "y" | "xr8") && !p.0.starts_with("xr/")) {
            let end = off + prefill_al256(size);
            assert!(
                end <= y.1 || off >= y.1 + y.2,
                "y aliases {name} at bytes {off}..{end}, outside its own xr8 slot {}..{}",
                y.1,
                y.1 + y.2
            );
        }
    }
}
