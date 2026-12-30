//! Ling-owned fused KDA decode stage: `csrc/ling_kda_fused.cu` runs the three independent per-layer stages that follow
//! the qkv/f/g projections (prep, the b_proj beta gate, the full-rank f/g gate) as ONE launch instead of three sequential
//! launches. Every element computes the same expressions in the same order as the separate kernels (`kda.cu`'s
//! `prep_kernel<true>`, `beta_from_b_kernel<X_BF16,1>`, `full_fg_gate_kernel<1>`), so the outputs are bit-identical; only
//! the launch count and the inter-kernel serialization change. Used by `bailing_moe_v3` for decode/verify windows of up to
//! 32 rows (the serial decode step, the verification the harness drives, and C = 4 speculative verify windows of up to
//! 8 tokens per slot = 32 rows; the 1-CTA per-sequence tile loop covers any per-sequence length); every other shape keeps
//! the unfused path.

use crate::kda::{self, Batch, Pool, Record, Weights, Workspace};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    crate::launchers! {
        pub fn gb_ling_kda_prep_beta_fgg(
            qkv: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            f_out: *const core::ffi::c_void,
            g_out: *const core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            lower: f32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            hidden: i32,
            emit_q: i32,
            skip_full: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            g_decay: *mut f32,
            z_gate: *mut f32,
            beta: *mut f32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_window_and_norm(
            q: *const f32,
            k: *const f32,
            v: *const core::ffi::c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            parity: *const i32,
            seq_start: *const i32,
            slot: *const i32,
            n_seq: i32,
            heads: i32,
            rz: i32,
            r_step: i32,
            y: *mut core::ffi::c_void,
            head_cnt: *mut i32,
            eps: f32,
            z: *const f32,
            norm_w: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            o_suh: *const core::ffi::c_void,
            o_xh: *mut core::ffi::c_void,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prep_beta_fgg_window_norm(
            qkv: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            f_out: *const core::ffi::c_void,
            g_out: *const core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            lower: f32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            hidden: i32,
            emit_q: i32,
            skip_full: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            g_decay: *mut f32,
            z_gate: *mut f32,
            beta: *mut f32,
            s: *mut f32,
            parity: *const i32,
            rz: i32,
            r_step: i32,
            y: *mut core::ffi::c_void,
            head_cnt: *mut i32,
            eps: f32,
            z: *mut f32,
            norm_w: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            o_suh: *const core::ffi::c_void,
            o_xh: *mut core::ffi::c_void,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prep_beta_fgg_window_norm_tree(
            qkv: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            f_out: *const core::ffi::c_void,
            g_out: *const core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            lower: f32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            hidden: i32,
            emit_q: i32,
            skip_full: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            g_decay: *mut f32,
            z_gate: *mut f32,
            beta: *mut f32,
            s: *mut f32,
            parity: *const i32,
            rz: i32,
            r_step: i32,
            y: *mut core::ffi::c_void,
            head_cnt: *mut i32,
            eps: f32,
            z: *mut f32,
            norm_w: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            o_suh: *const core::ffi::c_void,
            o_xh: *mut core::ffi::c_void,
            tree_parents: u64,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prep_beta_fgg_window_norm_tree_dev(
            qkv: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            f_out: *const core::ffi::c_void,
            g_out: *const core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            lower: f32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            hidden: i32,
            emit_q: i32,
            skip_full: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            g_decay: *mut f32,
            z_gate: *mut f32,
            beta: *mut f32,
            s: *mut f32,
            parity: *const i32,
            rz: i32,
            r_step: i32,
            y: *mut core::ffi::c_void,
            head_cnt: *mut i32,
            eps: f32,
            z: *mut f32,
            norm_w: *const core::ffi::c_void,
            out: *mut core::ffi::c_void,
            o_suh: *const core::ffi::c_void,
            o_xh: *mut core::ffi::c_void,
            tree_meta: *const u64,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_commit_tree_layer(
            k: *const f32,
            v: *const core::ffi::c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            parity: *mut i32,
            raw: *const core::ffi::c_void,
            conv_pool: *mut core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            slot: i32,
            heads: i32,
            conv_dim: i32,
            win_path: u64,
            win_len: i32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_commit_tree_all(
            layers: *const core::ffi::c_void,
            n_layers: i32,
            slot: i32,
            heads: i32,
            conv_dim: i32,
            win_path: u64,
            win_len: i32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_kda_prep(
            qkv: *const core::ffi::c_void,
            in_f32: i32,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            emit_q: i32,
            skip_full: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_kda_replay(
            k: *const f32,
            v: *const core::ffi::c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            parity: *const i32,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            n_seq: i32,
            heads: i32,
            skip_full: i32,
            r_step: i32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_commit_tail_all(
            layers: *const core::ffi::c_void,
            n_layers: i32,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            n_seq: i32,
            conv_dim: i32,
            flip: i32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prefill_prep_gate_fgg(
            qkv: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            conv_w: *const core::ffi::c_void,
            conv_pool: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            f_out: *const core::ffi::c_void,
            g_out: *const core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            lower: f32,
            n_seq: i32,
            rows: i32,
            heads: i32,
            hidden: i32,
            raw_out: *mut core::ffi::c_void,
            q: *mut f32,
            k: *mut f32,
            v: *mut core::ffi::c_void,
            g_decay: *mut f32,
            z_gate: *mut f32,
            beta: *mut f32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prefill_prep_gate_fgg_rot(
            qkv_raw: *const core::ffi::c_void,
            f_raw: *const core::ffi::c_void,
            g_raw: *const core::ffi::c_void,
            qkv_svh: *const core::ffi::c_void,
            f_svh: *const core::ffi::c_void,
            g_svh: *const core::ffi::c_void,
            x: *const core::ffi::c_void,
            b_weight: *const core::ffi::c_void,
            seq_start: *const i32,
            slot: *const i32,
            conv_w: *const core::ffi::c_void,
            conv_pool: *mut core::ffi::c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            rms_eps: f32,
            rows: i32,
            n_seq: i32,
            heads: i32,
            hidden: i32,
            q_out: *mut core::ffi::c_void,
            k_out: *mut core::ffi::c_void,
            v_out: *mut core::ffi::c_void,
            g_decay: *mut core::ffi::c_void,
            z_out: *mut core::ffi::c_void,
            beta_out: *mut core::ffi::c_void,
            raw_out: *mut core::ffi::c_void,
            bf16_io: i32,
            stream: *mut core::ffi::c_void,
            ) -> i32;
        pub fn gb_ling_kda_prefill_chunk_norm_commit(
            q: *const f32,
            k: *const f32,
            v: *const core::ffi::c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            parity: *mut i32,
            slot: i32,
            rows: i32,
            heads: i32,
            rz: i32,
            y: *mut core::ffi::c_void,
            z: *const f32,
            norm_w: *const core::ffi::c_void,
            eps: f32,
            out: *mut core::ffi::c_void,
            raw: *const core::ffi::c_void,
            conv_pool: *mut core::ffi::c_void,
            head_cnt: *mut i32,
            stream: *mut core::ffi::c_void,
            ko_suh: *const core::ffi::c_void,
            ko_xh: *mut core::ffi::c_void,
            ) -> i32;
    }
}

/// One launch, `rows <= 8` (checked), replacing `kda::gate_from_full_fg` + `kda::prep` for the decode profile
/// (fp32 qkv, emit q, no keep, raw rows to the record).
#[allow(clippy::too_many_arguments)]
pub fn prep_gate_fused(
    st: &Stream,
    d: kda::Dims,
    w: &Weights<'_>,
    qkv: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    f_out: &DevBuf,
    g_out: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    lower: f32,
) -> Result<(), CudaError> {
    debug_assert!(batch.rows <= 8 && batch.n_seq >= 1);
    let rc = unsafe {
        ffi::gb_ling_kda_prep_beta_fgg(
            qkv.ptr(),
            x.ptr(),
            b_weight.ptr(),
            w.conv_w.ptr(),
            pool.conv.ptr(),
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            core::ptr::null(),
            f_out.ptr(),
            g_out.ptr(),
            a_log.ptr() as *const f32,
            dt_bias.ptr() as *const f32,
            lower,
            batch.n_seq as i32,
            batch.rows as i32,
            d.heads as i32,
            d.hidden as i32,
            1, // emit_q
            0, // skip_full
            rec.qkv.ptr(),
            ws.q().ptr() as *mut f32,
            ws.k().ptr() as *mut f32,
            ws.v().ptr(),
            rec.g.ptr() as *mut f32,
            ws.z_mut().ptr() as *mut f32,
            rec.beta.ptr() as *mut f32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// One launch, `rows <= 8` (checked), replacing `kda::window` (write_final, no keep) + `kda::norm` on the decode
/// profile: the `state_kernel<R, true, RZ>` body, then the `norm_kernel<1>` math of the last of the `G_X` blocks per
/// `(seq, head)` (a per-`(seq, head)` atomic counter in `head_cnt`, self-reset every call, decides it). Bit-identical to
/// the two separate launches. `head_cnt` must hold `n_seq * heads` zeroed i32s; `out` the fp16 `[rows, heads * 128]`
/// norm output (`s.gated`).
#[allow(clippy::too_many_arguments)]
pub fn window_and_norm(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    pool: &kda::Pool,
    batch: &kda::Batch<'_>,
    rec: &kda::Record,
    ws: &mut kda::Workspace,
    head_cnt: &DevBuf,
    w: &kda::Weights<'_>,
    o_suh: Option<&DevBuf>,
    o_xh: Option<&mut DevBuf>,
    out: &mut DevBuf,
) -> Result<(), CudaError> {
    debug_assert!(batch.rows <= 8 && batch.n_seq >= 1);
    debug_assert!(batch.n_seq * d.heads <= head_cnt.bytes() / 4);
    let rc = unsafe {
        ffi::gb_ling_kda_window_and_norm(
            ws.q().ptr() as *const f32,
            ws.k().ptr() as *const f32,
            ws.v().ptr(),
            rec.g.ptr() as *const f32,
            rec.beta.ptr() as *const f32,
            pool.s.ptr() as *mut f32,
            pool.parity.ptr() as *const i32,
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            batch.n_seq as i32,
            d.heads as i32,
            (p.round == kda::Round::TowardZero) as i32,
            p.r_step as i32,
            ws.y().ptr() as *mut core::ffi::c_void,
            head_cnt.ptr() as *mut i32,
            p.eps,
            ws.z().ptr() as *const f32,
            w.o_norm.ptr() as *const core::ffi::c_void,
            out.ptr() as *mut core::ffi::c_void,
            o_suh.map_or(core::ptr::null(), |s| s.ptr()),
            o_xh.map_or(core::ptr::null_mut(), |x| x.ptr()),
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// One launch replacing `prep_gate_fused` + `window_and_norm` on the decode/verify profile
/// (`rows <= 32`, `n_seq` within `head_cnt`; the 1-CTA/2-CTA paths handle any per-sequence length by 8-row tiling,
/// the 4-CTA fallback only `rows <= 16`): prep + beta + fgg + window + norm in a single
/// `dim3(gx, heads, n_seq)` launch of 128-thread blocks. Bit-identical to the sequential pair
/// (every q/k/v/raw_out/g_decay/z/beta/y/S/out/o_xh element computes the same expressions in
/// the same order as the separate launches).
#[allow(clippy::too_many_arguments)]
pub fn prep_beta_fgg_window_norm_fused(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    w: &Weights<'_>,
    qkv: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    head_cnt: &DevBuf,
    f_out: &DevBuf,
    g_out: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    lower: f32,
    o_suh: Option<&DevBuf>,
    o_xh: Option<&mut DevBuf>,
    out: &mut DevBuf,
) -> Result<(), CudaError> {
    debug_assert!(batch.rows <= 32 && batch.n_seq >= 1);
    debug_assert!(batch.n_seq * d.heads <= head_cnt.bytes() / 4);
    let rc = unsafe {
        ffi::gb_ling_kda_prep_beta_fgg_window_norm(
            qkv.ptr(),
            x.ptr(),
            b_weight.ptr(),
            w.conv_w.ptr(),
            pool.conv.ptr(),
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            core::ptr::null(),
            f_out.ptr(),
            g_out.ptr(),
            a_log.ptr() as *const f32,
            dt_bias.ptr() as *const f32,
            lower,
            batch.n_seq as i32,
            batch.rows as i32,
            d.heads as i32,
            d.hidden as i32,
            1, // emit_q
            0, // skip_full
            rec.qkv.ptr(),
            ws.q().ptr() as *mut f32,
            ws.k().ptr() as *mut f32,
            ws.v().ptr(),
            rec.g.ptr() as *mut f32,
            ws.z_mut().ptr() as *mut f32,
            rec.beta.ptr() as *mut f32,
            pool.s.ptr() as *mut f32,
            pool.parity.ptr() as *const i32,
            (p.round == kda::Round::TowardZero) as i32,
            p.r_step as i32,
            ws.y().ptr() as *mut core::ffi::c_void,
            head_cnt.ptr() as *mut i32,
            p.eps,
            ws.z_mut().ptr() as *mut f32,
            w.o_norm.ptr() as *const core::ffi::c_void,
            out.ptr() as *mut core::ffi::c_void,
            o_suh.map_or(core::ptr::null(), |s| s.ptr()),
            o_xh.map_or(core::ptr::null_mut(), |x| x.ptr()),
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// Tree verify for the 1-CTA decode stage: same fused prep/beta/fgg/window/norm in one launch as
/// [`prep_beta_fgg_window_norm_fused`], but the `rows <= 8` rows are the nodes of a speculative tree
/// (`n_seq == 1`, root = node 0, `0 <= parent[r] < r`). `tree_parents` packs byte `r` = `(u8)parent[r]`
/// (`parent[0] = 0xFF`). Every node's conv taps and state recurrence follow its own root-to-node path, so
/// each node's `y`/`out` matches a sequential `T = 1` run on that path. Every valid 2..=8 node topology is
/// supported: leaf trees are evaluated read-only from the register state (zero extra DRAM); deeper or
/// multi-fork branches reload the old state and replay their root-to-parent chain in registers (zero
/// extra VRAM). `parity` is not flipped here; follow with [`commit_tree_layer`].
#[allow(clippy::too_many_arguments)]
pub fn prep_beta_fgg_window_norm_tree(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    w: &Weights<'_>,
    qkv: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    head_cnt: &DevBuf,
    f_out: &DevBuf,
    g_out: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    lower: f32,
    o_suh: Option<&DevBuf>,
    o_xh: Option<&mut DevBuf>,
    out: &mut DevBuf,
    tree_parents: u64,
) -> Result<(), CudaError> {
    debug_assert!(batch.rows >= 1 && batch.rows <= 8 && batch.n_seq == 1);
    debug_assert_eq!(tree_parents & 0xFF, 0xFF, "tree root parent must be 0xFF");
    let rc = unsafe {
        ffi::gb_ling_kda_prep_beta_fgg_window_norm_tree(
            qkv.ptr(),
            x.ptr(),
            b_weight.ptr(),
            w.conv_w.ptr(),
            pool.conv.ptr(),
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            core::ptr::null(),
            f_out.ptr(),
            g_out.ptr(),
            a_log.ptr() as *const f32,
            dt_bias.ptr() as *const f32,
            lower,
            batch.n_seq as i32,
            batch.rows as i32,
            d.heads as i32,
            d.hidden as i32,
            1, // emit_q
            0, // skip_full
            rec.qkv.ptr(),
            ws.q().ptr() as *mut f32,
            ws.k().ptr() as *mut f32,
            ws.v().ptr(),
            rec.g.ptr() as *mut f32,
            ws.z_mut().ptr() as *mut f32,
            rec.beta.ptr() as *mut f32,
            pool.s.ptr() as *mut f32,
            pool.parity.ptr() as *const i32,
            (p.round == kda::Round::TowardZero) as i32,
            p.r_step as i32,
            ws.y().ptr() as *mut core::ffi::c_void,
            head_cnt.ptr() as *mut i32,
            p.eps,
            ws.z_mut().ptr() as *mut f32,
            w.o_norm.ptr() as *const core::ffi::c_void,
            out.ptr() as *mut core::ffi::c_void,
            o_suh.map_or(core::ptr::null(), |s| s.ptr()),
            o_xh.map_or(core::ptr::null_mut(), |x| x.ptr()),
            tree_parents,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// Exact winning-path commit after [`prep_beta_fgg_window_norm_tree`]: replays the rows packed in
/// `win_path` (byte `i` = node row `win_path[i]` for `i = 0..win_len`) sequentially from the OLD committed
/// state (`pool.parity[slot]`), writes the final state into the other parity half, shifts `pool.conv` by the
/// last `min(3, win_len)` winning raw rows and flips `parity[slot]`. Bit-identical to `T = 1` execution on
/// the winning token sequence.
///
/// The `k` and `v` rows the tree verify left in `ws` are SHARED across every KDA layer and are
/// overwritten by the next layer's prep, so this commit never trusts them as inputs: it first launches a
/// tiny prep over `win_path` that recomputes this layer's exact `k` (`conv1d + silu + l2norm`) and `v`
/// (`conv1d + silu`) from `rec.qkv`, `pool.conv` and `w.conv_w` into `ws.k`/`ws.v` scratch, then replays
/// the recurrence from `pool`.
#[allow(clippy::too_many_arguments)]
pub fn commit_tree_layer(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    w: &kda::Weights<'_>,
    pool: &mut Pool,
    rec: &Record,
    ws: &Workspace,
    slot: usize,
    win_path: u64,
    win_len: usize,
) -> Result<(), CudaError> {
    debug_assert!(slot < pool.n_slots);
    debug_assert!(win_len >= 1 && win_len <= 8);
    debug_assert_eq!(p.r_step, 8);
    let rc = unsafe {
        ffi::gb_ling_kda_commit_tree_layer(
            ws.k().ptr() as *const f32,
            ws.v().ptr(),
            rec.g.ptr() as *const f32,
            rec.beta.ptr() as *const f32,
            pool.s.ptr() as *mut f32,
            pool.parity.ptr() as *mut i32,
            rec.qkv.ptr(),
            pool.conv.ptr() as *mut core::ffi::c_void,
            w.conv_w.ptr(),
            slot as i32,
            d.heads as i32,
            d.conv_dim() as i32,
            win_path,
            win_len as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// One KDA layer's pointer bundle for the batched tree-path commit (`TreeCommitLayer`, 64 bytes,
/// matching `LingKdaTreeCommitLayer` in `csrc/ling_kda_fused.cu`): the raw record rows, conv
/// kernel/pool, decay `g` (`fgg`), `beta`, recurrent state and parity word. Built once at load time
/// and uploaded as a device table for [`commit_tree_all`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeCommitLayer {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_pool: u64,
    pub fgg: u64,
    pub beta: u64,
    pub state: u64,
    pub parity: u64,
    pub _pad: u64,
}

impl TreeCommitLayer {
    /// Pack the seven device pointers into the 64-byte POD descriptor (pad zeroed). The pointers
    /// must stay stable for the model's lifetime (the table is uploaded once).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        qkv: *const core::ffi::c_void,
        conv_w: *const core::ffi::c_void,
        conv_pool: *mut core::ffi::c_void,
        fgg: *const f32,
        beta: *const f32,
        state: *mut f32,
        parity: *mut i32,
    ) -> Self {
        Self {
            qkv: qkv as usize as u64,
            conv_w: conv_w as usize as u64,
            conv_pool: conv_pool as usize as u64,
            fgg: fgg as usize as u64,
            beta: beta as usize as u64,
            state: state as usize as u64,
            parity: parity as usize as u64,
            _pad: 0,
        }
    }

    /// Little-endian 64-byte wire form for the device table.
    pub fn to_bytes(&self) -> [u8; 64] {
        let fields = [self.qkv, self.conv_w, self.conv_pool, self.fgg, self.beta, self.state, self.parity, self._pad];
        let mut out = [0u8; 64];
        for (i, w) in fields.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Build one [`TreeCommitLayer`] descriptor from the layer's existing device buffers (the
/// `fgg` field is `rec.g`).
#[allow(clippy::too_many_arguments)]
pub fn tree_commit_layer_entry(
    qkv: *const core::ffi::c_void,
    conv_w: *const core::ffi::c_void,
    conv_pool: *mut core::ffi::c_void,
    fgg: *const f32,
    beta: *const f32,
    state: *mut f32,
    parity: *mut i32,
) -> TreeCommitLayer {
    TreeCommitLayer::new(qkv, conv_w, conv_pool, fgg, beta, state, parity)
}

/// Batched winning-path commit for every KDA layer in `layers_d` in ONE fused launch (plus a
/// 1-block parity flip): replaces one [`commit_tree_layer`] per layer (three launches each).
/// `layers_d` is the device table of `n_layers` [`TreeCommitLayer`] descriptors (64 bytes each).
/// Bit-identical to calling [`commit_tree_layer`] for every layer, with the parity reads strictly
/// before the flip kernel (no race across heads or layers).
#[allow(clippy::too_many_arguments)]
pub fn commit_tree_all(
    st: &Stream,
    d: kda::Dims,
    layers_d: &DevBuf,
    n_layers: usize,
    slot: usize,
    win_path: u64,
    win_len: usize,
) -> Result<(), CudaError> {
    assert!(n_layers >= 1, "kda: commit_tree_all needs at least one layer");
    assert!(layers_d.bytes() >= n_layers * 64, "kda: commit_tree_all layer table too small");
    debug_assert!(win_len >= 1 && win_len <= 8);
    #[cfg(gb_no_cuda)]
    {
        let _ = (st, d, layers_d, n_layers, slot, win_path, win_len);
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_kda_commit_tree_all(
                layers_d.ptr(),
                n_layers as i32,
                slot as i32,
                d.heads as i32,
                d.conv_dim() as i32,
                win_path,
                win_len as i32,
                st.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// Byte size of the locked CUDA-graph `tree_meta` device buffer (`uint64_t tree_meta[8]`).
pub const TREE_META_BYTES: usize = 64;

/// Pack the per-round tree topology / position fields into the locked 64-byte `tree_meta[8]` device
/// buffer layout (`uint64_t tree_meta[8]`, see `csrc/ling_kda_fused.cu`):
///   `[0] = tree_parents` (byte `r` = `parent[r]`, byte 0 = `0xFF`),
///   `[1] = tree_depths` (byte `r` = `depth[r]`),
///   `[2] = anc_mask` (byte `r` = inclusive ancestor bitmask),
///   `[3] = (slot as u32) | ((base_pos as u32) << 32)`,
///   `[4] = (prefix_n as u32) | ((prefix_sparse as u32) << 32)`,
///   `[5] = rows as u32`, `[6] = 0`, `[7] = 0`.
/// Staged once per tree round before graph launch; the captured `_dev` kernels read the dynamic
/// fields from device memory so the graph itself has no per-round host scalar inputs.
pub fn pack_tree_meta(
    parents: u64,
    depths: u64,
    anc_mask: u64,
    slot: usize,
    base_pos: usize,
    prefix_n: usize,
    prefix_sparse: bool,
    rows: usize,
) -> [u64; 8] {
    [
        parents,
        depths,
        anc_mask,
        (slot as u32 as u64) | ((base_pos as u32 as u64) << 32),
        (prefix_n as u32 as u64) | ((prefix_sparse as u32 as u64) << 32),
        rows as u32 as u64,
        0,
        0,
    ]
}

/// CUDA-graph-capturable twin of [`prep_beta_fgg_window_norm_tree`]: the per-round `tree_parents`
/// word is read on device from `tree_meta[0]` (64-byte device buffer built with [`pack_tree_meta`]),
/// so there is no per-round host scalar dependency and the launch can be captured in a CUDA graph.
/// `d.heads` / `d.hidden` / `batch.rows` remain fixed graph-key scalars. Arithmetic is bit-identical
/// to the scalar-topology launch.
#[allow(clippy::too_many_arguments)]
pub fn prep_beta_fgg_window_norm_tree_dev(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    w: &Weights<'_>,
    qkv: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    head_cnt: &DevBuf,
    f_out: &DevBuf,
    g_out: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    lower: f32,
    o_suh: Option<&DevBuf>,
    o_xh: Option<&mut DevBuf>,
    out: &mut DevBuf,
    tree_meta: &DevBuf,
) -> Result<(), CudaError> {
    debug_assert!(batch.rows >= 1 && batch.rows <= 8 && batch.n_seq == 1);
    debug_assert!(tree_meta.bytes() >= TREE_META_BYTES, "tree_meta must be at least 64 bytes");
    #[cfg(gb_no_cuda)]
    {
        let _ = (
            st, d, p, w, qkv, pool, batch, rec, ws, head_cnt, f_out, g_out, x, b_weight, a_log, dt_bias, lower, o_suh, o_xh, out,
            tree_meta,
        );
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_kda_prep_beta_fgg_window_norm_tree_dev(
                qkv.ptr(),
                x.ptr(),
                b_weight.ptr(),
                w.conv_w.ptr(),
                pool.conv.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                core::ptr::null(),
                f_out.ptr(),
                g_out.ptr(),
                a_log.ptr() as *const f32,
                dt_bias.ptr() as *const f32,
                lower,
                batch.n_seq as i32,
                batch.rows as i32,
                d.heads as i32,
                d.hidden as i32,
                1, // emit_q
                0, // skip_full
                rec.qkv.ptr(),
                ws.q().ptr() as *mut f32,
                ws.k().ptr() as *mut f32,
                ws.v().ptr(),
                rec.g.ptr() as *mut f32,
                ws.z_mut().ptr() as *mut f32,
                rec.beta.ptr() as *mut f32,
                pool.s.ptr() as *mut f32,
                pool.parity.ptr() as *const i32,
                (p.round == kda::Round::TowardZero) as i32,
                p.r_step as i32,
                ws.y().ptr() as *mut core::ffi::c_void,
                head_cnt.ptr() as *mut i32,
                p.eps,
                ws.z_mut().ptr() as *mut f32,
                w.o_norm.ptr() as *const core::ffi::c_void,
                out.ptr() as *mut core::ffi::c_void,
                o_suh.map_or(core::ptr::null(), |s| s.ptr()),
                o_xh.map_or(core::ptr::null_mut(), |x| x.ptr()),
                tree_meta.ptr() as *const u64,
                st.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// Pack tree parents into the kernel's `uint64_t tree_parents` word: byte `r` = `(parent[r] & 0xFF)`, with
/// `parents[0]` passed as `0xFF` (root). Rows beyond `parents.len()` are zero; the kernel only reads
/// `0..rows`.
pub fn encode_tree_parents(parents: &[u8]) -> u64 {
    let mut word = 0u64;
    for (r, &p) in parents.iter().enumerate().take(8) {
        word |= ((p as u64) & 0xFF) << (8 * r);
    }
    word
}

/// Pack a winning node path into the kernel's `uint64_t win_path` word: byte `i` = `path[i] & 0xFF`.
pub fn encode_win_path(path: &[usize]) -> u64 {
    let mut word = 0u64;
    for (i, &r) in path.iter().enumerate().take(8) {
        word |= ((r as u64) & 0xFF) << (8 * i);
    }
    word
}

/// Replay the accepted prefix of every sequence from the OLD committed state without running `commit_tail_kernel`.
#[allow(clippy::too_many_arguments)]
pub fn replay(
    st: &Stream,
    d: kda::Dims,
    w: &Weights<'_>,
    p: &kda::Params,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &Record,
    ws: &mut Workspace,
    keep: Option<&DevBuf>,
    window_wrote_final: bool,
) -> Result<(), CudaError> {
    let keep_ptr = keep.map_or(core::ptr::null(), |k| k.ptr() as *const i32);
    if !keep_ptr.is_null() || !window_wrote_final {
        let rc = unsafe {
            ffi::gb_kda_prep(
                rec.qkv.ptr(),
                0,
                w.conv_w.ptr(),
                pool.conv.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                keep_ptr,
                batch.n_seq as i32,
                batch.rows as i32,
                d.heads as i32,
                0,
                window_wrote_final as i32,
                core::ptr::null_mut(),
                ws.q().ptr() as *mut f32,
                ws.k().ptr() as *mut f32,
                ws.v().ptr(),
                st.raw(),
            )
        };
        CudaError::check(rc)?;
        let rc = unsafe {
            ffi::gb_kda_replay(
                ws.k().ptr() as *const f32,
                ws.v().ptr(),
                rec.g.ptr() as *const f32,
                rec.beta.ptr() as *const f32,
                pool.s.ptr() as *mut f32,
                pool.parity.ptr() as *const i32,
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                keep_ptr,
                batch.n_seq as i32,
                d.heads as i32,
                window_wrote_final as i32,
                p.r_step as i32,
                st.raw(),
            )
        };
        CudaError::check(rc)?;
    }
    Ok(())
}

/// Commit the tail (conv shift + parity flip) of every KDA layer in `layers_d` in ONE batched launch.
pub fn commit_tail_all(
    st: &Stream,
    d: kda::Dims,
    layers_d: &DevBuf,
    n_layers: usize,
    batch: &Batch<'_>,
    keep: Option<&DevBuf>,
    flip: bool,
) -> Result<(), CudaError> {
    assert!(n_layers >= 1 && layers_d.bytes() >= n_layers * 24, "kda: commit_tail_all layer table too small");
    let keep_ptr = keep.map_or(core::ptr::null(), |k| k.ptr() as *const i32);
    let rc = unsafe {
        ffi::gb_ling_kda_commit_tail_all(
            layers_d.ptr(),
            n_layers as i32,
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            keep_ptr,
            batch.n_seq as i32,
            d.conv_dim() as i32,
            flip as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// One launch replacing `kda::gate_from_full_fg` + `kda::prep_prefill_bf16` on the P2 prefill path
/// (`prefill && !p1_dense`): the `beta_from_b_kernel<X_BF16, 4>` + `full_fg_gate_kernel<8>` bodies of the gate and
/// the `prep_kernel<false>` body (tile_rows = 64) dispatched across `blockIdx.y` of one 256-thread kernel.
/// Bit-identical per element to the three separate launches; every output byte is exactly the source kernels'.
/// `Rows` is the prefill chunk's (any >= 1); `n_seq == 1` (a prefill chunk is one sequence).
#[allow(clippy::too_many_arguments)]
pub fn prep_gate_fused_prefill(
    st: &Stream,
    d: kda::Dims,
    w: &Weights<'_>,
    qkv: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    f_out: &DevBuf,
    g_out: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    lower: f32,
) -> Result<(), CudaError> {
    debug_assert!(batch.n_seq == 1);
    let rc = unsafe {
        ffi::gb_ling_kda_prefill_prep_gate_fgg(
            qkv.ptr(),
            x.ptr(),
            b_weight.ptr(),
            w.conv_w.ptr(),
            pool.conv.ptr(),
            batch.seq_start.ptr() as *const i32,
            batch.slot.ptr() as *const i32,
            f_out.ptr(),
            g_out.ptr(),
            a_log.ptr() as *const f32,
            dt_bias.ptr() as *const f32,
            lower,
            batch.n_seq as i32,
            batch.rows as i32,
            d.heads as i32,
            d.hidden as i32,
            core::ptr::null_mut(), // raw_out: bf16 qkv already holds the rounded rows
            ws.q().ptr() as *mut f32,
            ws.k().ptr() as *mut f32,
            ws.v().ptr(),
            rec.g.ptr() as *mut f32,
            ws.z_mut().ptr() as *mut f32,
            rec.beta.ptr() as *mut f32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// The P2 prefill BF16-IO packing flag the fused KDA prefill kernels read (`REXL3_LING_KDA_PREFILL_BF16`,
/// default ON; `=0` or `REXL3_LING_KDA_PREFILL_OPT=0` reverts to the f32 layout). Mirrors `ling_kda_prefill_bf16`
/// in `csrc/ling_kda_fused.cu`; read per call so a test can toggle it between launches.
pub fn prefill_bf16_io() -> bool {
    fn on(name: &str) -> bool {
        !std::env::var(name).map(|v| v.starts_with('0')).unwrap_or(false)
    }
    on("REXL3_LING_KDA_PREFILL_BF16") && on("REXL3_LING_KDA_PREFILL_OPT")
}

/// One launch replacing the three `rot_out` epilogues + `prep_gate_fgg` on the P2 prefill path
/// (`gb_ling_kda_prefill_prep_gate_fgg_rot`): `qkv_raw` `[rows, 3*heads*128]`, `f_raw` / `g_raw`
/// `[rows, heads*128]` are the unrotated BF16 GEMM results (`exl3_linear::forward_fp8_raw_out`), with their
/// `*_svh` half scale vectors. The kernel rotates each 128-column head in registers (`had128 * HAD_SCALE * svh`,
/// rounded to BF16 for qkv and FP16 for f/g — the bits the unfused `rot_out` stored), runs the prep/beta/fgg
/// sections, writes the same `ws.q`/`ws.k`/`ws.v`/`rec.g`/`ws.z`/`rec.beta` outputs as [`prep_gate_fused_prefill`]
/// (BF16-packed when `bf16_io`, matching `prefill_bf16_io`), updates `conv_pool`'s commit-tail shift, and writes
/// the rotated qkv rows into `rec.qkv` for the following `chunk_norm_commit_fused` conv shift.
#[allow(clippy::too_many_arguments)]
pub fn prefill_prep_gate_fgg_rot(
    st: &Stream,
    d: kda::Dims,
    w: &Weights<'_>,
    qkv_raw: &DevBuf,
    f_raw: &DevBuf,
    g_raw: &DevBuf,
    qkv_svh: &DevBuf,
    f_svh: &DevBuf,
    g_svh: &DevBuf,
    x: &DevBuf,
    b_weight: &DevBuf,
    pool: &Pool,
    batch: &Batch<'_>,
    rec: &mut Record,
    ws: &mut Workspace,
    a_log: &DevBuf,
    dt_bias: &DevBuf,
    rms_eps: f32,
    bf16_io: bool,
) -> Result<(), CudaError> {
    debug_assert!(batch.n_seq == 1);
    #[cfg(gb_no_cuda)]
    {
        let _ = (
            st, d, w, qkv_raw, f_raw, g_raw, qkv_svh, f_svh, g_svh, x, b_weight, pool, batch, rec, ws, a_log, dt_bias, rms_eps,
            bf16_io,
        );
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_kda_prefill_prep_gate_fgg_rot(
                qkv_raw.ptr(),
                f_raw.ptr(),
                g_raw.ptr(),
                qkv_svh.ptr(),
                f_svh.ptr(),
                g_svh.ptr(),
                x.ptr(),
                b_weight.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                w.conv_w.ptr(),
                pool.conv.ptr(),
                a_log.ptr() as *const f32,
                dt_bias.ptr() as *const f32,
                rms_eps,
                batch.rows as i32,
                batch.n_seq as i32,
                d.heads as i32,
                d.hidden as i32,
                ws.q().ptr() as *mut core::ffi::c_void,
                ws.k().ptr() as *mut core::ffi::c_void,
                ws.v().ptr(),
                rec.g.ptr() as *mut core::ffi::c_void,
                ws.z_mut().ptr() as *mut core::ffi::c_void,
                rec.beta.ptr() as *mut core::ffi::c_void,
                rec.qkv.ptr(),
                bf16_io as i32,
                st.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// One launch replacing `kda::window_chunked` + `kda::norm` + `kda::commit_from` on the P2 prefill path
/// (`prefill && !p1_dense`): the `chunk_kernel<64>` body (glm_p2_kda.cu, verbatim), then the LAST CTA per head
/// (gridDim.x = 2, a per-head self-resetting atomic counter in `head_cnt`, `heads + 1` zeroed i32s: the last one counts
/// the heads done, and the parity flips only when all are, after every CTA has read it) runs the exact
/// `norm_kernel<4>` math for that head over every row and the exact `commit_tail_kernel` body for the head's
/// channels (whole-chunk prefill: keep = null, seq 0, conv shift off `raw` + parity flip). Bit-identical per
/// element to the three separate launches; every output byte is exactly the source kernels'.
#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn chunk_norm_commit_fused(
    st: &Stream,
    d: kda::Dims,
    p: &kda::Params,
    pool: &mut kda::Pool,
    slot: usize,
    rows: usize,
    rec: &kda::Record,
    ws: &mut kda::Workspace,
    head_cnt: &DevBuf,
    w: &kda::Weights<'_>,
    raw: *const core::ffi::c_void,
    out: &mut DevBuf,
    ko_suh: Option<&DevBuf>,
    ko_xh: Option<&mut DevBuf>,
) -> Result<(), CudaError> {
    debug_assert!(rows >= 1 && slot < pool.n_slots && d.heads == pool.dims.heads);
    // the per-head counters and the grid-wide one at index `heads`: a shorter buffer would take an atomic out of bounds
    if d.heads + 1 > head_cnt.bytes() / 4 {
        return Err(CudaError(1));
    }
    let rc = unsafe {
        ffi::gb_ling_kda_prefill_chunk_norm_commit(
            ws.q().ptr() as *const f32,
            ws.k().ptr() as *const f32,
            ws.v().ptr(),
            rec.g.ptr() as *const f32,
            rec.beta.ptr() as *const f32,
            pool.s.ptr() as *mut f32,
            pool.parity.ptr() as *mut i32,
            slot as i32,
            rows as i32,
            d.heads as i32,
            (p.round == kda::Round::TowardZero) as i32,
            ws.y().ptr() as *mut core::ffi::c_void,
            ws.z().ptr() as *const f32,
            w.o_norm.ptr() as *const core::ffi::c_void,
            p.eps,
            out.ptr() as *mut core::ffi::c_void,
            raw,
            pool.conv.ptr() as *mut core::ffi::c_void,
            head_cnt.ptr() as *mut i32,
            st.raw(),
            ko_suh.map_or(core::ptr::null(), |d| d.ptr()),
            ko_xh.as_ref().map_or(core::ptr::null_mut(), |d| d.ptr()),
        )
    };
    CudaError::check(rc)
}

#[cfg(test)]
mod tests {
    use super::{
        encode_tree_parents, encode_win_path, pack_tree_meta, tree_commit_layer_entry, TreeCommitLayer, TREE_META_BYTES,
    };

    #[test]
    fn tree_commit_layer_is_64_byte_pod() {
        assert_eq!(core::mem::size_of::<TreeCommitLayer>(), 64);
        assert_eq!(core::mem::align_of::<TreeCommitLayer>(), 8);
        let l = tree_commit_layer_entry(
            0x1000 as *const core::ffi::c_void,
            0x2000 as *const core::ffi::c_void,
            0x3000 as *mut core::ffi::c_void,
            0x4000 as *const f32,
            0x5000 as *const f32,
            0x6000 as *mut f32,
            0x7000 as *mut i32,
        );
        assert_eq!(l.qkv, 0x1000);
        assert_eq!(l.conv_w, 0x2000);
        assert_eq!(l.conv_pool, 0x3000);
        assert_eq!(l.fgg, 0x4000);
        assert_eq!(l.beta, 0x5000);
        assert_eq!(l.state, 0x6000);
        assert_eq!(l.parity, 0x7000);
        assert_eq!(l._pad, 0);
        let bytes = l.to_bytes();
        assert_eq!(&bytes[0..8], &0x1000u64.to_le_bytes());
        assert_eq!(&bytes[48..56], &0x7000u64.to_le_bytes());
        assert_eq!(&bytes[56..64], &0u64.to_le_bytes());
    }

    #[test]
    fn tree_meta_packs_locked_layout() {
        let parents = encode_tree_parents(&[0xFF, 0, 1, 2, 3, 0, 5, 6]);
        let depths = 0x0100_0203_0405_0607u64;
        let anc = 0x0001_0307_0f11_1f21u64;
        let meta = pack_tree_meta(parents, depths, anc, 3, 262_144, 2048, true, 8);
        assert_eq!(TREE_META_BYTES, 64);
        assert_eq!(meta.len(), 8);
        assert_eq!(meta[0], parents);
        assert_eq!(meta[1], depths);
        assert_eq!(meta[2], anc);
        assert_eq!(meta[3], 3u64 | (262_144u64 << 32));
        assert_eq!(meta[4], 2048u64 | (1u64 << 32));
        assert_eq!(meta[5], 8);
        assert_eq!(meta[6], 0);
        assert_eq!(meta[7], 0);

        // Roundtrip every dynamic field from the packed words exactly as the device kernels decode them.
        assert_eq!((meta[3] & 0xFFFF_FFFF) as u32 as usize, 3);
        assert_eq!((meta[3] >> 32) as u32 as usize, 262_144);
        assert_eq!((meta[4] & 0xFFFF_FFFF) as u32 as usize, 2048);
        assert_eq!((meta[4] >> 32) as u32, 1);
        let dense = pack_tree_meta(parents, depths, anc, 0, 0, 128, false, 4);
        assert_eq!(dense[4] >> 32, 0);
        assert_eq!(dense[5], 4);

        // Large 32-bit positions must not bleed into the neighbouring 32-bit lane.
        let big = pack_tree_meta(parents, depths, anc, 0xDEAD_BEEF, 0x8000_0001, 0xFFFF_FFFF, true, 7);
        assert_eq!(big[3], 0xDEAD_BEEFu64 | (0x8000_0001u64 << 32));
        assert_eq!(big[4], 0xFFFF_FFFFu64 | (1u64 << 32));
    }

    #[test]
    fn tree_parents_pack_linear_and_forked_layouts() {
        // Linear chain: root(0xFF), 1->0, 2->1, 3->2.
        let lin = encode_tree_parents(&[0xFF, 0, 1, 2]);
        assert_eq!(lin & 0xFF, 0xFF);
        assert_eq!((lin >> 8) & 0xFF, 0);
        assert_eq!((lin >> 16) & 0xFF, 1);
        assert_eq!((lin >> 24) & 0xFF, 2);
        assert_eq!((lin >> 32) & 0xFF, 0, "bytes past rows are zero");

        // Multi-fork depth-1 leaf tree: trunk 0..4 plus leaves 5(p=0), 6(p=1), 7(p=2).
        let fork = encode_tree_parents(&[0xFF, 0, 1, 2, 3, 0, 1, 2]);
        for (r, p) in [(0, 0xFF), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 1), (7, 2)] {
            assert_eq!((fork >> (8 * r)) & 0xFF, p as u64, "fork node {r}");
        }

        // Deep 2-branch tree: trunk 0..4 with branch 5(p=0) -> 6(p=5) -> 7(p=6).
        let deep = encode_tree_parents(&[0xFF, 0, 1, 2, 3, 0, 5, 6]);
        assert_eq!((deep >> (8 * 5)) & 0xFF, 0);
        assert_eq!((deep >> (8 * 6)) & 0xFF, 5);
        assert_eq!((deep >> (8 * 7)) & 0xFF, 6);
    }

    #[test]
    fn win_path_packs_bytes_in_order() {
        let w = encode_win_path(&[0, 1, 2, 3, 4]);
        for (i, r) in [0usize, 1, 2, 3, 4].iter().enumerate() {
            assert_eq!((w >> (8 * i)) & 0xFF, *r as u64);
        }
        assert_eq!((w >> 40) & 0xFF, 0);

        // Single-row winning path (e.g. only root accepted) is just byte 0.
        assert_eq!(encode_win_path(&[0]), 0);

        // Winning path may pick a deep branch row (node 7).
        let wd = encode_win_path(&[0, 5, 6, 7]);
        for (i, r) in [0usize, 5, 6, 7].iter().enumerate() {
            assert_eq!((wd >> (8 * i)) & 0xFF, *r as u64);
        }
    }

    #[test]
    fn pack_ignores_entries_past_eight() {
        let parents = [0xFFu8, 0, 1, 2, 3, 4, 5, 6, 7, 7];
        let w = encode_tree_parents(&parents);
        assert_eq!((w >> 56) & 0xFF, 6, "only the first 8 bytes are packed");
        let path: Vec<usize> = (0..12).collect();
        let wp = encode_win_path(&path);
        assert_eq!((wp >> 56) & 0xFF, 7);
    }
}
