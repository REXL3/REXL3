//! Inkling-2-Mini (`inkling2_loop`) custom ops (kernels in `csrc/inkling2_loop.cu`).
//!
//! Wrappers: [`rmsnorm`], [`unweighted_rmsnorm`], [`value_norm`], [`block_attn_res`], [`message_gate`], [`sconv_static`],
//! [`sconv_dynamic`], [`qk_l2_clip`], [`kv_write`], [`attn_decode`], [`attn_prefill`], [`softcapped_swiglu`], [`route_topk8`],
//! [`logit_softcap`], [`mtp_rnn_step`]. Each launches on the given stream and returns without synchronising; buffers are checked
//! for size and a bad shape is `CudaError(1)`.
//!
//! Host mirrors (`*_host`, pure Rust, no device): the same arithmetic in the same order as the kernels (fp32, one bf16 rounding
//! where the kernel rounds, the block / warp reduction order of `inkling2_loop.cu`). The unit tests check the formulas against
//! the reference equations (`tf_modeling_inkling2_loop.py`, `inkling2_mtp.py`) on any host. GPU-vs-mirror differential tests are
//! not written yet (they need a CUDA device); the wrappers type-check in both the stub and the GPU build.
//!
//! Layouts: bf16 activations and bf16 weights are `u16` bits in device buffers; fp32 tensors are `f32`. Shapes are the config's:
//! hidden 2304, 24 query / 8 KV heads of 128, sconv W = 4, rel_extent 1024, d_rel 16, router 128 experts of top-8 with
//! route_scale 8.0, rank-64 message gates, 200,058 real vocabulary columns.
//!
//! Stability: the `*_host` mirrors are the contract for the kernels, not a bit-exact replica of the torch reference: the reference
//! rounds some intermediates to bf16 that these kernels keep in fp32 (for example the rel bias and attention logits, see the notes
//! on [`attn_row_online_host`]).
#![allow(clippy::too_many_arguments)]

use crate::rt::{CudaError, DevBuf, Stream};

/// Tokens per KV page (attention.cu's block size).
pub const PAGE_TOKENS: usize = 256;
/// Head dim of the attention kernels.
pub const HEAD_DIM: usize = 128;
/// Relative-bias state width (`config.d_rel`).
pub const D_REL: usize = 16;
/// Causal short-conv taps (`config.sconv_kernel_size`).
pub const SCONV_W: usize = 4;
/// Largest round (tokens) the sconv rollback window saves ([`sconv_save_window`]); the window holds `3 + this` rows.
pub const SCONV_SAVE_MAX_ROWS: usize = 8;
/// Bytes per (token, kv head) q4 record: 64 nibble bytes + 4 E8M0 group scales.
pub const Q4_RECORD_BYTES: usize = 68;
/// Experts per token (`config.num_experts_per_tok`).
pub const TOPK: usize = 8;
/// Largest expert count the router kernel takes (a multiple of 32).
pub const ROUTE_MAX_EXPERTS: usize = 256;
/// Largest message-gate rank the kernel takes (`config.loop_config.gate_rank` is 64).
pub const MESSAGE_RANK_MAX: usize = 128;
/// Largest stacked state count (block states + the partial) of the attention residual.
pub const ATTN_RES_MAX_K: usize = 16;
/// Largest query count of the attention residual.
pub const ATTN_RES_MAX_Q: usize = 8;
/// The RMSNorm epsilon (`config.rms_norm_eps`).
pub const RMS_EPS: f32 = 1e-6;
/// Logit softcap (`config.final_logit_softcapping`).
pub const FINAL_LOGIT_SOFTCAP: f32 = 30.0;
/// Real vocabulary columns (`config.unpadded_vocab_size`).
pub const UNPADDED_VOCAB: usize = 200_058;
/// Threads per row of the block reductions in the kernels.
pub const NORM_THREADS: usize = 256;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_rmsnorm(x: *const c_void, gamma: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_unweighted_rmsnorm(x: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_rmsnorm_f32in(x: *const c_void, gamma: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_value_norm(v: *const c_void, out: *mut c_void, rows: i32, kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_block_attn_res(
            blocks: *const c_void,
            partial: *const c_void,
            query: *const c_void,
            out: *mut c_void,
            rows: i32,
            kb: i32,
            nq: i32,
            slots: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_set_switches(bar_fast: i32, mg_tile: i32) -> i32;
        pub fn gb_inkling2_attn_decode_ds(
            q: *const c_void,
            rel: *const c_void,
            sink: *const c_void,
            gate: *const c_void,
            pos: *const c_void,
            slots: *const c_void,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            rel_proj: *const c_void,
            part: *mut c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            max_pages: i32,
            n_slots: i32,
            extent: i32,
            scale: f32,
            split_keys: i32,
            cap: i32,
            ctas: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_block_attn_res_multi(
            blocks: *const c_void,
            partial: *const c_void,
            queries: *const *const c_void,
            outs: *const *mut c_void,
            nz: i32,
            rows: i32,
            kb: i32,
            nq: i32,
            slots: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_message_gate(
            h: *const c_void,
            msg: *const c_void,
            down: *const c_void,
            forget: *const c_void,
            gain: *const c_void,
            out: *mut c_void,
            rows: i32,
            hidden: i32,
            rank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_message_gate_n(
            ptrs: *const *const c_void,
            n: i32,
            rows: i32,
            hidden: i32,
            rank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_rmsnorm_f32in_n(ptrs: *const *const c_void, n: i32, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_sconv_static(
            x: *const c_void,
            w: *const c_void,
            state: *mut c_void,
            out: *mut c_void,
            n_seq: i32,
            t: i32,
            channels: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_sconv_dynamic(
            x: *const c_void,
            dyn_w: *const c_void,
            static_w: *const c_void,
            state: *mut c_void,
            out: *mut c_void,
            n_seq: i32,
            t: i32,
            channels: i32,
            heads: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_sconv_static_slots(
            x: *const c_void,
            w: *const c_void,
            state: *mut c_void,
            seq_slot: *const c_void,
            state_slots: i32,
            out: *mut c_void,
            n_seq: i32,
            t: i32,
            channels: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_sconv_dynamic_slots(
            x: *const c_void,
            dyn_w: *const c_void,
            static_w: *const c_void,
            state: *mut c_void,
            seq_slot: *const c_void,
            state_slots: i32,
            out: *mut c_void,
            n_seq: i32,
            t: i32,
            channels: i32,
            heads: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_scatter_rows_slot(
            src: *const c_void,
            dst: *mut c_void,
            slot_ids: *const c_void,
            rows: i32,
            row_bytes: i64,
            n_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_sconv_save_window(
            state: *const c_void,
            state_byte_off: usize,
            x: *const c_void,
            hist: *mut c_void,
            hist_byte_off: usize,
            rows: i32,
            channels: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_sconv_rewind_batch(
            hist_ptrs: *const c_void,
            state_ptrs: *const c_void,
            channels_arr: *const c_void,
            count: i32,
            keep: i32,
            max_channels: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_qk_l2_clip(
            x: *const c_void,
            scale: *const c_void,
            positions: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            dim: i32,
            threshold: f32,
            log_alpha: f32,
            log_floor: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_kv_write(
            k: *const c_void,
            v: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            block_table: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            rows: i32,
            kv_heads: i32,
            max_pages: i32,
            n_slots: i32,
            kv_fmt: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_attn_decode(
            q: *const c_void,
            rel: *const c_void,
            sink: *const c_void,
            gate: *const c_void,
            pos: *const c_void,
            slots: *const c_void,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            rel_proj: *const c_void,
            part: *mut c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            kv_fmt: i32,
            max_pages: i32,
            n_slots: i32,
            extent: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_attn_prefill(
            q: *const c_void,
            rel: *const c_void,
            sink: *const c_void,
            gate: *const c_void,
            pos: *const c_void,
            slot: i32,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            rel_proj: *const c_void,
            part: *mut c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            kv_fmt: i32,
            max_pages: i32,
            n_slots: i32,
            extent: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_attn_flash_prefill(
            q: *const c_void,
            rel: *const c_void,
            sink: *const c_void,
            gate: *const c_void,
            pos: *const c_void,
            slot: i32,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            rel_proj: *const c_void,
            part: *mut c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            max_pages: i32,
            n_slots: i32,
            extent: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_softcapped_swiglu(g: *const c_void, u: *const c_void, out: *mut c_void, n: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_route_topk8(
            x: *const c_void,
            gate_w: *const c_void,
            bias: *const c_void,
            idx_out: *mut c_void,
            w_out: *mut c_void,
            logits_out: *mut c_void,
            rows: i32,
            hidden: i32,
            experts: i32,
            route_scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_logit_softcap(logits: *mut c_void, rows: i64, stride: i32, valid: i32, cap: f32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_mtp_rnn_step(
            state: *const c_void,
            prev: *const c_void,
            w1: *const c_void,
            hidden: *const c_void,
            f_rnn: *const c_void,
            proj_w: *const c_void,
            proj_b: *const c_void,
            state_out: *mut c_void,
            latent: *mut c_void,
            rows: i32,
            vocab: i32,
            rank: i32,
            hidden_size: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_mix_rmsnorm(
            x: *const c_void,
            alpha: *const c_void,
            weight: *const c_void,
            y: *mut c_void,
            rows: i32,
            taps: i32,
            hidden: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_bf16_linear(
            x: *const c_void,
            w: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            rows: i32,
            k: i32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_cast_f32_to_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_cast_bf16_to_f32(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_add_bf16_to_f32(acc: *mut c_void, delta: *const c_void, n: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_add_weighted_bf16_to_f32(
            acc: *mut c_void,
            delta: *const c_void,
            weight: f32,
            n: i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_topk_f32(
            logits: *const c_void,
            out_ids: *mut c_void,
            out_vals: *mut c_void,
            rows: i32,
            stride: i32,
            valid: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_logprob_norm_f32(
            logits: *const c_void,
            rows: i32,
            stride: i32,
            valid: i32,
            chosen: *const c_void,
            norm: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_gather_rows_bf16(src: *const c_void, idx: *const c_void, dst: *mut c_void, n: i64, h: i32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_moe_combine(
            acc: *mut c_void,
            down: *const c_void,
            slot_pos: *const c_void,
            wts: *const c_void,
            rows: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_round_bf16_inplace(x: *mut c_void, n: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_rope_rmsnorm_bf16(
            x: *mut c_void,
            norm_w: *const c_void,
            positions: *const c_void,
            pos_base: i32,
            rows: i32,
            heads: i32,
            eps: f32,
            theta: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dspark_block_attn(
            q: *const c_void,
            k_block: *const c_void,
            v_block: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_table: *const c_void,
            out: *mut c_void,
            slot: i32,
            ctx_len: i32,
            block_rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            swa_ring: i32,
            max_pages: i32,
            n_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dspark_split_form(form: i32) -> i32;
        pub fn gb_inkling2_dspark_block_attn_split(
            q: *const c_void,
            k_block: *const c_void,
            v_block: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_table: *const c_void,
            out: *mut c_void,
            part: *mut c_void,
            part_cap: i32,
            slot: i32,
            ctx_len: i32,
            block_rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            swa_ring: i32,
            max_pages: i32,
            n_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_mtp_rnn_pack_z(
            state: *const c_void,
            prev_tok: *const c_void,
            markov_w1: *const c_void,
            hidden: *const c_void,
            f_tap: *const c_void,
            z_out: *mut c_void,
            vocab: i32,
            rank: i32,
            hidden_size: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_mtp_rnn_gates(
            proj: *const c_void,
            state: *const c_void,
            state_next: *mut c_void,
            latent: *mut c_void,
            rank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dspark_markov_logits(
            base: *const c_void,
            fold: *const c_void,
            fold_b: *const c_void,
            latent: *const c_void,
            rank: i32,
            ld: i64,
            valid: i32,
            softcap: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dspark_markov_pick(
            cand_ids: *const c_void,
            cand_vals: *const c_void,
            k: i32,
            fold: *const c_void,
            fold_b: *const c_void,
            ld: i64,
            latent: *const c_void,
            rank: i32,
            valid: i32,
            softcap: f32,
            params: *const c_void,
            step: i32,
            dst_prev: *mut c_void,
            dst_arr: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_copy_i32_to_slot(
            src_first: *const c_void,
            dst_prev: *mut c_void,
            dst_arr: *mut c_void,
            arr_index: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The kernels' A/B switches, read once from the environment and handed to the launchers before the first attention-residual or
/// message-gate launch. Every value gives the same bits; only the kernel shapes change.
/// - `REXL3_INKLING2_BAR_FAST`: decode-sized `block_attn_res` as one launch (unset or `2`), the three-kernel path (`1`) or the
///   one-CTA kernel (`0`).
/// - `REXL3_INKLING2_MG_TILE`: rows per CTA of the prompt-pass message gate, `2` (default), `4` or `8`; `0` one CTA a row.
fn apply_switches() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let bar = match std::env::var("REXL3_INKLING2_BAR_FAST").ok().as_deref().map(str::trim) {
            Some("0") => 0,
            Some("1") => 1,
            _ => 2,
        };
        let tile = match std::env::var("REXL3_INKLING2_MG_TILE").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
            Some(v @ (0 | 2 | 4 | 8)) => v,
            _ => 2,
        };
        // SAFETY: plain integer arguments; the launcher only stores them.
        let rc = unsafe { ffi::gb_inkling2_set_switches(bar, tile) };
        if rc != 0 {
            eprintln!("inkling2 switches: gb_inkling2_set_switches({bar}, {tile}) returned {rc}; the defaults stay");
        }
    });
}

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("inkling2 {what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn l(v: usize) -> Result<i64, CudaError> {
    i64::try_from(v).map_err(|_| CudaError(1))
}

/// Slots a block table holds: it is `[n_slots, max_pages]` i32, so its byte size gives `n_slots` (a longer buffer is allowed).
fn table_slots(block_table: &DevBuf, max_pages: usize) -> Result<usize, CudaError> {
    if max_pages == 0 {
        return Err(CudaError(1));
    }
    Ok(block_table.bytes() / (max_pages * 4))
}

fn opt_ptr(b: Option<&DevBuf>) -> *const std::ffi::c_void {
    b.map_or(core::ptr::null(), |b| b.ptr() as *const std::ffi::c_void)
}

/// `y = bf16((x * inv) * gamma)` per row, `inv = 1 / sqrt(mean(x^2) + eps)`, raw gamma (bf16, `[dim]`), fp32 variance. x, y bf16
/// `[rows, dim]`; y may alias x.
pub fn rmsnorm(
    x: &DevBuf,
    gamma: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, rows * dim * 2, "rmsnorm x")?;
    need(gamma, dim * 2, "rmsnorm gamma")?;
    need(y, rows * dim * 2, "rmsnorm y")?;
    CudaError::check(unsafe { ffi::gb_inkling2_rmsnorm(x.ptr(), gamma.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
}

/// The same without gamma (`Inkling2LoopUnweightedRMSNorm`), bf16 `[rows, dim]` in and out.
pub fn unweighted_rmsnorm(x: &DevBuf, y: &mut DevBuf, rows: usize, dim: usize, eps: f32, st: &Stream) -> Result<(), CudaError> {
    need(x, rows * dim * 2, "unweighted x")?;
    need(y, rows * dim * 2, "unweighted y")?;
    CudaError::check(unsafe { ffi::gb_inkling2_unweighted_rmsnorm(x.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
}

/// The value norm: unweighted RMSNorm per `(row, kv head)` vector of `head_dim`. v, out bf16 `[rows, kv_heads, head_dim]`.
pub fn value_norm(
    v: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(v, rows * kv_heads * head_dim * 2, "value_norm v")?;
    need(out, rows * kv_heads * head_dim * 2, "value_norm out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_value_norm(v.ptr(), out.ptr(), i(rows)?, i(kv_heads)?, i(head_dim)?, eps, st.raw())
    })
}

/// Block / message attention residual. `blocks` bf16 `[rows, slots, hidden]` (row stride `slots` = the storage slots, of which the
/// first `kb` are live; `None` when `kb == 0`), `partial` f32 `[rows, hidden]`, `query` f32 `[nq, hidden]`, `out` f32
/// `[nq, rows, hidden]` (query-major). The stacked states are `[blocks..., partial]`.
pub fn block_attn_res(
    blocks: Option<&DevBuf>,
    partial: &DevBuf,
    query: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    kb: usize,
    nq: usize,
    slots: usize,
    hidden: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    apply_switches();
    if kb + 1 > ATTN_RES_MAX_K || nq == 0 || nq > ATTN_RES_MAX_Q || hidden == 0 || slots < kb {
        return Err(CudaError(1));
    }
    if let (true, Some(b)) = (kb > 0, blocks) {
        // row r, live block k sits at ((r * slots) + k) * hidden: the last row's last live block ends the range
        need(b, ((rows.max(1) - 1) * slots + kb) * hidden * 2, "attn_res blocks")?;
    } else if kb > 0 {
        return Err(CudaError(1));
    }
    need(partial, rows * hidden * 4, "attn_res partial")?;
    need(query, nq * hidden * 4, "attn_res query")?;
    need(out, nq * rows * hidden * 4, "attn_res out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_block_attn_res(
            opt_ptr(blocks),
            partial.ptr(),
            query.ptr(),
            out.ptr(),
            i(rows)?,
            i(kb)?,
            i(nq)?,
            i(slots)?,
            i(hidden)?,
            st.raw(),
        )
    })
}

/// Query sets [`block_attn_res_multi`] takes at most.
pub const ATTN_RES_MAX_SETS: usize = 16;

/// [`block_attn_res`] over the same states for several query sets: `queries[z]` f32 `[nq, hidden]` -> `outs[z]` f32
/// `[nq, rows, hidden]` (the 12 message reads of a loop pass share the previous pass's states). Every output has the bits of its own
/// [`block_attn_res`] call; decode-sized calls run as one launch.
#[allow(clippy::too_many_arguments)]
pub fn block_attn_res_multi(
    blocks: Option<&DevBuf>,
    partial: &DevBuf,
    queries: &[&DevBuf],
    outs: &mut [DevBuf],
    rows: usize,
    kb: usize,
    nq: usize,
    slots: usize,
    hidden: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    apply_switches();
    if queries.is_empty() || queries.len() > ATTN_RES_MAX_SETS || queries.len() != outs.len() {
        return Err(CudaError(1));
    }
    if kb + 1 > ATTN_RES_MAX_K || nq == 0 || nq > ATTN_RES_MAX_Q || hidden == 0 || slots < kb {
        return Err(CudaError(1));
    }
    if let (true, Some(b)) = (kb > 0, blocks) {
        need(b, ((rows.max(1) - 1) * slots + kb) * hidden * 2, "attn_res blocks")?;
    } else if kb > 0 {
        return Err(CudaError(1));
    }
    need(partial, rows * hidden * 4, "attn_res partial")?;
    let mut qp = [core::ptr::null::<std::ffi::c_void>(); ATTN_RES_MAX_SETS];
    let mut op = [core::ptr::null_mut::<std::ffi::c_void>(); ATTN_RES_MAX_SETS];
    for (z, (q, o)) in queries.iter().zip(outs.iter()).enumerate() {
        need(q, nq * hidden * 4, "attn_res query")?;
        need(o, nq * rows * hidden * 4, "attn_res out")?;
        qp[z] = q.ptr() as *const _;
        op[z] = o.ptr();
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_block_attn_res_multi(
            opt_ptr(blocks),
            partial.ptr(),
            qp.as_ptr(),
            op.as_ptr(),
            i(queries.len())?,
            i(rows)?,
            i(kb)?,
            i(nq)?,
            i(slots)?,
            i(hidden)?,
            st.raw(),
        )
    })
}

/// The RMSNorm of an FP32 input (the reference's `_rms` on a float32 tensor, as the attention and MLP inputs after block residual
/// or message gating are): x f32 `[rows, dim]`, gamma bf16 `[dim]`, y bf16 `[rows, dim]`. The input is not rounded to bf16 first.
pub fn rmsnorm_f32in(
    x: &DevBuf,
    gamma: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, rows * dim * 4, "rmsnorm_f32in x")?;
    need(gamma, dim * 2, "rmsnorm_f32in gamma")?;
    need(y, rows * dim * 2, "rmsnorm_f32in y")?;
    CudaError::check(unsafe { ffi::gb_inkling2_rmsnorm_f32in(x.ptr(), gamma.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
}

/// `Inkling2LoopMessageGate`: `out = (1 - tanh(forget)) * h + tanh(gain) * msg` (f32) with `g = bf16(down . [norm(h); norm(msg)])`,
/// `forget = forget_w . g`, `gain = gain_w . g`. h, msg, out f32 `[rows, hidden]`; down bf16 `[rank, 2 hidden]`; forget, gain bf16
/// `[hidden, rank]`. `out` must not alias `h` or `msg`.
pub fn message_gate(
    h: &DevBuf,
    msg: &DevBuf,
    down: &DevBuf,
    forget: &DevBuf,
    gain: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    hidden: usize,
    rank: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    apply_switches();
    if rank == 0 || rank > MESSAGE_RANK_MAX || hidden == 0 {
        return Err(CudaError(1));
    }
    need(h, rows * hidden * 4, "message_gate h")?;
    need(msg, rows * hidden * 4, "message_gate msg")?;
    need(down, rank * 2 * hidden * 2, "message_gate down")?;
    need(forget, hidden * rank * 2, "message_gate forget")?;
    need(gain, hidden * rank * 2, "message_gate gain")?;
    need(out, rows * hidden * 4, "message_gate out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_message_gate(
            h.ptr(),
            msg.ptr(),
            down.ptr(),
            forget.ptr(),
            gain.ptr(),
            out.ptr(),
            i(rows)?,
            i(hidden)?,
            i(rank)?,
            eps,
            st.raw(),
        )
    })
}

/// Gates [`message_gate_n`] (and norms [`rmsnorm_f32in_n`]) run in one launch at most.
pub const GATES_PER_LAUNCH: usize = 3;

/// One gate of [`message_gate_n`]: the arguments of [`message_gate`].
pub struct GateIo<'a> {
    pub h: &'a DevBuf,
    pub msg: &'a DevBuf,
    pub down: &'a DevBuf,
    pub forget: &'a DevBuf,
    pub gain: &'a DevBuf,
    pub out: &'a mut DevBuf,
}

/// Up to [`GATES_PER_LAUNCH`] independent [`message_gate`] calls of one shape (the q/k/v sublayer inputs of a layer visit). Each
/// output has the bits of its own [`message_gate`] call; decode-sized calls (rows <= 8) run as one launch pair. No `out` may alias
/// any `h` or `msg`.
pub fn message_gate_n(
    gates: &mut [GateIo<'_>],
    rows: usize,
    hidden: usize,
    rank: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    apply_switches();
    if gates.is_empty() || gates.len() > GATES_PER_LAUNCH || rank == 0 || rank > MESSAGE_RANK_MAX || hidden == 0 {
        return Err(CudaError(1));
    }
    let mut ptrs = [core::ptr::null::<std::ffi::c_void>(); 6 * GATES_PER_LAUNCH];
    for (z, g) in gates.iter().enumerate() {
        need(g.h, rows * hidden * 4, "message_gate_n h")?;
        need(g.msg, rows * hidden * 4, "message_gate_n msg")?;
        need(g.down, rank * 2 * hidden * 2, "message_gate_n down")?;
        need(g.forget, hidden * rank * 2, "message_gate_n forget")?;
        need(g.gain, hidden * rank * 2, "message_gate_n gain")?;
        need(g.out, rows * hidden * 4, "message_gate_n out")?;
        ptrs[6 * z..6 * z + 6].copy_from_slice(&[
            g.h.ptr() as *const _,
            g.msg.ptr() as *const _,
            g.down.ptr() as *const _,
            g.forget.ptr() as *const _,
            g.gain.ptr() as *const _,
            g.out.ptr() as *const _,
        ]);
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_message_gate_n(ptrs.as_ptr(), i(gates.len())?, i(rows)?, i(hidden)?, i(rank)?, eps, st.raw())
    })
}

/// Up to [`GATES_PER_LAUNCH`] independent [`rmsnorm_f32in`] calls of one shape in one launch, each with its own bits:
/// `(x, gamma, y)` per call.
pub fn rmsnorm_f32in_n(
    calls: &mut [(&DevBuf, &DevBuf, &mut DevBuf)],
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if calls.is_empty() || calls.len() > GATES_PER_LAUNCH || dim == 0 {
        return Err(CudaError(1));
    }
    let mut ptrs = [core::ptr::null::<std::ffi::c_void>(); 3 * GATES_PER_LAUNCH];
    for (z, (x, gamma, y)) in calls.iter().enumerate() {
        need(x, rows * dim * 4, "rmsnorm_f32in_n x")?;
        need(gamma, dim * 2, "rmsnorm_f32in_n gamma")?;
        need(y, rows * dim * 2, "rmsnorm_f32in_n y")?;
        ptrs[3 * z..3 * z + 3].copy_from_slice(&[x.ptr() as *const _, gamma.ptr() as *const _, y.ptr() as *const _]);
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_rmsnorm_f32in_n(ptrs.as_ptr(), i(calls.len())?, i(rows)?, i(dim)?, eps, st.raw())
    })
}

/// Static causal short convolution (W = 4). x, out bf16 `[n_seq, t, channels]`; w bf16 `[channels, 4]` (the checkpoint's
/// `conv1d.weight[:, 0, :]`, tap 0 the oldest); state bf16 `[n_seq, 3, channels]`, read then overwritten with the last 3 inputs.
pub fn sconv_static(
    x: &DevBuf,
    w: &DevBuf,
    state: &mut DevBuf,
    out: &mut DevBuf,
    n_seq: usize,
    t: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, n_seq * t * channels * 2, "sconv_static x")?;
    need(w, channels * SCONV_W * 2, "sconv_static w")?;
    need(state, n_seq * (SCONV_W - 1) * channels * 2, "sconv_static state")?;
    need(out, n_seq * t * channels * 2, "sconv_static out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_static(x.ptr(), w.ptr(), state.ptr(), out.ptr(), i(n_seq)?, i(t)?, i(channels)?, st.raw())
    })
}

/// Dynamic short convolution (W = 4): taps are `static[lag, c] + dyn[t, head(c), lag]`. x, out bf16 `[n_seq, t, channels]`;
/// dyn bf16 `[n_seq, t, heads * 4]` (`weight_proj(input)`); static_w bf16 `[4, channels]` (lag-indexed); state as [`sconv_static`].
pub fn sconv_dynamic(
    x: &DevBuf,
    dyn_w: &DevBuf,
    static_w: &DevBuf,
    state: &mut DevBuf,
    out: &mut DevBuf,
    n_seq: usize,
    t: usize,
    channels: usize,
    heads: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || channels % heads != 0 {
        return Err(CudaError(1));
    }
    need(x, n_seq * t * channels * 2, "sconv_dynamic x")?;
    need(dyn_w, n_seq * t * heads * SCONV_W * 2, "sconv_dynamic dyn")?;
    need(static_w, SCONV_W * channels * 2, "sconv_dynamic static")?;
    need(state, n_seq * (SCONV_W - 1) * channels * 2, "sconv_dynamic state")?;
    need(out, n_seq * t * channels * 2, "sconv_dynamic out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_dynamic(
            x.ptr(),
            dyn_w.ptr(),
            static_w.ptr(),
            state.ptr(),
            out.ptr(),
            i(n_seq)?,
            i(t)?,
            i(channels)?,
            i(heads)?,
            st.raw(),
        )
    })
}

/// Rows of one call a slot-indexed short convolution takes at most per sequence (the serial kernels' limit).
pub const SCONV_SLOTS_MAX_T: usize = 8;

/// [`sconv_static`] for a batched decode pass: sequence `seq` (its `t` rows of `x` / `out`) reads and rewrites state row
/// `seq_slot[seq]` (i32 `[n_seq]`) of `state` (bf16 `[state_slots, 3, channels]`, the whole buffer of every slot). Same kernel and sum
/// as an `n_seq = 1` call on that slot's state row, so a slot's bits do not depend on the other sequences of the call. `t` at most
/// [`SCONV_SLOTS_MAX_T`]; a slot id outside `[0, state_slots)` leaves its sequence unwritten.
#[allow(clippy::too_many_arguments)]
pub fn sconv_static_slots(
    x: &DevBuf,
    w: &DevBuf,
    state: &mut DevBuf,
    seq_slot: &DevBuf,
    state_slots: usize,
    out: &mut DevBuf,
    n_seq: usize,
    t: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if t > SCONV_SLOTS_MAX_T {
        return Err(CudaError(1));
    }
    need(x, n_seq * t * channels * 2, "sconv_static_slots x")?;
    need(w, channels * SCONV_W * 2, "sconv_static_slots w")?;
    need(state, state_slots * (SCONV_W - 1) * channels * 2, "sconv_static_slots state")?;
    need(seq_slot, n_seq * 4, "sconv_static_slots seq_slot")?;
    need(out, n_seq * t * channels * 2, "sconv_static_slots out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_static_slots(
            x.ptr(),
            w.ptr(),
            state.ptr(),
            seq_slot.ptr(),
            i(state_slots)?,
            out.ptr(),
            i(n_seq)?,
            i(t)?,
            i(channels)?,
            st.raw(),
        )
    })
}

/// [`sconv_dynamic`] for a batched decode pass, state rows by `seq_slot` as [`sconv_static_slots`].
#[allow(clippy::too_many_arguments)]
pub fn sconv_dynamic_slots(
    x: &DevBuf,
    dyn_w: &DevBuf,
    static_w: &DevBuf,
    state: &mut DevBuf,
    seq_slot: &DevBuf,
    state_slots: usize,
    out: &mut DevBuf,
    n_seq: usize,
    t: usize,
    channels: usize,
    heads: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || channels % heads != 0 || t > SCONV_SLOTS_MAX_T {
        return Err(CudaError(1));
    }
    need(x, n_seq * t * channels * 2, "sconv_dynamic_slots x")?;
    need(dyn_w, n_seq * t * heads * SCONV_W * 2, "sconv_dynamic_slots dyn")?;
    need(static_w, SCONV_W * channels * 2, "sconv_dynamic_slots static")?;
    need(state, state_slots * (SCONV_W - 1) * channels * 2, "sconv_dynamic_slots state")?;
    need(seq_slot, n_seq * 4, "sconv_dynamic_slots seq_slot")?;
    need(out, n_seq * t * channels * 2, "sconv_dynamic_slots out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_dynamic_slots(
            x.ptr(),
            dyn_w.ptr(),
            static_w.ptr(),
            state.ptr(),
            seq_slot.ptr(),
            i(state_slots)?,
            out.ptr(),
            i(n_seq)?,
            i(t)?,
            i(channels)?,
            i(heads)?,
            st.raw(),
        )
    })
}

/// Row `r` of `src` (`row_bytes` each, a multiple of 16) to `dst` at `slot_ids[r] * row_bytes` (i32 `[rows]`; a slot outside
/// `[0, n_slots)` is skipped). Device-only, so it captures into a graph whatever the slot set.
pub fn scatter_rows_slot(
    src: &DevBuf,
    dst: &mut DevBuf,
    slot_ids: &DevBuf,
    rows: usize,
    row_bytes: usize,
    n_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if row_bytes == 0 || row_bytes % 16 != 0 {
        return Err(CudaError(1));
    }
    need(src, rows * row_bytes, "scatter_rows_slot src")?;
    need(dst, n_slots * row_bytes, "scatter_rows_slot dst")?;
    need(slot_ids, rows * 4, "scatter_rows_slot slot_ids")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_scatter_rows_slot(src.ptr(), dst.ptr(), slot_ids.ptr(), i(rows)?, l(row_bytes)?, i(n_slots)?, st.raw())
    })
}

/// Save the rollback window of one sconv buffer before a speculative round of `rows` tokens (1..=[`SCONV_SAVE_MAX_ROWS`]): the
/// window at `hist` (bf16 `[3 + rows, channels]`, starting `hist_byte_off` bytes in) is the buffer's state rows (bf16 `[3, channels]`
/// at `state_byte_off`) followed by `x[0 .. rows * channels]` (bf16). Afterwards [`sconv_rewind_batch`] restores the state after any
/// `keep <= rows` tokens from window rows `keep .. keep + 3`, with no replay. One launch, no allocation (CUDA-graph safe).
#[allow(clippy::too_many_arguments)]
pub fn sconv_save_window(
    state: &DevBuf,
    state_byte_off: usize,
    x: &DevBuf,
    hist: &mut DevBuf,
    hist_byte_off: usize,
    rows: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > SCONV_SAVE_MAX_ROWS || channels == 0 {
        return Err(CudaError(1));
    }
    let (rows_i, channels_i) = (i(rows)?, i(channels)?);
    need(state, state_byte_off + 3 * channels * 2, "sconv_save_window state")?;
    need(x, rows * channels * 2, "sconv_save_window x")?;
    need(hist, hist_byte_off + (3 + rows) * channels * 2, "sconv_save_window hist")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_save_window(
            state.ptr(),
            state_byte_off,
            x.ptr(),
            hist.ptr(),
            hist_byte_off,
            rows_i,
            channels_i,
            st.raw(),
        )
    })
}

/// Restore every sconv slot state of a speculative round in one launch. Entry `idx` (of `count`) is a buffer's window and state:
/// `hist_ptrs[idx]` is the device byte address of the window [`sconv_save_window`] wrote, `state_ptrs[idx]` the device byte address
/// of its `[3, channels]` bf16 state, and `channels_arr[idx]` its width (each `<= max_channels`). `hist_ptrs`, `state_ptrs` are device
/// `u64` `[count]`; `channels_arr` device `i32` `[count]`. After the call each state is window rows `keep .. keep + 3`, the state
/// after `keep` tokens of that round. `keep <= SCONV_SAVE_MAX_ROWS`, and `keep` must not exceed the rows that were saved (the
/// window beyond them is stale). `count == 0` is a no-op. Graph safe: no allocation, no sync.
pub fn sconv_rewind_batch(
    hist_ptrs: &DevBuf,
    state_ptrs: &DevBuf,
    channels_arr: &DevBuf,
    count: usize,
    keep: usize,
    max_channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if count == 0 {
        return Ok(());
    }
    if keep > SCONV_SAVE_MAX_ROWS || max_channels == 0 || count > 65535 {
        return Err(CudaError(1));
    }
    need(hist_ptrs, count * 8, "sconv_rewind_batch hist_ptrs")?;
    need(state_ptrs, count * 8, "sconv_rewind_batch state_ptrs")?;
    need(channels_arr, count * 4, "sconv_rewind_batch channels_arr")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_sconv_rewind_batch(
            hist_ptrs.ptr(),
            state_ptrs.ptr(),
            channels_arr.ptr(),
            i(count)?,
            i(keep)?,
            i(max_channels)?,
            st.raw(),
        )
    })
}

/// Head-wise L2 clip (`Inkling2LoopL2Clip` / `ScaledL2Clip` / `LogScaledL2Clip`). x bf16 `[rows, heads, dim]` -> out bf16; `scale`
/// bf16 `[heads, dim]` when the head has a learnable scale (`None` otherwise); `positions` i32 `[rows]` when log scaling applies
/// (`None` otherwise). `dim <= 128`.
pub fn qk_l2_clip(
    x: &DevBuf,
    scale: Option<&DevBuf>,
    positions: Option<&DevBuf>,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    dim: usize,
    threshold: f32,
    log: Option<(f32, f32)>,
    st: &Stream,
) -> Result<(), CudaError> {
    if dim == 0 || dim > HEAD_DIM || heads == 0 {
        return Err(CudaError(1));
    }
    need(x, rows * heads * dim * 2, "qk_l2_clip x")?;
    need(out, rows * heads * dim * 2, "qk_l2_clip out")?;
    if let Some(s) = scale {
        need(s, heads * dim * 2, "qk_l2_clip scale")?;
    }
    if let Some(p) = positions {
        need(p, rows * 4, "qk_l2_clip positions")?;
    }
    let (alpha, floor) = log.unwrap_or((0.0, 1.0));
    CudaError::check(unsafe {
        ffi::gb_inkling2_qk_l2_clip(
            x.ptr(),
            opt_ptr(scale),
            opt_ptr(positions),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(dim)?,
            threshold,
            alpha,
            floor,
            st.raw(),
        )
    })
}

/// The KV write. k, v bf16 `[rows, kv_heads, 128]`; slots, pos i32 `[rows]`; block_table i32 `[n_slots, max_pages]`; the caches are
/// the page pool (`kv_fmt`: bf16 records or 68-byte q4 records, see [`KvFmt`]). A row with `pos < 0` or an unallocated page writes
/// nothing.
pub fn kv_write(
    k: &DevBuf,
    v: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &mut DevBuf,
    v_cache: &mut DevBuf,
    rows: usize,
    kv_heads: usize,
    max_pages: usize,
    kv_fmt: KvFmt,
    st: &Stream,
) -> Result<(), CudaError> {
    need(k, rows * kv_heads * HEAD_DIM * 2, "kv_write k")?;
    need(v, rows * kv_heads * HEAD_DIM * 2, "kv_write v")?;
    need(slots, rows * 4, "kv_write slots")?;
    need(pos, rows * 4, "kv_write pos")?;
    need(block_table, max_pages * 4, "kv_write block_table")?;
    need(k_cache, kv_fmt.page_bytes(kv_heads), "kv_write k_cache")?;
    need(v_cache, kv_fmt.page_bytes(kv_heads), "kv_write v_cache")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_kv_write(
            k.ptr(),
            v.ptr(),
            slots.ptr(),
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            i(rows)?,
            i(kv_heads)?,
            i(max_pages)?,
            i(table_slots(block_table, max_pages)?)?,
            kv_fmt.code(),
            st.raw(),
        )
    })
}

/// KV record format of the page pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFmt {
    /// bf16, 128 values per (token, kv head).
    Bf16,
    /// q4: 68 bytes per (token, kv head), see the layout note in `csrc/inkling2_loop.cu`.
    Q4,
}

impl KvFmt {
    /// The `kv_fmt` argument of the kernels.
    pub fn code(self) -> i32 {
        match self {
            KvFmt::Bf16 => 0,
            KvFmt::Q4 => 1,
        }
    }
    /// Bytes of one page (`PAGE_TOKENS` tokens, `kv_heads` records each).
    pub fn page_bytes(self, kv_heads: usize) -> usize {
        let rec = match self {
            KvFmt::Bf16 => HEAD_DIM * 2,
            KvFmt::Q4 => Q4_RECORD_BYTES,
        };
        PAGE_TOKENS * kv_heads * rec
    }
    /// Bytes of one (token, kv head) record.
    pub fn record_bytes(self) -> usize {
        match self {
            KvFmt::Bf16 => HEAD_DIM * 2,
            KvFmt::Q4 => Q4_RECORD_BYTES,
        }
    }
}

/// Static shape of the attention kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnShape {
    /// Rows (decode: one per query; prefill: the chunk's tokens).
    pub rows: usize,
    /// Query heads (24).
    pub heads: usize,
    /// KV heads (8). `heads % kv_heads == 0`.
    pub kv_heads: usize,
    /// Sliding window in tokens (1024), or 0 for full causal attention.
    pub window: usize,
    /// KV record format.
    pub kv_fmt: KvFmt,
    /// Pages per slot in the block table.
    pub max_pages: usize,
    /// Relative-bias extent (`rel_extent`, 1024): distances `>= extent` get no bias.
    pub extent: usize,
    /// `head_dim^-0.5` (0.0883883...).
    pub scale: f32,
}

impl AttnShape {
    /// The shape rules the kernels assume (checked on the host before any launch).
    pub fn check(&self) -> Result<(), CudaError> {
        if self.heads == 0 || self.kv_heads == 0 || self.heads % self.kv_heads != 0 {
            return Err(CudaError(1));
        }
        if self.max_pages == 0 || self.extent == 0 || !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(CudaError(1));
        }
        Ok(())
    }
}

/// The device buffers the attention kernels read.
pub struct AttnIo<'a> {
    /// q bf16 `[rows, heads, 128]` (clipped and log-scaled).
    pub q: &'a DevBuf,
    /// Relative-bias states bf16 `[rows, heads, 16]` (clipped, log-scaled).
    pub rel: &'a DevBuf,
    /// Attention sink logits bf16 `[rows, heads]` (`attn_sink_proj`, before the softmax).
    pub sink: &'a DevBuf,
    /// Gate pre-activations bf16 `[rows, heads * 128]` (`gate_attn`).
    pub gate: &'a DevBuf,
    /// Absolute positions i32 `[rows]`.
    pub pos: &'a DevBuf,
    /// Block table i32 `[n_slots, max_pages]`.
    pub block_table: &'a DevBuf,
    /// The K page pool (see [`KvFmt`]).
    pub k_cache: &'a DevBuf,
    /// The V page pool.
    pub v_cache: &'a DevBuf,
    /// The relative-bias bank bf16 `[16, extent]` (`rel_logits_proj.proj`).
    pub rel_proj: &'a DevBuf,
}

fn attn_bytes_check(io: &AttnIo, s: &AttnShape) -> Result<(), CudaError> {
    s.check()?;
    need(io.q, s.rows * s.heads * HEAD_DIM * 2, "attn q")?;
    need(io.rel, s.rows * s.heads * D_REL * 2, "attn rel")?;
    need(io.sink, s.rows * s.heads * 2, "attn sink")?;
    need(io.gate, s.rows * s.heads * HEAD_DIM * 2, "attn gate")?;
    need(io.pos, s.rows * 4, "attn pos")?;
    need(io.block_table, s.max_pages * 4, "attn block_table")?;
    need(io.k_cache, s.kv_fmt.page_bytes(s.kv_heads), "attn k_cache")?;
    need(io.v_cache, s.kv_fmt.page_bytes(s.kv_heads), "attn v_cache")?;
    need(io.rel_proj, D_REL * s.extent * 2, "attn rel_proj")?;
    Ok(())
}

/// Rows whose visible key count is above this take the split pair in [`attn_decode`] / [`attn_prefill`]; at most this many keys is the
/// single-pass kernel. The rule is the row's own, so a row's bits do not depend on the other rows of its call.
pub const SPLIT_MIN_LEN: usize = 64;

/// Slices per (row, head) on the split path: `ceil(len / SPLIT_MIN_LEN)`, capped here (the partials take this many slots per head).
pub const SPLIT_MAX: usize = 32;

/// The split of a split-path row of `len` visible keys: `(slices, keys per slice)`, by the kernels' rule (`split_count`,
/// `split_chunk`). Slice `s` covers the keys `[lo + s * chunk, min(lo + (s + 1) * chunk, p + 1))`, so the last slice takes the rest.
pub fn split_plan(len: usize) -> (usize, usize) {
    if len == 0 {
        return (0, 0);
    }
    let n = len.div_ceil(SPLIT_MIN_LEN).min(SPLIT_MAX);
    (n, len.div_ceil(n))
}

/// Bytes of the split pair's scratch for a call of `rows` rows of `heads` heads: per (row, head, slice) one running max, one sum and
/// a 128-wide f32 accumulator, as three planes (`m`, then `l`, then `acc`). Sized for the largest call the device pass makes.
pub fn attn_split_bytes(rows: usize, heads: usize) -> usize {
    rows * heads * SPLIT_MAX * (2 + HEAD_DIM) * 4
}

/// Decode / verify attention: row r reads slot `slots[r]` at position `pos[r]` (`slots` i32 `[rows]`). Output bf16
/// `[rows, heads * 128]` = `bf16(attn) * sigmoid(gate)`. The keys of a row must already be in the cache (see [`kv_write`]).
/// A row with more than [`SPLIT_MIN_LEN`] visible keys runs the split pair, whose partials go to `split` ([`attn_split_bytes`]).
pub fn attn_decode(
    io: &AttnIo,
    slots: &DevBuf,
    s: &AttnShape,
    split: &mut DevBuf,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if s.kv_fmt == KvFmt::Bf16 {
        // a bf16 cache: the shared-KV pair (each K/V tile read once for every (row, query head) of its kv head)
        return attn_decode_ds(io, slots, s, ds_split_keys(s.window), 0, split, out, st);
    }
    attn_bytes_check(io, s)?;
    need(slots, s.rows * 4, "attn_decode slots")?;
    need(out, s.rows * s.heads * HEAD_DIM * 2, "attn_decode out")?;
    if s.rows == 0 {
        return Ok(());
    }
    need(split, attn_split_bytes(s.rows, s.heads), "attn_decode split")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_attn_decode(
            io.q.ptr(),
            io.rel.ptr(),
            io.sink.ptr(),
            io.gate.ptr(),
            io.pos.ptr(),
            slots.ptr(),
            io.block_table.ptr(),
            io.k_cache.ptr(),
            io.v_cache.ptr(),
            io.rel_proj.ptr(),
            split.ptr(),
            out.ptr(),
            i(s.rows)?,
            i(s.heads)?,
            i(s.kv_heads)?,
            i(s.window)?,
            s.kv_fmt.code(),
            i(s.max_pages)?,
            i(table_slots(io.block_table, s.max_pages)?)?,
            i(s.extent)?,
            s.scale,
            st.raw(),
        )
    })
}

/// Keys per split of the shared-KV decode attention on full-attention layers (fixed and absolute: split s is keys [s S, (s + 1) S)).
/// Part of the arithmetic: a row's bits depend on it. 512: GB10 bench (perf_decode_attention_shared_kv) best at 32K and 262K.
pub const DS_SPLIT_FULL: usize = 512;
/// Keys per split on sliding-window layers (a 1,024-key window spans 8-9 splits): the bench's best for one-row decode.
pub const DS_SPLIT_SWA: usize = 128;

/// The split size of a decode call by its window (0 = full attention).
pub fn ds_split_keys(window: usize) -> usize {
    if window > 0 {
        DS_SPLIT_SWA
    } else {
        DS_SPLIT_FULL
    }
}

/// Bytes of the partials scratch [`attn_decode`] needs for `rows` rows of `heads` heads over a cache of `max_pages` pages, either
/// path (the shared-KV pair on bf16, the split pair on q4). It grows with the context: size it from the pool, never from a call.
pub fn attn_decode_scratch_bytes(rows: usize, heads: usize, max_pages: usize) -> usize {
    attn_split_bytes(rows, heads).max(attn_ds_bytes(rows, heads, max_pages, DS_SPLIT_FULL.min(DS_SPLIT_SWA)))
}

/// Splits per (row, head) the shared-KV decode attention's partials hold for a cache of `max_pages` pages and `split_keys`-key splits.
pub fn attn_ds_cap(max_pages: usize, split_keys: usize) -> usize {
    max_pages * PAGE_TOKENS / split_keys + 1
}

/// Bytes of the shared-KV decode attention's partials for `rows` rows of `heads` heads ([`attn_ds_cap`] splits each).
pub fn attn_ds_bytes(rows: usize, heads: usize, max_pages: usize, split_keys: usize) -> usize {
    rows * heads * attn_ds_cap(max_pages, split_keys) * (2 + HEAD_DIM) * 4
}

/// Shared-KV decode / verify attention on a bf16 cache: as [`attn_decode`], but a CTA reads each K/V tile of a (fixed absolute
/// split of `split_keys` keys, kv head) item once for every (row, query head) of the call (see `attn_ds_k` in the .cu). `ctas`
/// CTAs per 8-row group (0: three per SM). Partials go to `split` ([`attn_ds_bytes`]); a call whose scratch is short fails.
pub fn attn_decode_ds(
    io: &AttnIo,
    slots: &DevBuf,
    s: &AttnShape,
    split_keys: usize,
    ctas: usize,
    split: &mut DevBuf,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    attn_bytes_check(io, s)?;
    if s.kv_fmt != KvFmt::Bf16 || split_keys == 0 || split_keys % 32 != 0 {
        return Err(CudaError(1));
    }
    need(slots, s.rows * 4, "attn_decode_ds slots")?;
    need(out, s.rows * s.heads * HEAD_DIM * 2, "attn_decode_ds out")?;
    if s.rows == 0 {
        return Ok(());
    }
    need(split, attn_ds_bytes(s.rows, s.heads, s.max_pages, split_keys), "attn_decode_ds split")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_attn_decode_ds(
            io.q.ptr(),
            io.rel.ptr(),
            io.sink.ptr(),
            io.gate.ptr(),
            io.pos.ptr(),
            slots.ptr(),
            io.block_table.ptr(),
            io.k_cache.ptr(),
            io.v_cache.ptr(),
            io.rel_proj.ptr(),
            split.ptr(),
            out.ptr(),
            i(s.rows)?,
            i(s.heads)?,
            i(s.kv_heads)?,
            i(s.window)?,
            i(s.max_pages)?,
            i(table_slots(io.block_table, s.max_pages)?)?,
            i(s.extent)?,
            s.scale,
            i(split_keys)?,
            i(attn_ds_cap(s.max_pages, split_keys))?,
            i(ctas)?,
            st.raw(),
        )
    })
}

/// Prefill attention for a chunk of one sequence: row r is token `pos[r]` of slot `slot`. The chunk's keys must already be in the
/// cache. Same per-row arithmetic as [`attn_decode`] (the same shape rule per row), so the result does not depend on how the prompt
/// is chunked. `split` as in [`attn_decode`].
pub fn attn_prefill(
    io: &AttnIo,
    slot: usize,
    s: &AttnShape,
    split: &mut DevBuf,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    attn_bytes_check(io, s)?;
    need(out, s.rows * s.heads * HEAD_DIM * 2, "attn_prefill out")?;
    if s.rows == 0 {
        return Ok(());
    }
    need(split, attn_split_bytes(s.rows, s.heads), "attn_prefill split")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_attn_prefill(
            io.q.ptr(),
            io.rel.ptr(),
            io.sink.ptr(),
            io.gate.ptr(),
            io.pos.ptr(),
            i(slot)?,
            io.block_table.ptr(),
            io.k_cache.ptr(),
            io.v_cache.ptr(),
            io.rel_proj.ptr(),
            split.ptr(),
            out.ptr(),
            i(s.rows)?,
            i(s.heads)?,
            i(s.kv_heads)?,
            i(s.window)?,
            s.kv_fmt.code(),
            i(s.max_pages)?,
            i(table_slots(io.block_table, s.max_pages)?)?,
            i(s.extent)?,
            s.scale,
            st.raw(),
        )
    })
}

/// Bytes of scratch [`attn_prompt`] needs in `split`: the larger of the scan's partials (a q4 cache) and the transposed rel bank of the
/// flash kernel (`extent * 16` bf16).
pub fn attn_prompt_scratch_bytes(rows: usize, heads: usize, extent: usize) -> usize {
    attn_split_bytes(rows, heads).max(extent * D_REL * 2)
}

/// Attention of PROMPT rows: a chunk of consecutive tokens of one sequence, row r at position `pos[r] = pos[0] + r` of slot `slot`, the
/// chunk's keys already in the cache. A bf16 cache runs the tensor-core flash kernel (`csrc/inkling2_loop.cu` `attn_flash_k`); a q4
/// cache runs the scan ([`attn_prefill`]) for prompt rows too. Either way a row's bits depend only on its position, its inputs and its
/// slot's keys, never on how the prompt was cut (chunked == whole, cached == cold). They are NOT the decode entry's bits for a bf16
/// cache: [`attn_decode`] (decode steps and verify windows) sums in another order, so the two agree to the formula's tolerance.
pub fn attn_prompt(
    io: &AttnIo,
    slot: usize,
    s: &AttnShape,
    split: &mut DevBuf,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if s.kv_fmt != KvFmt::Bf16 {
        return attn_prefill(io, slot, s, split, out, st);
    }
    attn_bytes_check(io, s)?;
    need(out, s.rows * s.heads * HEAD_DIM * 2, "attn_prompt out")?;
    if s.rows == 0 {
        return Ok(());
    }
    need(split, s.extent * D_REL * 2, "attn_prompt scratch")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_attn_flash_prefill(
            io.q.ptr(),
            io.rel.ptr(),
            io.sink.ptr(),
            io.gate.ptr(),
            io.pos.ptr(),
            i(slot)?,
            io.block_table.ptr(),
            io.k_cache.ptr(),
            io.v_cache.ptr(),
            io.rel_proj.ptr(),
            split.ptr(),
            out.ptr(),
            i(s.rows)?,
            i(s.heads)?,
            i(s.kv_heads)?,
            i(s.window)?,
            i(s.max_pages)?,
            i(table_slots(io.block_table, s.max_pages)?)?,
            i(s.extent)?,
            s.scale,
            st.raw(),
        )
    })
}

/// `out = bf16((4 tanh(g / 4)) * sigmoid(g) * (25 tanh(u / 25)))` over `n` elements (bf16 `g`, `u`, out). The sigmoid sees the raw gate.
pub fn softcapped_swiglu(g: &DevBuf, u: &DevBuf, out: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(g, n * 2, "swiglu g")?;
    need(u, n * 2, "swiglu u")?;
    need(out, n * 2, "swiglu out")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_softcapped_swiglu(g.ptr(), u.ptr(), out.ptr(), l(n)?, st.raw()) })
}

/// The FP32 top-8 router. x bf16 `[rows, hidden]`; gate_w bf16 `[experts, hidden]` (`mlp.gate.weight`); bias f32 `[experts]`
/// (`e_score_correction_bias`). Outputs: idx i32 `[rows, 8]` and w f32 `[rows, 8]` (`route_scale` applied, selection order), and
/// optionally the fp32 logits f32 `[rows, experts]`. `experts` is a multiple of 32, at most [`ROUTE_MAX_EXPERTS`].
pub fn route_topk8(
    x: &DevBuf,
    gate_w: &DevBuf,
    bias: &DevBuf,
    idx_out: &mut DevBuf,
    w_out: &mut DevBuf,
    logits_out: Option<&mut DevBuf>,
    rows: usize,
    hidden: usize,
    experts: usize,
    route_scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if !(TOPK..=ROUTE_MAX_EXPERTS).contains(&experts) || experts % 32 != 0 || hidden == 0 {
        return Err(CudaError(1));
    }
    need(x, rows * hidden * 2, "route x")?;
    need(gate_w, experts * hidden * 2, "route gate_w")?;
    need(bias, experts * 4, "route bias")?;
    need(idx_out, rows * TOPK * 4, "route idx")?;
    need(w_out, rows * TOPK * 4, "route w")?;
    let logits_ptr = match logits_out {
        Some(ref b) => {
            need(b, rows * experts * 4, "route logits")?;
            b.ptr()
        }
        None => core::ptr::null_mut(),
    };
    CudaError::check(unsafe {
        ffi::gb_inkling2_route_topk8(
            x.ptr(),
            gate_w.ptr(),
            bias.ptr(),
            idx_out.ptr(),
            w_out.ptr(),
            logits_ptr,
            i(rows)?,
            i(hidden)?,
            i(experts)?,
            route_scale,
            st.raw(),
        )
    })
}

/// Logit softcap over `f32 [rows, stride]` in place: columns `[0, valid)` -> `cap * tanh(x / cap)`, the padded tail
/// `[valid, stride)` -> `-inf`. Real callers pass `valid = UNPADDED_VOCAB`, `cap = FINAL_LOGIT_SOFTCAP`.
pub fn logit_softcap(
    logits: &mut DevBuf,
    rows: usize,
    stride: usize,
    valid: usize,
    cap: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if stride == 0 || valid > stride || cap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(CudaError(1));
    }
    need(logits, rows * stride * 4, "logit_softcap logits")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_logit_softcap(logits.ptr(), l(rows)?, i(stride)?, i(valid)?, cap, st.raw()) })
}

/// One MTP RNN step for `rows` draft rows (`Inkling2MTPHead._rnn_step`). state bf16 `[rows, R]`; prev i32 `[rows]`; w1 bf16
/// `[vocab, R]` (`markov_w1`); hidden, f_rnn bf16 `[rows, H]`; proj_w bf16 `[3R, 2R + 2H]`; proj_b bf16 `[3R]` (or `None`);
/// state_out, latent bf16 `[rows, R]`. `R <= 256`, `H <= 4096`.
pub fn mtp_rnn_step(
    state: &DevBuf,
    prev: &DevBuf,
    w1: &DevBuf,
    hidden: &DevBuf,
    f_rnn: &DevBuf,
    proj_w: &DevBuf,
    proj_b: Option<&DevBuf>,
    state_out: &mut DevBuf,
    latent: &mut DevBuf,
    rows: usize,
    vocab: usize,
    rank: usize,
    hidden_size: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rank == 0 || rank > 256 || hidden_size == 0 || hidden_size > 4096 || vocab == 0 {
        return Err(CudaError(1));
    }
    need(state, rows * rank * 2, "mtp state")?;
    need(prev, rows * 4, "mtp prev")?;
    need(w1, vocab * rank * 2, "mtp w1")?;
    need(hidden, rows * hidden_size * 2, "mtp hidden")?;
    need(f_rnn, rows * hidden_size * 2, "mtp f_rnn")?;
    need(proj_w, 3 * rank * (2 * rank + 2 * hidden_size) * 2, "mtp proj_w")?;
    if let Some(b) = proj_b {
        need(b, 3 * rank * 2, "mtp proj_b")?;
    }
    need(state_out, rows * rank * 2, "mtp state_out")?;
    need(latent, rows * rank * 2, "mtp latent")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_mtp_rnn_step(
            state.ptr(),
            prev.ptr(),
            w1.ptr(),
            hidden.ptr(),
            f_rnn.ptr(),
            proj_w.ptr(),
            opt_ptr(proj_b),
            state_out.ptr(),
            latent.ptr(),
            i(rows)?,
            i(vocab)?,
            i(rank)?,
            i(hidden_size)?,
            st.raw(),
        )
    })
}

/// The DSpark tap mix and RMSNorm (`_mix_rmsnorm`): `y = bf16(rmsnorm(sum_t x[:, t] * alpha[t]) * weight)` per row. x bf16
/// `[rows, taps, hidden]`; alpha bf16 `[taps]` (a row of `softmax(fuse_weight)`, rounded to bf16 as the reference does); weight bf16
/// `[hidden]` (raw gamma); y bf16 `[rows, hidden]`. `taps <= 16`, `hidden <= 8192`.
pub fn mix_rmsnorm(
    x: &DevBuf,
    alpha: &DevBuf,
    weight: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    taps: usize,
    hidden: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if taps == 0 || taps > 16 || hidden == 0 || hidden > 8192 {
        return Err(CudaError(1));
    }
    need(x, rows * taps * hidden * 2, "mix x")?;
    need(alpha, taps * 2, "mix alpha")?;
    need(weight, hidden * 2, "mix weight")?;
    need(y, rows * hidden * 2, "mix y")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_mix_rmsnorm(x.ptr(), alpha.ptr(), weight.ptr(), y.ptr(), i(rows)?, i(taps)?, i(hidden)?, eps, st.raw())
    })
}

/// Plain BF16 linear `y = bf16(x @ w^T + bias)`. x bf16 `[rows, k]`, w bf16 `[n, k]`, bias optional bf16 `[n]`, y bf16 `[rows, n]`.
pub fn bf16_linear(
    x: &DevBuf,
    w: &DevBuf,
    bias: Option<&DevBuf>,
    y: &mut DevBuf,
    rows: usize,
    k: usize,
    n: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if k == 0 || n == 0 {
        return Err(CudaError(1));
    }
    need(x, rows * k * 2, "bf16_linear x")?;
    need(w, n * k * 2, "bf16_linear w")?;
    if let Some(b) = bias {
        need(b, n * 2, "bf16_linear bias")?;
    }
    need(y, rows * n * 2, "bf16_linear y")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_bf16_linear(x.ptr(), w.ptr(), opt_ptr(bias), y.ptr(), i(rows)?, i(k)?, i(n)?, st.raw())
    })
}

/// Elementwise cast `f32 [n]` -> `bf16 [n]`.
pub fn cast_f32_to_bf16(x: &DevBuf, y: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(x, n * 4, "cast_f32_to_bf16 x")?;
    need(y, n * 2, "cast_f32_to_bf16 y")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_cast_f32_to_bf16(x.ptr(), y.ptr(), l(n)?, st.raw()) })
}

/// Elementwise cast `bf16 [n]` -> `f32 [n]`.
pub fn cast_bf16_to_f32(x: &DevBuf, y: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(x, n * 2, "cast_bf16_to_f32 x")?;
    need(y, n * 4, "cast_bf16_to_f32 y")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_cast_bf16_to_f32(x.ptr(), y.ptr(), l(n)?, st.raw()) })
}

/// In-place `acc[i] += bf16_to_f32(delta[i])` over `n` elements (`acc` f32, `delta` bf16).
pub fn add_bf16_to_f32(acc: &mut DevBuf, delta: &DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(acc, n * 4, "add_bf16_to_f32 acc")?;
    need(delta, n * 2, "add_bf16_to_f32 delta")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_add_bf16_to_f32(acc.ptr(), delta.ptr(), l(n)?, st.raw()) })
}

/// In-place `acc[i] += weight * bf16_to_f32(delta[i])` over `n` elements (`acc` f32, `delta` bf16).
pub fn add_weighted_bf16_to_f32(acc: &mut DevBuf, delta: &DevBuf, weight: f32, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(acc, n * 4, "add_weighted_bf16_to_f32 acc")?;
    need(delta, n * 2, "add_weighted_bf16_to_f32 delta")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_add_weighted_bf16_to_f32(acc.ptr(), delta.ptr(), weight, l(n)?, st.raw()) })
}

/// Row gather for the expert groups: `dst[i, :] = src[idx[i], :]` for `i < n` (bf16 rows of `h`). `src` holds `rows_src` bf16 rows, `idx`
/// is i32 `[>= n]` with every entry in `[0, rows_src)`, `dst` is bf16 `[n, h]`. A pure copy.
pub fn gather_rows_bf16(
    src: &DevBuf,
    rows_src: usize,
    idx: &DevBuf,
    dst: &mut DevBuf,
    n: usize,
    h: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if h == 0 {
        return Err(CudaError(1));
    }
    need(src, rows_src * h * 2, "gather_rows src")?;
    need(idx, n * 4, "gather_rows idx")?;
    need(dst, n * h * 2, "gather_rows dst")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_gather_rows_bf16(src.ptr(), idx.ptr(), dst.ptr(), l(n)?, i(h)?, st.raw()) })
}

/// The routed-expert combine of one layer: `acc` f32 `[rows, h]` (zeroed on the stream first) gets, per row, the weighted expert outputs
/// of its slots in slot order: `acc = acc + wts[r, k] * down[slot_pos[r, k], :]` for each slot with `slot_pos >= 0`. `down` is bf16
/// `[n_down, h]` in sorted (expert-grouped) order, `slot_pos` i32 `[rows, TOPK]`, `wts` f32 `[rows, TOPK]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_combine(
    acc: &mut DevBuf,
    down: &DevBuf,
    n_down: usize,
    slot_pos: &DevBuf,
    wts: &DevBuf,
    rows: usize,
    h: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(acc, rows * h * 4, "moe_combine acc")?;
    need(down, n_down * h * 2, "moe_combine down")?;
    need(slot_pos, rows * TOPK * 4, "moe_combine slot_pos")?;
    need(wts, rows * TOPK * 4, "moe_combine wts")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_moe_combine(acc.ptr(), down.ptr(), slot_pos.ptr(), wts.ptr(), i(rows)?, i(h)?, st.raw())
    })
}

/// `x[i] = bf16_round(x[i])` in place over `n` f32 elements: the value a cast to bf16 and back leaves, with no bf16 buffer.
pub fn round_bf16_inplace(x: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(x, n * 4, "round_bf16_inplace x")?;
    if n == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_inkling2_round_bf16_inplace(x.ptr(), l(n)?, st.raw()) })
}

/// Per-row top-`k` (`1 <= k <= 64`) over `logits` f32 `[rows, stride]`, valid columns `[0, valid)`.
pub fn topk_f32(
    logits: &DevBuf,
    out_ids: &mut DevBuf,
    out_vals: &mut DevBuf,
    rows: usize,
    stride: usize,
    valid: usize,
    k: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if stride == 0 || valid == 0 || valid > stride || k == 0 || k > 64 || k > valid {
        return Err(CudaError(1));
    }
    need(logits, rows * stride * 4, "topk_f32 logits")?;
    need(out_ids, rows * k * 4, "topk_f32 out_ids")?;
    need(out_vals, rows * k * 4, "topk_f32 out_vals")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_topk_f32(logits.ptr(), out_ids.ptr(), out_vals.ptr(), i(rows)?, i(stride)?, i(valid)?, i(k)?, st.raw())
    })
}

/// The `prompt_logprobs` normalisers of f32 `logits` `[rows, stride]` over columns `[0, valid)`: `norm` f32 `[rows, 2]` = (the
/// row's log-sum-exp, max-shifted in fp32 in a fixed order; the logit of column `chosen[r]`, i32 `[rows]`, -inf outside
/// `[0, valid)`). A row's bits do not depend on its index or on the rows beside it. NaN for a row holding a NaN.
pub fn logprob_norm_f32(
    logits: &DevBuf,
    chosen: &DevBuf,
    norm: &mut DevBuf,
    rows: usize,
    stride: usize,
    valid: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if stride == 0 || valid == 0 || valid > stride {
        return Err(CudaError(1));
    }
    need(logits, rows * stride * 4, "logprob_norm_f32 logits")?;
    need(chosen, rows * 4, "logprob_norm_f32 chosen")?;
    need(norm, rows * 8, "logprob_norm_f32 norm")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_logprob_norm_f32(logits.ptr(), i(rows)?, i(stride)?, i(valid)?, chosen.ptr(), norm.ptr(), st.raw())
    })
}

// ------------------------------------------------------------------------------------------------ DSpark drafter ops

/// RMSNorm + NeoX RoPE of the drafter's head vectors, in place (`dspark.py` `_rms` then `_rope`; host mirror [`rope_rmsnorm_host`]).
/// x bf16 `[rows, heads, 128]`; norm_w bf16 `[128]` (raw gamma). Row `r` is at position `pos_base + r`, or at `positions[r]` (i32
/// `[rows]`) when given; a negative `positions[r]` leaves that row untouched. `theta` is the RoPE base.
#[allow(clippy::too_many_arguments)]
pub fn rope_rmsnorm_bf16(
    x: &mut DevBuf,
    norm_w: &DevBuf,
    positions: Option<&DevBuf>,
    pos_base: usize,
    rows: usize,
    heads: usize,
    eps: f32,
    theta: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || theta.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(CudaError(1));
    }
    if pos_base.checked_add(rows).is_none_or(|end| end > i32::MAX as usize) {
        return Err(CudaError(1));
    }
    need(x, rows * heads * HEAD_DIM * 2, "rope x")?;
    need(norm_w, HEAD_DIM * 2, "rope norm_w")?;
    if let Some(p) = positions {
        need(p, rows * 4, "rope positions")?;
    }
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_rope_rmsnorm_bf16(
            x.ptr(),
            norm_w.ptr(),
            opt_ptr(positions),
            i(pos_base)?,
            i(rows)?,
            i(heads)?,
            eps,
            theta,
            st.raw(),
        )
    })
}

/// Non-causal block attention of the DSpark drafter (host mirror [`dspark_block_attn_host`]). Block row `j` (query position
/// `ctx_len + j`) attends to the `ctx_len` context keys of `slot` in the paged bf16 KV cache and to the `block_rows` block keys.
/// q bf16 `[block_rows, heads * 128]`; k_block, v_block bf16 `[block_rows, kv_heads * 128]`; k_cache, v_cache the paged bf16 pool
/// (kv_fmt 0 record layout, [`kv_write`]); block_table i32 `[n_slots, max_pages]`; out bf16 `[block_rows, heads * 128]`.
/// `window` 0 is full attention, else a key is masked when `q_pos - key >= window`. `swa_ring` 0 maps position `p` to itself, else
/// to `p % swa_ring`. A context page that is `< 0` or past `max_pages` contributes no keys.
#[allow(clippy::too_many_arguments)]
pub fn dspark_block_attn(
    q: &DevBuf,
    k_block: &DevBuf,
    v_block: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    block_table: &DevBuf,
    out: &mut DevBuf,
    slot: usize,
    ctx_len: usize,
    block_rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    swa_ring: usize,
    max_pages: usize,
    n_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || max_pages == 0 {
        return Err(CudaError(1));
    }
    need(q, block_rows * heads * HEAD_DIM * 2, "dspark attn q")?;
    need(k_block, block_rows * kv_heads * HEAD_DIM * 2, "dspark attn k_block")?;
    need(v_block, block_rows * kv_heads * HEAD_DIM * 2, "dspark attn v_block")?;
    need(out, block_rows * heads * HEAD_DIM * 2, "dspark attn out")?;
    if ctx_len > 0 {
        need(block_table, n_slots * max_pages * 4, "dspark attn block_table")?;
    }
    if block_rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_dspark_block_attn(
            q.ptr(),
            k_block.ptr(),
            v_block.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            block_table.ptr(),
            out.ptr(),
            i(slot)?,
            i(ctx_len)?,
            i(block_rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(swa_ring)?,
            i(max_pages)?,
            i(n_slots)?,
            st.raw(),
        )
    })
}

/// The kernel form [`dspark_block_attn_split`] launches (process-wide): 2 (the default) scores a key per lane and folds a tile per
/// head at once; 1 folds key by key with a warp butterfly each (`dspark_attn_split_k`). Both are drafter arithmetic only.
pub fn set_dspark_split_form(form: u8) -> Result<(), CudaError> {
    CudaError::check(unsafe { ffi::gb_inkling2_dspark_split_form(form as i32) })
}

/// Context keys a split of [`dspark_block_attn_split`] holds (`DSA_SPLIT` in the .cu).
pub const DSA_SPLIT_KEYS: usize = 512;

/// f32 words of one split partial of [`dspark_block_attn_split`]: m, l and the 128-wide accumulator.
const DSA_REC: usize = 2 + HEAD_DIM;

/// Bytes of [`dspark_block_attn_split`]'s partials for `heads` heads, `block_rows` rows and a context of up to `ctx_cap` keys.
pub fn dspark_split_bytes(heads: usize, block_rows: usize, ctx_cap: usize) -> usize {
    heads * block_rows * ctx_cap.div_ceil(DSA_SPLIT_KEYS).max(1) * DSA_REC * 4
}

/// [`dspark_block_attn`] with the context cut into fixed splits of [`DSA_SPLIT_KEYS`] keys: a CTA per (split, kv head) reads each K/V
/// tile once for every (block row, query head of the group), each (head, row) writes the split's partial into `part`
/// (f32 `[heads, block_rows, cap, 130]`, `cap = part.bytes() / (heads * block_rows * 520)`), and a reduce combines the splits in order,
/// then the block keys. The drafter's own arithmetic (another fold order than [`dspark_block_attn`]): it moves proposals only, never a
/// committed token. `block_rows <= 8`, `heads / kv_heads` in 1..=4. The same masking and paging as [`dspark_block_attn`].
#[allow(clippy::too_many_arguments)]
pub fn dspark_block_attn_split(
    q: &DevBuf,
    k_block: &DevBuf,
    v_block: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    block_table: &DevBuf,
    out: &mut DevBuf,
    part: &mut DevBuf,
    slot: usize,
    ctx_len: usize,
    block_rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    swa_ring: usize,
    max_pages: usize,
    n_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || !(1..=4).contains(&(heads / kv_heads)) || max_pages == 0 {
        return Err(CudaError(1));
    }
    if block_rows > 8 {
        return Err(CudaError(1));
    }
    need(q, block_rows * heads * HEAD_DIM * 2, "dspark split attn q")?;
    need(k_block, block_rows * kv_heads * HEAD_DIM * 2, "dspark split attn k_block")?;
    need(v_block, block_rows * kv_heads * HEAD_DIM * 2, "dspark split attn v_block")?;
    need(out, block_rows * heads * HEAD_DIM * 2, "dspark split attn out")?;
    if ctx_len > 0 {
        need(block_table, n_slots * max_pages * 4, "dspark split attn block_table")?;
    }
    if block_rows == 0 {
        return Ok(());
    }
    let cap = part.bytes() / (heads * block_rows * DSA_REC * 4);
    let lo0 = if window > 0 && ctx_len >= window { ctx_len - window + 1 } else { 0 };
    if (ctx_len - lo0).div_ceil(DSA_SPLIT_KEYS) > cap || cap == 0 {
        eprintln!("inkling2 dspark split attn: {ctx_len} keys need more than the {cap} splits the partials hold");
        return Err(CudaError(1));
    }
    CudaError::check(unsafe {
        ffi::gb_inkling2_dspark_block_attn_split(
            q.ptr(),
            k_block.ptr(),
            v_block.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            block_table.ptr(),
            out.ptr(),
            part.ptr(),
            i(cap.min(i32::MAX as usize))?,
            i(slot)?,
            i(ctx_len)?,
            i(block_rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(swa_ring)?,
            i(max_pages)?,
            i(n_slots)?,
            st.raw(),
        )
    })
}

/// The MTP RNN input pack for one row (host mirror [`mtp_rnn_pack_z_host`]): z_out bf16 `[2 * rank + 2 * hidden_size]` =
/// `[state[0..R] | markov_w1[tok][0..R] | hidden[0..H] | f_tap[0..H]]`, `tok = prev_tok[0]`; a token outside `0..vocab` uses row 0.
/// state, markov_w1, hidden, f_tap bf16; prev_tok i32 `[1]`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_rnn_pack_z(
    state: &DevBuf,
    prev_tok: &DevBuf,
    markov_w1: &DevBuf,
    hidden: &DevBuf,
    f_tap: &DevBuf,
    z_out: &mut DevBuf,
    vocab: usize,
    rank: usize,
    hidden_size: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if vocab == 0 || rank == 0 || hidden_size == 0 || 2 * rank + 2 * hidden_size > 1 << 24 {
        return Err(CudaError(1));
    }
    need(state, rank * 2, "mtp pack state")?;
    need(prev_tok, 4, "mtp pack prev_tok")?;
    need(markov_w1, vocab * rank * 2, "mtp pack markov_w1")?;
    need(hidden, hidden_size * 2, "mtp pack hidden")?;
    need(f_tap, hidden_size * 2, "mtp pack f_tap")?;
    need(z_out, (2 * rank + 2 * hidden_size) * 2, "mtp pack z_out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_mtp_rnn_pack_z(
            state.ptr(),
            prev_tok.ptr(),
            markov_w1.ptr(),
            hidden.ptr(),
            f_tap.ptr(),
            z_out.ptr(),
            i(vocab)?,
            i(rank)?,
            i(hidden_size)?,
            st.raw(),
        )
    })
}

/// The MTP RNN gates for one row (`dspark.py` `rnn_gates`; host mirror [`mtp_rnn_gates_host`]): with `g = sigmoid(proj[i])`,
/// `state_next[i] = bf16(g * state[i] + (1 - g) * tanh(proj[R + i]))` and `latent[i] = bf16(tanh(proj[2R + i]))`. proj bf16 `[3R]`
/// (gate | candidate | output); state, state_next, latent bf16 `[R]`; state_next and latent may not alias the inputs.
pub fn mtp_rnn_gates(
    proj: &DevBuf,
    state: &DevBuf,
    state_next: &mut DevBuf,
    latent: &mut DevBuf,
    rank: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rank == 0 || rank > 1 << 24 {
        return Err(CudaError(1));
    }
    need(proj, 3 * rank * 2, "mtp gates proj")?;
    need(state, rank * 2, "mtp gates state")?;
    need(state_next, rank * 2, "mtp gates state_next")?;
    need(latent, rank * 2, "mtp gates latent")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_mtp_rnn_gates(proj.ptr(), state.ptr(), state_next.ptr(), latent.ptr(), i(rank)?, st.raw())
    })
}

/// `dst_prev[0] = dst_arr[arr_index] = max(src_first[0], 0)` on the device, with no host sync (i32 buffers; `arr_index` is an element index).
/// Host mirror: [`copy_i32_to_slot_host`].
pub fn copy_i32_to_slot(
    src_first: &DevBuf,
    dst_prev: &mut DevBuf,
    dst_arr: &mut DevBuf,
    arr_index: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(src_first, 4, "copy_i32 src")?;
    need(dst_prev, 4, "copy_i32 dst_prev")?;
    need(dst_arr, (arr_index + 1) * 4, "copy_i32 dst_arr")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_copy_i32_to_slot(src_first.ptr(), dst_prev.ptr(), dst_arr.ptr(), i(arr_index)?, st.raw())
    })
}

/// The keyed-draw record of a DSpark draft step (`csrc/inkling2_loop.cu::DraftKeyed`, 48 bytes, passed by value): the request's sampling and
/// the absolute position its depth-0 draft is verified at (`gb_spec::draft_position(len, 0)`). `keyed = 0` picks the argmax.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftKeyed {
    pub seed: u64,
    pub first_position: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
    pub top_k: i32,
    pub keyed: i32,
}

const _: () = assert!(core::mem::size_of::<DraftKeyed>() == 48);

/// Candidates the draft head keeps per step from its base logits (the kernel's CTA and the keyed draw's limit).
pub const DRAFT_CANDIDATES: usize = 64;

/// One DSpark draft step's corrected logits over the whole vocabulary: `out[v] = softcap(base[v] + fold_b[v] + fold[:, v] . latent)` for
/// `v < valid` and `-inf` up to `ld` (`base` f32 `[ld]`, one row of the round's base logits; `fold` bf16 `[rank, ld]` = unembed(hidden_out);
/// `fold_b` f32 `[ld]`; `latent` bf16 `[rank]`; `out` f32 `[ld]`). Device only, no sync.
#[allow(clippy::too_many_arguments)]
pub fn dspark_markov_logits(
    base: &DevBuf,
    fold: &DevBuf,
    fold_b: &DevBuf,
    latent: &DevBuf,
    rank: usize,
    ld: usize,
    valid: usize,
    softcap: f32,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if valid == 0 || ld < valid || rank == 0 {
        return Err(CudaError(1));
    }
    need(base, ld * 4, "markov_logits base")?;
    need(fold, rank * ld * 2, "markov_logits fold")?;
    need(fold_b, ld * 4, "markov_logits fold_b")?;
    need(latent, rank * 2, "markov_logits latent")?;
    need(out, ld * 4, "markov_logits out")?;
    CudaError::check(unsafe {
        ffi::gb_inkling2_dspark_markov_logits(
            base.ptr(),
            fold.ptr(),
            fold_b.ptr(),
            latent.ptr(),
            i(rank)?,
            l(ld)?,
            i(valid)?,
            softcap,
            out.ptr(),
            st.raw(),
        )
    })
}

/// The Markov correction a pick applies to its candidates itself (the kernel's own path, which its GPU test pins): `fold` f32 `[rank, ld]`,
/// `fold_b` f32 `[ld]`, `latent` bf16 `[rank]`. The serving round passes `None`: its candidates come from [`dspark_markov_logits`], corrected.
pub struct PickCorrection<'a> {
    pub fold: &'a DevBuf,
    pub fold_b: &'a DevBuf,
    pub latent: &'a DevBuf,
    pub rank: usize,
    pub ld: usize,
    pub softcap: f32,
}

/// One DSpark draft step's pick over `k` candidates (`cand_ids` i32 / `cand_vals` f32 `[k]`, k in 1..=64): with `correction`, each candidate
/// first gets `fold[:, id] . latent + fold_b[id]` and the softcap; without, the values are taken as they are. The pick is the argmax
/// (value desc, id asc) or, with `params.keyed`, the target's keyed draw over the first `top_k` candidates in that order at
/// `params.first_position + step`. Writes it to `dst_prev[0]` and `dst_arr[step]`. Device only, no sync.
#[allow(clippy::too_many_arguments)]
pub fn dspark_markov_pick(
    cand_ids: &DevBuf,
    cand_vals: &DevBuf,
    k: usize,
    correction: Option<&PickCorrection<'_>>,
    valid: usize,
    params: &DraftKeyed,
    step: usize,
    dst_prev: &mut DevBuf,
    dst_arr: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if k == 0 || k > DRAFT_CANDIDATES || valid == 0 {
        return Err(CudaError(1));
    }
    need(cand_ids, k * 4, "markov_pick cand_ids")?;
    need(cand_vals, k * 4, "markov_pick cand_vals")?;
    need(dst_prev, 4, "markov_pick dst_prev")?;
    need(dst_arr, (step + 1) * 4, "markov_pick dst_arr")?;
    let (fold, fold_b, latent, rank, ld, softcap) = match correction {
        Some(c) => {
            if c.ld < valid {
                return Err(CudaError(1));
            }
            need(c.fold, c.rank * c.ld * 4, "markov_pick fold")?;
            need(c.fold_b, c.ld * 4, "markov_pick fold_b")?;
            need(c.latent, c.rank * 2, "markov_pick latent")?;
            (
                c.fold.ptr() as *const core::ffi::c_void,
                c.fold_b.ptr() as *const core::ffi::c_void,
                c.latent.ptr() as *const core::ffi::c_void,
                c.rank,
                c.ld,
                c.softcap,
            )
        }
        None => (core::ptr::null(), core::ptr::null(), core::ptr::null(), 0, valid, 0.0),
    };
    CudaError::check(unsafe {
        ffi::gb_inkling2_dspark_markov_pick(
            cand_ids.ptr(),
            cand_vals.ptr(),
            i(k)?,
            fold,
            fold_b,
            l(ld)?,
            latent,
            i(rank)?,
            i(valid)?,
            softcap,
            params as *const DraftKeyed as *const core::ffi::c_void,
            i(step)?,
            dst_prev.ptr(),
            dst_arr.ptr(),
            st.raw(),
        )
    })
}

/// bf16 bits to f32 (exact).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 to bf16 bits, round to nearest even (NaN stays a quiet NaN), as `__float2bfloat16_rn`.
pub fn f32_to_bf16(f: f32) -> u16 {
    if f.is_nan() {
        return 0x7fc0;
    }
    let bits = f.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

/// Round an f32 to bf16 precision (the kernels' `rbf`).
pub fn rbf(f: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(f))
}

/// Sum of 32 lanes in the kernel's xor-butterfly order (16, 8, 4, 2, 1).
fn warp_sum_host(mut v: [f32; 32]) -> f32 {
    let mut m = 16;
    while m >= 1 {
        let mut nv = [0f32; 32];
        for (lane, o) in nv.iter_mut().enumerate() {
            *o = v[lane] + v[lane ^ m];
        }
        v = nv;
        m >>= 1;
    }
    v[0]
}

/// Sum of [`NORM_THREADS`] per-thread partials: warp butterflies, then warps 0..7 added in order (`block_sum`).
fn block_sum_host(parts: &[f32]) -> f32 {
    debug_assert_eq!(parts.len(), NORM_THREADS);
    let mut ws = [0f32; NORM_THREADS / 32];
    for (w, slot) in ws.iter_mut().enumerate() {
        let mut lane = [0f32; 32];
        lane.copy_from_slice(&parts[w * 32..w * 32 + 32]);
        *slot = warp_sum_host(lane);
    }
    let mut s = ws[0];
    for w in &ws[1..] {
        s += *w;
    }
    s
}

/// One thread's partial of an element-strided sum: `sum_{i = t, t + 256, ...} f(i)`, in increasing `i`.
fn thread_partials(n: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..NORM_THREADS)
        .map(|t| {
            let mut acc = 0f32;
            let mut i = t;
            while i < n {
                acc += f(i);
                i += NORM_THREADS;
            }
            acc
        })
        .collect()
}

/// Host mirror of [`rmsnorm`] (weighted, bf16 gamma). `x` `[rows, dim]` bf16 bits.
pub fn rmsnorm_host(x: &[u16], gamma: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let parts = thread_partials(dim, |i| {
            let v = bf16_to_f32(xr[i]);
            v * v
        });
        let ss = block_sum_host(&parts);
        let inv = 1.0f32 / ((ss / dim as f32) + eps).sqrt();
        for i in 0..dim {
            out[r * dim + i] = f32_to_bf16((bf16_to_f32(xr[i]) * inv) * bf16_to_f32(gamma[i]));
        }
    }
    out
}

/// Host mirror of [`unweighted_rmsnorm`] / [`value_norm`] (one vector of `dim` per row).
pub fn unweighted_rmsnorm_host(x: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let parts = thread_partials(dim, |i| {
            let v = bf16_to_f32(xr[i]);
            v * v
        });
        let ss = block_sum_host(&parts);
        let inv = 1.0f32 / ((ss / dim as f32) + eps).sqrt();
        for i in 0..dim {
            out[r * dim + i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv);
        }
    }
    out
}

/// Host mirror of [`block_attn_res`]. `blocks` bf16 `[rows, slots, hidden]` (row stride `slots`; the first `kb` live; empty when
/// `kb == 0`), `partial` f32 `[rows, hidden]`, `query` f32 `[nq, hidden]`. Returns f32 `[nq, rows, hidden]` (query-major).
#[allow(clippy::too_many_arguments)]
pub fn block_attn_res_host(
    blocks: &[u16],
    partial: &[f32],
    query: &[f32],
    rows: usize,
    kb: usize,
    slots: usize,
    nq: usize,
    hidden: usize,
    eps: f32,
) -> Vec<f32> {
    let k_count = kb + 1;
    let scale = 1.0f32 / (hidden as f32).sqrt();
    let mut out = vec![0f32; nq * rows * hidden];
    for r in 0..rows {
        let at = |k: usize, j: usize| -> f32 {
            if k < kb {
                bf16_to_f32(blocks[(r * slots + k) * hidden + j])
            } else {
                partial[r * hidden + j]
            }
        };
        let inv: Vec<f32> = (0..k_count)
            .map(|k| {
                let parts = thread_partials(hidden, |j| {
                    let v = at(k, j);
                    v * v
                });
                let ss = block_sum_host(&parts);
                1.0f32 / ((ss / hidden as f32) + eps).sqrt()
            })
            .collect();
        for q in 0..nq {
            let scores: Vec<f32> = (0..k_count)
                .map(|k| {
                    let parts = thread_partials(hidden, |j| query[q * hidden + j] * (at(k, j) * inv[k]));
                    block_sum_host(&parts) * scale
                })
                .collect();
            let mx = scores.iter().copied().fold(scores[0], f32::max);
            let es: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let mut den = 0f32;
            for e in &es {
                den += *e;
            }
            let probs: Vec<f32> = es.iter().map(|e| e / den).collect();
            for j in 0..hidden {
                let mut o = 0f32;
                for k in 0..k_count {
                    o += probs[k] * (at(k, j) * inv[k]);
                }
                out[(q * rows + r) * hidden + j] = o;
            }
        }
    }
    out
}

/// Host mirror of [`message_gate`]. h, msg f32 `[rows, hidden]`; down bf16 `[rank, 2 hidden]`; forget, gain bf16 `[hidden, rank]`.
pub fn message_gate_host(
    h: &[f32],
    msg: &[f32],
    down: &[u16],
    forget: &[u16],
    gain: &[u16],
    rows: usize,
    hidden: usize,
    rank: usize,
    eps: f32,
) -> Vec<f32> {
    let k2 = 2 * hidden;
    let mut out = vec![0f32; rows * hidden];
    for r in 0..rows {
        let hr = &h[r * hidden..(r + 1) * hidden];
        let mr = &msg[r * hidden..(r + 1) * hidden];
        let inv_h = 1.0f32 / ((block_sum_host(&thread_partials(hidden, |j| hr[j] * hr[j])) / hidden as f32) + eps).sqrt();
        let inv_m = 1.0f32 / ((block_sum_host(&thread_partials(hidden, |j| mr[j] * mr[j])) / hidden as f32) + eps).sqrt();
        let nc = |k: usize| -> f32 {
            if k < hidden {
                rbf(hr[k] * inv_h)
            } else {
                rbf(mr[k - hidden] * inv_m)
            }
        };
        let g: Vec<f32> = (0..rank)
            .map(|rk| {
                let parts = thread_partials(k2, |k| bf16_to_f32(down[rk * k2 + k]) * nc(k));
                rbf(block_sum_host(&parts))
            })
            .collect();
        for j in 0..hidden {
            let mut fp = 0f32;
            let mut gp = 0f32;
            for (rk, gv) in g.iter().enumerate() {
                fp += bf16_to_f32(forget[j * rank + rk]) * gv;
                gp += bf16_to_f32(gain[j * rank + rk]) * gv;
            }
            let fg = fp.tanh();
            let mg = gp.tanh();
            out[r * hidden + j] = (1.0 - fg) * hr[j] + mg * mr[j];
        }
    }
    out
}

/// Host mirror of [`sconv_save_window`] for one buffer: the `(3 + rows) * channels` window `[state (3 rows), x (rows rows)]`, bf16 bits.
pub fn sconv_save_window_host(state: &[u16], x: &[u16], rows: usize, channels: usize) -> Vec<u16> {
    assert!((1..=SCONV_SAVE_MAX_ROWS).contains(&rows) && channels > 0, "rows 1..=8, channels > 0");
    assert_eq!(state.len(), 3 * channels, "state is 3 rows");
    assert_eq!(x.len(), rows * channels, "x is rows rows");
    let mut hist = Vec::with_capacity((3 + rows) * channels);
    hist.extend_from_slice(state);
    hist.extend_from_slice(x);
    hist
}

/// Host mirror of one entry of [`sconv_rewind_batch`]: `state` (3 rows) becomes window rows `keep .. keep + 3` of `hist`.
pub fn sconv_rewind_host(hist: &[u16], state: &mut [u16], channels: usize, keep: usize) {
    assert!(keep <= SCONV_SAVE_MAX_ROWS, "keep <= 8");
    state[..3 * channels].copy_from_slice(&hist[keep * channels..(keep + 3) * channels]);
}

/// Host mirror of [`sconv_static`] (state updated in place). x `[n_seq, t, c]`, w `[c, 4]`, state `[n_seq, 3, c]`, bf16 bits.
pub fn sconv_static_host(x: &[u16], w: &[u16], state: &mut [u16], n_seq: usize, t: usize, c: usize) -> Vec<u16> {
    let div = 5f32.sqrt();
    let mut out = vec![0u16; n_seq * t * c];
    for seq in 0..n_seq {
        for ch in 0..c {
            let wt: Vec<f32> = (0..SCONV_W).map(|k| bf16_to_f32(w[ch * SCONV_W + k])).collect();
            let mut h = [0f32; 3];
            for (i, hv) in h.iter_mut().enumerate() {
                *hv = bf16_to_f32(state[(seq * 3 + i) * c + ch]);
            }
            for ti in 0..t {
                let idx = (seq * t + ti) * c + ch;
                let xt = bf16_to_f32(x[idx]);
                let mut acc = 0f32;
                acc += wt[0] * h[0];
                acc += wt[1] * h[1];
                acc += wt[2] * h[2];
                acc += wt[3] * xt;
                // the conv runs on bf16 and returns bf16: round the sum before the residual add (see the kernel)
                out[idx] = f32_to_bf16((rbf(acc) + xt) / div);
                h = [h[1], h[2], xt];
            }
            for (i, hv) in h.iter().enumerate() {
                state[(seq * 3 + i) * c + ch] = f32_to_bf16(*hv);
            }
        }
    }
    out
}

/// Host mirror of [`sconv_dynamic`] (state updated in place). dyn `[n_seq, t, heads * 4]`, static `[4, c]` (lag-indexed).
pub fn sconv_dynamic_host(
    x: &[u16],
    dyn_w: &[u16],
    static_w: &[u16],
    state: &mut [u16],
    n_seq: usize,
    t: usize,
    c: usize,
    heads: usize,
) -> Vec<u16> {
    let div = 9f32.sqrt();
    let head_dim = c / heads;
    let mut out = vec![0u16; n_seq * t * c];
    for seq in 0..n_seq {
        for ch in 0..c {
            let hd = ch / head_dim;
            let s: Vec<f32> = (0..SCONV_W).map(|lag| bf16_to_f32(static_w[lag * c + ch])).collect();
            let mut h = [0f32; 3];
            for (i, hv) in h.iter_mut().enumerate() {
                *hv = bf16_to_f32(state[(seq * 3 + i) * c + ch]);
            }
            for ti in 0..t {
                let idx = (seq * t + ti) * c + ch;
                let xt = bf16_to_f32(x[idx]);
                let base = ((seq * t + ti) * heads + hd) * SCONV_W;
                let wt: Vec<f32> = (0..SCONV_W).map(|lag| s[lag] + bf16_to_f32(dyn_w[base + lag])).collect();
                let mut acc = 0f32;
                acc += xt * wt[0];
                acc += h[2] * wt[1];
                acc += h[1] * wt[2];
                acc += h[0] * wt[3];
                out[idx] = f32_to_bf16((acc + xt) / div);
                h = [h[1], h[2], xt];
            }
            for (i, hv) in h.iter().enumerate() {
                state[(seq * 3 + i) * c + ch] = f32_to_bf16(*hv);
            }
        }
    }
    out
}

/// Host mirror of [`qk_l2_clip`]. x `[rows, heads, dim]` bf16 bits; scale `[heads, dim]` bf16 bits (or `None`); positions `[rows]`
/// (or `None`); log as `(alpha, floor)`.
pub fn qk_l2_clip_host(
    x: &[u16],
    scale: Option<&[u16]>,
    positions: Option<&[i32]>,
    rows: usize,
    heads: usize,
    dim: usize,
    threshold: f32,
    log: Option<(f32, f32)>,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * heads * dim];
    for wid in 0..rows * heads {
        let row = wid / heads;
        let head = wid % heads;
        let base = wid * dim;
        let a = |d: usize| -> f32 {
            let v = bf16_to_f32(x[base + d]);
            match scale {
                Some(s) => v * bf16_to_f32(s[head * dim + d]),
                None => v,
            }
        };
        let mut lanes = [0f32; 32];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let mut acc = 0f32;
            let mut d = lane;
            while d < dim {
                let v = a(d);
                acc += v * v;
                d += 32;
            }
            *slot = acc;
        }
        let norm = warp_sum_host(lanes).sqrt();
        let clip = (threshold / (norm + 1e-6)).min(1.0);
        let tau = match (positions, log) {
            (Some(p), Some((alpha, floor))) => {
                let ratio = (((p[row] + 1) as f32) / floor).max(1.0);
                1.0 + alpha * ratio.ln()
            }
            _ => 1.0,
        };
        let logged = positions.is_some() && log.is_some();
        for d in 0..dim {
            let c = a(d) * clip;
            let mut v = rbf(c);
            if logged {
                v *= tau;
            }
            out[base + d] = f32_to_bf16(v);
        }
    }
    out
}

/// Host mirror of [`logit_softcap`] over `logits` `[rows, stride]` (in place).
pub fn logit_softcap_host(logits: &mut [f32], stride: usize, valid: usize, cap: f32) {
    for (i, v) in logits.iter_mut().enumerate() {
        let col = i % stride;
        *v = if col < valid { (*v / cap).tanh() * cap } else { f32::NEG_INFINITY };
    }
}

/// Host mirror of [`softcapped_swiglu`] (bf16 bits in and out).
pub fn softcapped_swiglu_host(g: &[u16], u: &[u16]) -> Vec<u16> {
    g.iter()
        .zip(u)
        .map(|(&gb, &ub)| {
            let gg = bf16_to_f32(gb);
            let uu = bf16_to_f32(ub);
            let a = ((gg / 4.0).tanh() * 4.0) * (1.0 / (1.0 + (-gg).exp()));
            f32_to_bf16(a * ((uu / 25.0).tanh() * 25.0))
        })
        .collect()
}

/// Host mirror of [`route_topk8`] for one row: returns (idx, w, logits). `x` bf16 `[hidden]`, `gate_w` bf16 `[experts, hidden]`,
/// `bias` f32 `[experts]`. The selection values are `sigmoid(logit) + bias` (NaN ranks last); ties go to the lower index.
pub fn route_topk8_host(
    x: &[u16],
    gate_w: &[u16],
    bias: &[f32],
    hidden: usize,
    experts: usize,
    route_scale: f32,
) -> ([usize; TOPK], [f32; TOPK], Vec<f32>) {
    let xf: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
    let logits: Vec<f32> = (0..experts)
        .map(|e| {
            let mut lanes = [0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut acc = 0f32;
                let mut i = lane;
                while i < hidden {
                    acc += xf[i] * bf16_to_f32(gate_w[e * hidden + i]);
                    i += 32;
                }
                *slot = acc;
            }
            warp_sum_host(lanes)
        })
        .collect();
    let scores: Vec<f32> = logits.iter().map(|&z| 1.0f32 / (1.0f32 + (-z).exp())).collect();
    let sel: Vec<f32> = (0..experts)
        .map(|e| {
            let s = scores[e] + bias[e];
            if s.is_nan() {
                f32::NEG_INFINITY
            } else {
                s
            }
        })
        .collect();
    let mut taken = vec![false; experts];
    let mut idx = [0usize; TOPK];
    for slot in idx.iter_mut() {
        let mut best: Option<usize> = None;
        for e in 0..experts {
            if taken[e] {
                continue;
            }
            best = Some(match best {
                None => e,
                Some(b) => {
                    if sel[e] > sel[b] || (sel[e] == sel[b] && e < b) {
                        e
                    } else {
                        b
                    }
                }
            });
        }
        let b = best.expect("experts >= TOPK");
        taken[b] = true;
        *slot = b;
    }
    let ws: Vec<f32> = idx.iter().map(|&e| scores[e]).collect();
    let mut tot = 0f32;
    for w in &ws {
        tot += *w;
    }
    let mut out_w = [0f32; TOPK];
    for k in 0..TOPK {
        out_w[k] = (ws[k] / (tot + 1e-20f32)) * route_scale;
    }
    (idx, out_w, logits)
}

/// Host mirror of [`mtp_rnn_step`] for one row set. Returns (state', latent) as bf16 bits.
pub fn mtp_rnn_step_host(
    state: &[u16],
    prev: &[i32],
    w1: &[u16],
    hidden: &[u16],
    f_rnn: &[u16],
    proj_w: &[u16],
    proj_b: Option<&[u16]>,
    rows: usize,
    vocab: usize,
    rank: usize,
    hidden_size: usize,
) -> (Vec<u16>, Vec<u16>) {
    let zin = 2 * rank + 2 * hidden_size;
    let mut state_out = vec![0u16; rows * rank];
    let mut latent = vec![0u16; rows * rank];
    for row in 0..rows {
        let mut z = vec![0f32; zin];
        for i in 0..rank {
            z[i] = bf16_to_f32(state[row * rank + i]);
        }
        let p = prev[row];
        let ok = p >= 0 && (p as usize) < vocab;
        for i in 0..rank {
            z[rank + i] = if ok { bf16_to_f32(w1[p as usize * rank + i]) } else { 0.0 };
        }
        for i in 0..hidden_size {
            z[2 * rank + i] = bf16_to_f32(hidden[row * hidden_size + i]);
            z[2 * rank + hidden_size + i] = bf16_to_f32(f_rnn[row * hidden_size + i]);
        }
        let mut pre = vec![0f32; 3 * rank];
        for (o, slot) in pre.iter_mut().enumerate() {
            let mut lanes = [0f32; 32];
            for (lane, sl) in lanes.iter_mut().enumerate() {
                let mut acc = 0f32;
                let mut k = lane;
                while k < zin {
                    acc += bf16_to_f32(proj_w[o * zin + k]) * z[k];
                    k += 32;
                }
                *sl = acc;
            }
            let b = proj_b.map_or(0.0, |pb| bf16_to_f32(pb[o]));
            *slot = rbf(warp_sum_host(lanes) + b);
        }
        for r in 0..rank {
            // `_rnn_gates`: every op rounds to bf16 (gate, kept, the blend's two factors and product, the sum)
            let gate = rbf(1.0f32 / (1.0f32 + (-pre[r]).exp()));
            let kept = rbf(gate * z[r]);
            let blend = rbf(rbf(1.0 - gate) * rbf(pre[rank + r].tanh()));
            state_out[row * rank + r] = f32_to_bf16(kept + blend);
            latent[row * rank + r] = f32_to_bf16(pre[2 * rank + r].tanh());
        }
    }
    (state_out, latent)
}

/// Host mirror of [`mix_rmsnorm`]: x bf16 `[rows, taps, hidden]`, alpha bf16 `[taps]`, weight bf16 `[hidden]` -> bf16 `[rows, hidden]`.
/// The reduction is the one of [`rmsnorm_host`] (per-thread partials, then the block order); the tap sum runs in tap order.
pub fn mix_rmsnorm_host(x: &[u16], alpha: &[u16], weight: &[u16], rows: usize, taps: usize, hidden: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * hidden];
    for r in 0..rows {
        let mix = |h: usize| -> f32 {
            let mut m = 0f32;
            for t in 0..taps {
                m += bf16_to_f32(x[(r * taps + t) * hidden + h]) * bf16_to_f32(alpha[t]);
            }
            m
        };
        let parts = thread_partials(hidden, |h| {
            let m = mix(h);
            m * m
        });
        let ss = block_sum_host(&parts);
        let inv = 1.0f32 / ((ss / hidden as f32) + eps).sqrt();
        for h in 0..hidden {
            out[r * hidden + h] = f32_to_bf16((mix(h) * inv) * bf16_to_f32(weight[h]));
        }
    }
    out
}

/// Host q4 record: encode one 128-value row (the kernel's `store_rec4` rule: group amax over 32 dims, scale exponent from the
/// bits of `max(amax, 1e-4) / 6`, nearest E2M1 with ties to the lower code). Values are bf16-valued f32.
pub fn q4_encode(x: &[f32]) -> [u8; Q4_RECORD_BYTES] {
    assert_eq!(x.len(), HEAD_DIM);
    let mut rec = [0u8; Q4_RECORD_BYTES];
    for g in 0..HEAD_DIM / 32 {
        let grp = &x[g * 32..(g + 1) * 32];
        let amax = grp.iter().fold(0f32, |a, v| a.max(v.abs()));
        let m = (amax.max(1e-4f32)) / 6.0f32;
        let bits = m.to_bits();
        let mut e = ((bits >> 23) & 0xFF) as i32 - 127 + if bits & 0x7F_FFFF != 0 { 1 } else { 0 };
        e = e.clamp(-126, 127);
        let b = (e + 127) as u8;
        rec[64 + g] = b;
        for (k, v) in grp.iter().enumerate() {
            let q = ((*v as f64) * 2f64.powi(-e)) as f32;
            let code = e2m1_code(q.abs());
            let nib = code | if q < 0.0 { 8 } else { 0 };
            let dim = g * 32 + k;
            let byte = dim / 2;
            if dim % 2 == 0 {
                rec[byte] = (rec[byte] & 0xF0) | nib;
            } else {
                rec[byte] = (rec[byte] & 0x0F) | (nib << 4);
            }
        }
    }
    rec
}

/// E2M1 code of a magnitude `a` (`0 <= a`): the count of midpoints strictly below `a`.
fn e2m1_code(a: f32) -> u8 {
    [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].iter().filter(|&&b| a > b).count() as u8
}

/// Host q4 record decode (the kernel's `load4_q4`): 128 values.
pub fn q4_decode(rec: &[u8; Q4_RECORD_BYTES]) -> Vec<f32> {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    (0..HEAD_DIM)
        .map(|dim| {
            let byte = rec[dim / 2];
            let n = if dim % 2 == 0 { byte & 15 } else { byte >> 4 };
            let scale = f32::from_bits((rec[64 + dim / 32] as u32) << 23);
            let mag = MAG[(n & 7) as usize] * scale;
            if n & 8 != 0 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

/// Inputs of one attention row for the host mirrors. `keys(j)` and `vals(j)` give the dequantised 128-dim key / value of absolute
/// position `j` (already bf16-valued f32), `rel_proj` is `[16, extent]` f32, `q`, `rel`, `gate` are the row's head values.
pub struct AttnRowHost<'a> {
    pub q: &'a [f32],
    pub rel: &'a [f32],
    pub sink: f32,
    pub gate: &'a [f32],
    pub p: usize,
    pub window: usize,
    pub extent: usize,
    pub scale: f32,
    pub rel_proj: &'a [f32],
    pub keys: &'a dyn Fn(usize) -> Vec<f32>,
    pub vals: &'a dyn Fn(usize) -> Vec<f32>,
}

impl AttnRowHost<'_> {
    fn lo(&self) -> usize {
        if self.window > 0 {
            (self.p + 1).saturating_sub(self.window)
        } else {
            0
        }
    }

    fn bias(&self, j: usize) -> f32 {
        let dist = self.p - j;
        if dist >= self.extent {
            return 0.0;
        }
        let mut b = 0f32;
        for d in 0..D_REL {
            b += self.rel[d] * self.rel_proj[d * self.extent + dist];
        }
        b
    }
}

/// The formula reference for one (row, head): a two-pass softmax over the sink and the visible keys, `attn = sum p v / l`, output
/// `bf16(attn) * sigmoid(gate)`. Writes 128 bf16-valued f32.
pub fn attn_row_naive_host(r: &AttnRowHost) -> Vec<f32> {
    let lo = r.lo();
    let mut scores = Vec::new();
    for j in lo..=r.p {
        let k = (r.keys)(j);
        let mut dot = 0f32;
        // a slice, not a zip: a short key or query panics here as the indexed loop did
        dot = r.q[..HEAD_DIM].iter().zip(&k[..HEAD_DIM]).fold(dot, |a, (x, y)| a + x * y);
        scores.push((j, dot * r.scale + r.bias(j)));
    }
    let mx = scores.iter().fold(r.sink, |m, (_, s)| m.max(*s));
    let mut l = (r.sink - mx).exp();
    let mut acc = vec![0f32; HEAD_DIM];
    for (j, s) in &scores {
        let pw = (*s - mx).exp();
        l += pw;
        let v = (r.vals)(*j);
        for d in 0..HEAD_DIM {
            acc[d] += pw * v[d];
        }
    }
    (0..HEAD_DIM).map(|d| rbf(acc[d] / l) * (1.0 / (1.0 + (-r.gate[d]).exp()))).map(rbf).collect()
}

/// The kernel's arithmetic for one (row, head): an online softmax over the visible keys in increasing position, the dot and the
/// rel bias accumulated in the warp's lane order (4 dims per lane, xor butterfly), the sink as the initial maximum. Writes 128
/// bf16-valued f32.
///
/// This mirror keeps the logits and the rel bias in fp32. The torch reference (`eager_attention_forward`) rounds `q k^T * scale`
/// and the bias to bf16 in the model dtype, so it differs from this formula by at most a bf16 ulp of the logits.
pub fn attn_row_online_host(r: &AttnRowHost) -> Vec<f32> {
    let lo = r.lo();
    let mut m = r.sink;
    let mut l = 1f32;
    let mut acc = vec![0f32; HEAD_DIM];
    for j in lo..=r.p {
        let k = (r.keys)(j);
        let mut lanes = [0f32; 32];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let mut dot = 0f32;
            for i in 0..4 {
                dot += r.q[4 * lane + i] * k[4 * lane + i];
            }
            *slot = dot;
        }
        let dot = warp_sum_host(lanes);
        let s = dot * r.scale + r.bias(j);
        let pw = if s > m {
            let c = (m - s).exp();
            l *= c;
            for a in acc.iter_mut() {
                *a *= c;
            }
            m = s;
            1.0
        } else {
            (s - m).exp()
        };
        l += pw;
        let v = (r.vals)(j);
        for d in 0..HEAD_DIM {
            acc[d] += pw * v[d];
        }
    }
    (0..HEAD_DIM).map(|d| rbf(rbf(acc[d] / l) * (1.0 / (1.0 + (-r.gate[d]).exp())))).collect()
}

/// The split pair's arithmetic for one (row, head), on the host: the visible keys cut into the slices of [`split_plan`], each slice scanned
/// from an empty online-softmax state with the kernel's per-key arithmetic (lane dot products, the xor-butterfly sum, the bias), then
/// the slices combined with the sink as `attn_split_reduce_k` does. Writes 128 bf16-valued f32 like [`attn_row_online_host`]. It equals
/// that single-pass result up to the reassociation of the softmax sum (the test pins the tolerance).
pub fn attn_row_split_host(r: &AttnRowHost) -> Vec<f32> {
    let lo = r.lo();
    let len = r.p + 1 - lo;
    let (n, chunk) = split_plan(len);
    let mut parts: Vec<(f32, f32, Vec<f32>)> = Vec::with_capacity(n);
    for s in 0..n {
        let j0 = lo + s * chunk;
        let j1 = (lo + (s + 1) * chunk).min(r.p + 1);
        let mut m = f32::NEG_INFINITY;
        let mut l = 0f32;
        let mut acc = vec![0f32; HEAD_DIM];
        for j in j0..j1 {
            let k = (r.keys)(j);
            let mut lanes = [0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut dot = 0f32;
                for i in 0..4 {
                    dot += r.q[4 * lane + i] * k[4 * lane + i];
                }
                *slot = dot;
            }
            let sc = warp_sum_host(lanes) * r.scale + r.bias(j);
            let v = (r.vals)(j);
            let pw = if sc > m {
                let c = (m - sc).exp();
                l *= c;
                for a in acc.iter_mut() {
                    *a *= c;
                }
                m = sc;
                1.0
            } else {
                (sc - m).exp()
            };
            l += pw;
            for d in 0..HEAD_DIM {
                acc[d] += pw * v[d];
            }
        }
        parts.push((m, l, acc));
    }
    let sk = r.sink;
    let mx = parts.iter().fold(sk, |a, p| a.max(p.0));
    let mut big_l = (sk - mx).exp();
    let mut big_a = vec![0f32; HEAD_DIM];
    for (m, l, acc) in &parts {
        let w = (m - mx).exp(); // 0 for an empty slice
        big_l += l * w;
        for d in 0..HEAD_DIM {
            big_a[d] += acc[d] * w;
        }
    }
    (0..HEAD_DIM).map(|d| rbf(rbf(big_a[d] / big_l) * (1.0 / (1.0 + (-r.gate[d]).exp())))).collect()
}

// ------------------------------------------------------------------------------------------------ top-k mirrors

/// Two-stage fast path constants (`TOPK_BLOCKS`, `TOPK_SLICE_MAX`, `TOPK_FAST_MIN_COLS` in the CUDA source).
pub const TOPK_BLOCKS: usize = 64;
pub const TOPK_SLICE_MAX: usize = 4096;
pub const TOPK_FAST_MIN_COLS: usize = 4096;

/// Order key of `topk_key` (larger is better). NaN and id < 0 give 0, which is never picked; -0 and +0 share one key.
fn topk_key_host(v: f32, idx: i32) -> u64 {
    if idx < 0 || v.is_nan() {
        return 0;
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let u = v.to_bits();
    let o = if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 };
    ((o as u64) << 32) | (0xFFFF_FFFFu32 - idx as u32) as u64
}

/// The key-max rounds of the CUDA `topk_select`: k picks in (value desc, id asc) order. A pick with no candidate left is (-inf, -1).
fn select_rounds_host(items: &[(f32, i32)], k: usize) -> Vec<(f32, i32)> {
    let keys: Vec<u64> = items.iter().map(|&(v, i)| topk_key_host(v, i)).collect();
    let mut used = vec![false; items.len()];
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let (mut best, mut best_key) = (0usize, 0u64);
        for p in 0..items.len() {
            if !used[p] && keys[p] > best_key {
                best_key = keys[p];
                best = p;
            }
        }
        if best_key == 0 {
            out.push((f32::NEG_INFINITY, -1));
        } else {
            used[best] = true;
            out.push(items[best]);
        }
    }
    out
}

/// Single-CTA reference: a transliteration of `topk_f32_k` for one row (`row` holds at least `valid` values). Returns (ids, vals).
pub fn topk_f32_ref_host(row: &[f32], valid: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
    let mut used = vec![false; valid];
    let (mut ids, mut vals) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for _ in 0..k {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = valid;
        for c in 0..valid {
            if used[c] {
                continue;
            }
            let v = row[c];
            if v > best_v || (v == best_v && c < best_i) {
                best_v = v;
                best_i = c;
            }
        }
        if best_i < valid {
            used[best_i] = true;
        }
        ids.push(best_i as i32);
        vals.push(best_v);
    }
    (ids, vals)
}

/// Host mirror of the two-stage fast path (valid >= TOPK_FAST_MIN_COLS, k <= 64): stage 1 takes the top-k of each of the
/// TOPK_BLOCKS contiguous slices, stage 2 takes the top-k of those candidates. Returns (ids, vals) for one row.
pub fn topk_f32_two_stage_host(row: &[f32], valid: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
    debug_assert!(valid >= TOPK_FAST_MIN_COLS && valid <= TOPK_BLOCKS * TOPK_SLICE_MAX && k <= 64);
    let slice = (valid + TOPK_BLOCKS - 1) / TOPK_BLOCKS;
    let mut cand: Vec<(f32, i32)> = Vec::with_capacity(TOPK_BLOCKS * k);
    for blk in 0..TOPK_BLOCKS {
        let c0 = blk * slice;
        let n = valid.saturating_sub(c0).min(slice);
        let items: Vec<(f32, i32)> = (c0..c0 + n).map(|c| (row[c], c as i32)).collect();
        cand.extend(select_rounds_host(&items, k));
    }
    let picks = select_rounds_host(&cand, k);
    let ids = picks.iter().map(|&(_, i)| if i >= 0 { i } else { valid as i32 }).collect();
    let vals = picks.iter().map(|&(v, i)| if i >= 0 { v } else { f32::NEG_INFINITY }).collect();
    (ids, vals)
}

// -------------------------------------------------------------------------------------------------------------- tests

// ---------------------------------------------------------------------------------------- DSpark host mirrors (CPU, no device)

/// Host mirror of [`rope_rmsnorm_bf16`] on bf16 bits, in place: the kernel's lane layout (lane l holds dims l, l + 32, l + 64,
/// l + 96), the warp butterfly for the sum of squares, and the RoPE in f64 with `sin_cos` / `powf` like `dspark.rs` `rope_host`.
#[allow(clippy::too_many_arguments)]
pub fn rope_rmsnorm_host(
    x: &mut [u16],
    norm_w: &[u16],
    positions: Option<&[i32]>,
    pos_base: usize,
    rows: usize,
    heads: usize,
    eps: f32,
    theta: f32,
) {
    assert!(x.len() >= rows * heads * HEAD_DIM && norm_w.len() >= HEAD_DIM);
    for row in 0..rows {
        let pos = match positions {
            Some(p) if p[row] < 0 => continue,
            Some(p) => p[row] as usize,
            None => pos_base + row,
        };
        for h in 0..heads {
            let base = (row * heads + h) * HEAD_DIM;
            let mut e = [[0f32; 4]; 32];
            for (lane, el) in e.iter_mut().enumerate() {
                for (i, v) in el.iter_mut().enumerate() {
                    *v = bf16_to_f32(x[base + lane + 32 * i]);
                }
            }
            let mut lanes = [0f32; 32];
            for (lane, s) in lanes.iter_mut().enumerate() {
                let q = e[lane];
                *s = (q[0] * q[0] + q[1] * q[1]) + (q[2] * q[2] + q[3] * q[3]);
            }
            let inv = 1.0f32 / (warp_sum_host(lanes) / HEAD_DIM as f32 + eps).sqrt();
            for lane in 0..32 {
                let mut y = [0f32; 4];
                for (i, yi) in y.iter_mut().enumerate() {
                    *yi = (e[lane][i] * inv) * bf16_to_f32(norm_w[lane + 32 * i]);
                }
                for half in 0..2 {
                    let pi = lane + 32 * half;
                    let inv_freq = 1.0f64 / (theta as f64).powf((2 * pi) as f64 / HEAD_DIM as f64);
                    let (s, c) = (pos as f64 * inv_freq).sin_cos();
                    let (x1, x2) = (y[half] as f64, y[half + 2] as f64);
                    x[base + pi] = f32_to_bf16((x1 * c - x2 * s) as f32);
                    x[base + pi + 64] = f32_to_bf16((x2 * c + x1 * s) as f32);
                }
            }
        }
    }
}

/// One online-softmax fold of a key (score `s`, bf16 value row `v`) into `(m, l, acc)`, in the kernel's order.
fn online_fold_host(s: f32, v: &[u16], m: &mut f32, l: &mut f32, acc: &mut [f32]) {
    let mn = (*m).max(s);
    let corr = if *m == f32::NEG_INFINITY { 0.0 } else { (*m - mn).exp() };
    let pw = if s == f32::NEG_INFINITY { 0.0 } else { (s - mn).exp() };
    *l = *l * corr + pw;
    for (a, &vi) in acc.iter_mut().zip(v) {
        *a = *a * corr + pw * bf16_to_f32(vi);
    }
    *m = mn;
}

/// Host mirror of [`dspark_block_attn`]. Per (block row, head): the score is the warp-butterfly sum of four-products-per-lane
/// dots, times `128^-0.5`; the softmax is the online fold over the context keys (paged, mapped as in the kernel) and then the block
/// keys. Returns bf16 `[block_rows, heads * 128]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_block_attn_host(
    q: &[u16],
    k_block: &[u16],
    v_block: &[u16],
    k_cache: &[u16],
    v_cache: &[u16],
    block_table: &[i32],
    slot: usize,
    ctx_len: usize,
    block_rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    swa_ring: usize,
    max_pages: usize,
    n_slots: usize,
) -> Vec<u16> {
    assert!(kv_heads > 0 && heads % kv_heads == 0 && max_pages > 0, "bad head / page shape");
    assert!(q.len() >= block_rows * heads * HEAD_DIM && k_block.len() >= block_rows * kv_heads * HEAD_DIM);
    assert!(v_block.len() >= block_rows * kv_heads * HEAD_DIM);
    let grp = heads / kv_heads;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    // The score of one (query, key) record pair: lane l holds dims 4l .. 4l + 4; the partials are summed by the warp butterfly.
    let score = |qv: &[u16], kr: &[u16]| -> f32 {
        let mut lanes = [0f32; 32];
        for (lane, sl) in lanes.iter_mut().enumerate() {
            let p = |i: usize| bf16_to_f32(qv[4 * lane + i]) * bf16_to_f32(kr[4 * lane + i]);
            *sl = p(0) + p(1) + p(2) + p(3);
        }
        warp_sum_host(lanes) * scale
    };
    let mut out = vec![0u16; block_rows * heads * HEAD_DIM];
    for j in 0..block_rows {
        for h in 0..heads {
            let g = h / grp;
            let q_pos = ctx_len + j;
            let qv = &q[(j * heads + h) * HEAD_DIM..][..HEAD_DIM];
            let (mut m, mut l) = (f32::NEG_INFINITY, 0f32);
            let mut acc = [0f32; HEAD_DIM];
            let lo = if window > 0 && q_pos >= window { q_pos - window + 1 } else { 0 };
            if slot < n_slots {
                for p in lo..ctx_len {
                    let mp = if swa_ring > 0 { p % swa_ring } else { p };
                    let pi = mp / PAGE_TOKENS;
                    if pi >= max_pages {
                        continue;
                    }
                    let page = block_table[slot * max_pages + pi];
                    if page < 0 {
                        continue;
                    }
                    let tok = (page as usize * PAGE_TOKENS + mp % PAGE_TOKENS) * kv_heads + g;
                    let kr = &k_cache[tok * HEAD_DIM..][..HEAD_DIM];
                    let vr = &v_cache[tok * HEAD_DIM..][..HEAD_DIM];
                    online_fold_host(score(qv, kr), vr, &mut m, &mut l, &mut acc);
                }
            }
            for b in 0..block_rows {
                if window > 0 && (j as i64 - b as i64) >= window as i64 {
                    continue;
                }
                let rec = (b * kv_heads + g) * HEAD_DIM;
                let kr = &k_block[rec..][..HEAD_DIM];
                let vr = &v_block[rec..][..HEAD_DIM];
                online_fold_host(score(qv, kr), vr, &mut m, &mut l, &mut acc);
            }
            for (d, &a) in acc.iter().enumerate() {
                out[(j * heads + h) * HEAD_DIM + d] = f32_to_bf16(if l > 0.0 { a / l } else { 0.0 });
            }
        }
    }
    out
}

/// Host mirror of [`mtp_rnn_pack_z`]: `[state | markov_w1[tok] | hidden | f_tap]`, with `tok` = `prev_tok` when it is in `0..vocab`, else 0.
pub fn mtp_rnn_pack_z_host(
    state: &[u16],
    prev_tok: i32,
    markov_w1: &[u16],
    hidden: &[u16],
    f_tap: &[u16],
    vocab: usize,
    rank: usize,
    hidden_size: usize,
) -> Vec<u16> {
    let tok = if prev_tok >= 0 && (prev_tok as usize) < vocab { prev_tok as usize } else { 0 };
    let mut z = Vec::with_capacity(2 * rank + 2 * hidden_size);
    z.extend_from_slice(&state[..rank]);
    z.extend_from_slice(&markov_w1[tok * rank..(tok + 1) * rank]);
    z.extend_from_slice(&hidden[..hidden_size]);
    z.extend_from_slice(&f_tap[..hidden_size]);
    z
}

/// Host mirror of [`mtp_rnn_gates`] for one row: returns `(state_next, latent)` as bf16 bits. Fp32 math, one rounding at the store.
pub fn mtp_rnn_gates_host(proj: &[u16], state: &[u16], rank: usize) -> (Vec<u16>, Vec<u16>) {
    assert!(proj.len() >= 3 * rank && state.len() >= rank);
    let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let mut next = vec![0u16; rank];
    let mut latent = vec![0u16; rank];
    for i in 0..rank {
        let g = sig(bf16_to_f32(proj[i]));
        next[i] = f32_to_bf16(g * bf16_to_f32(state[i]) + (1.0f32 - g) * bf16_to_f32(proj[rank + i]).tanh());
        latent[i] = f32_to_bf16(bf16_to_f32(proj[2 * rank + i]).tanh());
    }
    (next, latent)
}

/// Host mirror of [`copy_i32_to_slot`]: `dst_prev[0] = dst_arr[arr_index] = max(src_first, 0)`.
pub fn copy_i32_to_slot_host(src_first: i32, dst_prev: &mut i32, dst_arr: &mut [i32], arr_index: usize) {
    let v = src_first.max(0);
    *dst_prev = v;
    dst_arr[arr_index] = v;
}

#[cfg(test)]
mod dspark_tests {
    use super::*;

    /// Deterministic xorshift in (-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn bf16s(&mut self, n: usize) -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(self.next_f32())).collect()
        }
    }

    fn close(a: f32, b: f32, abs: f32, rel: f32) -> bool {
        (a - b).abs() <= abs + rel * b.abs()
    }

    #[test]
    fn rope_rmsnorm_matches_the_f64_reference_and_skips_negative_positions() {
        let (rows, heads) = (3usize, 4usize);
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let x0 = rng.bf16s(rows * heads * HEAD_DIM);
        let w = rng.bf16s(HEAD_DIM);
        let (eps, theta) = (1e-6f32, 10_000f32);
        let cases: [(Option<Vec<i32>>, usize); 2] = [(None, 7), (Some(vec![5, -1, 0]), 0)];
        for (positions, pos_base) in cases {
            let mut x = x0.clone();
            rope_rmsnorm_host(&mut x, &w, positions.as_deref(), pos_base, rows, heads, eps, theta);
            for row in 0..rows {
                let pos = match &positions {
                    Some(p) => p[row],
                    None => (pos_base + row) as i32,
                };
                for h in 0..heads {
                    let base = (row * heads + h) * HEAD_DIM;
                    if pos < 0 {
                        assert_eq!(&x[base..base + HEAD_DIM], &x0[base..base + HEAD_DIM], "a skipped row keeps its bits");
                        continue;
                    }
                    // f64 reference: RMSNorm over the head, then NeoX RoPE on the pairs (d, d + 64) at frequency 2d / 128.
                    let v: Vec<f64> = (0..HEAD_DIM).map(|d| bf16_to_f32(x0[base + d]) as f64).collect();
                    let ss: f64 = v.iter().map(|a| a * a).sum();
                    let inv = 1.0 / (ss / HEAD_DIM as f64 + eps as f64).sqrt();
                    let y: Vec<f64> = (0..HEAD_DIM).map(|d| v[d] * inv * bf16_to_f32(w[d]) as f64).collect();
                    let mut want = y.clone();
                    for d in 0..64 {
                        let freq = 1.0 / (theta as f64).powf(2.0 * d as f64 / HEAD_DIM as f64);
                        let (s, c) = (pos as f64 * freq).sin_cos();
                        want[d] = y[d] * c - y[d + 64] * s;
                        want[d + 64] = y[d + 64] * c + y[d] * s;
                    }
                    for d in 0..HEAD_DIM {
                        let got = bf16_to_f32(x[base + d]);
                        assert!(close(got, want[d] as f32, 1e-2, 1e-2), "row {row} head {h} dim {d}: {got} vs {}", want[d]);
                    }
                }
            }
        }
    }

    /// f64 reference of the block attention: full softmax over the allowed keys, each context key read through the same page map.
    #[allow(clippy::too_many_arguments)]
    fn block_attn_ref(
        q: &[u16],
        kb: &[u16],
        vb: &[u16],
        kc: &[u16],
        vc: &[u16],
        table: &[i32],
        slot: usize,
        n_slots: usize,
        ctx: usize,
        block_rows: usize,
        heads: usize,
        kv_heads: usize,
        window: usize,
        ring: usize,
        max_pages: usize,
    ) -> Vec<f32> {
        let grp = heads / kv_heads;
        let rec =
            |c: &[u16], t: usize| -> Vec<f64> { c[t * HEAD_DIM..][..HEAD_DIM].iter().map(|&u| bf16_to_f32(u) as f64).collect() };
        let mut out = vec![0f32; block_rows * heads * HEAD_DIM];
        for j in 0..block_rows {
            for h in 0..heads {
                let g = h / grp;
                let q_pos = (ctx + j) as i64;
                let qv: Vec<f64> = q[(j * heads + h) * HEAD_DIM..][..HEAD_DIM].iter().map(|&u| bf16_to_f32(u) as f64).collect();
                let dot = |k: &[f64]| -> f64 { qv.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (HEAD_DIM as f64).sqrt() };
                // (score, value) of every allowed key
                let mut keys: Vec<(f64, Vec<f64>)> = Vec::new();
                if slot < n_slots {
                    for p in 0..ctx {
                        if window > 0 && q_pos - p as i64 >= window as i64 {
                            continue;
                        }
                        let mp = if ring > 0 { p % ring } else { p };
                        if mp / PAGE_TOKENS >= max_pages {
                            continue;
                        }
                        let page = table[slot * max_pages + mp / PAGE_TOKENS];
                        if page < 0 {
                            continue;
                        }
                        let tok = (page as usize * PAGE_TOKENS + mp % PAGE_TOKENS) * kv_heads + g;
                        keys.push((dot(&rec(kc, tok)), rec(vc, tok)));
                    }
                }
                for b in 0..block_rows {
                    if window > 0 && j as i64 - b as i64 >= window as i64 {
                        continue;
                    }
                    let t = b * kv_heads + g;
                    keys.push((dot(&rec(kb, t)), rec(vb, t)));
                }
                if keys.is_empty() {
                    continue;
                }
                let m = keys.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = keys.iter().map(|k| (k.0 - m).exp()).sum();
                for d in 0..HEAD_DIM {
                    let acc: f64 = keys.iter().map(|k| (k.0 - m).exp() * k.1[d]).sum();
                    out[(j * heads + h) * HEAD_DIM + d] = (acc / denom) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn dspark_block_attn_matches_the_naive_reference_over_paged_and_ring_context() {
        // 4 pages of 256 tokens, 2 KV heads: the cache holds every record the cases touch.
        let (heads, kv_heads, block_rows, n_pages) = (4usize, 2usize, 4usize, 4usize);
        let mut rng = Rng(0x0dd5_eed5_1ce_0001);
        let q = rng.bf16s(block_rows * heads * HEAD_DIM);
        let kb = rng.bf16s(block_rows * kv_heads * HEAD_DIM);
        let vb = rng.bf16s(block_rows * kv_heads * HEAD_DIM);
        let kc = rng.bf16s(n_pages * PAGE_TOKENS * kv_heads * HEAD_DIM);
        let vc = rng.bf16s(n_pages * PAGE_TOKENS * kv_heads * HEAD_DIM);
        // slot 0 maps page 0 to -1 (no keys); slot 1 uses pages 3 and 2.
        let table: Vec<i32> = vec![-1, 1, 3, 2];
        let (n_slots, max_pages) = (2usize, 2usize);
        // (slot, ctx, window, ring): full, sliding, sliding over a 128-slot ring, a page that is -1, a slot past n_slots,
        // and a 2-key window that masks the block keys.
        let cases: [(usize, usize, usize, usize); 6] =
            [(1, 300, 0, 0), (1, 300, 64, 0), (1, 300, 64, 128), (0, 300, 0, 0), (2, 300, 0, 0), (1, 300, 2, 0)];
        for (slot, ctx, window, ring) in cases {
            let got = dspark_block_attn_host(
                &q, &kb, &vb, &kc, &vc, &table, slot, ctx, block_rows, heads, kv_heads, window, ring, max_pages, n_slots,
            );
            let want = block_attn_ref(
                &q, &kb, &vb, &kc, &vc, &table, slot, n_slots, ctx, block_rows, heads, kv_heads, window, ring, max_pages,
            );
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let gf = bf16_to_f32(g);
                assert!(close(gf, w, 5e-3, 4e-3), "slot {slot} ctx {ctx} window {window} ring {ring}: out[{i}] = {gf}, want {w}");
            }
        }
    }

    #[test]
    fn dspark_block_attn_without_context_is_the_block_only_softmax() {
        // ctx 0 and a 1-row block: one key, so the output is exactly that key's value row (bf16 round trip).
        let (heads, kv_heads) = (2usize, 1usize);
        let mut rng = Rng(77);
        let q = rng.bf16s(heads * HEAD_DIM);
        let kb = rng.bf16s(kv_heads * HEAD_DIM);
        let vb = rng.bf16s(kv_heads * HEAD_DIM);
        let got = dspark_block_attn_host(&q, &kb, &vb, &[], &[], &[], 0, 0, 1, heads, kv_heads, 0, 0, 1, 0);
        for h in 0..heads {
            for d in 0..HEAD_DIM {
                assert_eq!(got[h * HEAD_DIM + d], vb[d], "head {h} dim {d}");
            }
        }
    }

    #[test]
    fn mtp_rnn_pack_z_concatenates_and_clamps_the_token() {
        let (vocab, rank, hidden) = (5usize, 3usize, 2usize);
        let state = [11u16, 12, 13];
        let w1: Vec<u16> = (0..vocab).flat_map(|t| (0..rank).map(move |i| (100 + 10 * t + i) as u16)).collect();
        let hid = [21u16, 22];
        let ftap = [31u16, 32];
        let z = mtp_rnn_pack_z_host(&state, 2, &w1, &hid, &ftap, vocab, rank, hidden);
        assert_eq!(z, vec![11, 12, 13, 120, 121, 122, 21, 22, 31, 32]);
        // out of range (negative, or equal to vocab) reads row 0
        for bad in [-1i32, vocab as i32] {
            let z = mtp_rnn_pack_z_host(&state, bad, &w1, &hid, &ftap, vocab, rank, hidden);
            assert_eq!(&z[3..6], &[100, 101, 102], "token {bad}");
        }
    }

    #[test]
    fn mtp_rnn_gates_matches_the_f64_reference() {
        let rank = 16usize;
        let mut rng = Rng(0xfeed_beef_0042);
        let proj = rng.bf16s(3 * rank);
        let state = rng.bf16s(rank);
        let (next, latent) = mtp_rnn_gates_host(&proj, &state, rank);
        for i in 0..rank {
            let p = |k: usize| bf16_to_f32(proj[k]) as f64;
            let g = 1.0 / (1.0 + (-p(i)).exp());
            let want_next = g * bf16_to_f32(state[i]) as f64 + (1.0 - g) * p(rank + i).tanh();
            let want_lat = p(2 * rank + i).tanh();
            assert!(close(bf16_to_f32(next[i]), want_next as f32, 1e-2, 1e-2), "state_next[{i}]");
            assert!(close(bf16_to_f32(latent[i]), want_lat as f32, 1e-2, 1e-2), "latent[{i}]");
        }
    }

    #[test]
    fn copy_i32_to_slot_clamps_negatives_and_writes_the_index() {
        let mut prev = 99i32;
        let mut arr = vec![-7i32; 4];
        copy_i32_to_slot_host(-3, &mut prev, &mut arr, 2);
        assert_eq!((prev, arr.clone()), (0, vec![-7, -7, 0, -7]));
        copy_i32_to_slot_host(42, &mut prev, &mut arr, 3);
        assert_eq!((prev, arr), (42, vec![-7, -7, 0, 42]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift in (-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn bf16s(&mut self, n: usize) -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(self.next_f32())).collect()
        }
        fn f32s(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn bf16_round_trip_is_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-2.0), 0xc000);
        // 1 + 2^-8 is a tie between 1.0 and 1 + 2^-7: ties to even (1.0)
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        // 1 + 3 * 2^-8 is a tie between 1 + 2^-7 and 1 + 2^-6: ties to even (1 + 2^-6, mantissa 0x02)
        assert_eq!(f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 0x3f82);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::INFINITY)), f32::INFINITY);
    }

    #[test]
    fn softcapped_swiglu_is_the_capped_formula_with_a_raw_gate_sigmoid() {
        // g = 40: the capped factor is 4 tanh(10) ~ 4, the sigmoid sees 40 (not the capped 4): sigmoid(40) = 1.
        // A capped sigmoid would give sigmoid(4) = 0.982 and a different output.
        let g = [40.0f32, -3.0, 0.5, 1.5];
        let u = [30.0f32, 2.0, -40.0, 0.25];
        let gb: Vec<u16> = g.iter().map(|&v| f32_to_bf16(v)).collect();
        let ub: Vec<u16> = u.iter().map(|&v| f32_to_bf16(v)).collect();
        let out = softcapped_swiglu_host(&gb, &ub);
        for i in 0..4 {
            let gg = bf16_to_f32(gb[i]);
            let uu = bf16_to_f32(ub[i]);
            let want = (4.0 * (gg / 4.0).tanh()) * (1.0 / (1.0 + (-gg).exp())) * (25.0 * (uu / 25.0).tanh());
            let got = bf16_to_f32(out[i]);
            assert!(approx(got, want, 1.0 / 128.0), "i={i}: {got} vs {want}");
        }
        // the up factor saturates at 25: u = 1e4 gives 25 tanh(400) = 25, so out = (4 tanh(1/4) sigmoid(1)) * 25
        let big = softcapped_swiglu_host(&[f32_to_bf16(1.0)], &[f32_to_bf16(1.0e4)]);
        let want = (4.0 * 0.25f32.tanh()) * (1.0 / (1.0 + (-1.0f32).exp())) * 25.0;
        assert!(approx(bf16_to_f32(big[0]), want, 1.0 / 64.0), "up cap: {} vs {want}", bf16_to_f32(big[0]));
    }

    #[test]
    fn router_top8_is_the_exact_top8_of_its_own_selection_values_and_scales_to_route_scale() {
        let hidden = 96;
        let experts = 128;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let x = rng.bf16s(hidden);
        let w = rng.bf16s(experts * hidden);
        let bias = rng.f32s(experts).into_iter().map(|v| v * 0.25).collect::<Vec<f32>>();
        let (idx, wts, logits) = route_topk8_host(&x, &w, &bias, hidden, experts, 8.0);
        // picks = the top 8 of (sigmoid(own logit) + bias), by that value descending, the lower index on a tie
        let sel: Vec<f32> = logits.iter().zip(&bias).map(|(z, b)| 1.0f32 / (1.0 + (-z).exp()) + b).collect();
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap().then(a.cmp(&b)));
        let mut want: Vec<usize> = order[..TOPK].to_vec();
        let mut got: Vec<usize> = idx.to_vec();
        want.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, want, "picks differ from the exact top-8 of the router's own selection values");
        // weights: unbiased scores over their sum, times route_scale, so they sum to route_scale
        let total: f32 = wts.iter().sum();
        assert!((total - 8.0).abs() < 1e-4, "weights sum {total}");
        for k in 0..TOPK {
            let score = 1.0f32 / (1.0 + (-logits[idx[k]]).exp());
            let scores_sum: f32 = idx.iter().map(|&e| 1.0f32 / (1.0 + (-logits[e]).exp())).sum();
            let want_w = score / scores_sum * 8.0;
            assert!(approx(wts[k], want_w, 1e-5), "k={k}: {} vs {want_w}", wts[k]);
        }
    }

    #[test]
    fn router_ties_go_to_the_lower_expert_index() {
        // Every expert has the same logit (zero gate weights), so the selection value is 0.5 + bias with bias 0: the eight lowest
        // indices win.
        let hidden = 32;
        let experts = 64;
        let x = vec![f32_to_bf16(0.5); hidden];
        let w = vec![0u16; experts * hidden];
        let bias = vec![0f32; experts];
        let (idx, wts, _) = route_topk8_host(&x, &w, &bias, hidden, experts, 8.0);
        assert_eq!(idx, [0, 1, 2, 3, 4, 5, 6, 7]);
        for wv in wts {
            assert!(approx(wv, 1.0, 1e-6), "equal scores give equal weights: {wv}");
        }
    }

    #[test]
    fn message_gate_zero_projection_is_the_identity_on_h_and_matches_the_formula() {
        let hidden = 300;
        let rank = 64;
        let rows = 2;
        let mut rng = Rng(42);
        let h = rng.f32s(rows * hidden);
        let msg = rng.f32s(rows * hidden);
        let zero_down = vec![0u16; rank * 2 * hidden];
        let zero_fg = vec![0u16; hidden * rank];
        let ident = message_gate_host(&h, &msg, &zero_down, &zero_fg, &zero_fg, rows, hidden, rank, RMS_EPS);
        for (o, hv) in ident.iter().zip(&h) {
            assert_eq!(o, hv, "zero projection: tanh(0) = 0, so out = h");
        }
        // with weights, compare to the direct formula on the same gate hidden state
        let down = rng.bf16s(rank * 2 * hidden);
        let fw = rng.bf16s(hidden * rank);
        let gw = rng.bf16s(hidden * rank);
        let out = message_gate_host(&h, &msg, &down, &fw, &gw, rows, hidden, rank, RMS_EPS);
        let r = 1usize;
        let hr = &h[r * hidden..(r + 1) * hidden];
        let mr = &msg[r * hidden..(r + 1) * hidden];
        let ms = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>() / hidden as f32;
        let (ih, im) = ((ms(hr) + RMS_EPS).sqrt().recip(), (ms(mr) + RMS_EPS).sqrt().recip());
        let mut g = vec![0f32; rank];
        for (rk, gv) in g.iter_mut().enumerate() {
            let mut acc = 0f32;
            for k in 0..2 * hidden {
                let v = if k < hidden { hr[k] * ih } else { mr[k - hidden] * im };
                acc += bf16_to_f32(down[rk * 2 * hidden + k]) * v;
            }
            *gv = acc;
        }
        for j in (0..hidden).step_by(37) {
            let f: f32 = (0..rank).map(|rk| bf16_to_f32(fw[j * rank + rk]) * bf16_to_f32(f32_to_bf16(g[rk]))).sum();
            let gn: f32 = (0..rank).map(|rk| bf16_to_f32(gw[j * rank + rk]) * bf16_to_f32(f32_to_bf16(g[rk]))).sum();
            let want = (1.0 - f.tanh()) * hr[j] + gn.tanh() * mr[j];
            assert!(approx(out[r * hidden + j], want, 2e-3), "j={j}: {} vs {want}", out[r * hidden + j]);
        }
    }

    #[test]
    fn block_attn_res_single_stack_is_the_normalised_partial_and_uniform_queries_average() {
        let hidden = 320;
        let rows = 2;
        let mut rng = Rng(7);
        let partial = rng.f32s(rows * hidden);
        // kb = 0: one stacked state, so the softmax is 1 and the output is the normalised partial, for any query.
        let q = rng.f32s(2 * hidden);
        let out = block_attn_res_host(&[], &partial, &q, rows, 0, 0, 2, hidden, RMS_EPS);
        for r in 0..rows {
            let x = &partial[r * hidden..(r + 1) * hidden];
            let inv = 1.0 / ((x.iter().map(|v| v * v).sum::<f32>() / hidden as f32) + RMS_EPS).sqrt();
            for qi in 0..2 {
                for j in (0..hidden).step_by(53) {
                    let got = out[(qi * rows + r) * hidden + j];
                    assert!(approx(got, x[j] * inv, 1e-5), "row {r} q {qi} j {j}: {got} vs {}", x[j] * inv);
                }
            }
        }
        // kb = 2 with a zero query: equal scores, so the output is the mean of the three normalised states.
        let blocks = rng.bf16s(rows * 2 * hidden);
        let zq = vec![0f32; hidden];
        let out = block_attn_res_host(&blocks, &partial, &zq, rows, 2, 2, 1, hidden, RMS_EPS);
        let r = 0;
        let norm = |v: &[f32]| {
            let inv = 1.0 / ((v.iter().map(|a| a * a).sum::<f32>() / hidden as f32) + RMS_EPS).sqrt();
            v.iter().map(|a| a * inv).collect::<Vec<f32>>()
        };
        let b0: Vec<f32> = (0..hidden).map(|j| bf16_to_f32(blocks[j])).collect();
        let b1: Vec<f32> = (0..hidden).map(|j| bf16_to_f32(blocks[hidden + j])).collect();
        let (n0, n1, n2) = (norm(&b0), norm(&b1), norm(&partial[r * hidden..(r + 1) * hidden]));
        for j in (0..hidden).step_by(29) {
            let want = (n0[j] + n1[j] + n2[j]) / 3.0;
            assert!(approx(out[j], want, 1e-5), "j {j}: {} vs {want}", out[j]);
        }
    }

    #[test]
    fn block_attn_res_reads_row_stride_slots_not_the_live_count() {
        // The block buffer is [rows, slots, hidden]: a row's live block k sits at (row * slots + k) * hidden, whatever kb is.
        // A stride of kb (the old kernel) reads the wrong block for every row after the first.
        let (hidden, rows, kb, slots, nq) = (40usize, 3usize, 2usize, 16usize, 2usize);
        let mut rng = Rng(123);
        let dense = rng.bf16s(rows * kb * hidden); // [rows, kb, hidden]
        let mut padded = vec![0u16; rows * slots * hidden]; // [rows, slots, hidden]
        for r in 0..rows {
            for k in 0..kb {
                for j in 0..hidden {
                    padded[(r * slots + k) * hidden + j] = dense[(r * kb + k) * hidden + j];
                }
            }
        }
        let partial = rng.f32s(rows * hidden);
        let query = rng.f32s(nq * hidden);
        let a = block_attn_res_host(&dense, &partial, &query, rows, kb, kb, nq, hidden, RMS_EPS);
        let b = block_attn_res_host(&padded, &partial, &query, rows, kb, slots, nq, hidden, RMS_EPS);
        assert_eq!(a, b, "blocks are read at the storage stride (slots), not at kb");
    }

    #[test]
    fn block_attn_res_scores_use_hidden_to_the_minus_half() {
        // A random query over three stacked states: the softmax depends on the scale, so a wrong hidden^-0.5 fails here
        // (the zero-query and single-state cases above do not see it).
        let (hidden, kb, nq) = (48usize, 2usize, 2usize);
        let mut rng = Rng(77);
        let blocks = rng.bf16s(kb * hidden);
        let partial = rng.f32s(hidden);
        let query = rng.f32s(nq * hidden);
        let got = block_attn_res_host(&blocks, &partial, &query, 1, kb, kb, nq, hidden, RMS_EPS);
        let states: Vec<Vec<f64>> = (0..kb + 1)
            .map(|k| {
                let v: Vec<f64> = if k < kb {
                    (0..hidden).map(|j| bf16_to_f32(blocks[k * hidden + j]) as f64).collect()
                } else {
                    partial.iter().map(|&a| a as f64).collect()
                };
                let inv = 1.0 / ((v.iter().map(|a| a * a).sum::<f64>() / hidden as f64) + RMS_EPS as f64).sqrt();
                v.iter().map(|a| a * inv).collect()
            })
            .collect();
        for q in 0..nq {
            let scores: Vec<f64> = states
                .iter()
                .map(|n| (0..hidden).map(|j| query[q * hidden + j] as f64 * n[j]).sum::<f64>() / (hidden as f64).sqrt())
                .collect();
            let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
            let es: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let den: f64 = es.iter().sum();
            for j in (0..hidden).step_by(7) {
                let want: f64 = (0..kb + 1).map(|k| es[k] / den * states[k][j]).sum();
                let g = got[q * hidden + j] as f64;
                assert!((g - want).abs() < 1e-4 * (1.0 + want.abs()), "q {q} j {j}: {g} vs {want}");
            }
        }
    }

    fn sconv_static_ref(x: &[f32], w: &[f32], t: usize, c: usize) -> Vec<f32> {
        // out[t, ch] = (sum_k w[ch, k] * x[t - 3 + k] + x[t]) / sqrt(5), x zero before the start (the causal conv1d definition)
        let mut out = vec![0f32; t * c];
        for ti in 0..t {
            for ch in 0..c {
                let mut acc = 0f32;
                for k in 0..SCONV_W {
                    let src = ti as isize - (SCONV_W as isize - 1) + k as isize;
                    if src >= 0 {
                        acc += w[ch * SCONV_W + k] * x[src as usize * c + ch];
                    }
                }
                out[ti * c + ch] = (acc + x[ti * c + ch]) / 5f32.sqrt();
            }
        }
        out
    }

    #[test]
    fn sconv_static_matches_the_causal_conv_definition_and_is_chunk_invariant() {
        let (t, c) = (11, 24);
        let mut rng = Rng(11);
        let xf = rng.f32s(t * c);
        let wf = rng.f32s(c * SCONV_W);
        let x: Vec<u16> = xf.iter().map(|&v| f32_to_bf16(v)).collect();
        let w: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
        let xr: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
        let wr: Vec<f32> = w.iter().map(|&b| bf16_to_f32(b)).collect();
        let want = sconv_static_ref(&xr, &wr, t, c);
        let mut state = vec![0u16; 3 * c];
        let got = sconv_static_host(&x, &w, &mut state, 1, t, c);
        for i in 0..t * c {
            assert!(approx(bf16_to_f32(got[i]), want[i], 1e-2), "i={i}: {} vs {}", bf16_to_f32(got[i]), want[i]);
        }
        // two chunks with the carried state give the same bits as one chunk
        let mut st2 = vec![0u16; 3 * c];
        let a = sconv_static_host(&x[..5 * c], &w, &mut st2, 1, 5, c);
        let b = sconv_static_host(&x[5 * c..], &w, &mut st2, 1, t - 5, c);
        let mut chunked = a;
        chunked.extend(b);
        assert_eq!(chunked, got, "chunked and whole outputs must match bit for bit");
        assert_eq!(st2, state, "the carried state must match");
    }

    #[test]
    fn sconv_dynamic_matches_the_dynamic_definition_and_is_chunk_invariant() {
        let (t, c, heads) = (9, 16, 4);
        let mut rng = Rng(13);
        let x: Vec<u16> = rng.bf16s(t * c);
        let dynw: Vec<u16> = rng.bf16s(t * heads * SCONV_W);
        let sw: Vec<u16> = rng.bf16s(SCONV_W * c);
        let xr: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
        let hd = c / heads;
        // direct: out[t, ch] = (sum_{lag} (sw[lag, ch] + dyn[t, head(ch), lag]) * x[t - lag, ch] + x[t, ch]) / 3
        let mut want = vec![0f32; t * c];
        for ti in 0..t {
            for ch in 0..c {
                let mut acc = 0f32;
                for lag in 0..SCONV_W {
                    if ti >= lag {
                        let wv = bf16_to_f32(sw[lag * c + ch]) + bf16_to_f32(dynw[(ti * heads + ch / hd) * SCONV_W + lag]);
                        acc += wv * xr[(ti - lag) * c + ch];
                    }
                }
                want[ti * c + ch] = (acc + xr[ti * c + ch]) / 3.0;
            }
        }
        let mut state = vec![0u16; 3 * c];
        let got = sconv_dynamic_host(&x, &dynw, &sw, &mut state, 1, t, c, heads);
        for i in 0..t * c {
            assert!(approx(bf16_to_f32(got[i]), want[i], 1e-2), "i={i}: {} vs {}", bf16_to_f32(got[i]), want[i]);
        }
        let mut st2 = vec![0u16; 3 * c];
        let mut chunked = sconv_dynamic_host(&x[..4 * c], &dynw[..4 * heads * SCONV_W], &sw, &mut st2, 1, 4, c, heads);
        chunked.extend(sconv_dynamic_host(&x[4 * c..], &dynw[4 * heads * SCONV_W..], &sw, &mut st2, 1, t - 4, c, heads));
        assert_eq!(chunked, got, "chunked and whole outputs must match bit for bit");
        assert_eq!(st2, state);
    }

    #[test]
    fn sconv_rollback_window_restores_the_state_after_every_keep_bit_for_bit() {
        // A speculative round of `rows` tokens: save the window, run the whole round (the live state moves on), then rewind to
        // `keep`. The rewound state must equal the state a run of exactly `keep` tokens leaves, for static and dynamic taps.
        let rows = SCONV_SAVE_MAX_ROWS;
        for (c, heads) in [(8usize, 4usize), (5, 5)] {
            let mut rng = Rng(31 + c as u64);
            let x: Vec<u16> = rng.bf16s(rows * c);
            let st0: Vec<u16> = rng.bf16s(3 * c);
            let w: Vec<u16> = rng.bf16s(c * SCONV_W);
            let dynw: Vec<u16> = rng.bf16s(rows * heads * SCONV_W);
            let sw: Vec<u16> = rng.bf16s(SCONV_W * c);
            let hist = sconv_save_window_host(&st0, &x, rows, c);
            assert_eq!(&hist[..3 * c], &st0[..], "window starts with the state rows");
            assert_eq!(&hist[3 * c..], &x[..], "window continues with the x rows");
            for keep in 0..=rows {
                let mut want = st0.clone();
                sconv_static_host(&x[..keep * c], &w, &mut want, 1, keep, c);
                let mut live = st0.clone();
                sconv_static_host(&x, &w, &mut live, 1, rows, c);
                sconv_rewind_host(&hist, &mut live, c, keep);
                assert_eq!(live, want, "static c={c} keep={keep}");

                let mut want = st0.clone();
                sconv_dynamic_host(&x[..keep * c], &dynw[..keep * heads * SCONV_W], &sw, &mut want, 1, keep, c, heads);
                let mut live = st0.clone();
                sconv_dynamic_host(&x, &dynw, &sw, &mut live, 1, rows, c, heads);
                sconv_rewind_host(&hist, &mut live, c, keep);
                assert_eq!(live, want, "dynamic c={c} keep={keep}");
            }
        }
    }

    #[test]
    fn logit_softcap_caps_the_real_columns_and_masks_the_tail() {
        let stride = 8;
        let valid = 5;
        let mut logits: Vec<f32> = (0..2 * stride).map(|i| (i as f32 - 6.0) * 40.0).collect();
        let before = logits.clone();
        logit_softcap_host(&mut logits, stride, valid, FINAL_LOGIT_SOFTCAP);
        for r in 0..2 {
            for col in 0..stride {
                let i = r * stride + col;
                if col < valid {
                    let want = FINAL_LOGIT_SOFTCAP * (before[i] / FINAL_LOGIT_SOFTCAP).tanh();
                    assert!(approx(logits[i], want, 1e-6), "col {col}: {} vs {want}", logits[i]);
                    assert!(logits[i].abs() < FINAL_LOGIT_SOFTCAP, "bounded by the cap");
                } else {
                    assert_eq!(logits[i], f32::NEG_INFINITY, "padded tail masked to -inf");
                }
            }
        }
        // small logits are nearly unchanged: 30 tanh(x / 30) ~ x for |x| << 30
        let mut small = vec![0.5f32];
        logit_softcap_host(&mut small, 1, 1, FINAL_LOGIT_SOFTCAP);
        assert!((small[0] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn qk_l2_clip_clips_to_the_threshold_and_applies_the_log_scale() {
        let (heads, dim) = (2, 16);
        let thr = 3.0f32;
        // vector 0 has norm 4 (clipped to 3); vector 1 has norm 0.5 (unchanged, bf16-rounded)
        let mut x = vec![0f32; heads * dim];
        x[0] = 4.0;
        x[1] = 0.0;
        x[dim] = 0.5;
        let xb: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
        let out = qk_l2_clip_host(&xb, None, None, 1, heads, dim, thr, None);
        let o0 = bf16_to_f32(out[0]);
        assert!(approx(o0, 3.0, 1e-2), "clipped to threshold: {o0}");
        assert!(approx(bf16_to_f32(out[dim]), 0.5, 1e-2), "short vector unchanged");
        // log scale: tau = 1 + 0.1 ln(max((pos+1)/8192, 1)): at pos 16383 the ratio is 2, tau = 1 + 0.1 ln 2
        let pos = [16383i32];
        let out_l = qk_l2_clip_host(&xb, None, Some(&pos), 1, heads, dim, thr, Some((0.1, 8192.0)));
        let tau = 1.0 + 0.1 * 2f32.ln();
        assert!(approx(bf16_to_f32(out_l[dim]), 0.5 * tau, 1e-2), "log scale on a short vector");
        // below the floor the log scale is 1
        let pos0 = [100i32];
        let out0 = qk_l2_clip_host(&xb, None, Some(&pos0), 1, heads, dim, thr, Some((0.1, 8192.0)));
        assert!(approx(bf16_to_f32(out0[dim]), 0.5, 1e-2));
    }

    #[test]
    fn rmsnorm_rows_are_independent_of_the_batch() {
        let (rows, dim) = (5, 264);
        let mut rng = Rng(99);
        let x = rng.bf16s(rows * dim);
        let g = rng.bf16s(dim);
        let all = rmsnorm_host(&x, &g, rows, dim, RMS_EPS);
        for r in 0..rows {
            let one = rmsnorm_host(&x[r * dim..(r + 1) * dim], &g, 1, dim, RMS_EPS);
            assert_eq!(&all[r * dim..(r + 1) * dim], &one[..], "row {r} must be bit-identical alone and in the batch");
        }
        let unw = unweighted_rmsnorm_host(&x, rows, dim, RMS_EPS);
        let ones = vec![f32_to_bf16(1.0); dim];
        assert_eq!(unw, rmsnorm_host(&x, &ones, rows, dim, RMS_EPS), "gamma of ones is the unweighted norm");
    }

    #[test]
    fn q4_record_round_trip_is_within_the_e2m1_step_and_the_tie_rule_holds() {
        let mut rng = Rng(5);
        let x: Vec<f32> = rng.f32s(HEAD_DIM).into_iter().map(|v| v * 3.0).collect();
        let xb: Vec<f32> = x.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let rec = q4_encode(&xb);
        let dec = q4_decode(&rec);
        for g in 0..HEAD_DIM / 32 {
            let grp = &xb[g * 32..(g + 1) * 32];
            let amax = grp.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = 2f32.powi(rec[64 + g] as i32 - 127);
            // |x / 2^e| <= 6 by construction, so the step is at most 2 * scale (between 4 and 6) and the error at most scale
            assert!(amax <= 6.0 * scale + 1e-30, "group {g}: amax {amax} vs scale {scale}");
            for k in 0..32 {
                let err = (dec[g * 32 + k] - grp[k]).abs();
                assert!(err <= scale + 1e-30, "group {g} dim {k}: error {err} > one scale unit {scale}");
            }
        }
        // a value exactly at a midpoint takes the lower code: 0.25 -> 0, 0.75 -> 1 (scaled by 2^0 with amax 6 -> scale 1)
        let mut probe = vec![0f32; HEAD_DIM];
        probe[0] = 6.0;
        probe[1] = 0.25;
        probe[2] = 0.75;
        probe[3] = -1.25;
        let d = q4_decode(&q4_encode(&probe));
        assert_eq!(d[1], 0.0, "0.25 is a tie between 0 and 0.5: the lower code wins");
        assert_eq!(d[2], 0.5, "0.75 is a tie between 0.5 and 1: the lower code wins");
        assert_eq!(d[3], -1.0, "-1.25 is a tie between 1 and 1.5: the lower code wins");
        assert_eq!(d[0], 6.0);
    }

    #[test]
    fn attention_online_mirror_matches_the_two_pass_formula_with_window_sink_bias_and_gate() {
        let heads_dim = HEAD_DIM;
        let extent = 64;
        let window = 40usize;
        let mut rng = Rng(2026);
        let p = 90usize;
        let keys_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..heads_dim).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
        let vals_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..heads_dim).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
        let q: Vec<f32> = (0..heads_dim).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 2.0))).collect();
        let rel: Vec<f32> = (0..D_REL).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect();
        let rel_proj: Vec<f32> = (0..D_REL * extent).map(|_| rng.next_f32()).collect();
        let gate: Vec<f32> = (0..heads_dim).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 3.0))).collect();
        let keys = |j: usize| keys_all[j].clone();
        let vals = |j: usize| vals_all[j].clone();
        let row = AttnRowHost {
            q: &q,
            rel: &rel,
            sink: 0.7,
            gate: &gate,
            p,
            window,
            extent,
            scale: 128f32.powf(-0.5),
            rel_proj: &rel_proj,
            keys: &keys,
            vals: &vals,
        };
        let a = attn_row_naive_host(&row);
        let b = attn_row_online_host(&row);
        for d in 0..HEAD_DIM {
            assert!(approx(a[d], b[d], 1e-3), "d={d}: naive {} vs online {}", a[d], b[d]);
        }
        // the window is real: the same row with the full context differs
        let full = AttnRowHost { window: 0, ..row };
        let c = attn_row_naive_host(&full);
        assert!((0..HEAD_DIM).any(|d| (a[d] - c[d]).abs() > 1e-4), "a sliding window must change the output");
    }

    #[test]
    fn attention_shape_rules_refuse_bad_shapes() {
        let good = AttnShape {
            rows: 1,
            heads: 24,
            kv_heads: 8,
            window: 1024,
            kv_fmt: KvFmt::Bf16,
            max_pages: 4,
            extent: 1024,
            scale: 128f32.powf(-0.5),
        };
        assert!(good.check().is_ok());
        assert!(AttnShape { heads: 25, ..good }.check().is_err(), "heads must be a multiple of kv_heads");
        assert!(AttnShape { max_pages: 0, ..good }.check().is_err());
        assert!(AttnShape { scale: 0.0, ..good }.check().is_err());
        assert_eq!(KvFmt::Q4.page_bytes(8), PAGE_TOKENS * 8 * Q4_RECORD_BYTES);
        assert_eq!(KvFmt::Bf16.page_bytes(8), PAGE_TOKENS * 8 * HEAD_DIM * 2);
    }

    #[test]
    fn mtp_rnn_step_concatenates_state_markov_hidden_and_frnn_in_that_order() {
        // z = [state (R) | markov_w1[prev] (R) | hidden (H) | f_rnn (H)] (sglang `rnn_inputs`). proj_w selects one column of z
        // for each of the first four latent outputs, one probe in each segment; latent = tanh(pre), so latent[r] must be
        // tanh(z[probe_r]). A swapped segment or a wrong offset changes a probed value.
        let (rank, hidden, vocab, prev) = (4usize, 8usize, 10usize, 3i32);
        let zin = 2 * rank + 2 * hidden;
        let state: Vec<u16> = (0..rank).map(|i| f32_to_bf16(0.1 * (i as f32 + 1.0))).collect();
        let w1: Vec<u16> = (0..vocab * rank).map(|i| f32_to_bf16(0.05 * ((i % 17) as f32) - 0.3)).collect();
        let hid: Vec<u16> = (0..hidden).map(|i| f32_to_bf16(0.07 * i as f32 - 0.2)).collect();
        let fr: Vec<u16> = (0..hidden).map(|i| f32_to_bf16(0.11 * i as f32 - 0.4)).collect();
        let probes = [2usize, rank + 1, 2 * rank + 3, 2 * rank + hidden + 5];
        let mut w = vec![0u16; 3 * rank * zin];
        for (r, &col) in probes.iter().enumerate() {
            w[(2 * rank + r) * zin + col] = f32_to_bf16(1.0);
        }
        let mut z = vec![0f32; zin];
        for i in 0..rank {
            z[i] = bf16_to_f32(state[i]);
            z[rank + i] = bf16_to_f32(w1[prev as usize * rank + i]);
        }
        for i in 0..hidden {
            z[2 * rank + i] = bf16_to_f32(hid[i]);
            z[2 * rank + hidden + i] = bf16_to_f32(fr[i]);
        }
        let (_, latent) = mtp_rnn_step_host(&state, &[prev], &w1, &hid, &fr, &w, None, 1, vocab, rank, hidden);
        for (r, &col) in probes.iter().enumerate() {
            assert_eq!(latent[r], f32_to_bf16(z[col].tanh()), "latent {r} must read z[{col}]");
        }
    }

    #[test]
    fn mix_rmsnorm_one_hot_alpha_is_that_tap_normalised_and_uniform_alpha_averages() {
        let (taps, hidden) = (4usize, 512usize);
        let x: Vec<u16> = (0..taps * hidden).map(|i| f32_to_bf16(((i % 13) as f32) * 0.25 - 1.0 + (i / hidden) as f32)).collect();
        let gamma: Vec<u16> = (0..hidden).map(|h| f32_to_bf16(1.0 + (h % 3) as f32 * 0.5)).collect();
        for t in 0..taps {
            let mut alpha = vec![0u16; taps];
            alpha[t] = f32_to_bf16(1.0);
            let got = mix_rmsnorm_host(&x, &alpha, &gamma, 1, taps, hidden, 1e-6);
            let want = rmsnorm_host(&x[t * hidden..(t + 1) * hidden], &gamma, 1, hidden, 1e-6);
            assert_eq!(got, want, "one-hot alpha at tap {t} is that tap's RMSNorm");
        }
        // every tap equal to t + 1: the mix with alpha = 1/4 is 2.5 everywhere, and rms-normalising a constant row gives gamma
        let flat: Vec<u16> = (0..taps * hidden).map(|i| f32_to_bf16((i / hidden) as f32 + 1.0)).collect();
        let quarter = vec![f32_to_bf16(0.25); taps];
        for v in mix_rmsnorm_host(&flat, &quarter, &vec![f32_to_bf16(1.0); hidden], 1, taps, hidden, 1e-6) {
            assert!(approx(bf16_to_f32(v), 1.0, 1e-2), "uniform alpha: {}", bf16_to_f32(v));
        }
    }

    #[test]
    fn mix_rmsnorm_rows_are_independent_of_the_batch() {
        let (rows, taps, hidden) = (3usize, 4usize, 256usize);
        let x: Vec<u16> = (0..rows * taps * hidden).map(|i| f32_to_bf16(((i * 7) % 29) as f32 * 0.1 - 1.0)).collect();
        let alpha: Vec<u16> = [0.1f32, 0.2, 0.3, 0.4].iter().map(|&a| f32_to_bf16(a)).collect();
        let gamma: Vec<u16> = (0..hidden).map(|h| f32_to_bf16(0.5 + (h % 5) as f32 * 0.25)).collect();
        let batch = mix_rmsnorm_host(&x, &alpha, &gamma, rows, taps, hidden, 1e-6);
        for r in 0..rows {
            let alone = mix_rmsnorm_host(&x[r * taps * hidden..(r + 1) * taps * hidden], &alpha, &gamma, 1, taps, hidden, 1e-6);
            assert_eq!(&batch[r * hidden..(r + 1) * hidden], &alone[..], "row {r} is the same bits alone and in the batch");
        }
    }

    #[test]
    fn mtp_rnn_step_saturated_gates_keep_or_replace_the_state() {
        // proj_w = 0 and proj_b drives the gate: a large positive gate keeps the state, a large negative one takes the candidate.
        let (rank, hidden, vocab) = (4usize, 8usize, 10usize);
        let zin = 2 * rank + 2 * hidden;
        let w = vec![0u16; 3 * rank * zin];
        let mut b = vec![0u16; 3 * rank];
        for x in b.iter_mut().take(rank) {
            *x = f32_to_bf16(30.0); // gate -> 1
        }
        for r in 0..rank {
            b[rank + r] = f32_to_bf16(0.0); // candidate -> tanh(0) = 0
        }
        let state = vec![f32_to_bf16(0.5); rank];
        let (keep, _) = mtp_rnn_step_host(
            &state,
            &[3],
            &vec![0u16; vocab * rank],
            &vec![0u16; hidden],
            &vec![0u16; hidden],
            &w,
            Some(&b),
            1,
            vocab,
            rank,
            hidden,
        );
        for s in keep {
            assert!(approx(bf16_to_f32(s), 0.5, 1e-2), "gate 1 keeps the state: {}", bf16_to_f32(s));
        }
        for x in b.iter_mut().take(rank) {
            *x = f32_to_bf16(-30.0); // gate -> 0
        }
        let (take, latent) = mtp_rnn_step_host(
            &state,
            &[3],
            &vec![0u16; vocab * rank],
            &vec![0u16; hidden],
            &vec![0u16; hidden],
            &w,
            Some(&b),
            1,
            vocab,
            rank,
            hidden,
        );
        for s in take {
            assert!(bf16_to_f32(s).abs() < 1e-6, "gate 0 takes the candidate (0): {}", bf16_to_f32(s));
        }
        for l in latent {
            assert!(bf16_to_f32(l).abs() < 1e-6, "tanh(0) latent");
        }
    }

    #[test]
    fn attention_window_and_relative_extent_boundaries_are_exact() {
        // Independent restatement of the rule: visible keys are p - window < j <= p (all j <= p for window 0), and the rel bias
        // applies only for p - j < extent. Checked at a window (10 < extent + 1, so the extent edge is not reached) and at full
        // attention (where distances reach the extent edge exactly, dist == extent is the first zero-bias distance).
        let extent = 16usize;
        let p = 40usize;
        let mut rng = Rng(3);
        let keys_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
        let vals_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
        let q: Vec<f32> = (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 2.0))).collect();
        let rel: Vec<f32> = (0..D_REL).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 4.0))).collect();
        let rel_proj: Vec<f32> = (0..D_REL * extent).map(|_| rng.next_f32() * 3.0).collect();
        let gate: Vec<f32> = (0..HEAD_DIM).map(|_| 0.0).collect();
        let sink = 0.3f32;
        let scale = 128f32.powf(-0.5);
        for window in [10usize, 0] {
            // brute force: logits in a flat list (sink first), softmax, weighted values (the sink has no value)
            let lo = if window > 0 { p + 1 - window } else { 0 };
            let mut logits = vec![sink as f64];
            let mut vis = Vec::new();
            for (j, key) in keys_all[lo..=p].iter().enumerate().map(|(i, key)| (lo + i, key)) {
                let dot: f64 = (0..HEAD_DIM).map(|d| q[d] as f64 * key[d] as f64).sum();
                let dist = p - j;
                let mut s = dot * scale as f64;
                if dist < extent {
                    s += (0..D_REL).map(|d| rel[d] as f64 * rel_proj[d * extent + dist] as f64).sum::<f64>();
                }
                logits.push(s);
                vis.push(j);
            }
            let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
            let es: Vec<f64> = logits.iter().map(|s| (s - mx).exp()).collect();
            let den: f64 = es.iter().sum();
            let want: Vec<f64> = (0..HEAD_DIM)
                .map(|d| vis.iter().enumerate().map(|(i, &j)| es[i + 1] / den * vals_all[j][d] as f64).sum::<f64>())
                .collect();
            let keys = |j: usize| keys_all[j].clone();
            let vals = |j: usize| vals_all[j].clone();
            let row = AttnRowHost {
                q: &q,
                rel: &rel,
                sink,
                gate: &gate,
                p,
                window,
                extent,
                scale,
                rel_proj: &rel_proj,
                keys: &keys,
                vals: &vals,
            };
            let got = attn_row_naive_host(&row);
            // gate = 0 gives sigmoid(0) = 0.5 on every output
            for d in 0..HEAD_DIM {
                let w = want[d] * 0.5;
                assert!((got[d] as f64 - w).abs() <= 5e-3 * (1.0 + w.abs()), "window {window} d {d}: {} vs {w}", got[d]);
            }
        }
    }

    #[test]
    fn attention_sink_dominated_row_outputs_zero() {
        // p = 0 with window 1: one visible key (itself) scoring 0; a sink logit of 50 takes all the mass, and the sink has a zero value
        let extent = 8;
        let rel_proj = vec![0f32; D_REL * extent];
        let q = vec![0f32; HEAD_DIM];
        let rel = vec![0f32; D_REL];
        let gate = vec![0f32; HEAD_DIM];
        let k = |_: usize| vec![0f32; HEAD_DIM];
        let v = |_: usize| vec![1f32; HEAD_DIM];
        let row = AttnRowHost {
            q: &q,
            rel: &rel,
            sink: 50.0,
            gate: &gate,
            p: 0,
            window: 1,
            extent,
            scale: 1.0,
            rel_proj: &rel_proj,
            keys: &k,
            vals: &v,
        };
        let out = attn_row_online_host(&row);
        // the key scores 0, the sink 50: the output is ~ 0 (the sink has a zero value) times sigmoid(0) = 0.5 -> 0 * 0.5 = 0
        assert!(out.iter().all(|x| x.abs() < 1e-6), "sink-dominated row outputs ~0: {}", out[0]);
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn split_plan_cuts_every_split_row_into_slices_that_cover_its_keys_once() {
        assert_eq!(split_plan(0), (0, 0));
        for len in 1..=40_000usize {
            let (n, chunk) = split_plan(len);
            assert!((1..=SPLIT_MAX).contains(&n), "len {len}: {n} slices");
            assert_eq!(n, len.div_ceil(SPLIT_MIN_LEN).min(SPLIT_MAX), "len {len}: the kernels' split count");
            assert!(n * chunk >= len, "len {len}: {n} slices of {chunk} keys do not reach {len}");
            assert!((n - 1) * chunk < len, "len {len}: the last slice would be empty");
        }
        // a split-path row (more than SPLIT_MIN_LEN keys) has at least two slices, up to the cap
        assert_eq!(split_plan(SPLIT_MIN_LEN + 1).0, 2);
        assert_eq!(split_plan(9483).0, SPLIT_MAX);
    }

    #[test]
    fn split_scratch_is_three_planes_per_row_head_and_slice() {
        // 2 rows of 24 heads: m and l are one f32 per (row, head, slice), acc is 128 of them
        assert_eq!(attn_split_bytes(2, 24), 2 * 24 * 32 * (2 + 128) * 4);
        assert_eq!(attn_split_bytes(0, 24), 0);
    }

    /// The split pair's mirror agrees with the single-pass mirror on long rows, full and sliding, with the sink, the rel bias and the
    /// gate. The two differ only by the reassociated softmax sum, so the bf16 outputs may differ by one ulp at a rounding boundary.
    #[test]
    fn split_row_mirror_matches_the_single_pass_row_on_long_rows() {
        let extent = 1024;
        for (p, window) in
            [(256usize, 0usize), (300, 0), (1023, 0), (2500, 0), (9000, 0), (300, 1024), (1500, 1024), (9482, 1024)]
        {
            let mut rng = Rng(1000 + p as u64 + window as u64);
            let keys_all: Vec<Vec<f32>> =
                (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
            let vals_all: Vec<Vec<f32>> =
                (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect()).collect();
            let q: Vec<f32> = (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 2.0))).collect();
            let rel: Vec<f32> = (0..D_REL).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32()))).collect();
            let rel_proj: Vec<f32> = (0..D_REL * extent).map(|_| rng.next_f32() * 0.25).collect();
            let gate: Vec<f32> = (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.next_f32() * 3.0))).collect();
            let keys = |j: usize| keys_all[j].clone();
            let vals = |j: usize| vals_all[j].clone();
            let row = AttnRowHost {
                q: &q,
                rel: &rel,
                sink: 0.7,
                gate: &gate,
                p,
                window,
                extent,
                scale: (HEAD_DIM as f32).powf(-0.5),
                rel_proj: &rel_proj,
                keys: &keys,
                vals: &vals,
            };
            let single = attn_row_online_host(&row);
            let split = attn_row_split_host(&row);
            for d in 0..HEAD_DIM {
                let (a, b) = (split[d], single[d]);
                assert!((a - b).abs() <= 0.02 * b.abs().max(1e-3), "p {p} window {window} d {d}: split {a} vs single-pass {b}");
            }
        }
    }

    /// The window and the sink: a long sliding row whose visible keys all sit in the last slices still normalises over the sink, and a
    /// row whose visible keys all have unallocated pages (no mass) reduces to the sink alone (zero value, so zero output).
    #[test]
    fn split_row_mirror_with_a_sink_dominated_long_row_outputs_zero() {
        let extent = 8;
        let rel_proj = vec![0f32; D_REL * extent];
        let q = vec![0f32; HEAD_DIM];
        let rel = vec![0f32; D_REL];
        let gate = vec![0f32; HEAD_DIM];
        let k = |_: usize| vec![0f32; HEAD_DIM];
        let v = |_: usize| vec![1f32; HEAD_DIM];
        let row = AttnRowHost {
            q: &q,
            rel: &rel,
            sink: 60.0,
            gate: &gate,
            p: 700,
            window: 0,
            extent,
            scale: 1.0,
            rel_proj: &rel_proj,
            keys: &k,
            vals: &v,
        };
        let out = attn_row_split_host(&row);
        assert!(out.iter().all(|x| x.abs() < 1e-6), "a sink-dominated long row outputs ~0: {}", out[0]);
    }

    /// The two-stage top-k returns the single-CTA kernel's (ids, vals) bit for bit: ties, -0 / +0, -inf, NaN (never picked), a
    /// row with fewer finite values than k (padded with (valid, -inf)), and columns past `valid` (never read).
    #[test]
    fn topk_two_stage_matches_the_single_cta_kernel_bit_for_bit() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &(valid, k) in &[(200_058usize, 1usize), (200_058, 16), (200_058, 64), (TOPK_FAST_MIN_COLS, 64), (4_999, 16)] {
            for case in 0..3 {
                let stride = valid + 37;
                let row: Vec<f32> = (0..stride)
                    .map(|c| {
                        let x = rng.next_f32();
                        match case {
                            // many exact ties: quarter steps in [-4, 4]
                            0 => (x * 16.0).round() / 4.0,
                            // ties plus specials: NaN, -inf, -0, +0, subnormals
                            1 => match ((x + 1.0) * 500.0) as u32 % 100 {
                                0 => f32::NAN,
                                1 => f32::NEG_INFINITY,
                                2 => -0.0,
                                3 => 0.0,
                                4 => -1.0e-40,
                                _ => (x * 8.0).round() / 2.0,
                            },
                            // almost everything NaN: fewer finite candidates than k
                            _ => {
                                if c == 7 || c == valid / 2 || c == valid - 1 {
                                    x
                                } else {
                                    f32::NAN
                                }
                            }
                        }
                    })
                    .collect();
                let (ri, rv) = topk_f32_ref_host(&row, valid, k);
                let (fi, fv) = topk_f32_two_stage_host(&row, valid, k);
                assert_eq!(ri, fi, "ids differ: valid={valid} k={k} case={case}");
                let rb: Vec<u32> = rv.iter().map(|v| v.to_bits()).collect();
                let fb: Vec<u32> = fv.iter().map(|v| v.to_bits()).collect();
                assert_eq!(rb, fb, "vals differ: valid={valid} k={k} case={case}");
                if case == 0 {
                    assert!(ri.iter().all(|&i| (i as usize) < valid), "case 0 has finite values for every pick");
                }
            }
        }
    }
}
