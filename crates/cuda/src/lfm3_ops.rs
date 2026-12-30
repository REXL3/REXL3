//! LFM3-1.7B / LFM3-VL-2B custom ops (kernels in `csrc/lfm3_ops.cu`).
//!
//! Wrappers: [`rmsnorm`], [`rmsnorm_add`], [`conv7_forward`], [`conv7_rewind`], [`conv7_tree`], [`conv7_commit_path`],
//! [`conv7_commit_path_all`], [`qk_rope_kv_write`], [`gqa_attn`], [`gqa_attn_tree_mma`], [`kv_commit_path`],
//! [`kv_commit_path_all`],
//! [`attn_head_gate`], [`vision_conv2d`],
//! [`vision_qk_axial_rope`], [`vision_bidir_attn`], [`layernorm_gelu`] (plus [`layernorm`] and [`gelu`]). Each launches on
//! the given stream and returns without synchronising; buffers are checked for size and a bad shape is `CudaError(1)`.
//!
//! Host mirrors (`pub mod cpu`, pure Rust, no device): the same arithmetic in the same order as the kernels (fp32, one bf16
//! rounding where the kernel rounds, the warp / block reduction order of `lfm3_ops.cu`). `crates/cuda/tests/lfm3_exact.rs`
//! proves the contract on the mirrors: row invariance, the zero-tail partial RoPE, tree conv == per-path serial conv and
//! tree attention == per-path serial attention bit for bit (full and sliding), the head gate, and the vision ops.
//!
//! Contract (docs/models/lfm3/INTERFACES.md §6): hidden 2048, 16 query / 4 KV heads of 128, conv width 7 with a 6-row
//! state, norm eps 1e-5 raw gamma (no `1 + w`), full_attention zero-tail partial RoPE (32 pairs, theta 1e6), sliding
//! full NeoX RoPE (64 pairs, theta 1e4) with window 256 over a 512-token ring, vision 16Q/8KV of 64, axial 2D RoPE theta
//! 1e6, projector LayerNorm eps 1e-6 + exact GELU.
#![allow(clippy::too_many_arguments)]

use crate::exl3_linear::Exl3Weights;
use crate::rt::{CudaError, DevBuf, Stream};
use std::sync::OnceLock;

/// Text hidden size.
pub const HIDDEN: usize = 2048;
/// Query heads of the text attention layers.
pub const HEADS: usize = 16;
/// KV heads of the text attention layers.
pub const KV_HEADS: usize = 4;
/// Head dim of the text attention layers.
pub const HEAD_DIM: usize = 128;
/// Short-conv taps (`config.conv_L_cache`).
pub const CONV_K: usize = 7;
/// Short-conv decode state rows per channel (`conv_L_cache - 1`).
pub const CONV_STATE: usize = 6;
/// Tokens per full-attention KV page.
pub const PAGE_TOKENS: usize = 256;
/// Tokens in the sliding-attention ring (`pos % 512`).
pub const RING_TOKENS: usize = 512;
/// Sliding-attention window (`config.sliding_window`).
pub const SLIDING_WINDOW: usize = 256;
/// Text norm eps (`config.norm_eps`).
pub const RMS_EPS: f32 = 1e-5;
/// `full_attention` RoPE theta.
pub const FULL_THETA: f32 = 1e6;
/// `sliding_attention` RoPE theta.
pub const SLIDING_THETA: f32 = 1e4;
/// `full_attention` rotating pairs (zero-tail partial RoPE, `partial_rotary_factor 0.5`).
pub const FULL_ROTARY_PAIRS: usize = 32;
/// `sliding_attention` rotating pairs (full NeoX).
pub const SLIDING_ROTARY_PAIRS: usize = 64;
/// Vision hidden size.
pub const VISION_HIDDEN: usize = 1024;
/// Vision query heads.
pub const VISION_HEADS: usize = 16;
/// Vision KV heads.
pub const VISION_KV_HEADS: usize = 8;
/// Vision head dim.
pub const VISION_HEAD_DIM: usize = 64;
/// Vision norm eps.
pub const VISION_EPS: f32 = 1e-5;
/// Vision axial RoPE theta.
pub const VISION_THETA: f32 = 1e6;
/// `i32` entries of one row's tree path (same value as `crate::tree::PATH_STRIDE`).
pub const PATH_STRIDE: usize = 128;
/// Tree rows of one verify window (same value as `crate::tree::MAX_NODES`).
pub const MAX_NODES: usize = 128;
/// Logical keys per fixed absolute chunk of the shared-KV tree attention kernel (`lfm3_ops.cu` TREE_CHUNK).
pub const GQA_TREE_SHARED_CHUNK: usize = 128;
/// Split count the LFM3 model launches the legacy shared-KV tree attention with (12 x 4 KV heads = 48 CTAs on a 48-SM part).
pub const GQA_TREE_SHARED_SPLITS: usize = 12;

/// True when `REXL3_LFM3_ATTN_MODE=legacy` (cached once): the LFM3 model then runs the Wave-14 per-(row, head) fast
/// attention (`gqa_attn`, 8 warps over the row's key range) for every row count instead of the tensor-core shared-KV
/// tree kernel (`gqa_attn_tree_mma`), so the two paths can be A/B benchmarked with one environment variable. Read once
/// so a graph capture and its replay always take the same kernel.
pub fn attn_mode_legacy() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| match std::env::var("REXL3_LFM3_ATTN_MODE") {
        Ok(v) => v.eq_ignore_ascii_case("legacy"),
        Err(_) => false,
    })
}
/// Logical keys per fixed absolute chunk of the legacy shared-KV tree attention (kept for source compatibility; the
/// tensor-core kernel groups keys into absolute 16-key blocks + a trailing 16-key tail, see [`GQA_TREE_MMA_BLOCK`]).
pub const GQA_TREE_MMA_CHUNK: usize = 64;
/// Absolute keys per block of the tensor-core shared-KV tree attention (`lfm3_ops.cu` TREE_MMA_BLOCK).
pub const GQA_TREE_MMA_BLOCK: usize = 16;
/// Trailing logical keys processed one per online-softmax update (`lfm3_ops.cu` TREE_MMA_TAIL).
pub const GQA_TREE_MMA_TAIL: usize = 16;
/// Split-K workers the tensor-core shared-KV tree attention launches (`lfm3_ops.cu` TREE_MMA_SPLITS): 6 x 4 KV heads
/// x 2 tiles = 48 CTAs at 24..32 rows on a 48-SM part (Wave 26: 6 beats 12 by -0.06 ms/rnd in merge + launch overhead).
pub const GQA_TREE_MMA_SPLITS: usize = 6;
/// Split-K CTAs per row of the two-stage greedy argmax (`lfm3_ops.cu` ARGMAX_SPLITS): 4 x rows CTAs (96 at 24 rows).
pub const ARGMAX_SPLITS: usize = 4;
/// Projector LayerNorm eps.
pub const LN_EPS: f32 = 1e-6;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_lfm3_rmsnorm(x: *const c_void, gamma: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_lfm3_rmsnorm_add(x: *const c_void, gamma: *const c_void, resid: *mut c_void, rows: i32, dim: i32, eps: f32, stream: *mut c_void) -> i32;
        pub fn gb_lfm3_rmsnorm_add_norm(
            x: *const c_void,
            gamma1: *const c_void,
            resid: *mut c_void,
            gamma2: *const c_void,
            normed: *mut c_void,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_forward(
            bcx: *const c_void,
            weight: *const c_void,
            state: *mut c_void,
            y: *mut c_void,
            undo_buf: *mut c_void,
            slots: *const c_void,
            row_seq_off: *const c_void,
            row_seq_len: *const c_void,
            n_seq: i32,
            channels: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_prefill(
            bcx: *const c_void,
            weight: *const c_void,
            state: *mut c_void,
            y: *mut c_void,
            slot: i32,
            rows: i32,
            channels: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_rewind(
            undo_buf: *const c_void,
            state: *mut c_void,
            slots: *const c_void,
            row_seq_off: *const c_void,
            seq_keep: *const c_void,
            n_seq: i32,
            channels: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_tree(
            bcx: *const c_void,
            weight: *const c_void,
            committed_state: *const c_void,
            parents: *const c_void,
            y: *mut c_void,
            rows: i32,
            channels: i32,
            slot: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_commit_path(
            bcx: *const c_void,
            committed_state: *mut c_void,
            path: *const c_void,
            keep: i32,
            slot: i32,
            channels: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_conv7_commit_path_all(
            bcx_ptrs: *const c_void,
            cstate_ptrs: *const c_void,
            n_layers: i32,
            path: *const c_void,
            keep: i32,
            slot: i32,
            channels: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_qk_rope_kv_write(
            q_in: *const c_void,
            k_in: *const c_void,
            v_in: *const c_void,
            q_gamma: *const c_void,
            k_gamma: *const c_void,
            q_out: *mut c_void,
            k_out: *mut c_void,
            v_out: *mut c_void,
            pos: *const c_void,
            slots: *const c_void,
            block_table: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            max_pages: i32,
            n_slots: i32,
            rotary_pairs: i32,
            theta: f32,
            eps: f32,
            mode: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_swa_ring_commit_tail(
            k_rows: *const c_void,
            v_rows: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            slot: i32,
            start_pos: i32,
            rows: i32,
            kv_heads: i32,
            head_dim: i32,
            n_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_gqa_attn(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_table: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            tree_k: *const c_void,
            tree_v: *const c_void,
            path_table: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            window: i32,
            max_pages: i32,
            n_slots: i32,
            ctx_len: i32,
            ring: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_gqa_attn_split(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_table: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            tree_k: *const c_void,
            tree_v: *const c_void,
            path_table: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            window: i32,
            max_pages: i32,
            n_slots: i32,
            ctx_len: i32,
            ring: i32,
            scale: f32,
            splits: i32,
            workspace: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_gqa_attn_tree_mma(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_table: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            tree_k: *const c_void,
            tree_v: *const c_void,
            path_table: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            window: i32,
            max_pages: i32,
            n_slots: i32,
            ctx_len: i32,
            ring: i32,
            scale: f32,
            workspace: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_gqa_attn_prefill_mma(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            k_chunk: *const c_void,
            v_chunk: *const c_void,
            block_table: *const c_void,
            out: *mut c_void,
            slot: i32,
            start_pos: i32,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            window: i32,
            max_pages: i32,
            state_slots: i32,
            ring: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_kv_commit_path(
            k_rows: *const c_void,
            v_rows: *const c_void,
            path: *const c_void,
            keep: i32,
            base_pos: i32,
            slot: i32,
            block_table: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            kv_heads: i32,
            head_dim: i32,
            max_pages: i32,
            n_slots: i32,
            ring: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_kv_commit_path_all(
            k_row_ptrs: *const c_void,
            v_row_ptrs: *const c_void,
            k_cache_ptrs: *const c_void,
            v_cache_ptrs: *const c_void,
            is_ring: *const c_void,
            n_layers: i32,
            path: *const c_void,
            keep: i32,
            base_pos: i32,
            slot: i32,
            block_table: *const c_void,
            kv_heads: i32,
            head_dim: i32,
            max_pages: i32,
            state_slots: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_attn_head_gate(
            h_in: *const c_void,
            gate_proj: *const c_void,
            attn_out: *mut c_void,
            rows: i32,
            heads: i32,
            hidden: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_argmax_bf16(
            logits: *const c_void,
            out_ids: *mut c_void,
            out_vals: *mut c_void,
            rows: i32,
            vocab: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_argmax_bf16_ws(
            logits: *const c_void,
            out_ids: *mut c_void,
            out_vals: *mut c_void,
            workspace: *mut c_void,
            rows: i32,
            vocab: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_vision_conv2d(
            bcx: *const c_void,
            weight: *const c_void,
            y: *mut c_void,
            frame_off: *const c_void,
            frame_h: *const c_void,
            frame_w: *const c_void,
            rows: i32,
            n_frames: i32,
            channels: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_vision_qk_axial_rope(
            q_in: *const c_void,
            k_in: *const c_void,
            q_gamma: *const c_void,
            k_gamma: *const c_void,
            q_out: *mut c_void,
            k_out: *mut c_void,
            pos_h: *const c_void,
            pos_w: *const c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            eps: f32,
            theta: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_vision_bidir_attn(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            frame_off: *const c_void,
            rows: i32,
            n_frames: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_layernorm_gelu(
            x: *const c_void,
            weight: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_lfm3_swiglu_rot_in_frag(
            gate: *const c_void,
            up: *const c_void,
            suh: *const c_void,
            xh_out: *mut c_void,
            rows: i32,
            hidden: i32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_lfm3_rmsnorm_rot_in(
            x: *const c_void,
            gamma: *const c_void,
            suh: *const c_void,
            xh_out: *mut c_void,
            rows: i32,
            dim: i32,
            eps: f32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_lfm3_rmsnorm_add_norm_rot_in(
            x: *const c_void,
            gamma1: *const c_void,
            resid: *mut c_void,
            gamma2: *const c_void,
            normed: *mut c_void,
            n_out: i32,
            suh0: *const c_void,
            suh1: *const c_void,
            suh2: *const c_void,
            xh0: *mut c_void,
            xh1: *mut c_void,
            xh2: *mut c_void,
            rows: i32,
            dim: i32,
            eps: f32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_lfm3_gate_mul_rot_in(
            h_in: *const c_void,
            gate_proj: *const c_void,
            attn_out: *const c_void,
            suh: *const c_void,
            xh_out: *mut c_void,
            rows: i32,
            heads: i32,
            hidden: i32,
            head_dim: i32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_lfm3_conv7_tree_rot_in(
            bcx: *const c_void,
            weight: *const c_void,
            committed_state: *const c_void,
            parents: *const c_void,
            suh: *const c_void,
            xh_out: *mut c_void,
            rows: i32,
            channels: i32,
            slot: i32,
            state_slots: i32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_lfm3_conv7_forward_rot_in(
            bcx: *const c_void,
            weight: *const c_void,
            state: *mut c_void,
            undo_buf: *mut c_void,
            slots: *const c_void,
            row_seq_off: *const c_void,
            row_seq_len: *const c_void,
            suh: *const c_void,
            xh_out: *mut c_void,
            rows: i32,
            channels: i32,
            state_slots: i32,
            frag_layout: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_grouped_plan(
            xh: *const *mut c_void,
            trellis: *const *const c_void,
            ns: *const i32,
            svh: *const *const c_void,
            bias: *const *const c_void,
            y: *const *mut c_void,
            z: *const *mut c_void,
            n: i32,
            m: i32,
            k: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            y_dtype: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_rotate_out_sk_n(
            c: *const *const c_void,
            svh: *const *const c_void,
            bias: *const *const c_void,
            y: *const *mut c_void,
            ns: *const i32,
            sks: *const i32,
            n: i32,
            m: i32,
            y_dtype: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("lfm3 {what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn opt_ptr(b: Option<&DevBuf>) -> *const std::ffi::c_void {
    b.map_or(core::ptr::null(), |b| b.ptr() as *const std::ffi::c_void)
}

fn opt_ptr_mut(b: Option<&DevBuf>) -> *mut std::ffi::c_void {
    b.map_or(core::ptr::null_mut(), |b| b.ptr())
}

/// `y = bf16((x * inv) * gamma)`, `inv = 1 / sqrt(mean(x^2) + eps)`, raw gamma (bf16 `[dim]`), fp32 variance: x, y bf16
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
    CudaError::check(unsafe { ffi::gb_lfm3_rmsnorm(x.ptr(), gamma.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
}

/// `resid[r] = bf16(bf16(resid[r]) + bf16(rmsnorm(x[r], gamma)))`: the fused sandwich post-norm + residual add.
pub fn rmsnorm_add(
    x: &DevBuf,
    gamma: &DevBuf,
    resid: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, rows * dim * 2, "rmsnorm_add x")?;
    need(gamma, dim * 2, "rmsnorm_add gamma")?;
    need(resid, rows * dim * 2, "rmsnorm_add resid")?;
    CudaError::check(unsafe { ffi::gb_lfm3_rmsnorm_add(x.ptr(), gamma.ptr(), resid.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
}

/// `resid[r] = bf16(bf16(resid[r]) + bf16(rmsnorm(x[r], gamma1)))` and then `normed[r] = bf16((bf16(resid[r]) * inv) *
/// gamma2[r])` in one launch: bit for bit [`rmsnorm_add`] followed by [`rmsnorm`] on the new residual. `normed` must not
/// alias `resid`.
pub fn rmsnorm_add_norm(
    x: &DevBuf,
    gamma1: &DevBuf,
    resid: &mut DevBuf,
    gamma2: &DevBuf,
    normed: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, rows * dim * 2, "rmsnorm_add_norm x")?;
    need(gamma1, dim * 2, "rmsnorm_add_norm gamma1")?;
    need(resid, rows * dim * 2, "rmsnorm_add_norm resid")?;
    need(gamma2, dim * 2, "rmsnorm_add_norm gamma2")?;
    need(normed, rows * dim * 2, "rmsnorm_add_norm normed")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_rmsnorm_add_norm(
            x.ptr(),
            gamma1.ptr(),
            resid.ptr(),
            gamma2.ptr(),
            normed.ptr(),
            i(rows)?,
            i(dim)?,
            eps,
            st.raw(),
        )
    })
}

/// 7-tap causal depthwise short conv (chain). `bcx` bf16 `[rows, 3 * channels]` (`[B, C, x]`), `weight` bf16
/// `[channels, 7]`, `state` bf16 `[state_slots, 6, channels]` (read + rewritten), `y` bf16 `[rows, channels]`. `n_seq`
/// sequences: sequence `s` owns rows `row_seq_off[s] .. + row_seq_len[s]` and state row `slots[s]`. `undo` (optional) bf16
/// `[n_seq * 6 + rows, channels]` for [`conv7_rewind`].
pub fn conv7_forward(
    bcx: &DevBuf,
    weight: &DevBuf,
    state: &mut DevBuf,
    y: &mut DevBuf,
    undo: Option<&DevBuf>,
    slots: &DevBuf,
    row_seq_off: &DevBuf,
    row_seq_len: &DevBuf,
    n_seq: usize,
    channels: usize,
    state_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || state_slots == 0 {
        return Err(CudaError(1));
    }
    let rows = bcx.bytes() / (3 * channels * 2);
    need(bcx, rows * 3 * channels * 2, "conv7_forward bcx")?;
    need(weight, channels * CONV_K * 2, "conv7_forward weight")?;
    need(state, state_slots * CONV_STATE * channels * 2, "conv7_forward state")?;
    need(y, rows * channels * 2, "conv7_forward y")?;
    need(slots, n_seq * 4, "conv7_forward slots")?;
    need(row_seq_off, n_seq * 4, "conv7_forward row_seq_off")?;
    need(row_seq_len, n_seq * 4, "conv7_forward row_seq_len")?;
    if let Some(u) = undo {
        need(u, (n_seq * CONV_STATE + rows) * channels * 2, "conv7_forward undo")?;
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_forward(
            bcx.ptr(),
            weight.ptr(),
            state.ptr(),
            y.ptr(),
            opt_ptr_mut(undo),
            slots.ptr(),
            row_seq_off.ptr(),
            row_seq_len.ptr(),
            i(n_seq)?,
            i(channels)?,
            i(state_slots)?,
            st.raw(),
        )
    })
}

/// 2D parallel prefill 7-tap causal depthwise short conv: the same arithmetic as [`conv7_forward`] with one sequence
/// (`slot`), no undo buffer and `rows >= 1`, bit-for-bit identical to `conv7_forward` (y and the final state) at
/// every row count. `bcx` bf16 `[rows, 3 * channels]`, `weight` bf16 `[channels, 7]`, `state` bf16
/// `[state_slots, 6, channels]` (read by the parallel grid, then rewritten by a second tiny launch:
/// `conv7_state_commit_k`), `y` bf16 `[rows, channels]`. Grid `(ceil(channels / 128), ceil(rows / 32))` at 128 threads,
/// so every output row is computed in parallel (~8x faster than the chain form on 2048-row prefill chunks).
pub fn conv7_prefill(
    bcx: &DevBuf,
    weight: &DevBuf,
    state: &mut DevBuf,
    y: &mut DevBuf,
    slot: usize,
    rows: usize,
    channels: usize,
    state_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || state_slots == 0 || slot >= state_slots {
        return Err(CudaError(1));
    }
    need(bcx, rows * 3 * channels * 2, "conv7_prefill bcx")?;
    need(weight, channels * CONV_K * 2, "conv7_prefill weight")?;
    need(state, state_slots * CONV_STATE * channels * 2, "conv7_prefill state")?;
    need(y, rows * channels * 2, "conv7_prefill y")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_prefill(
            bcx.ptr(),
            weight.ptr(),
            state.ptr(),
            y.ptr(),
            i(slot)?,
            i(rows)?,
            i(channels)?,
            i(state_slots)?,
            st.raw(),
        )
    })
}

/// Zero-replay prefix rewind: `state[slots[s]]` becomes window rows `seq_keep[s] .. seq_keep[s] + 6` of the undo buffer
/// [`conv7_forward`] recorded. `undo` bf16 `[n_seq * 6 + rows, channels]`, `seq_keep` i32 `[n_seq]`.
pub fn conv7_rewind(
    undo: &DevBuf,
    state: &mut DevBuf,
    slots: &DevBuf,
    row_seq_off: &DevBuf,
    seq_keep: &DevBuf,
    n_seq: usize,
    channels: usize,
    state_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || state_slots == 0 {
        return Err(CudaError(1));
    }
    need(undo, n_seq * CONV_STATE * channels * 2, "conv7_rewind undo")?;
    need(state, state_slots * CONV_STATE * channels * 2, "conv7_rewind state")?;
    need(slots, n_seq * 4, "conv7_rewind slots")?;
    need(row_seq_off, n_seq * 4, "conv7_rewind row_seq_off")?;
    need(seq_keep, n_seq * 4, "conv7_rewind seq_keep")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_rewind(
            undo.ptr(),
            state.ptr(),
            slots.ptr(),
            row_seq_off.ptr(),
            seq_keep.ptr(),
            i(n_seq)?,
            i(channels)?,
            i(state_slots)?,
            st.raw(),
        )
    })
}

/// Exact tree-verify 7-tap causal depthwise short conv: `bcx` bf16 `[rows, 3 * channels]`, `weight` bf16
/// `[channels, 7]`, `committed_state` bf16 `[state_slots, 6, channels]` (READ-ONLY), `parents` i32 `[rows]` (local parent,
/// `-1` root), `y` bf16 `[rows, channels]`. Row `r` reads its ancestors' gated inputs and, past the root, the committed
/// state; nothing is written to the committed state (fold the winner in with [`conv7_commit_path`]).
pub fn conv7_tree(
    bcx: &DevBuf,
    weight: &DevBuf,
    committed_state: &DevBuf,
    parents: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    channels: usize,
    slot: usize,
    state_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || state_slots == 0 || rows > MAX_NODES {
        return Err(CudaError(1));
    }
    need(bcx, rows * 3 * channels * 2, "conv7_tree bcx")?;
    need(weight, channels * CONV_K * 2, "conv7_tree weight")?;
    need(committed_state, state_slots * CONV_STATE * channels * 2, "conv7_tree committed_state")?;
    need(parents, rows * 4, "conv7_tree parents")?;
    need(y, rows * channels * 2, "conv7_tree y")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_tree(
            bcx.ptr(),
            weight.ptr(),
            committed_state.ptr(),
            parents.ptr(),
            y.ptr(),
            i(rows)?,
            i(channels)?,
            i(slot)?,
            i(state_slots)?,
            st.raw(),
        )
    })
}

/// Shift `committed_state[slot]` by the winning root-to-leaf path (`path` i32 `[keep]`, `bcx` row indices in path order).
/// `channels` at most 4096. `bcx` must be a whole number of `[rows, 3 * channels]` rows with `rows >= keep` (the path
/// indexes it by row); `path` i64/i32 entries are device values, so the caller bounds them (`model::check_tree_path`).
pub fn conv7_commit_path(
    bcx: &DevBuf,
    committed_state: &mut DevBuf,
    path: &DevBuf,
    keep: usize,
    slot: usize,
    channels: usize,
    state_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || channels > 4096 || state_slots == 0 || slot >= state_slots {
        return Err(CudaError(1));
    }
    let row_bytes = channels.checked_mul(3 * 2).ok_or(CudaError(1))?;
    if bcx.bytes() < row_bytes || bcx.bytes() % row_bytes != 0 {
        eprintln!("lfm3 conv7_commit_path bcx: buffer of {} bytes is not a whole number of {channels}-channel rows", bcx.bytes());
        return Err(CudaError(1));
    }
    if keep > bcx.bytes() / row_bytes {
        eprintln!("lfm3 conv7_commit_path bcx: a {keep}-row path over a buffer of {} rows", bcx.bytes() / row_bytes);
        return Err(CudaError(1));
    }
    need(committed_state, state_slots * CONV_STATE * channels * 2, "conv7_commit_path committed_state")?;
    need(path, keep * 4, "conv7_commit_path path")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_commit_path(
            bcx.ptr(),
            committed_state.ptr(),
            path.ptr(),
            i(keep)?,
            i(slot)?,
            i(channels)?,
            i(state_slots)?,
            st.raw(),
        )
    })
}

/// Batched all-layer [`conv7_commit_path`]: `bcx_ptrs` / `cstate_ptrs` are device arrays (`n_layers` u64 entries) of
/// `const u16*` / `u16*` pointers to each short-conv layer's `bcx` and `state.conv_state`; one launch shifts every
/// layer's `committed_state[slot]` by the same path (grid `(blocks, n_layers)`). Exactness is bit-for-bit the per-layer
/// function (each channel group does the same `u = bf16(B * x)` and old-row staging).
pub fn conv7_commit_path_all(
    bcx_ptrs: &DevBuf,
    cstate_ptrs: &DevBuf,
    n_layers: usize,
    path: &DevBuf,
    keep: usize,
    slot: usize,
    channels: usize,
    state_slots: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || channels > 4096 || state_slots == 0 || slot >= state_slots {
        return Err(CudaError(1));
    }
    need(bcx_ptrs, n_layers * 8, "conv7_commit_path_all bcx_ptrs")?;
    need(cstate_ptrs, n_layers * 8, "conv7_commit_path_all cstate_ptrs")?;
    need(path, keep * 4, "conv7_commit_path_all path")?;
    if n_layers == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_commit_path_all(
            bcx_ptrs.ptr(),
            cstate_ptrs.ptr(),
            i(n_layers)?,
            path.ptr(),
            i(keep)?,
            i(slot)?,
            i(channels)?,
            i(state_slots)?,
            stream.raw(),
        )
    })
}

/// QK RMSNorm (raw gamma, eps) + RoPE + KV write. `q_in` bf16 `[rows, heads, head_dim]`, `k_in` / `v_in` bf16
/// `[rows, kv_heads, head_dim]`, `q_gamma` / `k_gamma` bf16 `[head_dim]`; `q_out` / `k_out` / `v_out` are the row-indexed
/// outputs (may alias the inputs). `pos` i32 `[rows]` logical positions (negative copies the raw input). `mode`:
/// 0 = paged (`block_table` i32 `[n_slots, max_pages]`, `k_cache` / `v_cache` `[pages, 256, kv_heads, head_dim]`),
/// 1 = sliding ring (`[n_slots, 512, kv_heads, head_dim]`), 2 = tree scratch (`[rows, kv_heads, head_dim]`, `slots` /
/// `block_table` unused), 3 = prefill rope-only (`q_out` / `k_out` / `v_out` written, the caches are NOT touched, so
/// the sliding ring keeps its intact history during a prefill attention; see [`swa_ring_commit_tail`]). `slots` i32
/// `[rows]` for modes 0 and 1. `rotary_pairs` = 32 + theta 1e6 for `full_attention`,
/// 64 + theta 1e4 for `sliding_attention`; `head_dim` 128 (64 for the vision variant, which has its own entry).
pub fn qk_rope_kv_write(
    q_in: &DevBuf,
    k_in: &DevBuf,
    v_in: &DevBuf,
    q_gamma: &DevBuf,
    k_gamma: &DevBuf,
    q_out: &mut DevBuf,
    k_out: &mut DevBuf,
    v_out: &mut DevBuf,
    pos: &DevBuf,
    slots: Option<&DevBuf>,
    block_table: Option<&DevBuf>,
    k_cache: Option<&DevBuf>,
    v_cache: Option<&DevBuf>,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pages: usize,
    n_slots: usize,
    rotary_pairs: usize,
    theta: f32,
    eps: f32,
    mode: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0
        || kv_heads == 0
        || (head_dim != 128 && head_dim != 64)
        || rotary_pairs > head_dim / 2
        || !(theta > 0.0)
        || !(eps > 0.0)
    {
        return Err(CudaError(1));
    }
    if mode > 3 || (mode == 0 && block_table.is_none()) || (!matches!(mode, 2 | 3) && slots.is_none()) {
        return Err(CudaError(1));
    }
    need(q_in, rows * heads * head_dim * 2, "qk_rope q_in")?;
    need(k_in, rows * kv_heads * head_dim * 2, "qk_rope k_in")?;
    need(v_in, rows * kv_heads * head_dim * 2, "qk_rope v_in")?;
    need(q_gamma, head_dim * 2, "qk_rope q_gamma")?;
    need(k_gamma, head_dim * 2, "qk_rope k_gamma")?;
    need(q_out, rows * heads * head_dim * 2, "qk_rope q_out")?;
    need(k_out, rows * kv_heads * head_dim * 2, "qk_rope k_out")?;
    need(v_out, rows * kv_heads * head_dim * 2, "qk_rope v_out")?;
    need(pos, rows * 4, "qk_rope pos")?;
    if let Some(s) = slots {
        need(s, rows * 4, "qk_rope slots")?;
    }
    if let Some(bt) = block_table {
        if mode == 0 {
            need(bt, n_slots * max_pages * 4, "qk_rope block_table")?;
        }
    }
    if mode != 3 {
        let cache_min = match mode {
            0 => PAGE_TOKENS * kv_heads * head_dim * 2,
            1 => n_slots * RING_TOKENS * kv_heads * head_dim * 2,
            _ => rows * kv_heads * head_dim * 2,
        };
        if let Some(c) = k_cache {
            need(c, cache_min, "qk_rope k_cache")?;
        }
        if let Some(c) = v_cache {
            need(c, cache_min, "qk_rope v_cache")?;
        }
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_qk_rope_kv_write(
            q_in.ptr(),
            k_in.ptr(),
            v_in.ptr(),
            q_gamma.ptr(),
            k_gamma.ptr(),
            q_out.ptr(),
            k_out.ptr(),
            v_out.ptr(),
            pos.ptr(),
            opt_ptr(slots),
            opt_ptr(block_table),
            opt_ptr_mut(k_cache),
            opt_ptr_mut(v_cache),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(max_pages)?,
            i(n_slots)?,
            i(rotary_pairs)?,
            theta,
            eps,
            i(mode)?,
            st.raw(),
        )
    })
}

/// SWA prefill ring tail commit: copy the last `min(rows, RING_TOKENS)` rows of the row-indexed chunk K/V `k_rows` /
/// `v_rows` bf16 `[rows, kv_heads, head_dim]` (e.g. [`qk_rope_kv_write`] mode 3 outputs) into the sliding ring
/// `k_cache` / `v_cache` bf16 `[n_slots, 512, kv_heads, head_dim]` of `slot` at logical positions `start_pos + r`
/// (ring row `(start_pos + r) % 512`). Coalesced `uint4` copies (<= 512 rows, a few microseconds). After a SWA prefill
/// attention over `[ring history || chunk]` this leaves the ring identical to writing every row in order with mode 1.
pub fn swa_ring_commit_tail(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    k_cache: &mut DevBuf,
    v_cache: &mut DevBuf,
    slot: usize,
    start_pos: usize,
    rows: usize,
    kv_heads: usize,
    head_dim: usize,
    n_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 || (head_dim != 128 && head_dim != 64) || n_slots == 0 || slot >= n_slots {
        return Err(CudaError(1));
    }
    need(k_rows, rows * kv_heads * head_dim * 2, "swa_ring_commit_tail k_rows")?;
    need(v_rows, rows * kv_heads * head_dim * 2, "swa_ring_commit_tail v_rows")?;
    let ring_bytes = n_slots * RING_TOKENS * kv_heads * head_dim * 2;
    need(k_cache, ring_bytes, "swa_ring_commit_tail k_cache")?;
    need(v_cache, ring_bytes, "swa_ring_commit_tail v_cache")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_swa_ring_commit_tail(
            k_rows.ptr(),
            v_rows.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            i(slot)?,
            i(start_pos)?,
            i(rows)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(n_slots)?,
            st.raw(),
        )
    })
}

/// GQA attention: `q` bf16 `[rows, heads, head_dim]`, `out` bf16 `[rows, heads, head_dim]`. Committed KV in `k_cache` /
/// `v_cache` (`ring` = 0: paged with `block_table` i32 `[n_slots, max_pages]`, pages of 256 tokens; `ring` = 1:
/// `[n_slots, 512, kv_heads, head_dim]`), `slots` i32 `[rows]`, `pos` i32 `[rows]`, `window` 0 (full) or 256 (sliding).
/// Tree verify: `tree_k` / `tree_v` bf16 `[rows, kv_heads, head_dim]` node-indexed scratch and `path_table` i32
/// `[rows * PATH_STRIDE]` root-to-row paths (-1 padded); `ctx_len` is the committed length: keys `0 .. ctx_len` come from
/// the committed cache, positions `>= ctx_len` from ancestor `path_table[row * PATH_STRIDE + depth]` (tree mode takes
/// `rows` at most [`MAX_NODES`]; without tree, any `rows` is a prompt chunk or decode batch). `ctx_len == usize::MAX`
/// passes `-1` to the kernel, which reads the committed length on device from `pos[0]` (the root row, at the first
/// committed position) so the launch carries no host scalar context length and captures into a CUDA graph.
pub fn gqa_attn(
    q: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    block_table: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    pos: &DevBuf,
    tree_k: Option<&DevBuf>,
    tree_v: Option<&DevBuf>,
    path_table: Option<&DevBuf>,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    max_pages: usize,
    n_slots: usize,
    ctx_len: usize,
    ring: bool,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || (head_dim != 128 && head_dim != 64) {
        return Err(CudaError(1));
    }
    if !ring && block_table.is_none() {
        return Err(CudaError(1));
    }
    if tree_k.is_some() || tree_v.is_some() || path_table.is_some() {
        if tree_k.is_none() || tree_v.is_none() || path_table.is_none() {
            return Err(CudaError(1));
        }
        if rows > MAX_NODES {
            return Err(CudaError(1));
        }
    }
    need(q, rows * heads * head_dim * 2, "gqa_attn q")?;
    need(out, rows * heads * head_dim * 2, "gqa_attn out")?;
    need(pos, rows * 4, "gqa_attn pos")?;
    let cache_min = if ring { n_slots * RING_TOKENS * kv_heads * head_dim * 2 } else { PAGE_TOKENS * kv_heads * head_dim * 2 };
    need(k_cache, cache_min, "gqa_attn k_cache")?;
    need(v_cache, cache_min, "gqa_attn v_cache")?;
    if let Some(bt) = block_table {
        need(bt, n_slots * max_pages * 4, "gqa_attn block_table")?;
    }
    if let Some(s) = slots {
        need(s, rows * 4, "gqa_attn slots")?;
    }
    if let Some(t) = tree_k {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn tree_k")?;
    }
    if let Some(t) = tree_v {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn tree_v")?;
    }
    if let Some(t) = path_table {
        need(t, rows * PATH_STRIDE * 4, "gqa_attn path_table")?;
    }
    let ctx_i = if ctx_len == usize::MAX { -1 } else { i(ctx_len)? };
    CudaError::check(unsafe {
        ffi::gb_lfm3_gqa_attn(
            q.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            opt_ptr(block_table),
            opt_ptr(slots),
            pos.ptr(),
            opt_ptr(tree_k),
            opt_ptr(tree_v),
            opt_ptr(path_table),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(window)?,
            i(max_pages)?,
            i(n_slots)?,
            ctx_i,
            i32::from(ring),
            scale,
            st.raw(),
        )
    })
}

/// Float workspace bytes [`gqa_attn_split`] needs: `rows * heads * splits * (head_dim + 4)` f32 slots.
pub fn gqa_attn_split_workspace_bytes(rows: usize, heads: usize, head_dim: usize, splits: usize) -> usize {
    rows * heads * splits * (head_dim + 4) * 4
}

/// Split-K variant of [`gqa_attn`]: the same contract (including `ctx_len == usize::MAX` reading `pos[0]` on device and
/// the tree path), but each row's key range is split into `splits` contiguous pieces computed by independent warps — one
/// per `(row, kv_head, split)`, sharing each K/V load across all query heads of the KV group — and merged in deterministic
/// split order. Light-up for short batches on a wide GPU: `rows * kv_heads * splits` tiles. `workspace` must be at least
/// [`gqa_attn_split_workspace_bytes`] bytes; `heads / kv_heads` must be 1, 2, 4 or 8.
pub fn gqa_attn_split(
    q: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    block_table: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    pos: &DevBuf,
    tree_k: Option<&DevBuf>,
    tree_v: Option<&DevBuf>,
    path_table: Option<&DevBuf>,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    max_pages: usize,
    n_slots: usize,
    ctx_len: usize,
    ring: bool,
    scale: f32,
    splits: usize,
    workspace: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || (head_dim != 128 && head_dim != 64) || splits == 0 {
        return Err(CudaError(1));
    }
    let grp = heads / kv_heads;
    if grp != 1 && grp != 2 && grp != 4 && grp != 8 {
        return Err(CudaError(1));
    }
    if !ring && block_table.is_none() {
        return Err(CudaError(1));
    }
    if tree_k.is_some() || tree_v.is_some() || path_table.is_some() {
        if tree_k.is_none() || tree_v.is_none() || path_table.is_none() {
            return Err(CudaError(1));
        }
        if rows > MAX_NODES {
            return Err(CudaError(1));
        }
    }
    need(q, rows * heads * head_dim * 2, "gqa_attn_split q")?;
    need(out, rows * heads * head_dim * 2, "gqa_attn_split out")?;
    need(pos, rows * 4, "gqa_attn_split pos")?;
    let cache_min = if ring { n_slots * RING_TOKENS * kv_heads * head_dim * 2 } else { PAGE_TOKENS * kv_heads * head_dim * 2 };
    need(k_cache, cache_min, "gqa_attn_split k_cache")?;
    need(v_cache, cache_min, "gqa_attn_split v_cache")?;
    if let Some(bt) = block_table {
        need(bt, n_slots * max_pages * 4, "gqa_attn_split block_table")?;
    }
    if let Some(s) = slots {
        need(s, rows * 4, "gqa_attn_split slots")?;
    }
    if let Some(t) = tree_k {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn_split tree_k")?;
    }
    if let Some(t) = tree_v {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn_split tree_v")?;
    }
    if let Some(t) = path_table {
        need(t, rows * PATH_STRIDE * 4, "gqa_attn_split path_table")?;
    }
    need(workspace, gqa_attn_split_workspace_bytes(rows, heads, head_dim, splits), "gqa_attn_split workspace")?;
    let ctx_i = if ctx_len == usize::MAX { -1 } else { i(ctx_len)? };
    CudaError::check(unsafe {
        ffi::gb_lfm3_gqa_attn_split(
            q.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            opt_ptr(block_table),
            opt_ptr(slots),
            pos.ptr(),
            opt_ptr(tree_k),
            opt_ptr(tree_v),
            opt_ptr(path_table),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(window)?,
            i(max_pages)?,
            i(n_slots)?,
            ctx_i,
            i32::from(ring),
            scale,
            i(splits)?,
            workspace.ptr(),
            st.raw(),
        )
    })
}

/// Float workspace bytes [`gqa_attn_tree_mma`] needs: `rows * heads * GQA_TREE_MMA_SPLITS * (head_dim + 4)` f32 slots.
/// Each split slot is `(m, l, pad, pad, acc[0..head_dim])`: the 132-float stride is a multiple of 16 bytes and `acc`
/// starts at float index 4, so the merge kernel reads it with 16-byte aligned `float4` loads.
pub fn gqa_attn_tree_mma_workspace_bytes(rows: usize, heads: usize, head_dim: usize) -> usize {
    rows * heads * GQA_TREE_MMA_SPLITS * (head_dim + 4) * 4
}

/// Tensor-core shared-KV split-K GQA-4 tree attention: the same contract as [`gqa_attn`] for the 16Q/4KV/head_dim-128
/// text layers (`heads == 4 * kv_heads`, `head_dim == 128`). Every row's logical keys are grouped ONLY by absolute
/// position: keys `j <= p - 16` in absolute [`GQA_TREE_MMA_BLOCK`]-key blocks (block `b` owned by worker
/// `b % GQA_TREE_MMA_SPLITS`), then the trailing [`GQA_TREE_MMA_TAIL`] keys `j in [p - 15, p]` one key per
/// online-softmax update (key `j` owned by worker `j % GQA_TREE_MMA_SPLITS`), with the partials merged in fixed worker
/// order `0 .. GQA_TREE_MMA_SPLITS`. A CTA owns one 16-row tile and one KV head with 4 warps (one query head of the KV
/// group per warp): each committed-prefix block of a uniform slot is loaded from DRAM ONCE with 128-bit `uint4` loads
/// into swizzled shared memory (16-byte chunk XOR row, conflict-free for the `ldmatrix` tiles) and shared by all rows
/// of the tile and all four query heads, and QK^T / PV run on `mma.sync.aligned.m16n8k16` bf16 tensor cores; tree-key
/// blocks load per row with the same per-column fragments. Splits double the grid (12 x 4 KV heads = 48 CTAs at 1
/// row tile, 96 = 2 exact waves at 24..32 rows) so a 48-SM part stays saturated. Because the grouping, per-row mask
/// and merge order depend only on absolute logical positions (never on cache vs tree-node origin), every row's bits
/// depend on that row alone and serial (rows == 1), chain and tree are bit-for-bit identical.
/// `REXL3_LFM3_ATTN_MODE=legacy` selects the old [`gqa_attn`] path as a debug fallback.
/// `workspace` must be at least [`gqa_attn_tree_mma_workspace_bytes`] bytes (allocated once per model).
pub fn gqa_attn_tree_mma(
    q: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    block_table: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    pos: &DevBuf,
    tree_k: Option<&DevBuf>,
    tree_v: Option<&DevBuf>,
    path_table: Option<&DevBuf>,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    max_pages: usize,
    n_slots: usize,
    ctx_len: usize,
    ring: bool,
    scale: f32,
    workspace: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || head_dim != 128 || heads != 4 * kv_heads {
        return Err(CudaError(1));
    }
    if !ring && block_table.is_none() {
        return Err(CudaError(1));
    }
    if tree_k.is_some() || tree_v.is_some() || path_table.is_some() {
        if tree_k.is_none() || tree_v.is_none() || path_table.is_none() {
            return Err(CudaError(1));
        }
        if rows > MAX_NODES {
            return Err(CudaError(1));
        }
    }
    need(q, rows * heads * head_dim * 2, "gqa_attn_tree_mma q")?;
    need(out, rows * heads * head_dim * 2, "gqa_attn_tree_mma out")?;
    need(pos, rows * 4, "gqa_attn_tree_mma pos")?;
    let cache_min = if ring { n_slots * RING_TOKENS * kv_heads * head_dim * 2 } else { PAGE_TOKENS * kv_heads * head_dim * 2 };
    need(k_cache, cache_min, "gqa_attn_tree_mma k_cache")?;
    need(v_cache, cache_min, "gqa_attn_tree_mma v_cache")?;
    if let Some(bt) = block_table {
        need(bt, n_slots * max_pages * 4, "gqa_attn_tree_mma block_table")?;
    }
    if let Some(s) = slots {
        need(s, rows * 4, "gqa_attn_tree_mma slots")?;
    }
    if let Some(t) = tree_k {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn_tree_mma tree_k")?;
    }
    if let Some(t) = tree_v {
        need(t, rows * kv_heads * head_dim * 2, "gqa_attn_tree_mma tree_v")?;
    }
    if let Some(t) = path_table {
        need(t, rows * PATH_STRIDE * 4, "gqa_attn_tree_mma path_table")?;
    }
    need(workspace, gqa_attn_tree_mma_workspace_bytes(rows, heads, head_dim), "gqa_attn_tree_mma workspace")?;
    let ctx_i = if ctx_len == usize::MAX { -1 } else { i(ctx_len)? };
    CudaError::check(unsafe {
        ffi::gb_lfm3_gqa_attn_tree_mma(
            q.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            opt_ptr(block_table),
            opt_ptr(slots),
            pos.ptr(),
            opt_ptr(tree_k),
            opt_ptr(tree_v),
            opt_ptr(path_table),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(window)?,
            i(max_pages)?,
            i(n_slots)?,
            ctx_i,
            i32::from(ring),
            scale,
            workspace.ptr(),
            st.raw(),
        )
    })
}

/// Logical keys per shared K/V tile of the causal prefill kernel (`lfm3_ops.cu` PREFILL_TILE_K).
pub const GQA_PREFILL_TILE_K: usize = 32;
/// Query rows per CTA of the causal prefill kernel (`lfm3_ops.cu` PREFILL_TILE_Q).
pub const GQA_PREFILL_TILE_Q: usize = 32;

/// Causal FlashAttention-2 prefill attention (tensor-core `mma.m16n8k16`) for the 16Q / 4KV / head_dim-128 text
/// layers (`heads == 4 * kv_heads`, `head_dim == 128`). `q` / `out` bf16 `[rows, heads, head_dim]` (Q already QK-normed
/// and roped); logical positions are `start_pos .. start_pos + rows - 1` of the single slot `slot`; `window` 0 = full
/// causal, 256 = sliding (`lo = max(0, p - window + 1)`). `ring == 0`: every key comes from the paged full cache
/// `k_cache` / `v_cache` via `block_table` i32 `[n_slots, max_pages]` (k_chunk / v_chunk unused; write the chunk's K/V
/// into the pages before calling, or use `qk_rope_kv_write` mode 0). `ring == 1`: SWA with ZERO extra KV bytes — keys
/// `j < start_pos` come from the 512-token ring `k_cache` / `v_cache` `[n_slots, 512, kv_heads, head_dim]`, keys
/// `j >= start_pos` from the row-indexed chunk `k_chunk` / `v_chunk` bf16 `[rows, kv_heads, head_dim]` (e.g.
/// [`qk_rope_kv_write`] mode 3 outputs); call [`swa_ring_commit_tail`] afterwards to fold the tail into the ring.
/// Grid `(ceil(rows / 32), kv_heads)`, 256 threads (8 warps = 4 query heads x 2 16-row query halves), 48 KiB shared
/// memory (32 KiB XOR-swizzled Q read on the fly by `ldmatrix4` + 16 KiB `cp.async` K/V ping-pong, TILE_K = 32 keys,
/// one 32-key `exp2` softmax block per tile, one page-table lookup per tile), 2 CTAs/SM, no workspace and no merge
/// kernel. Absolute 32-aligned key tiles and per-row masks make the output 0-ULP identical across any chunk split of
/// the same token stream (128 / 256 / 512 / 2048 / 4096 chunks and prefix-cache splits), and within 2e-3 of a float64
/// attention oracle.
pub fn gqa_attn_prefill_mma(
    q: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    k_chunk: Option<&DevBuf>,
    v_chunk: Option<&DevBuf>,
    block_table: Option<&DevBuf>,
    out: &mut DevBuf,
    slot: usize,
    start_pos: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    max_pages: usize,
    state_slots: usize,
    ring: bool,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || head_dim != 128 || heads != 4 * kv_heads || state_slots == 0 || slot >= state_slots {
        return Err(CudaError(1));
    }
    if !ring && block_table.is_none() {
        return Err(CudaError(1));
    }
    if ring && (k_chunk.is_none() || v_chunk.is_none()) {
        return Err(CudaError(1));
    }
    need(q, rows * heads * head_dim * 2, "gqa_attn_prefill_mma q")?;
    need(out, rows * heads * head_dim * 2, "gqa_attn_prefill_mma out")?;
    let cache_min =
        if ring { state_slots * RING_TOKENS * kv_heads * head_dim * 2 } else { PAGE_TOKENS * kv_heads * head_dim * 2 };
    need(k_cache, cache_min, "gqa_attn_prefill_mma k_cache")?;
    need(v_cache, cache_min, "gqa_attn_prefill_mma v_cache")?;
    if let Some(bt) = block_table {
        need(bt, state_slots * max_pages * 4, "gqa_attn_prefill_mma block_table")?;
    }
    if let Some(c) = k_chunk {
        need(c, rows * kv_heads * head_dim * 2, "gqa_attn_prefill_mma k_chunk")?;
    }
    if let Some(c) = v_chunk {
        need(c, rows * kv_heads * head_dim * 2, "gqa_attn_prefill_mma v_chunk")?;
    }
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_gqa_attn_prefill_mma(
            q.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            opt_ptr(k_chunk),
            opt_ptr(v_chunk),
            opt_ptr(block_table),
            out.ptr(),
            i(slot)?,
            i(start_pos)?,
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            i(window)?,
            i(max_pages)?,
            i(state_slots)?,
            i32::from(ring),
            scale,
            st.raw(),
        )
    })
}

/// Copy the winning path's K/V rows (`k_rows` / `v_rows` bf16 `[rows, kv_heads, head_dim]`, e.g. [`qk_rope_kv_write`]'s
/// `k_out` / `v_out`) into the committed cache: for `j in 0 .. keep`, row `path[j]` goes to logical position
/// `base_pos + j` of `slot` (`ring` 0 paged with `block_table`, 1 the 512-token ring).
pub fn kv_commit_path(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    path: &DevBuf,
    keep: usize,
    base_pos: usize,
    slot: usize,
    block_table: Option<&DevBuf>,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    rows: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pages: usize,
    n_slots: usize,
    ring: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 || (head_dim != 128 && head_dim != 64) || (!ring && block_table.is_none()) {
        return Err(CudaError(1));
    }
    need(path, keep * 4, "kv_commit_path path")?;
    need(k_rows, rows * kv_heads * head_dim * 2, "kv_commit_path k_rows")?;
    need(v_rows, rows * kv_heads * head_dim * 2, "kv_commit_path v_rows")?;
    let cache_min = if ring { n_slots * RING_TOKENS * kv_heads * head_dim * 2 } else { PAGE_TOKENS * kv_heads * head_dim * 2 };
    need(k_cache, cache_min, "kv_commit_path k_cache")?;
    need(v_cache, cache_min, "kv_commit_path v_cache")?;
    if let Some(bt) = block_table {
        need(bt, n_slots * max_pages * 4, "kv_commit_path block_table")?;
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_kv_commit_path(
            k_rows.ptr(),
            v_rows.ptr(),
            path.ptr(),
            i(keep)?,
            i(base_pos)?,
            i(slot)?,
            opt_ptr(block_table),
            k_cache.ptr(),
            v_cache.ptr(),
            i(kv_heads)?,
            i(head_dim)?,
            i(max_pages)?,
            i(n_slots)?,
            i32::from(ring),
            st.raw(),
        )
    })
}

/// Batched all-layer [`kv_commit_path`]: `k_row_ptrs` / `v_row_ptrs` / `k_cache_ptrs` / `v_cache_ptrs` are device
/// arrays (`n_layers` u64 entries) of `const u16*` / `u16*` pointers to each attention layer's row-indexed K/V and
/// committed cache, and `is_ring` is a device i32 array (`n_layers` entries: `0` = paged full cache via `block_table`,
/// `1` = 512-token sliding ring). One launch commits half the attention layers at once (grid `(blocks, n_layers)`).
/// `state_slots` is the KV cache's slot count (`n_slots`).
pub fn kv_commit_path_all(
    k_row_ptrs: &DevBuf,
    v_row_ptrs: &DevBuf,
    k_cache_ptrs: &DevBuf,
    v_cache_ptrs: &DevBuf,
    is_ring: &DevBuf,
    n_layers: usize,
    path: &DevBuf,
    keep: usize,
    base_pos: usize,
    slot: usize,
    block_table: &DevBuf,
    kv_heads: usize,
    head_dim: usize,
    max_pages: usize,
    state_slots: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 || (head_dim != 128 && head_dim != 64) {
        return Err(CudaError(1));
    }
    need(k_row_ptrs, n_layers * 8, "kv_commit_path_all k_row_ptrs")?;
    need(v_row_ptrs, n_layers * 8, "kv_commit_path_all v_row_ptrs")?;
    need(k_cache_ptrs, n_layers * 8, "kv_commit_path_all k_cache_ptrs")?;
    need(v_cache_ptrs, n_layers * 8, "kv_commit_path_all v_cache_ptrs")?;
    need(is_ring, n_layers * 4, "kv_commit_path_all is_ring")?;
    need(path, keep * 4, "kv_commit_path_all path")?;
    if max_pages > 0 && state_slots > 0 {
        need(block_table, state_slots * max_pages * 4, "kv_commit_path_all block_table")?;
    }
    if n_layers == 0 || keep == 0 || state_slots == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_kv_commit_path_all(
            k_row_ptrs.ptr(),
            v_row_ptrs.ptr(),
            k_cache_ptrs.ptr(),
            v_cache_ptrs.ptr(),
            is_ring.ptr(),
            i(n_layers)?,
            path.ptr(),
            i(keep)?,
            i(base_pos)?,
            i(slot)?,
            block_table.ptr(),
            i(kv_heads)?,
            i(head_dim)?,
            i(max_pages)?,
            i(state_slots)?,
            stream.raw(),
        )
    })
}

/// Per-head sigmoid attention output gate: `attn_out[r, h, :] = bf16(bf16(attn_out[r, h, :]) * bf16(sigmoid(dot(h_in[r],
/// gate_proj[h]))))` in place. `h_in` bf16 `[rows, hidden]`, `gate_proj` bf16 `[heads, hidden]`, `attn_out` bf16
/// `[rows, heads, head_dim]`, `head_dim % 32 == 0`.
pub fn attn_head_gate(
    h_in: &DevBuf,
    gate_proj: &DevBuf,
    attn_out: &mut DevBuf,
    rows: usize,
    heads: usize,
    hidden: usize,
    head_dim: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || hidden == 0 || head_dim == 0 || head_dim % 32 != 0 {
        return Err(CudaError(1));
    }
    need(h_in, rows * hidden * 2, "attn_head_gate h_in")?;
    need(gate_proj, heads * hidden * 2, "attn_head_gate gate_proj")?;
    need(attn_out, rows * heads * head_dim * 2, "attn_head_gate attn_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_attn_head_gate(
            h_in.ptr(),
            gate_proj.ptr(),
            attn_out.ptr(),
            i(rows)?,
            i(heads)?,
            i(hidden)?,
            i(head_dim)?,
            st.raw(),
        )
    })
}

/// Vision gated 3x3 depthwise spatial conv over the 2x2 merge grid: `bcx` bf16 `[rows, 3 * channels]`, `weight` bf16
/// `[channels, 3, 3]`, `y` bf16 `[rows, channels]`; `frame_off` i32 `[n_frames + 1]` token offsets, `frame_h` / `frame_w`
/// i32 `[n_frames]`.
pub fn vision_conv2d(
    bcx: &DevBuf,
    weight: &DevBuf,
    y: &mut DevBuf,
    frame_off: &DevBuf,
    frame_h: &DevBuf,
    frame_w: &DevBuf,
    rows: usize,
    n_frames: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if channels == 0 || channels > 8192 || n_frames == 0 {
        return Err(CudaError(1));
    }
    need(bcx, rows * 3 * channels * 2, "vision_conv2d bcx")?;
    need(weight, channels * 9 * 2, "vision_conv2d weight")?;
    need(y, rows * channels * 2, "vision_conv2d y")?;
    need(frame_off, (n_frames + 1) * 4, "vision_conv2d frame_off")?;
    need(frame_h, n_frames * 4, "vision_conv2d frame_h")?;
    need(frame_w, n_frames * 4, "vision_conv2d frame_w")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_vision_conv2d(
            bcx.ptr(),
            weight.ptr(),
            y.ptr(),
            frame_off.ptr(),
            frame_h.ptr(),
            frame_w.ptr(),
            i(rows)?,
            i(n_frames)?,
            i(channels)?,
            st.raw(),
        )
    })
}

/// Vision QK RMSNorm + axial 2D RoPE: `q_in` bf16 `[rows, heads, head_dim]`, `k_in` bf16 `[rows, kv_heads, head_dim]`,
/// gamma bf16 `[head_dim]`, `pos_h` / `pos_w` i32 `[rows]`, `head_dim` 64.
pub fn vision_qk_axial_rope(
    q_in: &DevBuf,
    k_in: &DevBuf,
    q_gamma: &DevBuf,
    k_gamma: &DevBuf,
    q_out: &mut DevBuf,
    k_out: &mut DevBuf,
    pos_h: &DevBuf,
    pos_w: &DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || head_dim != VISION_HEAD_DIM || !(eps > 0.0) || !(theta > 0.0) {
        return Err(CudaError(1));
    }
    need(q_in, rows * heads * head_dim * 2, "vision_rope q_in")?;
    need(k_in, rows * kv_heads * head_dim * 2, "vision_rope k_in")?;
    need(q_gamma, head_dim * 2, "vision_rope q_gamma")?;
    need(k_gamma, head_dim * 2, "vision_rope k_gamma")?;
    need(q_out, rows * heads * head_dim * 2, "vision_rope q_out")?;
    need(k_out, rows * kv_heads * head_dim * 2, "vision_rope k_out")?;
    need(pos_h, rows * 4, "vision_rope pos_h")?;
    need(pos_w, rows * 4, "vision_rope pos_w")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_vision_qk_axial_rope(
            q_in.ptr(),
            k_in.ptr(),
            q_gamma.ptr(),
            k_gamma.ptr(),
            q_out.ptr(),
            k_out.ptr(),
            pos_h.ptr(),
            pos_w.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            eps,
            theta,
            st.raw(),
        )
    })
}

/// Vision per-frame bidirectional GQA: `q` bf16 `[rows, heads, head_dim]`, `k` / `v` bf16 `[rows, kv_heads, head_dim]`,
/// `out` bf16 `[rows, heads, head_dim]`, `frame_off` i32 `[n_frames + 1]`, `scale` = `head_dim^-0.5`.
pub fn vision_bidir_attn(
    q: &DevBuf,
    k: &DevBuf,
    v: &DevBuf,
    out: &mut DevBuf,
    frame_off: &DevBuf,
    rows: usize,
    n_frames: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || (head_dim != 64 && head_dim != 128) {
        return Err(CudaError(1));
    }
    need(q, rows * heads * head_dim * 2, "vision_attn q")?;
    need(k, rows * kv_heads * head_dim * 2, "vision_attn k")?;
    need(v, rows * kv_heads * head_dim * 2, "vision_attn v")?;
    need(out, rows * heads * head_dim * 2, "vision_attn out")?;
    need(frame_off, (n_frames + 1) * 4, "vision_attn frame_off")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_vision_bidir_attn(
            q.ptr(),
            k.ptr(),
            v.ptr(),
            out.ptr(),
            frame_off.ptr(),
            i(rows)?,
            i(n_frames)?,
            i(heads)?,
            i(kv_heads)?,
            i(head_dim)?,
            scale,
            st.raw(),
        )
    })
}

/// Projector norm / activation. `mode`: 0 = LayerNorm (weight + bias, `eps`, bf16 out); 1 = exact GELU over `rows * dim`
/// elements (`weight` / `bias` ignored, `rows` may be 1 and `dim` the element count); 2 = LayerNorm then exact GELU.
/// `x` / `y` bf16 `[rows, dim]`, `weight` / `bias` bf16 `[dim]`.
pub fn layernorm_gelu(
    x: &DevBuf,
    weight: Option<&DevBuf>,
    bias: Option<&DevBuf>,
    y: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    mode: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if dim == 0 || mode > 2 {
        return Err(CudaError(1));
    }
    need(x, rows * dim * 2, "layernorm_gelu x")?;
    need(y, rows * dim * 2, "layernorm_gelu y")?;
    if mode != 1 {
        if !(eps > 0.0) || weight.is_none() || bias.is_none() {
            return Err(CudaError(1));
        }
        need(weight.unwrap(), dim * 2, "layernorm_gelu weight")?;
        need(bias.unwrap(), dim * 2, "layernorm_gelu bias")?;
    }
    CudaError::check(unsafe {
        ffi::gb_lfm3_layernorm_gelu(x.ptr(), opt_ptr(weight), opt_ptr(bias), y.ptr(), i(rows)?, i(dim)?, eps, i(mode)?, st.raw())
    })
}

/// Greedy argmax of bf16 `logits` `[rows, vocab]`: `out_ids` i32 `[rows]`, `out_vals` f32 `[rows]`. One launch, no
/// workspace; bit-identical to [`crate::glue::topk`] with `count = 1` (value DESC, lower id on ties; NaN -> -inf,
/// -0 -> +0), row invariant.
pub fn argmax_bf16(
    logits: &DevBuf,
    out_ids: &mut DevBuf,
    out_vals: &mut DevBuf,
    rows: usize,
    vocab: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if vocab == 0 {
        return Err(CudaError(1));
    }
    if rows == 0 {
        return Ok(());
    }
    let logit_bytes = rows.checked_mul(vocab).and_then(|n| n.checked_mul(2)).ok_or(CudaError(1))?;
    need(logits, logit_bytes, "argmax_bf16 logits")?;
    need(out_ids, rows * 4, "argmax_bf16 out_ids")?;
    need(out_vals, rows * 4, "argmax_bf16 out_vals")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_argmax_bf16(logits.ptr(), out_ids.ptr(), out_vals.ptr(), i(rows)?, i(vocab)?, st.raw())
    })
}

/// Bytes of the split-K partial-key scratch the two-stage argmax needs: `rows * ARGMAX_SPLITS * 8` (one u64 ordered key
/// per (row, split); 2 KB at 64 rows).
pub fn argmax_bf16_workspace_bytes(rows: usize) -> usize {
    rows * ARGMAX_SPLITS * 8
}

/// Two-stage greedy argmax of bf16 `logits` `[rows, vocab]`: the same result as [`argmax_bf16`] (bit-identical), but
/// the vocab of each row is split across [`ARGMAX_SPLITS`] CTAs (grid `(4, rows)`) into `workspace`
/// ([`argmax_bf16_workspace_bytes`] bytes) and reduced by a one-warp-per-row kernel, so a 24-row logits tensor fills
/// 96 CTAs (two exact waves) instead of 24 on a 48-SM part.
pub fn argmax_bf16_ws(
    logits: &DevBuf,
    out_ids: &mut DevBuf,
    out_vals: &mut DevBuf,
    workspace: &mut DevBuf,
    rows: usize,
    vocab: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if vocab == 0 {
        return Err(CudaError(1));
    }
    if rows == 0 {
        return Ok(());
    }
    let logit_bytes = rows.checked_mul(vocab).and_then(|n| n.checked_mul(2)).ok_or(CudaError(1))?;
    need(logits, logit_bytes, "argmax_bf16_ws logits")?;
    need(out_ids, rows * 4, "argmax_bf16_ws out_ids")?;
    need(out_vals, rows * 4, "argmax_bf16_ws out_vals")?;
    need(workspace, argmax_bf16_workspace_bytes(rows), "argmax_bf16_ws workspace")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_argmax_bf16_ws(logits.ptr(), out_ids.ptr(), out_vals.ptr(), workspace.ptr(), i(rows)?, i(vocab)?, st.raw())
    })
}

/// Projector LayerNorm (`eps` = 1e-6, weight + bias, bf16 in and out).
pub fn layernorm(
    x: &DevBuf,
    weight: &DevBuf,
    bias: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    layernorm_gelu(x, Some(weight), Some(bias), y, rows, dim, eps, 0, st)
}

/// Exact GELU `bf16(0.5 * x * (1 + erf(x / sqrt(2))))` over `n` elements (x, y bf16; y may alias x).
pub fn gelu(x: &DevBuf, y: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    if n == 0 {
        return Ok(());
    }
    layernorm_gelu(x, None, None, y, 1, n, 0.0, 1, st)
}

/// Fused SwiGLU + EXL3 rotate-in: `xh_out = rot_in(bf16(silu(gate) * up))` in the layout
/// [`gb_cuda::exl3_linear::Exl3Weights::forward_plan_prerotated`] reads. `gate` / `up` bf16 `[rows, hidden]`,
/// `suh` fp16 `[hidden]` (the w2 layer's scale vector), `hidden` a multiple of 128. `frag_layout == false`: `xh_out`
/// fp16 `[rows, hidden]` row-major (1..=16 rows, `rot_in`'s layout); `frag_layout == true`: `xh_out` fp16 in
/// `rot_in_frag`'s mma A-fragment layout of `ceil(rows / 16)` 16-row tiles (`17..=32` rows). The bits are
/// `glue::swiglu` followed by `gb_exl3_rotate_in` / `gb_exl3_rotate_in_frag`, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_rot_in_frag(
    gate: &DevBuf,
    up: &DevBuf,
    suh: &DevBuf,
    xh_out: &mut DevBuf,
    rows: usize,
    hidden: usize,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if hidden == 0 || hidden % 128 != 0 || (frag_layout && rows > 64) {
        return Err(CudaError(1));
    }
    if rows == 0 {
        return Ok(());
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    need(gate, rows * hidden * 2, "swiglu_rot_in_frag gate")?;
    need(up, rows * hidden * 2, "swiglu_rot_in_frag up")?;
    need(suh, hidden * 2, "swiglu_rot_in_frag suh")?;
    need(xh_out, m_rows * hidden * 2, "swiglu_rot_in_frag xh_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_swiglu_rot_in_frag(
            gate.ptr(),
            up.ptr(),
            suh.ptr(),
            xh_out.ptr(),
            i(rows)?,
            i(hidden)?,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

// ----------------------------------------------------------------------------------- fused producer kernels

/// Fused RMSNorm + EXL3 rotate-in: `xh_out = rot_in(bf16(rmsnorm(x, gamma)))` in the layout
/// [`gb_cuda::exl3_linear::Exl3Weights::forward_plan_prerotated`] reads. `frag_layout == rows > 16` (row-major for
/// `1..=16` rows, mma A-fragment for `17..=32` rows); bits are [`rmsnorm`] followed by `gb_exl3_rotate_in(_frag)`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_rot_in(
    x: &DevBuf,
    gamma: &DevBuf,
    suh: &DevBuf,
    xh_out: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > 64 || dim == 0 || dim % 128 != 0 || dim > 16384 || !(eps > 0.0) || frag_layout != (rows > 16) {
        return Err(CudaError(1));
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    need(x, rows * dim * 2, "rmsnorm_rot_in x")?;
    need(gamma, dim * 2, "rmsnorm_rot_in gamma")?;
    need(suh, dim * 2, "rmsnorm_rot_in suh")?;
    need(xh_out, m_rows * dim * 2, "rmsnorm_rot_in xh_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_rmsnorm_rot_in(
            x.ptr(),
            gamma.ptr(),
            suh.ptr(),
            xh_out.ptr(),
            i(rows)?,
            i(dim)?,
            eps,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

/// Fused post-norm residual add + RMSNorm + EXL3 rotate-in for `n_out` (`1..=3`) weight inputs:
/// `resid = bf16(bf16(resid) + bf16(rmsnorm(x, gamma1)))`, `normed = bf16((resid * inv) * gamma2)` (written to `normed`
/// when given), `xh_out[o] = rot_in(bf16(normed * suh[o]))`. Bits are [`rmsnorm_add_norm`] followed by
/// `gb_exl3_rotate_in(_frag)` for each `suh[o]`, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_add_norm_rot_in(
    x: &DevBuf,
    gamma1: &DevBuf,
    resid: &mut DevBuf,
    gamma2: &DevBuf,
    normed: Option<&mut DevBuf>,
    suhs: &[&DevBuf],
    xhs: &mut [&mut DevBuf],
    rows: usize,
    dim: usize,
    eps: f32,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_out = suhs.len();
    if rows == 0
        || rows > 64
        || dim == 0
        || dim % 128 != 0
        || dim > 16384
        || !(eps > 0.0)
        || frag_layout != (rows > 16)
        || n_out == 0
        || n_out > 3
        || xhs.len() != n_out
    {
        return Err(CudaError(1));
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    need(x, rows * dim * 2, "rmsnorm_add_norm_rot_in x")?;
    need(gamma1, dim * 2, "rmsnorm_add_norm_rot_in gamma1")?;
    need(resid, rows * dim * 2, "rmsnorm_add_norm_rot_in resid")?;
    need(gamma2, dim * 2, "rmsnorm_add_norm_rot_in gamma2")?;
    if let Some(nb) = normed.as_ref() {
        need(nb, rows * dim * 2, "rmsnorm_add_norm_rot_in normed")?;
    }
    for o in 0..n_out {
        need(suhs[o], dim * 2, "rmsnorm_add_norm_rot_in suh")?;
        need(xhs[o], m_rows * dim * 2, "rmsnorm_add_norm_rot_in xh_out")?;
    }
    let null = core::ptr::null::<core::ffi::c_void>();
    let null_mut = core::ptr::null_mut::<core::ffi::c_void>();
    let mut suhp = [null; 3];
    let mut xhp = [null_mut; 3];
    for o in 0..n_out {
        suhp[o] = suhs[o].ptr();
        xhp[o] = xhs[o].ptr();
    }
    let normed_ptr = match normed {
        Some(nb) => nb.ptr(),
        None => null_mut,
    };
    CudaError::check(unsafe {
        ffi::gb_lfm3_rmsnorm_add_norm_rot_in(
            x.ptr(),
            gamma1.ptr(),
            resid.ptr(),
            gamma2.ptr(),
            normed_ptr,
            i(n_out)?,
            suhp[0],
            suhp[1],
            suhp[2],
            xhp[0],
            xhp[1],
            xhp[2],
            i(rows)?,
            i(dim)?,
            eps,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

/// Fused attention output gate + EXL3 rotate-in for `o_proj`: scales each head of `attn_out` (`[rows, heads, 128]`) by
/// `bf16(sigmoid(dot(h_in[r], gate_proj[h])))` (the [`attn_head_gate`] arithmetic), then rotates each 128-wide head with
/// `suh` into `xh_out` (same `frag_layout` contract as [`swiglu_rot_in_frag`]). Bits equal `attn_head_gate` followed by
/// `gb_exl3_rotate_in(_frag)` bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn gate_mul_rot_in(
    h_in: &DevBuf,
    gate_proj: &DevBuf,
    attn_out: &DevBuf,
    suh: &DevBuf,
    xh_out: &mut DevBuf,
    rows: usize,
    heads: usize,
    hidden: usize,
    head_dim: usize,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > 64 || heads == 0 || hidden == 0 || head_dim != 128 || frag_layout != (rows > 16) {
        return Err(CudaError(1));
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    let q_dim = heads * head_dim;
    need(h_in, rows * hidden * 2, "gate_mul_rot_in h_in")?;
    need(gate_proj, heads * hidden * 2, "gate_mul_rot_in gate_proj")?;
    need(attn_out, rows * q_dim * 2, "gate_mul_rot_in attn_out")?;
    need(suh, q_dim * 2, "gate_mul_rot_in suh")?;
    need(xh_out, m_rows * q_dim * 2, "gate_mul_rot_in xh_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_gate_mul_rot_in(
            h_in.ptr(),
            gate_proj.ptr(),
            attn_out.ptr(),
            suh.ptr(),
            xh_out.ptr(),
            i(rows)?,
            i(heads)?,
            i(hidden)?,
            i(head_dim)?,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

/// Fused exact tree conv + EXL3 rotate-in for `out_proj`: `xh_out = rot_in(bf16(conv7_tree(...)), suh)` in the same
/// `frag_layout` contract; bits equal [`conv7_tree`] followed by `gb_exl3_rotate_in(_frag)` bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn conv7_tree_rot_in(
    bcx: &DevBuf,
    weight: &DevBuf,
    committed_state: &DevBuf,
    parents: &DevBuf,
    suh: &DevBuf,
    xh_out: &mut DevBuf,
    rows: usize,
    channels: usize,
    slot: usize,
    state_slots: usize,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > 64 || channels == 0 || channels % 128 != 0 || state_slots == 0 || frag_layout != (rows > 16) {
        return Err(CudaError(1));
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    need(bcx, rows * 3 * channels * 2, "conv7_tree_rot_in bcx")?;
    need(weight, channels * CONV_K * 2, "conv7_tree_rot_in weight")?;
    need(committed_state, state_slots * CONV_STATE * channels * 2, "conv7_tree_rot_in state")?;
    need(parents, rows * 4, "conv7_tree_rot_in parents")?;
    need(suh, channels * 2, "conv7_tree_rot_in suh")?;
    need(xh_out, m_rows * channels * 2, "conv7_tree_rot_in xh_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_tree_rot_in(
            bcx.ptr(),
            weight.ptr(),
            committed_state.ptr(),
            parents.ptr(),
            suh.ptr(),
            xh_out.ptr(),
            i(rows)?,
            i(channels)?,
            i(slot)?,
            i(state_slots)?,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

/// Fused chain conv (one sequence) + EXL3 rotate-in for `out_proj`: state and undo update exactly as [`conv7_forward`]
/// with `n_seq == 1`, and each row's bf16 conv output rotated with `suh` into `xh_out`. Bits equal [`conv7_forward`]
/// followed by `gb_exl3_rotate_in(_frag)` bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn conv7_forward_rot_in(
    bcx: &DevBuf,
    weight: &DevBuf,
    state: &mut DevBuf,
    y_unused: &mut DevBuf,
    undo: Option<&DevBuf>,
    slots: &DevBuf,
    row_seq_off: &DevBuf,
    row_seq_len: &DevBuf,
    suh: &DevBuf,
    xh_out: &mut DevBuf,
    n_seq: usize,
    rows: usize,
    channels: usize,
    state_slots: usize,
    frag_layout: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let _ = y_unused;
    if n_seq != 1
        || rows == 0
        || rows > 64
        || channels == 0
        || channels % 512 != 0
        || state_slots == 0
        || frag_layout != (rows > 16)
    {
        return Err(CudaError(1));
    }
    let m_rows = if frag_layout { rows.div_ceil(16) * 16 } else { rows };
    need(bcx, rows * 3 * channels * 2, "conv7_forward_rot_in bcx")?;
    need(weight, channels * CONV_K * 2, "conv7_forward_rot_in weight")?;
    need(state, state_slots * CONV_STATE * channels * 2, "conv7_forward_rot_in state")?;
    if let Some(u) = undo.as_ref() {
        need(u, (CONV_STATE + rows) * channels * 2, "conv7_forward_rot_in undo")?;
    }
    need(slots, 4, "conv7_forward_rot_in slots")?;
    need(row_seq_off, 4, "conv7_forward_rot_in row_seq_off")?;
    need(row_seq_len, 4, "conv7_forward_rot_in row_seq_len")?;
    need(suh, channels * 2, "conv7_forward_rot_in suh")?;
    need(xh_out, m_rows * channels * 2, "conv7_forward_rot_in xh_out")?;
    CudaError::check(unsafe {
        ffi::gb_lfm3_conv7_forward_rot_in(
            bcx.ptr(),
            weight.ptr(),
            state.ptr(),
            opt_ptr_mut(undo),
            slots.ptr(),
            row_seq_off.ptr(),
            row_seq_len.ptr(),
            suh.ptr(),
            xh_out.ptr(),
            i(rows)?,
            i(channels)?,
            i(state_slots)?,
            i32::from(frag_layout),
            st.raw(),
        )
    })
}

// ------------------------------------------------------------------------------- batched pre-rotated EXL3 decode

/// The decode path on `n` independent BF16 layers of one K at once over inputs ALREADY rotated into the decode kernel's
/// layout (`xhs[i]`, each by layer `i`'s own `suh`; row-major for `m <= 16`, mma A-fragment for `17 <= m <= 32`), with an
/// explicit `(sk, wk)` plan: exactly `exl3_split::forward_batch_plan` minus the input rotation launch. One launch of all
/// layers' decode blocks (`gb_exl3_linear_grouped_plan`): `sk == 1` finishes into `ys[i]` directly, `sk > 1` writes the
/// split partials to `ws` and finishes every layer with one `gb_exl3_rotate_out_sk_n`. Uniform width/k2/bits/codebook only
/// (the same condition `forward_batch_plan` groups on); a layer's bits are its own `forward_plan_prerotated`'s.
#[allow(clippy::too_many_arguments)]
pub fn exl3_batch_plan_prerotated(
    layers: &[&Exl3Weights],
    xhs: &[&DevBuf],
    ys: &mut [&mut DevBuf],
    m: usize,
    sk: usize,
    wk: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    use crate::exl3_linear::Dtype;
    use gb_exl3::Codebook;
    let n = layers.len();
    let k = layers.first().map_or(0, |w| w.k);
    if n == 0 || n > crate::exl3_split::BATCH_MAX_LAYERS || xhs.len() != n || ys.len() != n || m == 0 || m > 32 || sk == 0 {
        return Err(CudaError(1));
    }
    let w0 = layers[0];
    let uniform =
        layers.iter().all(|w| w.k == k && w.k2 % 2 == 0 && w.k2 == w0.k2 && w.bits == w0.bits && w.codebook == w0.codebook);
    if !uniform {
        return Err(CudaError(1));
    }
    for (i, w) in layers.iter().enumerate() {
        if xhs[i].bytes() < m * k * 2 || ys[i].bytes() < m * w.n * 2 {
            return Err(CudaError(1));
        }
    }
    if sk > 1 && ws.bytes() < crate::exl3_split::batch_workspace_bytes_plan(layers, m, sk) {
        return Err(CudaError(1));
    }
    let cb = match w0.codebook {
        Codebook::Inst3 => 0i32,
        Codebook::Mcg => 1i32,
        Codebook::Mul1 => 2i32,
    };
    let y_dtype = Dtype::BF16 as i32;
    #[cfg(not(gb_no_cuda))]
    {
        let xf_bytes = |w: &Exl3Weights| ((m + 15) / 16 * 16 * w.k * 2).div_ceil(256) * 256;
        let mut off = 0usize;
        let mut xhp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
        let mut zp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
        let mut svhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
        let mut biasp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
        let mut yp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
        let mut ns: Vec<i32> = Vec::with_capacity(n);
        for (i, w) in layers.iter().enumerate() {
            xhp.push(xhs[i].ptr());
            zp.push(if sk > 1 { ws.ptr_at(off + xf_bytes(w)) } else { core::ptr::null_mut() });
            svhp.push(w.svh.ptr() as *const _);
            biasp.push(w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _));
            yp.push(ys[i].ptr());
            ns.push(w.n as i32);
            off += w.workspace_bytes_plan(m, sk).div_ceil(256) * 256;
        }
        let tp: Vec<*const core::ffi::c_void> = layers.iter().map(|w| w.trellis.ptr() as *const _).collect();
        CudaError::check(unsafe {
            ffi::gb_exl3_linear_grouped_plan(
                xhp.as_ptr(),
                tp.as_ptr(),
                ns.as_ptr(),
                svhp.as_ptr(),
                biasp.as_ptr(),
                yp.as_ptr(),
                zp.as_ptr(),
                i(n)?,
                i(m)?,
                i(k)?,
                i(w0.bits)?,
                cb,
                i(sk)?,
                i(wk)?,
                y_dtype,
                st.raw(),
            )
        })?;
        if sk == 1 {
            return Ok(());
        }
        let cp: Vec<*const core::ffi::c_void> = zp.iter().map(|p| *p as *const _).collect();
        let sks: Vec<i32> = vec![i(sk)?; n];
        CudaError::check(unsafe {
            ffi::gb_exl3_rotate_out_sk_n(
                cp.as_ptr(),
                svhp.as_ptr(),
                biasp.as_ptr(),
                yp.as_ptr(),
                ns.as_ptr(),
                sks.as_ptr(),
                i(n)?,
                i(m)?,
                y_dtype,
                st.raw(),
            )
        })
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (k, cb, y_dtype);
        for (i, w) in layers.iter().enumerate() {
            w.forward_plan_prerotated(xhs[i], &mut *ys[i], m, sk, wk, &mut *ws, st)?;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------------------------------- host mirrors

/// Pure-Rust host mirrors of the kernels above: the same arithmetic in the same order, no device.
///
/// Rounding and order (see `csrc/lfm3_ops.cu`): bf16 enters fp32 by `<< 16`, leaves by round-to-nearest-even; every op is
/// a separate multiply / add (`--fmad=false`); a warp reduction is the xor butterfly 16, 8, 4, 2, 1; a block reduction is
/// the 256-thread partials, warp butterflies, then warps 0..7 added in order. The partial ownership differs by kernel:
/// `layernorm_k` / `gelu_k` are element-strided (`lane t` sums `t, t + 256, ...`), `rmsnorm_k` / `rmsnorm_add_k` own
/// 8-element blocks (`t` sums blocks `b = t, t + 256, ...`, elements in index order — the `uint4` load order), the head
/// gate owns 8-element blocks per lane (`b = l, l + 32, ...`), and the attention kernels split a row's key range into
/// fixed contiguous chunks (8 warps in `gqa_attn_k` / `vision_bidir_attn_k`, `splits` in `gqa_attn_split`) merged in
/// chunk order.
pub mod cpu {
    // The model constants, usable unqualified here and re-exported as `cpu::*` for the tests.
    pub use super::{
        CONV_K, CONV_STATE, FULL_ROTARY_PAIRS, FULL_THETA, GQA_PREFILL_TILE_K, GQA_PREFILL_TILE_Q, GQA_TREE_MMA_CHUNK,
        GQA_TREE_MMA_SPLITS, GQA_TREE_SHARED_CHUNK, GQA_TREE_SHARED_SPLITS, HEADS, HEAD_DIM, HIDDEN, KV_HEADS, LN_EPS, MAX_NODES,
        PAGE_TOKENS, PATH_STRIDE, RING_TOKENS, RMS_EPS, SLIDING_ROTARY_PAIRS, SLIDING_THETA, SLIDING_WINDOW, VISION_EPS,
        VISION_HEADS, VISION_HEAD_DIM, VISION_HIDDEN, VISION_KV_HEADS, VISION_THETA,
    };

    /// Threads per row of the block reductions (`lfm3_ops.cu` NORM_NT).
    pub const NORM_THREADS: usize = 256;

    extern "C" {
        // libm's f32 erf (the kernels' erff).
        fn erff(x: f32) -> f32;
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

    /// Sigmoid in fp32 (the kernels' `sigmoid_f`).
    pub fn sigmoid_f(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// SiLU in fp32 (the kernels' `silu_f`, glue.cu's swiglu activation): x / (1 + exp(-x)).
    pub fn silu_f(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// f32 to IEEE fp16 bits, round to nearest even (NaN stays a quiet NaN), as `__float2half_rn`.
    pub fn f32_to_f16_bits(f: f32) -> u16 {
        if f.is_nan() {
            return 0x7e00;
        }
        let bits = f.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp32 = (bits >> 23) & 0xff;
        let man = bits & 0x7fffff;
        if exp32 == 0xff {
            return sign | 0x7c00; // Inf
        }
        if exp32 == 0 {
            return sign; // f32 subnormal is far below the half subnormal range
        }
        let e = exp32 as i32 - 127;
        let sig = 0x800000u32 | man;
        if e >= -14 {
            // normal half: round the 24-bit significand to 11 bits
            let q = sig >> 13;
            let rem = sig & 0x1fff;
            let mut q = q + u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) == 1));
            let mut e = e;
            if q == 0x800 {
                q >>= 1;
                e += 1;
            }
            if e > 15 {
                return sign | 0x7c00;
            }
            sign | (((e + 15) as u16) << 10) | (q as u16 & 0x3ff)
        } else {
            // half subnormal: round value / 2^-24 = sig * 2^(e + 1)
            let s = -e - 1; // 14..24 for e in -15..-25 (e = -25 can still round up to one unit)
            if s > 24 {
                return sign;
            }
            let su = s as u32;
            let q = sig >> su;
            let half = 1u32 << (su - 1);
            let rem = sig & ((1u32 << su) - 1);
            let q = q + u32::from(rem > half || (rem == half && (q & 1) == 1));
            sign | q as u16 // q == 0x400 becomes the smallest normal (exp field 1, mantissa 0)
        }
    }

    /// IEEE fp16 bits to f32 (exact), as `__half2float`.
    pub fn f16_bits_to_f32(b: u16) -> f32 {
        let sign = ((b >> 15) & 1) as u32;
        let exp = ((b >> 10) & 0x1f) as u32;
        let man = (b & 0x3ff) as u32;
        let bits = if exp == 0 {
            if man == 0 {
                sign << 31
            } else {
                // subnormal: normalize
                let mut m = man;
                let mut e = -14i32;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                ((e + 127) as u32) << 23 | m << 13 | (sign << 31)
            }
        } else if exp == 31 {
            0x7f800000 | (man << 13) | (sign << 31)
        } else {
            ((exp + 112) << 23) | (man << 13) | (sign << 31)
        };
        f32::from_bits(bits)
    }

    /// Exact GELU in fp32 (the kernels' `gelu_f`): (0.5 * x) * (1 + erff(x / sqrt(2))).
    pub fn gelu_f(x: f32) -> f32 {
        (0.5 * x) * (1.0 + unsafe { erff(x * 0.707_106_78_f32) })
    }

    /// Sum of 32 lanes in the kernel's xor-butterfly order (16, 8, 4, 2, 1). The butterfly gives every lane the same
    /// bits (`a + b` and `b + a` are the same f32), so folding the active lanes in half each round — 16 pairs, then 8,
    /// 4, 2, 1 — evaluates the same binary tree as the 32-lane kernel in lane 0.
    pub fn warp_sum_host(v: [f32; 32]) -> f32 {
        let mut u = [0f32; 16];
        for i in 0..16 {
            u[i] = v[i] + v[i + 16];
        }
        let mut w = [0f32; 8];
        for i in 0..8 {
            w[i] = u[i] + u[i ^ 8];
        }
        let mut x = [0f32; 4];
        for i in 0..4 {
            x[i] = w[i] + w[i ^ 4];
        }
        let mut y = [0f32; 2];
        for i in 0..2 {
            y[i] = x[i] + x[i ^ 2];
        }
        y[0] + y[1]
    }

    /// Sum of [`NORM_THREADS`] per-thread partials: warp butterflies, then warps 0..7 added in order (`block_sum`).
    pub fn block_sum_host(parts: &[f32]) -> f32 {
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

    /// One thread's partial of an element-strided sum: `sum_{i = t, t + 256, ...} f(i)`, in increasing `i` (layernorm_k).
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

    /// One thread's partial of the rmsnorm_k / rmsnorm_add_k vector order: thread `t` owns the 8-element blocks
    /// `b = t, t + 256, ...` (kernel `uint4` loads), elements of each block in increasing index.
    fn thread_partials_x8(n: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..NORM_THREADS)
            .map(|t| {
                let mut acc = 0f32;
                let mut b = t;
                while 8 * b < n {
                    for k in 0..8 {
                        let i = 8 * b + k;
                        if i < n {
                            acc += f(i);
                        }
                    }
                    b += NORM_THREADS;
                }
                acc
            })
            .collect()
    }

    // ----------------------------------------------------------------------------------------------- norms

    /// Host mirror of `gb_lfm3_rmsnorm`: `x` `[rows, dim]` bf16 bits, `gamma` `[dim]` bf16.
    pub fn rmsnorm_host(x: &[u16], gamma: &[u16], rows: usize, dim: usize, eps: f32) -> Vec<u16> {
        let mut out = vec![0u16; rows * dim];
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let parts = thread_partials_x8(dim, |i| {
                let v = bf16_to_f32(xr[i]);
                v * v
            });
            let ss = block_sum_host(&parts);
            let inv = 1.0f32 / ((ss / dim as f32) + eps).sqrt();
            for d in 0..dim {
                out[r * dim + d] = f32_to_bf16((bf16_to_f32(xr[d]) * inv) * bf16_to_f32(gamma[d]));
            }
        }
        out
    }

    /// Host mirror of `gb_lfm3_rmsnorm_add`: `resid` is updated in place.
    pub fn rmsnorm_add_host(x: &[u16], gamma: &[u16], resid: &mut [u16], rows: usize, dim: usize, eps: f32) {
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let rr = &mut resid[r * dim..(r + 1) * dim];
            let parts = thread_partials_x8(dim, |i| {
                let v = bf16_to_f32(xr[i]);
                v * v
            });
            let ss = block_sum_host(&parts);
            let inv = 1.0f32 / ((ss / dim as f32) + eps).sqrt();
            for d in 0..dim {
                let n = f32_to_bf16((bf16_to_f32(xr[d]) * inv) * bf16_to_f32(gamma[d]));
                rr[d] = f32_to_bf16(bf16_to_f32(rr[d]) + bf16_to_f32(n));
            }
        }
    }

    /// Host mirror of `gb_lfm3_rmsnorm_add_norm`: the fused post-norm residual add + the next layer's RMSNorm in one
    /// pass. `resid` is updated in place and the normed rows are returned. The residual is the exact bits of
    /// [`rmsnorm_add_host`] and the output the exact bits of [`rmsnorm_host`] on that new residual: pass 1 computes the
    /// new residual and the squared-sum partials in the rmsnorm threads' 8-element-block ownership order, pass 2 uses
    /// the staged bf16 residual values (the kernel's registers) with the same order and rounding.
    pub fn rmsnorm_add_norm_host(
        x: &[u16],
        gamma1: &[u16],
        resid: &mut [u16],
        gamma2: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * dim];
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let rr = &mut resid[r * dim..(r + 1) * dim];
            let parts1 = thread_partials_x8(dim, |i| {
                let v = bf16_to_f32(xr[i]);
                v * v
            });
            let ss1 = block_sum_host(&parts1);
            let inv1 = 1.0f32 / ((ss1 / dim as f32) + eps).sqrt();
            let mut hbits = vec![0u16; dim];
            for i in 0..dim {
                let n = f32_to_bf16((bf16_to_f32(xr[i]) * inv1) * bf16_to_f32(gamma1[i]));
                hbits[i] = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(n));
            }
            rr.copy_from_slice(&hbits);
            // the new residual as the next rmsnorm reads it (bf16 bits widened), with rmsnorm_k's block order
            let hval: Vec<f32> = hbits.iter().map(|&b| bf16_to_f32(b)).collect();
            let parts2 = thread_partials_x8(dim, |i| {
                let v = hval[i];
                v * v
            });
            let ss2 = block_sum_host(&parts2);
            let inv2 = 1.0f32 / ((ss2 / dim as f32) + eps).sqrt();
            for d in 0..dim {
                out[r * dim + d] = f32_to_bf16((hval[d] * inv2) * bf16_to_f32(gamma2[d]));
            }
        }
        out
    }

    // ------------------------------------------------------------------------------------- short convolution

    /// `u = bf16(B * x)` of row `row`, channel `c` (bf16-rounded, as the kernel's `conv7_u`).
    pub fn conv7_u_host(bcx: &[u16], row: usize, c: usize, channels: usize) -> f32 {
        let bi = row * 3 * channels;
        rbf(bf16_to_f32(bcx[bi + c]) * bf16_to_f32(bcx[bi + 2 * channels + c]))
    }

    /// Host mirror of `gb_lfm3_conv7_forward`: `bcx` `[rows, 3 * channels]`, `weight` `[channels, 7]`, `state`
    /// `[state_slots, 6, channels]` (updated in place), `y` returned `[rows, channels]`. `undo` (optional)
    /// `[n_seq * 6 + rows, channels]` written like the kernel's.
    pub fn conv7_forward_host(
        bcx: &[u16],
        weight: &[u16],
        state: &mut [u16],
        slots: &[i32],
        row_seq_off: &[i32],
        row_seq_len: &[i32],
        channels: usize,
        mut undo: Option<&mut [u16]>,
    ) -> Vec<u16> {
        let n_seq = slots.len();
        let state_slots = state.len() / (CONV_STATE * channels);
        let rows = bcx.len() / (3 * channels);
        let mut y = vec![0u16; rows * channels];
        for seq in 0..n_seq {
            let slot = slots[seq];
            if slot < 0 || slot as usize >= state_slots {
                continue;
            }
            let slot = slot as usize;
            for c in 0..channels {
                let wt: Vec<f32> = (0..CONV_K).map(|k| bf16_to_f32(weight[c * CONV_K + k])).collect();
                let mut h = [0f32; CONV_STATE];
                for (k, hv) in h.iter_mut().enumerate() {
                    *hv = bf16_to_f32(state[(slot * CONV_STATE + k) * channels + c]);
                }
                if let Some(u) = undo.as_deref_mut() {
                    for k in 0..CONV_STATE {
                        u[(seq * CONV_STATE + k) * channels + c] = f32_to_bf16(h[k]);
                    }
                }
                let off = row_seq_off[seq] as usize;
                let len = row_seq_len[seq] as usize;
                for t in 0..len {
                    let row = off + t;
                    let u = conv7_u_host(bcx, row, c, channels);
                    if let Some(uo) = undo.as_deref_mut() {
                        uo[(n_seq * CONV_STATE + row) * channels + c] = f32_to_bf16(u);
                    }
                    let mut acc = 0f32;
                    for k in 0..CONV_STATE {
                        acc += wt[k] * h[k];
                    }
                    acc += wt[CONV_STATE] * u;
                    let conv = rbf(acc);
                    let cc = bf16_to_f32(bcx[(row * 3 + 1) * channels + c]);
                    y[row * channels + c] = f32_to_bf16(cc * conv);
                    for k in 0..CONV_STATE - 1 {
                        h[k] = h[k + 1];
                    }
                    h[CONV_STATE - 1] = u;
                }
                for k in 0..CONV_STATE {
                    state[(slot * CONV_STATE + k) * channels + c] = f32_to_bf16(h[k]);
                }
            }
        }
        y
    }

    /// Host mirror of `gb_lfm3_conv7_prefill` (kernels `conv7_prefill_k` + `conv7_state_commit_k`): the same
    /// per-channel arithmetic as `conv7_forward_host` with one sequence `slot`, computed with the kernel's 2D strips
    /// (32-row strips over the virtual input stream `U[t]` = gated input of row `t`, old state row `t + 6` for
    /// `t < 0`), then the state commit from the last six `U` values. Returns `y` `[rows, channels]`; `state` is updated
    /// in place for `slot` only. 0-ULP bit-identical to `conv7_forward_host` at every row count.
    pub fn conv7_prefill_host(
        bcx: &[u16],
        weight: &[u16],
        state: &mut [u16],
        slot: usize,
        rows: usize,
        channels: usize,
        state_slots: usize,
    ) -> Vec<u16> {
        let mut y = vec![0u16; rows * channels];
        if slot >= state_slots || rows == 0 {
            return y;
        }
        let strips = rows.div_ceil(32);
        for c in 0..channels {
            let wt: Vec<f32> = (0..CONV_K).map(|k| bf16_to_f32(weight[c * CONV_K + k])).collect();
            // virtual input stream U[t]: bf16 gated input of row t; old state row t + 6 for t < 0
            let u_row = |t: i64| -> f32 {
                if t >= 0 {
                    conv7_u_host(bcx, t as usize, c, channels)
                } else {
                    bf16_to_f32(state[(slot * CONV_STATE + (t + CONV_STATE as i64) as usize) * channels + c])
                }
            };
            for strip in 0..strips {
                let r0 = strip * 32;
                let r1 = (r0 + 32).min(rows);
                let mut win = [0f32; CONV_STATE];
                for (j, w) in win.iter_mut().enumerate() {
                    *w = u_row(r0 as i64 - CONV_STATE as i64 + j as i64);
                }
                for r in r0..r1 {
                    let uv = [win[0], win[1], win[2], win[3], win[4], win[5], conv7_u_host(bcx, r, c, channels)];
                    let mut acc = 0f32;
                    for k in 0..CONV_K {
                        acc += wt[k] * uv[k];
                    }
                    let conv = rbf(acc);
                    let cc = bf16_to_f32(bcx[(r * 3 + 1) * channels + c]);
                    y[r * channels + c] = f32_to_bf16(cc * conv);
                    for k in 0..CONV_STATE - 1 {
                        win[k] = win[k + 1];
                    }
                    win[CONV_STATE - 1] = uv[CONV_STATE];
                }
            }
            // state commit kernel: state[slot, j] = U[rows - 6 + j], staged before writing
            let mut nv = [0u16; CONV_STATE];
            for (j, v) in nv.iter_mut().enumerate() {
                let t = rows as i64 - CONV_STATE as i64 + j as i64;
                *v = if t >= 0 {
                    f32_to_bf16(conv7_u_host(bcx, t as usize, c, channels))
                } else {
                    state[(slot * CONV_STATE + (t + CONV_STATE as i64) as usize) * channels + c]
                };
            }
            for (j, &v) in nv.iter().enumerate() {
                state[(slot * CONV_STATE + j) * channels + c] = v;
            }
        }
        y
    }

    /// Host mirror of `gb_lfm3_conv7_rewind`: `state[slots[i]]` becomes undo window rows `[seq_keep[i], seq_keep[i] + 6)`.
    pub fn conv7_rewind_host(
        undo: &[u16],
        state: &mut [u16],
        slots: &[i32],
        row_seq_off: &[i32],
        seq_keep: &[i32],
        channels: usize,
    ) {
        let n_seq = slots.len();
        let state_slots = state.len() / (CONV_STATE * channels);
        for seq in 0..n_seq {
            let slot = slots[seq];
            if slot < 0 || slot as usize >= state_slots {
                continue;
            }
            let slot = slot as usize;
            let keep = seq_keep[seq] as usize;
            for j in 0..CONV_STATE {
                let src_row = if keep + j < CONV_STATE {
                    seq * CONV_STATE + keep + j
                } else {
                    n_seq * CONV_STATE + row_seq_off[seq] as usize + (keep + j - CONV_STATE)
                };
                for c in 0..channels {
                    state[(slot * CONV_STATE + j) * channels + c] = undo[src_row * channels + c];
                }
            }
        }
    }

    /// Host mirror of `gb_lfm3_conv7_tree`: `cstate` `[state_slots, 6, channels]` (read-only). Returns `y` `[rows, channels]`.
    pub fn conv7_tree_host(
        bcx: &[u16],
        weight: &[u16],
        cstate: &[u16],
        parents: &[i32],
        rows: usize,
        channels: usize,
        slot: usize,
        state_slots: usize,
    ) -> Vec<u16> {
        let mut y = vec![0u16; rows * channels];
        if slot >= state_slots {
            return y;
        }
        for r in 0..rows {
            let mut dep = 0usize;
            let mut q = parents[r];
            while q >= 0 && dep < rows {
                dep += 1;
                q = parents[q as usize];
            }
            for c in 0..channels {
                let wt: Vec<f32> = (0..CONV_K).map(|k| bf16_to_f32(weight[c * CONV_K + k])).collect();
                let mut uval = [0f32; CONV_K];
                let mut cur = r as i32;
                for lag in 0..CONV_K {
                    let v = if lag <= dep {
                        let v = conv7_u_host(bcx, cur as usize, c, channels);
                        if lag < CONV_STATE {
                            cur = parents[cur as usize];
                        }
                        v
                    } else {
                        let srow = CONV_STATE - (lag - dep);
                        bf16_to_f32(cstate[(slot * CONV_STATE + srow) * channels + c])
                    };
                    uval[CONV_STATE - lag] = v;
                }
                let mut acc = 0f32;
                for k in 0..CONV_K {
                    acc += wt[k] * uval[k];
                }
                let conv = rbf(acc);
                let cc = bf16_to_f32(bcx[(r * 3 + 1) * channels + c]);
                y[r * channels + c] = f32_to_bf16(cc * conv);
            }
        }
        y
    }

    /// Host mirror of `gb_lfm3_conv7_commit_path`: shifts `cstate[slot]` by the path's `u` rows.
    pub fn conv7_commit_path_host(
        bcx: &[u16],
        cstate: &mut [u16],
        path: &[i32],
        keep: usize,
        slot: usize,
        channels: usize,
        state_slots: usize,
    ) {
        if slot >= state_slots {
            return;
        }
        let old: Vec<u16> = cstate[slot * CONV_STATE * channels..(slot + 1) * CONV_STATE * channels].to_vec();
        for j in 0..CONV_STATE {
            for c in 0..channels {
                let srco = keep as i64 - CONV_STATE as i64 + j as i64;
                let v = if srco >= 0 {
                    f32_to_bf16(conv7_u_host(bcx, path[srco as usize] as usize, c, channels))
                } else {
                    old[(keep + j) * channels + c]
                };
                cstate[(slot * CONV_STATE + j) * channels + c] = v;
            }
        }
    }

    /// Host mirror of `gb_lfm3_conv7_commit_path_all`: shifts every layer's `cstate[slot]` by `path` — the batched
    /// launch is the per-layer shift applied to each `(bcx, cstate)` pair independently.
    pub fn conv7_commit_path_all_host(
        bcx_layers: &[&[u16]],
        cstate_layers: &mut [&mut [u16]],
        path: &[i32],
        keep: usize,
        slot: usize,
        channels: usize,
        state_slots: usize,
    ) {
        for (bcx, cstate) in bcx_layers.iter().zip(cstate_layers.iter_mut()) {
            conv7_commit_path_host(bcx, cstate, path, keep, slot, channels, state_slots);
        }
    }

    // ------------------------------------------------------------------------------- QK RMSNorm + RoPE

    /// `1 / theta^(2 p / head_dim)`.
    pub fn inv_freq_host(p: usize, head_dim: usize, theta: f32) -> f32 {
        1.0 / theta.powf((2 * p) as f32 / head_dim as f32)
    }

    /// Host mirror of the kernels' `rmsnorm_rope_vals`: one head vector `src` (bf16, `head_dim`), `gamma` (bf16, `head_dim`).
    /// Normalizes in fp32 (raw gamma, eps), rotates pairs `(d, d + head_dim / 2)` for `d < rotary_pairs` at angle
    /// `pos * inv_freq(d)`, leaves the zero-tail pairs on their exact normed bits, and rounds once to bf16.
    pub fn rmsnorm_rope_vals_host(
        src: &[u16],
        gamma: &[u16],
        pos: i32,
        rotary_pairs: usize,
        theta: f32,
        eps: f32,
        head_dim: usize,
    ) -> Vec<u16> {
        let dpl = head_dim / 32;
        let mut parts = [0f32; 32];
        for (lane, part) in parts.iter_mut().enumerate() {
            let mut ss = 0f32;
            for i in 0..dpl {
                let v = bf16_to_f32(src[lane * dpl + i]);
                ss += v * v;
            }
            *part = ss;
        }
        let ss = warp_sum_host(parts);
        let inv = 1.0f32 / ((ss / head_dim as f32) + eps).sqrt();
        let nrm: Vec<f32> = (0..head_dim).map(|d| (bf16_to_f32(src[d]) * inv) * bf16_to_f32(gamma[d])).collect();
        let half = head_dim / 2;
        let mut out = vec![0u16; head_dim];
        for d in 0..head_dim {
            let p = d & (half - 1);
            if p >= rotary_pairs {
                out[d] = f32_to_bf16(nrm[d]);
            } else {
                let ang = pos as f32 * inv_freq_host(p, head_dim, theta);
                let (cs, sn) = (ang.cos(), ang.sin());
                let partner = nrm[d ^ half];
                let r = if d < half { nrm[d] * cs - partner * sn } else { nrm[d] * cs + partner * sn };
                out[d] = f32_to_bf16(r);
            }
        }
        out
    }

    /// Destination token row of a KV write (`-1` when skipped), the kernels' `kv_tok`.
    pub fn kv_tok_host(
        block_table: Option<&[i32]>,
        slot: i32,
        pos: i32,
        max_pages: usize,
        n_slots: usize,
        mode: usize,
        row: usize,
    ) -> i64 {
        if mode == 2 {
            return row as i64;
        }
        if mode == 3 {
            return -1;
        }
        if slot < 0 || slot as usize >= n_slots || pos < 0 {
            return -1;
        }
        if mode == 1 {
            return slot as i64 * RING_TOKENS as i64 + (pos as usize % RING_TOKENS) as i64;
        }
        let pi = pos as usize / PAGE_TOKENS;
        if pi >= max_pages {
            return -1;
        }
        let page = match block_table {
            Some(bt) => bt[slot as usize * max_pages + pi],
            None => -1,
        };
        if page < 0 {
            return -1;
        }
        page as i64 * PAGE_TOKENS as i64 + (pos as usize % PAGE_TOKENS) as i64
    }

    /// Host mirror of `gb_lfm3_qk_rope_kv_write`. Returns `(q_out, k_out, v_out)`; the caches are updated in place (in
    /// `mode` 0 / 1 / 2: page rows, ring rows, or row-indexed scratch). `mode` and `slots` as the launcher.
    pub fn qk_rope_kv_write_host(
        q_in: &[u16],
        k_in: &[u16],
        v_in: &[u16],
        q_gamma: &[u16],
        k_gamma: &[u16],
        pos: &[i32],
        slots: Option<&[i32]>,
        block_table: Option<&[i32]>,
        mut k_cache: Option<&mut [u16]>,
        mut v_cache: Option<&mut [u16]>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        max_pages: usize,
        n_slots: usize,
        rotary_pairs: usize,
        theta: f32,
        eps: f32,
        mode: usize,
    ) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let mut q_out = vec![0u16; rows * heads * head_dim];
        let mut k_out = vec![0u16; rows * kv_heads * head_dim];
        let mut v_out = vec![0u16; rows * kv_heads * head_dim];
        for row in 0..rows {
            let p = pos[row];
            for h in 0..heads {
                let base = (row * heads + h) * head_dim;
                if p < 0 {
                    q_out[base..base + head_dim].copy_from_slice(&q_in[base..base + head_dim]);
                } else {
                    let v = rmsnorm_rope_vals_host(&q_in[base..base + head_dim], q_gamma, p, rotary_pairs, theta, eps, head_dim);
                    q_out[base..base + head_dim].copy_from_slice(&v);
                }
            }
            let slot = if mode == 2 || mode == 3 { 0 } else { slots.map_or(-1, |s| s[row]) };
            let have_cache = mode != 3 && (k_cache.is_some() || v_cache.is_some());
            let tok = if have_cache { kv_tok_host(block_table, slot, p, max_pages, n_slots, mode, row) } else { -1 };
            for g in 0..kv_heads {
                let base = (row * kv_heads + g) * head_dim;
                let kk: Vec<u16> = if p < 0 {
                    k_in[base..base + head_dim].to_vec()
                } else {
                    rmsnorm_rope_vals_host(&k_in[base..base + head_dim], k_gamma, p, rotary_pairs, theta, eps, head_dim)
                };
                k_out[base..base + head_dim].copy_from_slice(&kk);
                v_out[base..base + head_dim].copy_from_slice(&v_in[base..base + head_dim]);
                if tok >= 0 {
                    let co = (tok as usize * kv_heads + g) * head_dim;
                    if let Some(kc) = k_cache.as_deref_mut() {
                        kc[co..co + head_dim].copy_from_slice(&kk);
                    }
                    if let Some(vc) = v_cache.as_deref_mut() {
                        vc[co..co + head_dim].copy_from_slice(&v_in[base..base + head_dim]);
                    }
                }
            }
        }
        (q_out, k_out, v_out)
    }

    /// Host mirror of `gb_lfm3_swa_ring_commit_tail`: copy the last `min(rows, RING_TOKENS)` rows of the row-indexed
    /// chunk K/V into the sliding ring of `slot` at logical positions `start_pos + r` (ring row `(start_pos + r) % 512`).
    #[allow(clippy::too_many_arguments)]
    pub fn swa_ring_commit_tail_host(
        k_rows: &[u16],
        v_rows: &[u16],
        k_cache: &mut [u16],
        v_cache: &mut [u16],
        slot: usize,
        start_pos: usize,
        rows: usize,
        kv_heads: usize,
        head_dim: usize,
        n_slots: usize,
    ) {
        if slot >= n_slots {
            return;
        }
        let n_keep = rows.min(RING_TOKENS);
        for ri in 0..n_keep {
            let r = rows - n_keep + ri;
            let dst_tok = slot * RING_TOKENS + (start_pos + r) % RING_TOKENS;
            for g in 0..kv_heads {
                let src = (r * kv_heads + g) * head_dim;
                let dst = (dst_tok * kv_heads + g) * head_dim;
                k_cache[dst..dst + head_dim].copy_from_slice(&k_rows[src..src + head_dim]);
                v_cache[dst..dst + head_dim].copy_from_slice(&v_rows[src..src + head_dim]);
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- attention

    /// Warps per CTA of the attention kernels (`lfm3_ops.cu` ATTN_WARPS): the row's key range splits into this many
    /// contiguous chunks merged in warp order.
    const ATTN_WARPS_HOST: usize = 8;

    /// One warp's attention partial over logical keys `[j0, j1)` for one (row, query head): the exact arithmetic of the
    /// kernels' `attn_range`. Lane `l` owns dims `[l * dpl, l * dpl + dpl)` (`dpl = head_dim / 32`); each available key
    /// forms its lane dot in increasing dim order, reduces it with the xor-butterfly warp sum (`warp_sum_host`) times
    /// `scale`, and runs one sequential online-softmax update per key in increasing `j` order:
    /// `mn = max(m, s); c = exp(m - mn); p = exp(s - mn); l = l * c + p; acc = acc * c + p * v; m = mn`.
    /// Returns `(m, l, acc)`; a range with no available key is `(-inf, 0, zeros)`.
    fn attn_range_host<'a, F>(qrow: &[u16], j0: i64, j1: i64, scale: f32, head_dim: usize, key: &F) -> (f32, f32, Vec<f32>)
    where
        F: Fn(usize) -> Option<(&'a [u16], &'a [u16])>,
    {
        let dpl = head_dim / 32;
        let qs: Vec<f32> = (0..head_dim).map(|d| bf16_to_f32(qrow[d])).collect();
        let mut m = f32::NEG_INFINITY;
        let mut l = 0f32;
        let mut acc = vec![0f32; head_dim];
        let mut j = j0;
        while j < j1 {
            if let Some((k, v)) = key(j as usize) {
                let mut parts = [0f32; 32];
                for (lane, part) in parts.iter_mut().enumerate() {
                    let mut a = 0f32;
                    for i in 0..dpl {
                        let d = lane * dpl + i;
                        a += qs[d] * bf16_to_f32(k[d]);
                    }
                    *part = a;
                }
                let s = warp_sum_host(parts) * scale;
                let mn = if m > s { m } else { s };
                let c = (m - mn).exp();
                let p = (s - mn).exp();
                l = (l * c) + p;
                for d in 0..head_dim {
                    acc[d] = (acc[d] * c) + (p * bf16_to_f32(v[d]));
                }
                m = mn;
            }
            j += 1;
        }
        (m, l, acc)
    }

    /// Merge one softmax partial `(mw, lw, aw)` into a running `(M, L, A)` (the kernels' `merge_partial`): an empty partial
    /// (`lw == 0`) is skipped; otherwise `mn = max(M, mw)`, `c = exp(M - mn)`, `cw = exp(mw - mn)`,
    /// `L = L * c + lw * cw`, `A = A * c + aw * cw`.
    fn merge_partial_host(m: &mut f32, l: &mut f32, a: &mut [f32], mw: f32, lw: f32, aw: &[f32]) {
        if !(lw > 0.0) {
            return;
        }
        let mn = if *m > mw { *m } else { mw };
        let c = (*m - mn).exp();
        let cw = (mw - mn).exp();
        let old_l = *l;
        *l = (old_l * c) + (lw * cw);
        for (x, v) in a.iter_mut().zip(aw.iter()) {
            *x = (*x * c) + (v * cw);
        }
        *m = mn;
    }

    /// One (row, query head) attention with the key range `[lo, hi]` split into `splits` contiguous pieces in order (the
    /// kernels' `attn_cta` for `splits = ATTN_WARPS_HOST`, `gqa_attn_split_k` + `gqa_attn_reduce_k` for an explicit split
    /// count): partial `s` owns `[lo + n * s / splits, lo + n * (s + 1) / splits)`, `n = hi - lo + 1`, and the partials merge
    /// in fixed order `0..splits`; `bf16(acc / l)`, zeros when no key was available.
    fn attn_head_splits_host<'a, F>(
        qrow: &[u16],
        lo: i64,
        hi: i64,
        scale: f32,
        head_dim: usize,
        splits: usize,
        key: &F,
    ) -> Vec<u16>
    where
        F: Fn(usize) -> Option<(&'a [u16], &'a [u16])>,
    {
        let n = hi - lo + 1;
        let ns = splits as i64;
        let mut m = f32::NEG_INFINITY;
        let mut l = 0f32;
        let mut a = vec![0f32; head_dim];
        for s in 0..ns {
            let j0 = lo + n * s / ns;
            let j1 = lo + n * (s + 1) / ns;
            let (mw, lw, aw) = attn_range_host(qrow, j0, j1, scale, head_dim, key);
            merge_partial_host(&mut m, &mut l, &mut a, mw, lw, &aw);
        }
        if l > 0.0 {
            a.iter().map(|v| f32_to_bf16(v / l)).collect()
        } else {
            vec![0u16; head_dim]
        }
    }

    /// One (row, query head) attention over logical key positions `[lo, hi]`: the exact arithmetic of the kernels'
    /// coalesced `attn_cta` (8 contiguous key chunks — one per warp — merged in warp order; `attn_range_host` per chunk).
    /// `key(j)` gives the K and V vectors of head `g` for logical position `j`, or `None` when the key is unavailable.
    fn attn_head_host<'a, F>(qrow: &[u16], lo: i64, hi: i64, scale: f32, head_dim: usize, key: F) -> Vec<u16>
    where
        F: Fn(usize) -> Option<(&'a [u16], &'a [u16])>,
    {
        attn_head_splits_host(qrow, lo, hi, scale, head_dim, ATTN_WARPS_HOST, &key)
    }

    fn cache_key_slice<'a>(
        k_cache: &'a [u16],
        v_cache: &'a [u16],
        block_table: Option<&[i32]>,
        slot: i32,
        j: i64,
        max_pages: usize,
        n_slots: usize,
        ring: bool,
        kv_heads: usize,
        head_dim: usize,
        g: usize,
    ) -> Option<(&'a [u16], &'a [u16])> {
        if j < 0 || slot < 0 || slot as usize >= n_slots {
            return None;
        }
        let j = j as usize;
        let tok: i64 = if ring {
            slot as i64 * RING_TOKENS as i64 + (j % RING_TOKENS) as i64
        } else {
            let pi = j / PAGE_TOKENS;
            if pi >= max_pages {
                return None;
            }
            let page = block_table?[slot as usize * max_pages + pi];
            if page < 0 {
                return None;
            }
            page as i64 * PAGE_TOKENS as i64 + (j % PAGE_TOKENS) as i64
        };
        let base = (tok as usize * kv_heads + g) * head_dim;
        Some((&k_cache[base..base + head_dim], &v_cache[base..base + head_dim]))
    }

    /// Host mirror of `gb_lfm3_gqa_attn`. `k_cache` / `v_cache` hold the committed KV (and, without tree, the rows of the
    /// call); `tree_k` / `tree_v` + `path_table` switch to the tree path (`ctx_len` = committed length; `ctx_len < 0`,
    /// the Rust `usize::MAX` device mode, reads it from `pos[0]`). Returns out `[rows, heads, head_dim]`.
    pub fn gqa_attn_host(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        block_table: Option<&[i32]>,
        slots: &[i32],
        pos: &[i32],
        tree_k: Option<&[u16]>,
        tree_v: Option<&[u16]>,
        path_table: Option<&[i32]>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: i32,
        max_pages: usize,
        n_slots: usize,
        ctx_len: i32,
        ring: bool,
        scale: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        let eff_ctx_len = if ctx_len < 0 { pos.first().copied().unwrap_or(0).max(0) } else { ctx_len };
        let grp = heads / kv_heads;
        for row in 0..rows {
            let p = pos[row];
            if p < 0 {
                continue;
            }
            let lo = if window > 0 { std::cmp::max(p - window + 1, 0) as i64 } else { 0i64 };
            let slot = if row < slots.len() { slots[row] } else { -1 };
            for h in 0..heads {
                let g = h / grp;
                let obase = (row * heads + h) * head_dim;
                let qrow = &q[obase..obase + head_dim];
                let key = |j: usize| -> Option<(&[u16], &[u16])> {
                    let jl = j as i64;
                    if let (Some(tk), Some(tv)) = (tree_k, tree_v) {
                        if jl >= eff_ctx_len as i64 {
                            let pt = path_table?;
                            let node = pt[row * PATH_STRIDE + (jl - eff_ctx_len as i64) as usize];
                            if node < 0 || node as usize >= rows {
                                return None;
                            }
                            let base = (node as usize * kv_heads + g) * head_dim;
                            return Some((&tk[base..base + head_dim], &tv[base..base + head_dim]));
                        }
                    }
                    cache_key_slice(k_cache, v_cache, block_table, slot, jl, max_pages, n_slots, ring, kv_heads, head_dim, g)
                };
                let o = attn_head_host(qrow, lo, p as i64, scale, head_dim, key);
                out[obase..obase + head_dim].copy_from_slice(&o);
            }
        }
        out
    }

    /// Logical keys per fixed absolute chunk of the shared-KV tree attention (`lfm3_ops.cu` TREE_CHUNK).
    pub const TREE_CHUNK_HOST: usize = super::GQA_TREE_SHARED_CHUNK;

    /// Host mirror of the legacy scalar shared-KV tree attention contract (Wave-15 `gqa_attn_tree_shared_k` +
    /// `gqa_attn_reduce_k`, retired in favor of the tensor-core `gqa_attn_tree_mma`): kept as the original
    /// bit-for-bit tree == serial reference the legacy exactness tests pin. The logical key axis is partitioned into
    /// fixed absolute chunks of [`TREE_CHUNK_HOST`] positions, chunk `c` belongs
    /// to worker `c % splits`, each worker accumulates its available keys for every (row, query head) of the KV group
    /// in ascending logical key order with the kernels' per-key arithmetic, and the workers merge in fixed order
    /// `0 .. splits`. Because the chunk owner, the per-row key order and the merge order depend only on absolute
    /// logical positions, a row's bits depend on that row alone (row-invariant) and on nothing but its logical key list
    /// (tree == serial). Returns out `[rows, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_tree_shared_host(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        block_table: Option<&[i32]>,
        slots: &[i32],
        pos: &[i32],
        tree_k: Option<&[u16]>,
        tree_v: Option<&[u16]>,
        path_table: Option<&[i32]>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: i32,
        max_pages: usize,
        n_slots: usize,
        ctx_len: i32,
        ring: bool,
        scale: f32,
        splits: usize,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        let eff_ctx_len = if ctx_len < 0 { pos.first().copied().unwrap_or(0).max(0) } else { ctx_len };
        let grp = heads / kv_heads;
        let dpl = head_dim / 32;
        let chunk = TREE_CHUNK_HOST as i64;
        for row in 0..rows {
            let p = pos[row];
            if p < 0 {
                continue;
            }
            let lo = if window > 0 { std::cmp::max(p - window + 1, 0) as i64 } else { 0i64 };
            let slot = if row < slots.len() { slots[row] } else { -1 };
            let hi = p as i64;
            let n_chunks = (hi / chunk) as usize + 1;
            for g in 0..kv_heads {
                let h0 = g * grp;
                let qrows: Vec<&[u16]> = (0..grp)
                    .map(|hl| {
                        let base = (row * heads + h0 + hl) * head_dim;
                        &q[base..base + head_dim]
                    })
                    .collect();
                let qs: Vec<Vec<f32>> = qrows.iter().map(|qr| (0..head_dim).map(|d| bf16_to_f32(qr[d])).collect()).collect();
                let key = |j: i64| -> Option<(&[u16], &[u16])> {
                    if let (Some(tk), Some(tv)) = (tree_k, tree_v) {
                        if j >= eff_ctx_len as i64 {
                            let pt = path_table?;
                            let node = pt[row * PATH_STRIDE + (j - eff_ctx_len as i64) as usize];
                            if node < 0 || node as usize >= rows {
                                return None;
                            }
                            let base = (node as usize * kv_heads + g) * head_dim;
                            return Some((&tk[base..base + head_dim], &tv[base..base + head_dim]));
                        }
                    }
                    cache_key_slice(k_cache, v_cache, block_table, slot, j, max_pages, n_slots, ring, kv_heads, head_dim, g)
                };
                let mut m = vec![f32::NEG_INFINITY; grp];
                let mut l = vec![0f32; grp];
                let mut a = vec![vec![0f32; head_dim]; grp];
                let mut kf = vec![0f32; head_dim];
                let mut vf = vec![0f32; head_dim];
                for w in 0..splits {
                    // worker partial: its chunks ascending, keys ascending within a chunk
                    let mut mw = vec![f32::NEG_INFINITY; grp];
                    let mut lw = vec![0f32; grp];
                    let mut aw = vec![vec![0f32; head_dim]; grp];
                    let mut c = w;
                    while c < n_chunks {
                        let cs = c as i64 * chunk;
                        let ce = cs + chunk - 1;
                        let jlo = std::cmp::max(cs, lo);
                        let jhi = std::cmp::min(ce, hi);
                        if jlo <= jhi {
                            for j in jlo..=jhi {
                                if let Some((k, v)) = key(j) {
                                    for d in 0..head_dim {
                                        kf[d] = bf16_to_f32(k[d]);
                                        vf[d] = bf16_to_f32(v[d]);
                                    }
                                    for hl in 0..grp {
                                        let mut parts = [0f32; 32];
                                        for (lane, part) in parts.iter_mut().enumerate() {
                                            let mut acc = 0f32;
                                            for i in 0..dpl {
                                                let d = lane * dpl + i;
                                                acc += qs[hl][d] * kf[d];
                                            }
                                            *part = acc;
                                        }
                                        let s = warp_sum_host(parts) * scale;
                                        let mn = if mw[hl] > s { mw[hl] } else { s };
                                        let cv = if mw[hl] - mn == 0.0 { 1.0 } else { (mw[hl] - mn).exp() };
                                        let pv = if s - mn == 0.0 { 1.0 } else { (s - mn).exp() };
                                        lw[hl] = (lw[hl] * cv) + pv;
                                        for d in 0..head_dim {
                                            aw[hl][d] = (aw[hl][d] * cv) + (pv * vf[d]);
                                        }
                                        mw[hl] = mn;
                                    }
                                }
                            }
                        }
                        c += splits;
                    }
                    for hl in 0..grp {
                        merge_partial_host(&mut m[hl], &mut l[hl], &mut a[hl], mw[hl], lw[hl], &aw[hl]);
                    }
                }
                for hl in 0..grp {
                    let obase = (row * heads + h0 + hl) * head_dim;
                    if l[hl] > 0.0 {
                        for d in 0..head_dim {
                            out[obase + d] = f32_to_bf16(a[hl][d] / l[hl]);
                        }
                    }
                }
            }
        }
        out
    }

    /// Absolute keys per block of the tensor-core shared-KV tree attention (`lfm3_ops.cu` TREE_MMA_BLOCK).
    pub const TREE_MMA_BLOCK_HOST: usize = super::GQA_TREE_MMA_BLOCK;
    /// Trailing logical keys processed one per online-softmax update (`lfm3_ops.cu` TREE_MMA_TAIL).
    pub const TREE_MMA_TAIL_HOST: usize = super::GQA_TREE_MMA_TAIL;
    /// Split-K workers of the tensor-core shared-KV tree attention (`lfm3_ops.cu` TREE_MMA_SPLITS).
    pub const TREE_MMA_SPLITS_HOST: usize = super::GQA_TREE_MMA_SPLITS;

    /// Host mirror of `gb_lfm3_gqa_attn_tree_mma` (kernels `gqa_attn_tree_mma_k` + `gqa_attn_tree_merge_k`): every
    /// row's key list `[lo, p]` is grouped ONLY by absolute logical position — keys `j <= p - TREE_MMA_TAIL` in absolute
    /// 16-key blocks (`b % GQA_TREE_MMA_SPLITS` split owner, one masked block online-softmax update with bf16-rounded P)
    /// and the trailing `TREE_MMA_TAIL` keys `j in [p - 15, p]` one key per online-softmax update
    /// (`j % GQA_TREE_MMA_SPLITS` split owner) — and the split partials merge in fixed order `0 .. GQA_TREE_MMA_SPLITS`.
    /// Because the key grouping and split ownership depend on absolute positions alone (never on whether a key comes
    /// from the committed cache or a tree node), a tree node's bits are the bits of serial decoding along its root path,
    /// and every row's bits depend only on that row: 0 ULP, row invariant, serial == chain == tree. Returns out
    /// `[rows, heads, head_dim]` (bf16).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_tree_mma_host(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        block_table: Option<&[i32]>,
        slots: &[i32],
        pos: &[i32],
        tree_k: Option<&[u16]>,
        tree_v: Option<&[u16]>,
        path_table: Option<&[i32]>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: i32,
        max_pages: usize,
        n_slots: usize,
        ctx_len: i32,
        ring: bool,
        scale: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        let eff_ctx_len = if ctx_len < 0 { pos.first().copied().unwrap_or(0).max(0) } else { ctx_len };
        let grp = heads / kv_heads;
        let splits = TREE_MMA_SPLITS_HOST;
        let tail = TREE_MMA_TAIL_HOST as i64;
        let tree_mode = tree_k.is_some() && tree_v.is_some() && path_table.is_some();
        for row in 0..rows {
            let p = pos[row];
            if p < 0 {
                continue;
            }
            let lo = if window > 0 { std::cmp::max(p - window + 1, 0) as i64 } else { 0i64 };
            let slot = if row < slots.len() { slots[row] } else { -1 };
            let hi = p as i64;
            let ub = hi - tail; // block region upper bound: keys j <= ub
            let tail_lo = std::cmp::max(lo, hi - (tail - 1));
            for g in 0..kv_heads {
                let h0 = g * grp;
                let qs: Vec<Vec<f32>> = (0..grp)
                    .map(|hl| {
                        let base = (row * heads + h0 + hl) * head_dim;
                        (0..head_dim).map(|d| bf16_to_f32(q[base + d])).collect()
                    })
                    .collect();
                let key = |j: i64| -> Option<(&[u16], &[u16])> {
                    if tree_mode && j >= eff_ctx_len as i64 {
                        let tk = tree_k?;
                        let tv = tree_v?;
                        let pt = path_table?;
                        let di = (j - eff_ctx_len as i64) as usize;
                        if di >= PATH_STRIDE {
                            return None;
                        }
                        let node = pt[row * PATH_STRIDE + di];
                        if node < 0 || node as usize >= rows {
                            return None;
                        }
                        let base = (node as usize * kv_heads + g) * head_dim;
                        return Some((&tk[base..base + head_dim], &tv[base..base + head_dim]));
                    }
                    cache_key_slice(k_cache, v_cache, block_table, slot, j, max_pages, n_slots, ring, kv_heads, head_dim, g)
                };
                let mut m = vec![f32::NEG_INFINITY; grp];
                let mut l = vec![0f32; grp];
                let mut a = vec![vec![0f32; head_dim]; grp];
                for w in 0..splits {
                    let mut mw = vec![f32::NEG_INFINITY; grp];
                    let mut lw = vec![0f32; grp];
                    let mut aw = vec![vec![0f32; head_dim]; grp];
                    // absolute 16-key blocks, ascending b, block b owned by split b % splits
                    if ub >= lo {
                        let b0 = lo / 16;
                        let b1 = ub / 16;
                        for b in b0..=b1 {
                            if (b as usize) % splits != w {
                                continue;
                            }
                            let blk0 = b * 16;
                            let j0 = std::cmp::max(lo, blk0);
                            let j1 = std::cmp::min(ub, blk0 + 15);
                            let mut cols: [Option<(&[u16], &[u16])>; 16] = [None; 16];
                            for col in 0..16 {
                                let j = blk0 + col as i64;
                                if j < j0 || j > j1 {
                                    continue;
                                }
                                cols[col] = key(j);
                            }
                            for hl in 0..grp {
                                let mut sc = [f32::NEG_INFINITY; 16];
                                let mut any = false;
                                for col in 0..16 {
                                    if let Some((k, _)) = cols[col] {
                                        let mut dot = 0f32;
                                        for d in 0..head_dim {
                                            dot += qs[hl][d] * bf16_to_f32(k[d]);
                                        }
                                        sc[col] = dot * scale;
                                        any = true;
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                let mut tmax = f32::NEG_INFINITY;
                                for col in 0..16 {
                                    if sc[col] > tmax {
                                        tmax = sc[col];
                                    }
                                }
                                let new_m = if mw[hl] > tmax { mw[hl] } else { tmax };
                                let alpha = if mw[hl] == f32::NEG_INFINITY { 0.0 } else { (mw[hl] - new_m).exp() };
                                let mut pr = [0f32; 16];
                                for col in 0..16 {
                                    if cols[col].is_some() {
                                        pr[col] = rbf((sc[col] - new_m).exp());
                                    }
                                }
                                let mut locals = [0f32; 4];
                                for tid in 0..4 {
                                    let c0 = 2 * tid;
                                    let c1 = c0 + 1;
                                    let c2 = 8 + c0;
                                    let c3 = c2 + 1;
                                    locals[tid] = (pr[c0] + pr[c1]) + (pr[c2] + pr[c3]);
                                }
                                let ql = (locals[0] + locals[1]) + (locals[2] + locals[3]);
                                for d in 0..head_dim {
                                    let mut sum = 0f32;
                                    for col in 0..16 {
                                        if let Some((_, v)) = cols[col] {
                                            sum += pr[col] * bf16_to_f32(v[d]);
                                        }
                                    }
                                    aw[hl][d] = aw[hl][d] * alpha + sum;
                                }
                                lw[hl] = lw[hl] * alpha + ql;
                                mw[hl] = new_m;
                            }
                        }
                    }
                    // trailing TREE_MMA_TAIL keys, ascending j, key j owned by split j % splits
                    if tail_lo <= hi {
                        for j in tail_lo..=hi {
                            if (j as usize) % splits != w {
                                continue;
                            }
                            if let Some((k, v)) = key(j) {
                                for hl in 0..grp {
                                    let mut dot = 0f32;
                                    for d in 0..head_dim {
                                        dot += qs[hl][d] * bf16_to_f32(k[d]);
                                    }
                                    let s = dot * scale;
                                    let new_m = if mw[hl] > s { mw[hl] } else { s };
                                    let alpha = if mw[hl] == f32::NEG_INFINITY { 0.0 } else { (mw[hl] - new_m).exp() };
                                    let pr = rbf((s - new_m).exp());
                                    for d in 0..head_dim {
                                        let vv = bf16_to_f32(v[d]);
                                        aw[hl][d] = aw[hl][d] * alpha + pr * vv;
                                    }
                                    lw[hl] = lw[hl] * alpha + pr;
                                    mw[hl] = new_m;
                                }
                            }
                        }
                    }
                    for hl in 0..grp {
                        merge_partial_host(&mut m[hl], &mut l[hl], &mut a[hl], mw[hl], lw[hl], &aw[hl]);
                    }
                }
                for hl in 0..grp {
                    let obase = (row * heads + h0 + hl) * head_dim;
                    if l[hl] > 0.0 {
                        for d in 0..head_dim {
                            out[obase + d] = f32_to_bf16(a[hl][d] / l[hl]);
                        }
                    }
                }
            }
        }
        out
    }

    /// Key slice of [`gqa_attn_prefill_mma_host`] for absolute logical position `j` and KV head `g`: `ring` mode reads
    /// `j >= start_pos` from the chunk row `j - start_pos` and `j < start_pos` from the ring row `j % 512`; paged mode
    /// reads page `block_table[slot * max_pages + j / 256]`. `None` when the key is unavailable (past the chunk, an
    /// unallocated page).
    #[allow(clippy::too_many_arguments)]
    fn prefill_key_slice<'a>(
        k_cache: &'a [u16],
        v_cache: &'a [u16],
        k_chunk: Option<&'a [u16]>,
        v_chunk: Option<&'a [u16]>,
        block_table: Option<&[i32]>,
        slot: i32,
        start_pos: i64,
        rows: usize,
        max_pages: usize,
        ring: bool,
        kv_heads: usize,
        head_dim: usize,
        g: usize,
        j: i64,
    ) -> Option<(&'a [u16], &'a [u16])> {
        if ring {
            if j >= start_pos {
                let ri = (j - start_pos) as usize;
                if ri >= rows {
                    return None;
                }
                let kc = k_chunk?;
                let vc = v_chunk?;
                let base = (ri * kv_heads + g) * head_dim;
                Some((&kc[base..base + head_dim], &vc[base..base + head_dim]))
            } else if j >= 0 {
                let tok = slot as usize * RING_TOKENS + (j as usize % RING_TOKENS);
                let base = (tok * kv_heads + g) * head_dim;
                Some((&k_cache[base..base + head_dim], &v_cache[base..base + head_dim]))
            } else {
                None
            }
        } else if slot < 0 || j < 0 {
            None
        } else {
            let pi = (j as usize) / PAGE_TOKENS;
            if pi >= max_pages {
                return None;
            }
            let page = block_table?[slot as usize * max_pages + pi];
            if page < 0 {
                return None;
            }
            let tok = page as usize * PAGE_TOKENS + (j as usize % PAGE_TOKENS);
            let base = (tok * kv_heads + g) * head_dim;
            Some((&k_cache[base..base + head_dim], &v_cache[base..base + head_dim]))
        }
    }

    /// Host mirror of `gb_lfm3_gqa_attn_prefill_mma` (kernel `gqa_attn_prefill_mma_k`): causal FlashAttention-2 for the
    /// 16Q/4KV/head_dim-128 geometry. Every query row `r` (position `p = start_pos + r`, key range `[lo, p]`,
    /// `lo = max(0, p - window + 1)` when `window > 0`) walks the absolute 32-key blocks `[32 b, 32 b + 31]` ascending
    /// from `floor(lo / 32) * 32` to `p`; each block is one masked online-softmax update in base 2 (`scale * log2(e)`,
    /// `exp2`) with bf16-rounded `P` for PV and the kernel's 4-lane `l` reduction order over the 32 unrounded fp32
    /// weights (the device kernel uses `ex2.approx.ftz.f32` + `__fmaf_rn`), and an all-masked block is skipped (the
    /// kernel's exact no-op). `ring` selects the SWA key source `[ring history
    /// (< start_pos) || chunk rows (>= start_pos)]` vs the paged full cache. Because the 32-key block grid and masks
    /// depend only on absolute positions, outputs are 0-ULP identical across chunk splits. Returns `out`
    /// `[rows, heads, head_dim]` bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_prefill_mma_host(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        k_chunk: Option<&[u16]>,
        v_chunk: Option<&[u16]>,
        block_table: Option<&[i32]>,
        slot: i32,
        start_pos: i32,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: i32,
        max_pages: usize,
        state_slots: usize,
        ring: bool,
        scale: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        if rows == 0 || kv_heads == 0 || heads != 4 * kv_heads || head_dim != 128 || slot < 0 || slot as usize >= state_slots {
            return out;
        }
        let grp = heads / kv_heads;
        let start64 = start_pos as i64;
        let scale2 = scale * std::f32::consts::LOG2_E;
        for r in 0..rows {
            let p = start_pos + r as i32;
            let lo = if window > 0 { (p - window + 1).max(0) } else { 0 };
            let j0_first = (lo / 32) * 32;
            for g in 0..kv_heads {
                let h0 = g * grp;
                let qs: Vec<Vec<f32>> = (0..grp)
                    .map(|hl| {
                        let base = (r * heads + h0 + hl) * head_dim;
                        (0..head_dim).map(|d| bf16_to_f32(q[base + d])).collect()
                    })
                    .collect();
                let mut ms = vec![f32::NEG_INFINITY; grp];
                let mut ls = vec![0f32; grp];
                let mut acc = vec![vec![0f32; head_dim]; grp];
                let mut j0 = j0_first;
                while j0 <= p {
                    let mut cols: [Option<(&[u16], &[u16])>; 32] = [None; 32];
                    let mut any_col = false;
                    for col in 0..32 {
                        let j = j0 as i64 + col as i64;
                        if j < lo as i64 || j > p as i64 {
                            continue;
                        }
                        if let Some(kv) = prefill_key_slice(
                            k_cache,
                            v_cache,
                            k_chunk,
                            v_chunk,
                            block_table,
                            slot,
                            start64,
                            rows,
                            max_pages,
                            ring,
                            kv_heads,
                            head_dim,
                            g,
                            j,
                        ) {
                            cols[col] = Some(kv);
                            any_col = true;
                        }
                    }
                    if any_col {
                        for hl in 0..grp {
                            let mut sc = [f32::NEG_INFINITY; 32];
                            let mut any = false;
                            for (col, c) in cols.iter().enumerate() {
                                if let Some((k, _)) = c {
                                    let mut dot = 0f32;
                                    for d in 0..head_dim {
                                        dot += qs[hl][d] * bf16_to_f32(k[d]);
                                    }
                                    sc[col] = dot * scale2;
                                    any = true;
                                }
                            }
                            if !any {
                                continue;
                            }
                            let mut tmax = f32::NEG_INFINITY;
                            for &s in sc.iter() {
                                if s > tmax {
                                    tmax = s;
                                }
                            }
                            let new_m = if ms[hl] > tmax { ms[hl] } else { tmax };
                            let alpha = if ms[hl] == f32::NEG_INFINITY { 0.0 } else { (ms[hl] - new_m).exp2() };
                            let mut pf = [0f32; 32];
                            let mut pr = [0f32; 32];
                            for (col, c) in cols.iter().enumerate() {
                                if c.is_some() {
                                    let e = (sc[col] - new_m).exp2();
                                    pf[col] = e;
                                    pr[col] = rbf(e);
                                }
                            }
                            // kernel's 4-lane row-sum order over the 32 unrounded fp32 exponentials (the kernel drives l
                            // from the fp32 P before bf16 rounding; PV consumes the bf16-rounded pr): lane tid owns
                            // columns 2 tid, 2 tid + 1, 8 + 2 tid, 8 + 2 tid + 1 and the same four + 16; the four
                            // lanes merge as (q0 + q1) + (q2 + q3).
                            let mut locals = [0f32; 4];
                            for (tid, loc) in locals.iter_mut().enumerate() {
                                let c0 = 2 * tid;
                                let c1 = c0 + 1;
                                let c2 = 8 + c0;
                                let c3 = c2 + 1;
                                let lo_half = (pf[c0] + pf[c1]) + (pf[c2] + pf[c3]);
                                let hi_half = (pf[16 + c0] + pf[16 + c1]) + (pf[16 + c2] + pf[16 + c3]);
                                *loc = lo_half + hi_half;
                            }
                            let ql = (locals[0] + locals[1]) + (locals[2] + locals[3]);
                            for d in 0..head_dim {
                                let mut sum = 0f32;
                                for (col, c) in cols.iter().enumerate() {
                                    if let Some((_, v)) = c {
                                        sum += pr[col] * bf16_to_f32(v[d]);
                                    }
                                }
                                acc[hl][d] = acc[hl][d] * alpha + sum;
                            }
                            ls[hl] = ls[hl] * alpha + ql;
                            ms[hl] = new_m;
                        }
                    }
                    j0 += 32;
                }
                for hl in 0..grp {
                    let obase = (r * heads + h0 + hl) * head_dim;
                    if ls[hl] > 0.0 {
                        for d in 0..head_dim {
                            out[obase + d] = f32_to_bf16(acc[hl][d] / ls[hl]);
                        }
                    }
                }
            }
        }
        out
    }

    /// Host mirror of `gb_lfm3_gqa_attn_split`: the same key list and per-head partial arithmetic as [`gqa_attn_host`],
    /// with each row's key range `[lo, p]` split into `splits` contiguous pieces merged in deterministic split order
    /// (`attn_head_splits_host`). `ctx_len < 0` reads the committed length from `pos[0]` like the device path.
    pub fn gqa_attn_split_host(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        block_table: Option<&[i32]>,
        slots: &[i32],
        pos: &[i32],
        tree_k: Option<&[u16]>,
        tree_v: Option<&[u16]>,
        path_table: Option<&[i32]>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: i32,
        max_pages: usize,
        n_slots: usize,
        ctx_len: i32,
        ring: bool,
        scale: f32,
        splits: usize,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        let eff_ctx_len = if ctx_len < 0 { pos.first().copied().unwrap_or(0).max(0) } else { ctx_len };
        let grp = heads / kv_heads;
        for row in 0..rows {
            let p = pos[row];
            if p < 0 {
                continue;
            }
            let lo = if window > 0 { std::cmp::max(p - window + 1, 0) as i64 } else { 0i64 };
            let slot = if row < slots.len() { slots[row] } else { -1 };
            for h in 0..heads {
                let g = h / grp;
                let obase = (row * heads + h) * head_dim;
                let qrow = &q[obase..obase + head_dim];
                let key = |j: usize| -> Option<(&[u16], &[u16])> {
                    let jl = j as i64;
                    if let (Some(tk), Some(tv)) = (tree_k, tree_v) {
                        if jl >= eff_ctx_len as i64 {
                            let pt = path_table?;
                            let node = pt[row * PATH_STRIDE + (jl - eff_ctx_len as i64) as usize];
                            if node < 0 || node as usize >= rows {
                                return None;
                            }
                            let base = (node as usize * kv_heads + g) * head_dim;
                            return Some((&tk[base..base + head_dim], &tv[base..base + head_dim]));
                        }
                    }
                    cache_key_slice(k_cache, v_cache, block_table, slot, jl, max_pages, n_slots, ring, kv_heads, head_dim, g)
                };
                let o = attn_head_splits_host(qrow, lo, p as i64, scale, head_dim, splits, &key);
                out[obase..obase + head_dim].copy_from_slice(&o);
            }
        }
        out
    }

    /// Host mirror of `gb_lfm3_kv_commit_path`: writes `path[j]`'s K/V rows to position `base_pos + j` of `slot`.
    pub fn kv_commit_path_host(
        k_rows: &[u16],
        v_rows: &[u16],
        path: &[i32],
        keep: usize,
        base_pos: usize,
        slot: i32,
        block_table: Option<&[i32]>,
        k_cache: &mut [u16],
        v_cache: &mut [u16],
        kv_heads: usize,
        head_dim: usize,
        max_pages: usize,
        n_slots: usize,
        ring: bool,
    ) {
        for j in 0..keep {
            let tok = kv_tok_host(block_table, slot, (base_pos + j) as i32, max_pages, n_slots, usize::from(ring), 0);
            if tok < 0 {
                continue;
            }
            let node = path[j] as usize;
            for g in 0..kv_heads {
                let src = (node * kv_heads + g) * head_dim;
                let dst = (tok as usize * kv_heads + g) * head_dim;
                k_cache[dst..dst + head_dim].copy_from_slice(&k_rows[src..src + head_dim]);
                v_cache[dst..dst + head_dim].copy_from_slice(&v_rows[src..src + head_dim]);
            }
        }
    }

    /// Host mirror of `gb_lfm3_kv_commit_path_all`: commits the same path into every attention layer, paged
    /// (`is_ring[l] == 0`, via `block_table`) or sliding ring (`is_ring[l] != 0`) per layer.
    pub fn kv_commit_path_all_host(
        k_row_layers: &[&[u16]],
        v_row_layers: &[&[u16]],
        k_cache_layers: &mut [&mut [u16]],
        v_cache_layers: &mut [&mut [u16]],
        is_ring: &[i32],
        path: &[i32],
        keep: usize,
        base_pos: usize,
        slot: i32,
        block_table: Option<&[i32]>,
        kv_heads: usize,
        head_dim: usize,
        max_pages: usize,
        n_slots: usize,
    ) {
        for li in 0..k_row_layers.len() {
            let ring = is_ring[li] != 0;
            kv_commit_path_host(
                k_row_layers[li],
                v_row_layers[li],
                path,
                keep,
                base_pos,
                slot,
                if ring { None } else { block_table },
                k_cache_layers[li],
                v_cache_layers[li],
                kv_heads,
                head_dim,
                max_pages,
                n_slots,
                ring,
            );
        }
    }

    // -------------------------------------------------------------------------------- attention head gate

    /// Host mirror of `gb_lfm3_attn_head_gate` (scales `attn_out` in place).
    pub fn attn_head_gate_host(
        h_in: &[u16],
        gate_proj: &[u16],
        attn_out: &mut [u16],
        rows: usize,
        heads: usize,
        hidden: usize,
        head_dim: usize,
    ) {
        for row in 0..rows {
            for h in 0..heads {
                let hr = &h_in[row * hidden..(row + 1) * hidden];
                let gr = &gate_proj[h * hidden..(h + 1) * hidden];
                let mut parts = [0f32; 32];
                if hidden % 8 == 0 {
                    // kernel uint4 path: lane l owns the 8-element blocks b = l, l + 32, ..., elements in index order
                    for (lane, part) in parts.iter_mut().enumerate() {
                        let mut acc = 0f32;
                        let mut b = lane;
                        while 8 * b < hidden {
                            for k in 0..8 {
                                let d = 8 * b + k;
                                acc += bf16_to_f32(hr[d]) * bf16_to_f32(gr[d]);
                            }
                            b += 32;
                        }
                        *part = acc;
                    }
                } else {
                    for (lane, part) in parts.iter_mut().enumerate() {
                        let mut acc = 0f32;
                        let mut d = lane;
                        while d < hidden {
                            acc += bf16_to_f32(hr[d]) * bf16_to_f32(gr[d]);
                            d += 32;
                        }
                        *part = acc;
                    }
                }
                let dot = warp_sum_host(parts);
                let g = rbf(sigmoid_f(dot));
                let obase = (row * heads + h) * head_dim;
                for d in 0..head_dim {
                    attn_out[obase + d] = f32_to_bf16(bf16_to_f32(attn_out[obase + d]) * g);
                }
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- vision

    /// Host mirror of `gb_lfm3_vision_conv2d`. `bcx` `[rows, 3 * channels]`, `weight` `[channels, 3, 3]`,
    /// `frame_off` / `frame_h` / `frame_w` per frame; returns `y` `[rows, channels]`.
    pub fn vision_conv2d_host(
        bcx: &[u16],
        weight: &[u16],
        frame_off: &[i32],
        frame_h: &[i32],
        frame_w: &[i32],
        n_frames: usize,
        channels: usize,
    ) -> Vec<u16> {
        let rows = frame_off[n_frames] as usize;
        let mut y = vec![0u16; rows * channels];
        for f in 0..n_frames {
            let off = frame_off[f] as usize;
            let len = (frame_off[f + 1] - frame_off[f]) as usize;
            let hgt = frame_h[f] as usize;
            let wid = frame_w[f] as usize;
            let w2 = wid / 2;
            for tl in 0..len {
                let blk = tl / 4;
                let a = (tl % 4) / 2;
                let b = tl % 2;
                let gi = blk / w2;
                let gj = blk % w2;
                let h = 2 * gi + a;
                let ww = 2 * gj + b;
                for c in 0..channels {
                    let mut acc = 0f32;
                    for kh in 0..3i64 {
                        for kw in 0..3i64 {
                            let nh = h as i64 + kh - 1;
                            let nw = ww as i64 + kw - 1;
                            let mut u = 0f32;
                            if nh >= 0 && nh < hgt as i64 && nw >= 0 && nw < wid as i64 {
                                let (nh, nw) = (nh as usize, nw as usize);
                                let t2 = ((nh / 2) * w2 + (nw / 2)) * 4 + (nh % 2) * 2 + (nw % 2);
                                u = conv7_u_host(bcx, off + t2, c, channels);
                            }
                            acc += bf16_to_f32(weight[c * 9 + kh as usize * 3 + kw as usize]) * u;
                        }
                    }
                    let conv = rbf(acc);
                    let row = off + tl;
                    let cc = bf16_to_f32(bcx[(row * 3 + 1) * channels + c]);
                    y[row * channels + c] = f32_to_bf16(cc * conv);
                }
            }
        }
        y
    }

    /// Host mirror of `gb_lfm3_vision_qk_axial_rope`: one warp per head vector, head_dim 64, DPL 2 (lane `l` owns dims
    /// `2l, 2l + 1`), RMSNorm over 64 + axial 2D RoPE over the whole 64 dims (pairs `d` and `d ^ 32`). Returns
    /// `(q_out, k_out)`.
    pub fn vision_qk_axial_rope_host(
        q_in: &[u16],
        k_in: &[u16],
        q_gamma: &[u16],
        k_gamma: &[u16],
        pos_h: &[i32],
        pos_w: &[i32],
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f32,
        theta: f32,
    ) -> (Vec<u16>, Vec<u16>) {
        let rope_one = |src: &[u16], gamma: &[u16], ph: f32, pw: f32| -> Vec<u16> {
            let dpl = 2usize;
            let mut parts = [0f32; 32];
            for (lane, part) in parts.iter_mut().enumerate() {
                let mut ss = 0f32;
                for i in 0..dpl {
                    let v = bf16_to_f32(src[lane * dpl + i]);
                    ss += v * v;
                }
                *part = ss;
            }
            let ss = warp_sum_host(parts);
            let inv = 1.0f32 / ((ss / head_dim as f32) + eps).sqrt();
            let nrm: Vec<f32> = (0..head_dim).map(|d| (bf16_to_f32(src[d]) * inv) * bf16_to_f32(gamma[d])).collect();
            let half = head_dim / 2;
            let mut out = vec![0u16; head_dim];
            for d in 0..head_dim {
                let p = d & (half - 1);
                let af = p & 15;
                let invf = 1.0f32 / theta.powf((2 * af) as f32 / half as f32);
                let ang = (if p < 16 { ph } else { pw }) * invf;
                let (cs, sn) = (ang.cos(), ang.sin());
                let partner = nrm[d ^ half];
                let r = if d < half { nrm[d] * cs - partner * sn } else { nrm[d] * cs + partner * sn };
                out[d] = f32_to_bf16(r);
            }
            out
        };
        let mut q_out = vec![0u16; rows * heads * head_dim];
        for row in 0..rows {
            for h in 0..heads {
                let base = (row * heads + h) * head_dim;
                let o = rope_one(&q_in[base..base + head_dim], q_gamma, pos_h[row] as f32, pos_w[row] as f32);
                q_out[base..base + head_dim].copy_from_slice(&o);
            }
        }
        let mut k_out = vec![0u16; rows * kv_heads * head_dim];
        for row in 0..rows {
            for h in 0..kv_heads {
                let base = (row * kv_heads + h) * head_dim;
                let o = rope_one(&k_in[base..base + head_dim], k_gamma, pos_h[row] as f32, pos_w[row] as f32);
                k_out[base..base + head_dim].copy_from_slice(&o);
            }
        }
        (q_out, k_out)
    }

    /// Host mirror of `gb_lfm3_vision_bidir_attn`: per-frame bidirectional GQA, key list = the frame's rows in order.
    /// For the LFM3-VL-2B geometry (`head_dim == 64`, `heads == 2 * kv_heads`, the tensor-core
    /// `vision_bidir_attn_mma_k`) every row walks its frame's 32-key blocks aligned to the frame start (`frame_off[f]`,
    /// `[lo + 32 b, lo + 32 b + 31]`, truncated at `frame_off[f + 1]`) with the kernel's base-2 `exp2` online-softmax
    /// update, bf16-rounded `P` and 4-lane row-sum order; all other shapes mirror the warp-split `vision_bidir_attn_k`
    /// (`attn_head_host`).
    #[allow(clippy::too_many_arguments)]
    pub fn vision_bidir_attn_host(
        q: &[u16],
        k: &[u16],
        v: &[u16],
        frame_off: &[i32],
        rows: usize,
        n_frames: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * head_dim];
        let grp = heads / kv_heads;
        let mma = head_dim == 64 && heads == 2 * kv_heads;
        let scale2 = scale * std::f32::consts::LOG2_E;
        for row in 0..rows {
            let mut f = 0usize;
            while f + 1 < n_frames && row >= frame_off[f + 1] as usize {
                f += 1;
            }
            let lo = frame_off[f] as i64;
            let hi_end = frame_off[f + 1] as i64; // exclusive
            let hi = hi_end - 1;
            for h in 0..heads {
                let g = h / grp;
                let obase = (row * heads + h) * head_dim;
                let qrow = &q[obase..obase + head_dim];
                let key = |j: usize| -> Option<(&[u16], &[u16])> {
                    if j as i64 >= hi_end {
                        return None;
                    }
                    let kb = (j * kv_heads + g) * head_dim;
                    let vb = (j * kv_heads + g) * head_dim;
                    Some((&k[kb..kb + head_dim], &v[vb..vb + head_dim]))
                };
                if !mma {
                    let o = attn_head_host(qrow, lo, hi, scale, head_dim, key);
                    out[obase..obase + head_dim].copy_from_slice(&o);
                    continue;
                }
                let qs: Vec<f32> = qrow.iter().map(|&b| bf16_to_f32(b)).collect();
                let mut m = f32::NEG_INFINITY;
                let mut l = 0f32;
                let mut a = vec![0f32; head_dim];
                let mut j0 = lo;
                while j0 < hi_end {
                    let mut cols: [Option<(&[u16], &[u16])>; 32] = [None; 32];
                    let mut any = false;
                    for col in 0..32 {
                        let j = j0 + col as i64;
                        if j >= hi_end {
                            continue;
                        }
                        if let Some(kv) = key(j as usize) {
                            cols[col] = Some(kv);
                            any = true;
                        }
                    }
                    if any {
                        let mut sc = [f32::NEG_INFINITY; 32];
                        for (col, c) in cols.iter().enumerate() {
                            if let Some((kk, _)) = c {
                                let mut dot = 0f32;
                                for d in 0..head_dim {
                                    dot += qs[d] * bf16_to_f32(kk[d]);
                                }
                                sc[col] = dot * scale2;
                            }
                        }
                        let mut tmax = f32::NEG_INFINITY;
                        for &s in sc.iter() {
                            if s > tmax {
                                tmax = s;
                            }
                        }
                        let new_m = if m > tmax { m } else { tmax };
                        let alpha = if m == f32::NEG_INFINITY { 0.0 } else { (m - new_m).exp2() };
                        let mut pr = [0f32; 32];
                        for (col, c) in cols.iter().enumerate() {
                            if c.is_some() {
                                pr[col] = rbf((sc[col] - new_m).exp2());
                            }
                        }
                        let mut locals = [0f32; 4];
                        for (tid, loc) in locals.iter_mut().enumerate() {
                            let c0 = 2 * tid;
                            let c1 = c0 + 1;
                            let c2 = 8 + c0;
                            let c3 = c2 + 1;
                            let lo_half = (pr[c0] + pr[c1]) + (pr[c2] + pr[c3]);
                            let hi_half = (pr[16 + c0] + pr[16 + c1]) + (pr[16 + c2] + pr[16 + c3]);
                            *loc = lo_half + hi_half;
                        }
                        let ql = (locals[0] + locals[1]) + (locals[2] + locals[3]);
                        for d in 0..head_dim {
                            let mut sum = 0f32;
                            for (col, c) in cols.iter().enumerate() {
                                if let Some((_, vv)) = c {
                                    sum += pr[col] * bf16_to_f32(vv[d]);
                                }
                            }
                            a[d] = a[d] * alpha + sum;
                        }
                        l = l * alpha + ql;
                        m = new_m;
                    }
                    j0 += 32;
                }
                if l > 0.0 {
                    for d in 0..head_dim {
                        out[obase + d] = f32_to_bf16(a[d] / l);
                    }
                }
            }
        }
        out
    }

    // ---------------------------------------------------------------------------------------- greedy argmax (top-1)

    /// Ordered top-1 key of one bf16 logit (`bits`) and its column id, the exact key of `glue::topk` (`make_key` in
    /// `csrc/glue.cu`): `(ordered16(bf16) << 32) | ~id`, NaN -> -inf, -0 -> +0. Larger key is better, so equal values
    /// resolve to the lower id.
    pub fn topk1_key_host(bits: u16, id: u32) -> u64 {
        let mut u = bits;
        if u & 0x7FFF > 0x7F80 {
            u = 0xFF80; // NaN -> -inf
        } else if u & 0x7FFF == 0 {
            u = 0; // -0 -> +0
        }
        let t: u32 = if u & 0x8000 != 0 { (!(u as u32)) & 0xFFFF } else { (u as u32) | 0x8000 };
        ((t as u64) << 32) | ((!id) as u64 & 0xFFFF_FFFF)
    }

    /// Inverse of [`topk1_key_host`]'s value half: `(id, fp32 value)` as `topk_stage2_k` decodes (NaN -> -inf, -0 ->
    /// +0). Key 0 is the empty pool slot: `(-1, -inf)`.
    pub fn topk1_decode_host(key: u64) -> (i32, f32) {
        if key == 0 {
            return (-1, f32::NEG_INFINITY);
        }
        let id = (!(key as u32)) as i32;
        let t = (key >> 32) as u32;
        let ub = if t & 0x8000 != 0 { t & 0x7FFF } else { (!t) & 0xFFFF };
        (id, f32::from_bits(ub << 16))
    }

    /// Host mirror of `gb_lfm3_argmax_bf16`: per row the max key of the bf16 logits `[rows, vocab]`, decoded like
    /// `glue::topk` with `count = 1` (value DESC, lower id on ties). Returns `(ids, vals)`.
    pub fn argmax_bf16_host(logits: &[u16], rows: usize, vocab: usize) -> (Vec<i32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(rows);
        let mut vals = Vec::with_capacity(rows);
        for r in 0..rows {
            let rowp = &logits[r * vocab..(r + 1) * vocab];
            let mut best = 0u64;
            for (i, &b) in rowp.iter().enumerate() {
                let key = topk1_key_host(b, i as u32);
                if key > best {
                    best = key;
                }
            }
            let (id, v) = topk1_decode_host(best);
            ids.push(id);
            vals.push(v);
        }
        (ids, vals)
    }

    // ------------------------------------------------------------------------------ projector LayerNorm + GELU

    /// Host mirror of the kernels' `layernorm_k`: LayerNorm over one row (`dim`, `eps`, weight + bias, bf16 out), with
    /// the exact GELU applied to the normalized output when `gelu` is true.
    pub fn layernorm_host(x: &[u16], w: &[u16], b: &[u16], rows: usize, dim: usize, eps: f32, gelu: bool) -> Vec<u16> {
        let mut out = vec![0u16; rows * dim];
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let parts = thread_partials(dim, |i| bf16_to_f32(xr[i]));
            let mean = block_sum_host(&parts) / dim as f32;
            let parts = thread_partials(dim, |i| {
                let d = bf16_to_f32(xr[i]) - mean;
                d * d
            });
            let inv = 1.0f32 / ((block_sum_host(&parts) / dim as f32) + eps).sqrt();
            for d in 0..dim {
                let xn = (bf16_to_f32(xr[d]) - mean) * inv;
                let mut o = (xn * bf16_to_f32(w[d])) + bf16_to_f32(b[d]);
                if gelu {
                    o = gelu_f(o);
                }
                out[r * dim + d] = f32_to_bf16(o);
            }
        }
        out
    }

    /// Host mirror of the kernels' `gelu_k`: exact GELU over `n` bf16 values.
    pub fn gelu_host(x: &[u16], n: usize) -> Vec<u16> {
        (0..n).map(|i| f32_to_bf16(gelu_f(bf16_to_f32(x[i])))).collect()
    }

    /// Host mirror of `gb_lfm3_layernorm_gelu`: mode 0 LayerNorm, 1 exact GELU, 2 LayerNorm then GELU.
    pub fn layernorm_gelu_host(x: &[u16], w: &[u16], b: &[u16], rows: usize, dim: usize, eps: f32, mode: usize) -> Vec<u16> {
        match mode {
            0 => layernorm_host(x, w, b, rows, dim, eps, false),
            1 => gelu_host(x, rows * dim),
            _ => layernorm_host(x, w, b, rows, dim, eps, true),
        }
    }

    // ----------------------------------------------------------------------------------------- SwiGLU + rotate-in

    /// `1 / sqrt(128)`, the EXL3 Hadamard scale (`gfwht128`'s HAD_SCALE).
    pub const HAD_SCALE_HOST: f32 = 0.08838834764831845;

    /// Host mirror of `glue::swiglu` (`gb_swiglu`): `bf16(silu(g) * u)` over `n` elements (fp32 math, one bf16 rounding).
    pub fn swiglu_host(g: &[u16], u: &[u16], n: usize) -> Vec<u16> {
        (0..n).map(|i| f32_to_bf16(silu_f(bf16_to_f32(g[i])) * bf16_to_f32(u[i]))).collect()
    }

    /// The EXL3 `fwht128` over 128 fp32 values in device lane order (element `4 * lane + j`): the 4-point within-lane
    /// butterfly, then the xor-butterfly distances 1, 2, 4, 8, 16 across the 32 lanes (element order unchanged).
    pub fn fwht128_host(v: &mut [f32; 128]) {
        for lane in 0..32 {
            let (v0, v1, v2, v3) = (v[4 * lane], v[4 * lane + 1], v[4 * lane + 2], v[4 * lane + 3]);
            let (a, b, c, d) = (v0 + v1, v0 - v1, v2 + v3, v2 - v3);
            v[4 * lane] = a + c;
            v[4 * lane + 1] = b + d;
            v[4 * lane + 2] = a - c;
            v[4 * lane + 3] = b - d;
        }
        for m in [1usize, 2, 4, 8, 16] {
            let old = *v;
            for lane in 0..32 {
                let p = lane ^ m;
                for j in 0..4 {
                    let cur = old[4 * lane + j];
                    let o = old[4 * p + j];
                    v[4 * lane + j] = if (lane & m) != 0 { o - cur } else { cur + o };
                }
            }
        }
    }

    /// The values of one row's `hidden`-wide rotate-in (fp16 bits) in element order (row-major): lane `l` of block
    /// `blk` owns the 4 values `k = blk*128 + 4*l`; `(x * suh)`, `fwht128`, `* HAD_SCALE`, one fp16 rounding.
    fn rot_in_row_host(x: &[u16], suh: &[u16], hidden: usize) -> Vec<u16> {
        let mut out = vec![0u16; hidden];
        for blk in 0..hidden / 128 {
            let mut v = [0f32; 128];
            for lane in 0..32 {
                let k = blk * 128 + 4 * lane;
                for j in 0..4 {
                    v[4 * lane + j] = bf16_to_f32(x[k + j]) * f16_bits_to_f32(suh[k + j]);
                }
            }
            fwht128_host(&mut v);
            for lane in 0..32 {
                let k = blk * 128 + 4 * lane;
                for j in 0..4 {
                    out[k + j] = f32_to_f16_bits(v[4 * lane + j] * HAD_SCALE_HOST);
                }
            }
        }
        out
    }

    /// Host mirror of `gb_exl3_rotate_in` over bf16 `x` `[rows, hidden]` and fp16 `suh` `[hidden]`: fp16 bits
    /// `[rows, hidden]` row-major.
    pub fn rot_in_host(x: &[u16], suh: &[u16], rows: usize, hidden: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(rows * hidden);
        for r in 0..rows {
            out.extend_from_slice(&rot_in_row_host(&x[r * hidden..(r + 1) * hidden], suh, hidden));
        }
        out
    }

    /// Host mirror of `gb_exl3_rotate_in_frag` over bf16 `x` `[rows, hidden]`: fp16 bits in the mma A-fragment word
    /// order of `ceil(rows / 16)` 16-row tiles, each word expanded little-endian into two fp16 entries (so buffer
    /// order matches the device `uint32_t*` store order). Padded rows repeat row `rows - 1`.
    pub fn rot_in_frag_host(x: &[u16], suh: &[u16], rows: usize, hidden: usize) -> Vec<u16> {
        let m_pad = rows.div_ceil(16) * 16;
        let kt_n = hidden / 16;
        let mut words = vec![0u32; (m_pad / 16) * kt_n * 32 * 4];
        for row in 0..m_pad {
            let src_row = row.min(rows - 1);
            let rv = rot_in_row_host(&x[src_row * hidden..(src_row + 1) * hidden], suh, hidden);
            let (mt, g, rh) = (row / 16, row & 7, (row >> 3) & 1);
            for word_col in 0..hidden / 2 {
                let k = word_col * 2;
                let word = (rv[k] as u32) | ((rv[k + 1] as u32) << 16);
                let (kt, kk) = (k / 16, k % 16);
                let idx = (((mt * kt_n + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4) + 2 * (kk >> 3) + rh;
                words[idx] = word;
            }
        }
        words.iter().flat_map(|&w| [w as u16, (w >> 16) as u16]).collect()
    }

    /// Host mirror of `gb_lfm3_swiglu_rot_in_frag`: `glue::swiglu` then `gb_exl3_rotate_in(_frag)` on the same
    /// bf16-rounded swiglu values. `frag_layout == false` returns fp16 bits `[rows, hidden]` row-major; `true`
    /// returns the fragment word order of `rot_in_frag_host`.
    pub fn swiglu_rot_in_frag_host(
        gate: &[u16],
        up: &[u16],
        suh: &[u16],
        rows: usize,
        hidden: usize,
        frag_layout: bool,
    ) -> Vec<u16> {
        let act = swiglu_host(gate, up, rows * hidden);
        if frag_layout {
            rot_in_frag_host(&act, suh, rows, hidden)
        } else {
            rot_in_host(&act, suh, rows, hidden)
        }
    }

    /// Host mirror of `gb_lfm3_rmsnorm_rot_in`: `rmsnorm_host` then `rot_in(_frag)_host` with `suh`.
    pub fn rmsnorm_rot_in_host(
        x: &[u16],
        gamma: &[u16],
        suh: &[u16],
        rows: usize,
        dim: usize,
        eps: f32,
        frag_layout: bool,
    ) -> Vec<u16> {
        let normed = rmsnorm_host(x, gamma, rows, dim, eps);
        if frag_layout {
            rot_in_frag_host(&normed, suh, rows, dim)
        } else {
            rot_in_host(&normed, suh, rows, dim)
        }
    }

    /// Host mirror of `gb_lfm3_rmsnorm_add_norm_rot_in`: `rmsnorm_add_norm_host` (which also updates `resid`) then
    /// `rot_in(_frag)_host` with each `suh`.
    pub fn rmsnorm_add_norm_rot_in_host(
        x: &[u16],
        gamma1: &[u16],
        resid: &mut [u16],
        gamma2: &[u16],
        suhs: &[&[u16]],
        rows: usize,
        dim: usize,
        eps: f32,
        frag_layout: bool,
    ) -> Vec<Vec<u16>> {
        let normed = rmsnorm_add_norm_host(x, gamma1, resid, gamma2, rows, dim, eps);
        suhs.iter()
            .map(|suh| if frag_layout { rot_in_frag_host(&normed, suh, rows, dim) } else { rot_in_host(&normed, suh, rows, dim) })
            .collect()
    }

    /// Host mirror of `gb_lfm3_gate_mul_rot_in`: `attn_head_gate_host` then `rot_in(_frag)_host` with `suh`
    /// over the `heads * head_dim` wide row.
    pub fn gate_mul_rot_in_host(
        h_in: &[u16],
        gate_proj: &[u16],
        attn_out: &[u16],
        suh: &[u16],
        rows: usize,
        heads: usize,
        hidden: usize,
        head_dim: usize,
        frag_layout: bool,
    ) -> Vec<u16> {
        let mut scaled = attn_out.to_vec();
        attn_head_gate_host(h_in, gate_proj, &mut scaled, rows, heads, hidden, head_dim);
        let q_dim = heads * head_dim;
        if frag_layout {
            rot_in_frag_host(&scaled, suh, rows, q_dim)
        } else {
            rot_in_host(&scaled, suh, rows, q_dim)
        }
    }

    /// Host mirror of `gb_lfm3_conv7_tree_rot_in`: `conv7_tree_host` then `rot_in(_frag)_host` with `suh`.
    pub fn conv7_tree_rot_in_host(
        bcx: &[u16],
        weight: &[u16],
        cstate: &[u16],
        parents: &[i32],
        suh: &[u16],
        rows: usize,
        channels: usize,
        slot: usize,
        state_slots: usize,
        frag_layout: bool,
    ) -> Vec<u16> {
        let y = conv7_tree_host(bcx, weight, cstate, parents, rows, channels, slot, state_slots);
        if frag_layout {
            rot_in_frag_host(&y, suh, rows, channels)
        } else {
            rot_in_host(&y, suh, rows, channels)
        }
    }

    /// Host mirror of `gb_lfm3_conv7_forward_rot_in`: `conv7_forward_host` then `rot_in(_frag)_host` with `suh`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv7_forward_rot_in_host(
        bcx: &[u16],
        weight: &[u16],
        state: &mut [u16],
        slots: &[i32],
        row_seq_off: &[i32],
        row_seq_len: &[i32],
        mut undo: Option<&mut [u16]>,
        suh: &[u16],
        rows: usize,
        channels: usize,
        frag_layout: bool,
    ) -> Vec<u16> {
        let y = conv7_forward_host(bcx, weight, state, slots, row_seq_off, row_seq_len, channels, undo.as_deref_mut());
        if frag_layout {
            rot_in_frag_host(&y, suh, rows, channels)
        } else {
            rot_in_host(&y, suh, rows, channels)
        }
    }
}

/// Compile-time checks on the constants the tests rely on: the tree tables match `crate::tree` (same numeric contract).
const _: () = {
    assert!(PATH_STRIDE == 128);
    assert!(MAX_NODES == 128);
    assert!(CONV_STATE == 6);
    assert!(HEAD_DIM == 128);
    assert!(RING_TOKENS == 512);
    assert!(RING_TOKENS == 2 * PAGE_TOKENS);
    assert!(SLIDING_WINDOW == 256);
    assert!(FULL_ROTARY_PAIRS == 32);
    assert!(SLIDING_ROTARY_PAIRS == 64);
};

/// The `gamma` eps the model uses in the text trunk (`RMS_EPS`).
pub const TEXT_EPS: f32 = RMS_EPS;
