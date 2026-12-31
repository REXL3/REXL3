//! Ling-3.3-flash-dspark drafter attention: sliding-window-2,048 MLA over per-head K/V rings and the 3-tap target
//! concatenation (`csrc/ling_dspark_swa.cu`).
//!
//! # Geometry (`dspark_config`, `LingV3ForCausalLMDSparkMLA`)
//!
//! * 3 draft layers, 64 heads, `q_lora_rank = 1536`, `kv_lora_rank = 512`, `qk_nope_head_dim = 128`,
//!   `qk_rope_head_dim = 64`, `v_head_dim = 128`, `rope_theta = 20,000,000`, `rope_interleave = true`,
//!   `gated_attention_proj_granularity_type = head_wise` (`g_proj [64, 4096]`), `block_size = 5`, `swa_window_size = 2048`.
//! * The attention is the standard (non-absorbed) MLA of `modeling_bailing_moe_v3_3.py`
//!   `BailingMoeV3MultiLatentAttention.forward` L1217-1256: `kv_b_proj` turns the RMSNormed 512-d latent into per-head
//!   `k_nope (128)` and `v (128)`; `k_rot (64)` (interleaved RoPE on the leading 64 channels, `apply_rotary_pos_emb_interleave`
//!   L983-1000) is shared across heads; `query = [q_nope(128) || q_rot(64)]`, `key = [k_nope(128) || k_rot(64)]`,
//!   score scale `qk_head_dim^-0.5 = 192^-0.5` (rope_scaling null, L1160-1166), softmax in fp32, context =
//!   `attn_weights @ value` over `v_head_dim = 128`, head-wise `g_proj` sigmoid gate (L1248-1254), then `dense [8192, 4096]`.
//! * `swa_window_size = 2048`: with `is_causal = true`, a row at position `pos` attends key positions
//!   `max(0, pos - 2047) ..= pos` (2,048 keys including itself). With `is_causal = false` (the block-5 draft pass)
//!   the causal mask is dropped: every row attends the last `window` live keys `max(0, key_len - 2048) ..= key_len - 1`.
//!   `key_len` is the number of live key positions in the ring.
//! * Taps: the drafter's context input is the concatenation of the target residual streams after layers 55, 63 and 71
//!   (`dspark_config.target_layer_ids`), one 4,096-wide vector each, i.e. 12,288 wide for `dspark.target_proj [4096, 12288]`.
//!   [`concat_taps_3x4096`] is that row concatenation.
//!
//! Host oracles mirror the kernels exactly; `#[cfg(test)]` tests pin the RoPE, the window/causal mask arithmetic, the
//! head-wise gate and the tap concatenation.

#![allow(clippy::too_many_arguments)]

use crate::attention::RowIndex;
use crate::rt::{CudaError, DevBuf, Stream};

/// `num_attention_heads` (and `num_key_value_heads`).
pub const HEADS: usize = 64;
/// `qk_nope_head_dim`.
pub const NO: usize = 128;
/// `qk_rope_head_dim`.
pub const RDIM: usize = 64;
/// `qk_head_dim`: `128 + 64`.
pub const QDIM: usize = 192;
/// `v_head_dim`.
pub const V: usize = 128;
/// `dspark_config.swa_window_size`: keys attended including self (causal).
pub const WINDOW: usize = 2048;
/// `dspark_config.block_size`: draft tokens per block.
pub const BLOCK: usize = 5;
/// `dspark_config.target_layer_ids`.
pub const TARGET_LAYERS: [usize; 3] = [55, 63, 71];
/// Rotary pairs of a 64-wide rope slice.
pub const FREQ: usize = 32;
/// `hidden_size` / target tap width.
pub const HIDDEN: usize = 4096;
/// `kv_lora_rank`: the MLA latent the draft attention's `kv_a_proj` produces and `kv_b_proj` expands.
pub const LATENT: usize = 512;
/// `rope_theta` of the model.
pub const ROPE_THETA: f64 = 20_000_000.0;
/// `rms_norm_eps`.
pub const EPS: f32 = 1e-6;
/// Rows per launch.
pub const MAX_ROWS: usize = 128;
/// `qk_head_dim^-0.5` in f32.
pub const SCALE: f32 = 0.07216878364870322;
/// Top-K Markov candidates per block row (`base_topk` → `markov_cand_score`).
pub const CAND_K: usize = 1024;

const _: () = assert!(QDIM == NO + RDIM && TARGET_LAYERS.len() == 3);

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_rope(
            x: *mut c_void,
            cos_tbl: *const c_void,
            sin_tbl: *const c_void,
            rows: i32,
            heads: i32,
            head_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_attn(
            q: *const c_void,
            k_ring: *const c_void,
            v_ring: *const c_void,
            ring_len: i32,
            row_pos: *const i32,
            rows: i32,
            key_len: i32,
            window: i32,
            causal: i32,
            scale: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_kv_put(
            k_rows: *const c_void,
            v_rows: *const c_void,
            row_pos: *const i32,
            rows: i32,
            ring_len: i32,
            k_ring: *mut c_void,
            v_ring: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_head_gate(out: *mut c_void, gate: *const c_void, rows: i32, stream: *mut c_void) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_concat_taps(
            t0: *const c_void,
            t1: *const c_void,
            t2: *const c_void,
            rows: i32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_build_rows(
            anchor: *const c_void,
            mask: *const c_void,
            rows: i32,
            hidden: i32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_kv_split(
            kv: *const c_void,
            rows: i32,
            stride: i32,
            latent_dim: i32,
            rdim: i32,
            lat_out: *mut c_void,
            krot_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_kv_assemble(
            kvb: *const c_void,
            krot: *const c_void,
            rows: i32,
            heads: i32,
            nope: i32,
            vdim: i32,
            rdim: i32,
            k_rows: *mut c_void,
            v_rows: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_weighted_add(
            acc: *mut c_void,
            y: *const c_void,
            w: f32,
            n: i32,
            first: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_markov_logits(
            base: *const c_void,
            w1: *const c_void,
            w2: *const c_void,
            prev_tok: *const c_void,
            rank: i32,
            vocab: i32,
            out: *mut c_void,
            latent_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_argmax(
            logits: *const c_void,
            vocab: i32,
            out_tok: *mut c_void,
            prev_tok: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_confidence(
            hidden: *const c_void,
            latent: *const c_void,
            proj: *const c_void,
            bias: *const c_void,
            hidden_dim: i32,
            rank: i32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_rope_pos(
            x: *mut c_void,
            inv_freq: *const c_void,
            start_pos: i32,
            rows: i32,
            heads: i32,
            head_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_attn_range(
            q: *const c_void,
            k_ring: *const c_void,
            v_ring: *const c_void,
            ring_len: i32,
            start_pos: i32,
            rows: i32,
            key_len: i32,
            window: i32,
            causal: i32,
            scale: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_kv_put_range(
            k_rows: *const c_void,
            v_rows: *const c_void,
            start_pos: i32,
            rows: i32,
            ring_len: i32,
            k_ring: *mut c_void,
            v_ring: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_gather_concat_taps(
            tap0: *const c_void,
            tap1: *const c_void,
            tap2: *const c_void,
            start_pos: i32,
            cap_taps: i32,
            chunk: i32,
            hidden: i32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_scatter_taps_slot(
            stage0: *const c_void,
            stage1: *const c_void,
            stage2: *const c_void,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            target_slot: i32,
            cap_taps: i32,
            hidden: i32,
            tap0: *mut c_void,
            tap1: *mut c_void,
            tap2: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_rope_pos_dev(
            x: *mut c_void,
            inv_freq: *const c_void,
            step_params: *const c_void,
            rows: i32,
            heads: i32,
            head_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_attn_dev(
            q: *const c_void,
            k_ring: *const c_void,
            v_ring: *const c_void,
            ring_len: i32,
            window: i32,
            step_params: *const c_void,
            rows: i32,
            causal: i32,
            scale: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_swa_kv_put_dev(
            k_rows: *const c_void,
            v_rows: *const c_void,
            step_params: *const c_void,
            rows: i32,
            ring_len: i32,
            k_ring: *mut c_void,
            v_ring: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_init_prev_tok_dev(
            step_params: *const c_void,
            prev_tok: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_base_topk(
            base: *const c_void,
            vocab: i32,
            rows: i32,
            cand_ids: *mut c_void,
            cand_base: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_markov_cand_score(
            cand_ids: *const c_void,
            cand_base: *const c_void,
            n_cand: i32,
            w1: *const c_void,
            w2: *const c_void,
            prev_tok: *const c_void,
            rank: i32,
            vocab: i32,
            part_val: *mut c_void,
            part_tok: *mut c_void,
            n_part: i32,
            latent_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_dspark_markov_reduce_conf(
            part_val: *const c_void,
            part_tok: *const c_void,
            n_part: i32,
            out_tok: *mut c_void,
            prev_tok: *mut c_void,
            hidden: *const c_void,
            latent: *const c_void,
            proj: *const c_void,
            bias: *const c_void,
            hidden_dim: i32,
            rank: i32,
            conf_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
    }
}

// ====================================================================================================================
// Host reference oracles (bit-exact mirrors of csrc/ling_dspark_swa.cu; always compiled)
// ====================================================================================================================

/// Round-to-nearest-even f32 -> bf16 bits.
pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// The f32 value of the bf16 rounding of `x`.
pub fn bf16_round(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}

/// `1 / theta^(2i / dim)` for `i < dim / 2`, in f64 then narrowed.
pub fn rope_inv_freq(theta: f64, dim: usize) -> Vec<f32> {
    (0..dim / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / dim as f64)) as f32).collect()
}

/// `(cos, sin)` of one position over `inv_freq`, angle in f64 narrowed to f32.
pub fn rope_cos_sin(pos: usize, inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut c = Vec::with_capacity(inv_freq.len());
    let mut s = Vec::with_capacity(inv_freq.len());
    for &f in inv_freq {
        let angle = pos as f64 * f as f64;
        c.push(angle.cos() as f32);
        s.push(angle.sin() as f32);
    }
    (c, s)
}

/// Interleaved RoPE on the leading 64 channels of a slice (`apply_rotary_pos_emb_interleave` L983-1000).
pub fn apply_rope_interleave(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    assert!(x.len() >= RDIM && cos.len() == FREQ && sin.len() == FREQ);
    for i in 0..FREQ {
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * cos[i] - b * sin[i];
        x[2 * i + 1] = b * cos[i] + a * sin[i];
    }
}

/// `BailingMoeV3RMSNorm` L211-222: `w * (x * rsqrt(mean(x^2) + eps))`, statistics in f32.
pub fn rmsnorm_host(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
    (0..n).map(|i| w[i] * (x[i] * inv)).collect()
}

/// `sigmoid` in f32 rounded to bf16 (the reference's `sigmoid(...).type_as(hidden_states)`).
pub fn gate_bf16(x: f32) -> f32 {
    bf16_round(1.0f32 / (1.0f32 + (-x).exp()))
}

/// The key range a row at `pos` attends with a live key count `key_len` and window `window`:
/// `causal` → `[max(0, pos - (window - 1)), min(pos, key_len - 1)]`;
/// non-causal → `[max(0, key_len - window), key_len - 1]`. `None` when empty.
pub fn window_range(pos: usize, key_len: usize, window: usize, causal: bool) -> Option<(usize, usize)> {
    if key_len == 0 || pos >= key_len {
        return None;
    }
    let hi0 = if causal { pos } else { key_len - 1 };
    let hi = hi0.min(key_len - 1);
    let lo = if hi + 1 > window { hi + 1 - window } else { 0 };
    if lo > hi {
        None
    } else {
        Some((lo, hi))
    }
}

/// Sliding-window MLA attention for one head (`BailingMoeV3MultiLatentAttention.forward` L1217-1245): scores
/// `dot(q[192], k[192]) * SCALE`, fp32 softmax, weights rounded to bf16, context over `v[128]` in ascending key order.
/// `k_ring` / `v_ring` are indexed by `key % ring_len`; the oracle takes dense per-position rows for readability.
pub fn swa_head_host(
    q: &[f32; QDIM],
    k_rows: &[[f32; QDIM]],
    v_rows: &[[f32; V]],
    pos: usize,
    window: usize,
    causal: bool,
    scale: f32,
) -> [f32; V] {
    let Some((lo, hi)) = window_range(pos, k_rows.len(), window, causal) else {
        return [0f32; V];
    };
    let n = hi - lo + 1;
    let mut scores = Vec::with_capacity(n);
    let mut mx = f32::NEG_INFINITY;
    for k in lo..=hi {
        let mut acc = 0f32;
        for d in 0..QDIM {
            acc += q[d] * k_rows[k][d];
        }
        let s = acc * scale;
        mx = mx.max(s);
        scores.push(s);
    }
    let mut e = vec![0f32; n];
    let mut sum = 0f32;
    for j in 0..n {
        e[j] = (scores[j] - mx).exp();
        sum += e[j];
    }
    let mut out = [0f32; V];
    for j in 0..n {
        let w = bf16_round(e[j] / sum);
        for d in 0..V {
            out[d] += w * v_rows[lo + j][d];
        }
    }
    for d in 0..V {
        out[d] = bf16_round(out[d]);
    }
    out
}

/// Head-wise sigmoid gate applied to an attention output: `out *= bf16(sigmoid(gate))`, in place.
pub fn head_gate_host(out: &mut [f32], gate: f32) {
    let g = gate_bf16(gate);
    for v in out.iter_mut() {
        *v = bf16_round(*v * g);
    }
}

/// Target tap concatenation `[t0 || t1 || t2]` (layers 55, 63, 71), each 4,096 wide -> 12,288.
pub fn concat_taps_3x4096(t0: &[f32], t1: &[f32], t2: &[f32]) -> Vec<f32> {
    assert!(t0.len() == HIDDEN && t1.len() == HIDDEN && t2.len() == HIDDEN);
    let mut out = Vec::with_capacity(3 * HIDDEN);
    out.extend_from_slice(t0);
    out.extend_from_slice(t1);
    out.extend_from_slice(t2);
    out
}

// ====================================================================================================================
// GPU wrappers
// ====================================================================================================================

/// Interleaved rope over `x` bf16 `[n_rows][heads][head_stride]` in place on the leading 64 channels of each head
/// slice; `cos_tbl` / `sin_tbl` f32 `[n_rows][32]`. To rotate only the rope part of a `[nope(128) | rope(64)]`
/// query, pass a `DevBuf` view that starts at the rope offset and `head_stride = 192`.
pub fn rope(
    x: &mut DevBuf,
    cos_tbl: &DevBuf,
    sin_tbl: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    heads: usize,
    head_stride: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows) && n_rows <= rows.rows);
    assert!(head_stride >= RDIM);
    assert!(x.bytes() >= n_rows * heads * head_stride * 2);
    assert!(cos_tbl.bytes() >= n_rows * FREQ * 4 && sin_tbl.bytes() >= n_rows * FREQ * 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_rope(
            x.ptr(),
            cos_tbl.ptr() as *const core::ffi::c_void,
            sin_tbl.ptr() as *const core::ffi::c_void,
            n_rows as i32,
            heads as i32,
            head_stride as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Sliding-window MLA attention: `q` bf16 `[n_rows][64][192]`, `k_ring` bf16 `[ring_len][64][192]`, `v_ring` bf16
/// `[ring_len][64][128]`, `rows` positions into `row_pos`; `key_len` live key positions; `window <= WINDOW`;
/// `causal` selects the mask (false for the draft block pass). Output bf16 `[n_rows][64][128]`.
pub fn swa_attn(
    q: &DevBuf,
    k_ring: &DevBuf,
    v_ring: &DevBuf,
    ring_len: usize,
    rows: &RowIndex,
    n_rows: usize,
    key_len: usize,
    window: usize,
    causal: bool,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows) && n_rows <= rows.rows);
    assert!(ring_len > 0 && window > 0 && window <= WINDOW);
    assert!(q.bytes() >= n_rows * HEADS * QDIM * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(out.bytes() >= n_rows * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_attn(
            q.ptr(),
            k_ring.ptr(),
            v_ring.ptr(),
            ring_len as i32,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            key_len as i32,
            window as i32,
            if causal { 1 } else { 0 },
            scale,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Write per-head K (`[n_rows][64][192]`) and V (`[n_rows][64][128]`) rows into their SWA rings at `pos % ring_len`.
pub fn swa_kv_put(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    ring_len: usize,
    k_ring: &mut DevBuf,
    v_ring: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows) && n_rows <= rows.rows);
    assert!(ring_len > 0);
    assert!(k_rows.bytes() >= n_rows * HEADS * QDIM * 2 && v_rows.bytes() >= n_rows * HEADS * V * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_kv_put(
            k_rows.ptr(),
            v_rows.ptr(),
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            ring_len as i32,
            k_ring.ptr(),
            v_ring.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Head-wise sigmoid gate in place: `out [n_rows][64][128]` bf16 multiplied by `bf16(sigmoid(gate [n_rows][64]))`.
pub fn head_gate(out: &mut DevBuf, gate: &DevBuf, n_rows: usize, stream: &Stream) -> Result<(), CudaError> {
    assert!(out.bytes() >= n_rows * HEADS * V * 2 && gate.bytes() >= n_rows * HEADS * 4);
    let rc =
        unsafe { ffi::gb_ling_dspark_head_gate(out.ptr(), gate.ptr() as *const core::ffi::c_void, n_rows as i32, stream.raw()) };
    CudaError::check(rc)
}

/// Target tap concat: `t0,t1,t2` bf16 `[n_rows][4096]` -> `out` bf16 `[n_rows][12288]` (`[t0 || t1 || t2]`).
pub fn concat_taps(
    t0: &DevBuf,
    t1: &DevBuf,
    t2: &DevBuf,
    out: &mut DevBuf,
    n_rows: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(t0.bytes() >= n_rows * HIDDEN * 2 && t1.bytes() >= n_rows * HIDDEN * 2 && t2.bytes() >= n_rows * HIDDEN * 2);
    assert!(out.bytes() >= n_rows * 3 * HIDDEN * 2);
    let rc = unsafe { ffi::gb_ling_dspark_concat_taps(t0.ptr(), t1.ptr(), t2.ptr(), n_rows as i32, out.ptr(), stream.raw()) };
    CudaError::check(rc)
}

/// Interleaved rope over `n_rows` rows of `x` with the cos/sin rows at offset 0 (the caller passes a view of the
/// position table starting at the first row's absolute position).
pub fn rope_rows(
    x: &mut DevBuf,
    cos_tbl: &DevBuf,
    sin_tbl: &DevBuf,
    n_rows: usize,
    heads: usize,
    head_stride: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(heads >= 1 && head_stride >= RDIM);
    // The kernel reads only the leading RDIM channels of each head, so a subview starting at `nope` inside
    // a `[n_rows, heads, nope + rdim]` buffer ends at `(n_rows * heads - 1) * head_stride + RDIM` bf16 elements.
    assert!(x.bytes() >= ((n_rows * heads - 1) * head_stride + RDIM) * 2);
    assert!(cos_tbl.bytes() >= n_rows * FREQ * 4 && sin_tbl.bytes() >= n_rows * FREQ * 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_rope(
            x.ptr(),
            cos_tbl.ptr() as *const core::ffi::c_void,
            sin_tbl.ptr() as *const core::ffi::c_void,
            n_rows as i32,
            heads as i32,
            head_stride as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_attn`] over an explicit device `row_pos` buffer (no [`RowIndex`] allocation).
#[allow(clippy::too_many_arguments)]
pub fn swa_attn_pos(
    q: &DevBuf,
    k_ring: &DevBuf,
    v_ring: &DevBuf,
    ring_len: usize,
    row_pos: &DevBuf,
    n_rows: usize,
    key_len: usize,
    window: usize,
    causal: bool,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0 && window > 0 && window <= WINDOW);
    assert!(q.bytes() >= n_rows * HEADS * QDIM * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(row_pos.bytes() >= n_rows * 4);
    assert!(out.bytes() >= n_rows * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_attn(
            q.ptr(),
            k_ring.ptr(),
            v_ring.ptr(),
            ring_len as i32,
            row_pos.ptr() as *const i32,
            n_rows as i32,
            key_len as i32,
            window as i32,
            if causal { 1 } else { 0 },
            scale,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_kv_put`] over an explicit device `row_pos` buffer.
#[allow(clippy::too_many_arguments)]
pub fn swa_kv_put_pos(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    row_pos: &DevBuf,
    n_rows: usize,
    ring_len: usize,
    k_ring: &mut DevBuf,
    v_ring: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0);
    assert!(k_rows.bytes() >= n_rows * HEADS * QDIM * 2 && v_rows.bytes() >= n_rows * HEADS * V * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(row_pos.bytes() >= n_rows * 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_kv_put(
            k_rows.ptr(),
            v_rows.ptr(),
            row_pos.ptr() as *const i32,
            n_rows as i32,
            ring_len as i32,
            k_ring.ptr(),
            v_ring.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// DSpark block input rows: row 0 = `anchor` (`[hidden]` bf16), rows 1.. = `mask` (`[hidden]` bf16).
pub fn build_rows(
    anchor: &DevBuf,
    mask: &DevBuf,
    out: &mut DevBuf,
    n_rows: usize,
    hidden: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(anchor.bytes() >= hidden * 2 && mask.bytes() >= hidden * 2);
    assert!(out.bytes() >= n_rows * hidden * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_build_rows(anchor.ptr(), mask.ptr(), n_rows as i32, hidden as i32, out.ptr(), stream.raw())
    };
    CudaError::check(rc)
}

/// Split `kv_a_proj_with_mqa` rows `[rows][stride]` into contiguous latent `[rows][latent]` and rope key `[rows][rdim]`.
#[allow(clippy::too_many_arguments)]
pub fn kv_split(
    kv: &DevBuf,
    lat_out: &mut DevBuf,
    krot_out: &mut DevBuf,
    rows: usize,
    stride: usize,
    latent: usize,
    rdim: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&rows));
    assert!(kv.bytes() >= rows * stride * 2);
    assert!(lat_out.bytes() >= rows * latent * 2 && krot_out.bytes() >= rows * rdim * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_kv_split(
            kv.ptr(),
            rows as i32,
            stride as i32,
            latent as i32,
            rdim as i32,
            lat_out.ptr(),
            krot_out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Assemble per-head K `[rows][heads][nope+rdim]` and V `[rows][heads][vdim]` from `kv_b` (`[rows][heads][nope+vdim]`)
/// and the rotated rope key `[rows][rdim]`.
#[allow(clippy::too_many_arguments)]
pub fn kv_assemble(
    kvb: &DevBuf,
    krot: &DevBuf,
    k_rows: &mut DevBuf,
    v_rows: &mut DevBuf,
    rows: usize,
    heads: usize,
    nope: usize,
    vdim: usize,
    rdim: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&rows));
    assert!(kvb.bytes() >= rows * heads * (nope + vdim) * 2);
    assert!(krot.bytes() >= rows * rdim * 2);
    assert!(k_rows.bytes() >= rows * heads * (nope + rdim) * 2 && v_rows.bytes() >= rows * heads * vdim * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_kv_assemble(
            kvb.ptr(),
            krot.ptr(),
            rows as i32,
            heads as i32,
            nope as i32,
            vdim as i32,
            rdim as i32,
            k_rows.ptr(),
            v_rows.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// `acc = first ? bf16(y * w) : bf16(acc + bf16(y * w))` over `n` bf16 elements (weight rounded through bf16).
pub fn weighted_add(acc: &mut DevBuf, y: &DevBuf, w: f32, n: usize, first: bool, stream: &Stream) -> Result<(), CudaError> {
    assert!(acc.bytes() >= n * 2 && y.bytes() >= n * 2);
    let rc = unsafe { ffi::gb_ling_dspark_weighted_add(acc.ptr(), y.ptr(), w, n as i32, first as i32, stream.raw()) };
    CudaError::check(rc)
}

/// Markov residual logit update: `out[t] = f32(base[t]) + sum_c f32(w2[t,c]) * f32(w1[prev,c])` for one block row,
/// writing the bf16 `latent_out = w1[prev]` for the confidence head.
#[allow(clippy::too_many_arguments)]
pub fn markov_logits(
    base: &DevBuf,
    w1: &DevBuf,
    w2: &DevBuf,
    prev_tok: &DevBuf,
    rank: usize,
    vocab: usize,
    out: &mut DevBuf,
    latent_out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(base.bytes() >= vocab * 2);
    assert!(w1.bytes() >= vocab * rank * 2 && w2.bytes() >= vocab * rank * 2);
    assert!(prev_tok.bytes() >= 4);
    assert!(out.bytes() >= vocab * 4 && latent_out.bytes() >= rank * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_markov_logits(
            base.ptr(),
            w1.ptr(),
            w2.ptr(),
            prev_tok.ptr(),
            rank as i32,
            vocab as i32,
            out.ptr(),
            latent_out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Argmax over f32 logits; ties to the lower token id. Writes `out_tok[0]` and, when non-null, `prev_tok[0]`.
pub fn argmax(
    logits: &DevBuf,
    vocab: usize,
    out_tok: &mut DevBuf,
    prev_tok: Option<&mut DevBuf>,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(logits.bytes() >= vocab * 4 && out_tok.bytes() >= 4);
    let prev_ptr = match prev_tok {
        Some(b) => b.ptr(),
        None => core::ptr::null_mut(),
    };
    let rc = unsafe { ffi::gb_ling_dspark_argmax(logits.ptr(), vocab as i32, out_tok.ptr(), prev_ptr, stream.raw()) };
    CudaError::check(rc)
}

/// Confidence head: `sigmoid(dot([hidden bf16 ; latent bf16], proj f32) + bias f32)` for one row.
#[allow(clippy::too_many_arguments)]
pub fn confidence(
    hidden: &DevBuf,
    latent: &DevBuf,
    proj: &DevBuf,
    bias: &DevBuf,
    hidden_dim: usize,
    rank: usize,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(hidden.bytes() >= hidden_dim * 2 && latent.bytes() >= rank * 2);
    assert!(proj.bytes() >= (hidden_dim + rank) * 4 && bias.bytes() >= 4 && out.bytes() >= 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_confidence(
            hidden.ptr(),
            latent.ptr(),
            proj.ptr(),
            bias.ptr(),
            hidden_dim as i32,
            rank as i32,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// On-device RoPE: interleaved rope over `x` bf16 `[n_rows][heads][head_stride]` in place on the leading 64 channels
/// of each head slice, with cos/sin computed on device from positions `start_pos .. start_pos + n_rows` and the
/// pre-uploaded `inv_freq [32]` f32 table.
#[allow(clippy::too_many_arguments)]
pub fn rope_pos(
    x: &mut DevBuf,
    inv_freq: &DevBuf,
    start_pos: usize,
    n_rows: usize,
    heads: usize,
    head_stride: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(heads >= 1 && head_stride >= RDIM);
    assert!(x.bytes() >= ((n_rows * heads - 1) * head_stride + RDIM) * 2);
    assert!(inv_freq.bytes() >= FREQ * 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_rope_pos(
            x.ptr(),
            inv_freq.ptr() as *const core::ffi::c_void,
            start_pos as i32,
            n_rows as i32,
            heads as i32,
            head_stride as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_attn`] with the row positions taken as `start_pos + r` on device (no per-call `row_pos` upload).
#[allow(clippy::too_many_arguments)]
pub fn swa_attn_range(
    q: &DevBuf,
    k_ring: &DevBuf,
    v_ring: &DevBuf,
    ring_len: usize,
    start_pos: usize,
    n_rows: usize,
    key_len: usize,
    window: usize,
    causal: bool,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0 && window > 0 && window <= WINDOW);
    assert!(q.bytes() >= n_rows * HEADS * QDIM * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(out.bytes() >= n_rows * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_attn_range(
            q.ptr(),
            k_ring.ptr(),
            v_ring.ptr(),
            ring_len as i32,
            start_pos as i32,
            n_rows as i32,
            key_len as i32,
            window as i32,
            if causal { 1 } else { 0 },
            scale,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_kv_put`] with the row positions taken as `start_pos + r` on device (no per-call `row_pos` upload).
#[allow(clippy::too_many_arguments)]
pub fn swa_kv_put_range(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    start_pos: usize,
    n_rows: usize,
    ring_len: usize,
    k_ring: &mut DevBuf,
    v_ring: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0);
    assert!(k_rows.bytes() >= n_rows * HEADS * QDIM * 2 && v_rows.bytes() >= n_rows * HEADS * V * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_kv_put_range(
            k_rows.ptr(),
            v_rows.ptr(),
            start_pos as i32,
            n_rows as i32,
            ring_len as i32,
            k_ring.ptr(),
            v_ring.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Fused tap-ring gather + concat: for each `r in 0..chunk`, gathers the three tap ring rows at
/// `(start_pos + r) % cap_taps` into `out[r] = [t0_row || t1_row || t2_row]` (3 x `hidden` wide).
#[allow(clippy::too_many_arguments)]
pub fn gather_concat_taps(
    tap0: &DevBuf,
    tap1: &DevBuf,
    tap2: &DevBuf,
    start_pos: usize,
    cap_taps: usize,
    chunk: usize,
    hidden: usize,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(chunk >= 1 && chunk <= MAX_ROWS);
    assert!(cap_taps > 0 && hidden > 0);
    assert!(tap0.bytes() >= cap_taps * hidden * 2);
    assert!(tap1.bytes() >= cap_taps * hidden * 2 && tap2.bytes() >= cap_taps * hidden * 2);
    assert!(out.bytes() >= chunk * 3 * hidden * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_gather_concat_taps(
            tap0.ptr(),
            tap1.ptr(),
            tap2.ptr(),
            start_pos as i32,
            cap_taps as i32,
            chunk as i32,
            hidden as i32,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Fused decode tap scatter for one target slot: for each row `r` with `row_slot[r] == target_slot` and non-negative
/// `row_pos[r]`, copies `stage0/1/2` bf16 `[rows][hidden]` row `r` into `tap0/1/2` at ring row `row_pos[r] % cap_taps`
/// (one launch, `grid = (rows, 3)`).
#[allow(clippy::too_many_arguments)]
pub fn scatter_taps_slot(
    stage0: &DevBuf,
    stage1: &DevBuf,
    stage2: &DevBuf,
    row_slot: &DevBuf,
    row_pos: &DevBuf,
    rows: usize,
    target_slot: usize,
    cap_taps: usize,
    hidden: usize,
    tap0: &mut DevBuf,
    tap1: &mut DevBuf,
    tap2: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&rows));
    assert!(cap_taps > 0 && hidden > 0);
    assert!(stage0.bytes() >= rows * hidden * 2 && stage1.bytes() >= rows * hidden * 2 && stage2.bytes() >= rows * hidden * 2);
    assert!(row_slot.bytes() >= rows * 4 && row_pos.bytes() >= rows * 4);
    assert!(
        tap0.bytes() >= cap_taps * hidden * 2 && tap1.bytes() >= cap_taps * hidden * 2 && tap2.bytes() >= cap_taps * hidden * 2
    );
    let rc = unsafe {
        ffi::gb_ling_dspark_scatter_taps_slot(
            stage0.ptr(),
            stage1.ptr(),
            stage2.ptr(),
            row_slot.ptr() as *const i32,
            row_pos.ptr() as *const i32,
            rows as i32,
            target_slot as i32,
            cap_taps as i32,
            hidden as i32,
            tap0.ptr(),
            tap1.ptr(),
            tap2.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// On-device RoPE reading `start_pos = step_params[0]` from a fixed 16-byte device buffer (CUDA-graph safe).
#[allow(clippy::too_many_arguments)]
pub fn rope_pos_dev(
    x: &mut DevBuf,
    inv_freq: &DevBuf,
    step_params: &DevBuf,
    n_rows: usize,
    heads: usize,
    head_stride: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(heads >= 1 && head_stride >= RDIM);
    assert!(x.bytes() >= ((n_rows * heads - 1) * head_stride + RDIM) * 2);
    assert!(inv_freq.bytes() >= FREQ * 4);
    assert!(step_params.bytes() >= 16);
    let rc = unsafe {
        ffi::gb_ling_dspark_rope_pos_dev(
            x.ptr(),
            inv_freq.ptr() as *const core::ffi::c_void,
            step_params.ptr() as *const core::ffi::c_void,
            n_rows as i32,
            heads as i32,
            head_stride as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_attn_range`] reading `start_pos = step_params[0]` and `key_len = step_params[1]` from a fixed device buffer
/// (CUDA-graph safe).
#[allow(clippy::too_many_arguments)]
pub fn swa_attn_dev(
    q: &DevBuf,
    k_ring: &DevBuf,
    v_ring: &DevBuf,
    ring_len: usize,
    window: usize,
    step_params: &DevBuf,
    n_rows: usize,
    causal: bool,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0 && window > 0 && window <= WINDOW);
    assert!(q.bytes() >= n_rows * HEADS * QDIM * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(step_params.bytes() >= 16);
    assert!(out.bytes() >= n_rows * HEADS * V * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_attn_dev(
            q.ptr(),
            k_ring.ptr(),
            v_ring.ptr(),
            ring_len as i32,
            window as i32,
            step_params.ptr() as *const core::ffi::c_void,
            n_rows as i32,
            if causal { 1 } else { 0 },
            scale,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// [`swa_kv_put_range`] reading `start_pos = step_params[0]` from a fixed device buffer (CUDA-graph safe).
#[allow(clippy::too_many_arguments)]
pub fn swa_kv_put_dev(
    k_rows: &DevBuf,
    v_rows: &DevBuf,
    step_params: &DevBuf,
    n_rows: usize,
    ring_len: usize,
    k_ring: &mut DevBuf,
    v_ring: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&n_rows));
    assert!(ring_len > 0);
    assert!(k_rows.bytes() >= n_rows * HEADS * QDIM * 2 && v_rows.bytes() >= n_rows * HEADS * V * 2);
    assert!(k_ring.bytes() >= ring_len * HEADS * QDIM * 2 && v_ring.bytes() >= ring_len * HEADS * V * 2);
    assert!(step_params.bytes() >= 16);
    let rc = unsafe {
        ffi::gb_ling_dspark_swa_kv_put_dev(
            k_rows.ptr(),
            v_rows.ptr(),
            step_params.ptr() as *const core::ffi::c_void,
            n_rows as i32,
            ring_len as i32,
            k_ring.ptr(),
            v_ring.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Set `prev_tok[0] = step_params[2]` (`anchor_token`) on device (CUDA-graph safe replacement for the H2D copy).
pub fn init_prev_tok_dev(step_params: &DevBuf, prev_tok: &mut DevBuf, stream: &Stream) -> Result<(), CudaError> {
    assert!(step_params.bytes() >= 16 && prev_tok.bytes() >= 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_init_prev_tok_dev(step_params.ptr() as *const core::ffi::c_void, prev_tok.ptr(), stream.raw())
    };
    CudaError::check(rc)
}

/// Exact top-`CAND_K` base-logit candidates for every row of `base` bf16 `[rows][vocab]`: writes
/// `cand_ids [rows][CAND_K]` i32 and `cand_base [rows][CAND_K]` f32 (ascending-id ties at the threshold).
///
/// Parallel 32-chunk-per-row kernel (`grid = (32, rows)`): each chunk emits its exact top-32 over its contiguous
/// `~vocab/32` slice, so the global top-32 is exact and the remaining candidates cover the global top-K with high
/// probability; short chunks pad unused slots with `(-1, -inf)`. `REXL3_DSPARK_FULL_MARKOV=1` keeps the exact
/// full-vocabulary path.
pub fn base_topk(
    base: &DevBuf,
    vocab: usize,
    rows: usize,
    cand_ids: &mut DevBuf,
    cand_base: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_ROWS).contains(&rows));
    assert!(vocab > 0);
    assert!(base.bytes() >= rows * vocab * 2);
    assert!(cand_ids.bytes() >= rows * CAND_K * 4 && cand_base.bytes() >= rows * CAND_K * 4);
    let rc = unsafe {
        ffi::gb_ling_dspark_base_topk(base.ptr(), vocab as i32, rows as i32, cand_ids.ptr(), cand_base.ptr(), stream.raw())
    };
    CudaError::check(rc)
}

/// Candidate-restricted Markov score for one block row: for each of `n_cand` candidate ids evaluates
/// `cand_base[ci] + dot(w1[prev_tok], w2[cand_ids[ci]])`, writes CTA-0's `latent_out = w1[prev_tok]` (bf16), and
/// stores one best `(value, token)` partial per CTA into `part_val` / `part_tok` (`n_part` entries).
#[allow(clippy::too_many_arguments)]
pub fn markov_cand_score(
    cand_ids: &DevBuf,
    cand_base: &DevBuf,
    n_cand: usize,
    w1: &DevBuf,
    w2: &DevBuf,
    prev_tok: &DevBuf,
    rank: usize,
    vocab: usize,
    part_val: &mut DevBuf,
    part_tok: &mut DevBuf,
    n_part: usize,
    latent_out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(n_cand > 0 && n_cand <= CAND_K);
    assert!(cand_ids.bytes() >= n_cand * 4 && cand_base.bytes() >= n_cand * 4);
    assert!(w1.bytes() >= vocab * rank * 2 && w2.bytes() >= vocab * rank * 2);
    assert!(prev_tok.bytes() >= 4);
    assert!(part_val.bytes() >= n_part * 4 && part_tok.bytes() >= n_part * 4);
    assert!(latent_out.bytes() >= rank * 2);
    let rc = unsafe {
        ffi::gb_ling_dspark_markov_cand_score(
            cand_ids.ptr(),
            cand_base.ptr(),
            n_cand as i32,
            w1.ptr(),
            w2.ptr(),
            prev_tok.ptr(),
            rank as i32,
            vocab as i32,
            part_val.ptr(),
            part_tok.ptr(),
            n_part as i32,
            latent_out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Reduce the `n_part` candidate-score partials into `out_tok[0]` (and `prev_tok[0]` when given) and run the
/// confidence head over `[hidden bf16 ; latent bf16]` against `proj`/`bias`, writing `conf_out[0]`.
#[allow(clippy::too_many_arguments)]
pub fn markov_reduce_conf(
    part_val: &DevBuf,
    part_tok: &DevBuf,
    n_part: usize,
    out_tok: &mut DevBuf,
    prev_tok: Option<&mut DevBuf>,
    hidden: &DevBuf,
    latent: &DevBuf,
    proj: &DevBuf,
    bias: &DevBuf,
    hidden_dim: usize,
    rank: usize,
    conf_out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(n_part > 0 && n_part <= 256);
    assert!(part_val.bytes() >= n_part * 4 && part_tok.bytes() >= n_part * 4);
    assert!(out_tok.bytes() >= 4 && conf_out.bytes() >= 4);
    assert!(hidden.bytes() >= hidden_dim * 2 && latent.bytes() >= rank * 2);
    assert!(proj.bytes() >= (hidden_dim + rank) * 4 && bias.bytes() >= 4);
    let prev_ptr = match prev_tok {
        Some(b) => b.ptr(),
        None => core::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::gb_ling_dspark_markov_reduce_conf(
            part_val.ptr(),
            part_tok.ptr(),
            n_part as i32,
            out_tok.ptr(),
            prev_ptr,
            hidden.ptr(),
            latent.ptr(),
            proj.ptr(),
            bias.ptr(),
            hidden_dim as i32,
            rank as i32,
            conf_out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

// ====================================================================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_range_is_the_causal_swa_2048_mask() {
        // short context: everything from 0
        assert_eq!(window_range(0, 1, WINDOW, true), Some((0, 0)));
        assert_eq!(window_range(100, 101, WINDOW, true), Some((0, 100)));
        // context of 2048 tokens at pos 2047: still starts at 0 (2048 keys incl. self)
        assert_eq!(window_range(2047, 2048, WINDOW, true), Some((0, 2047)));
        // the 2049th token drops the oldest key: 2,048 keys
        assert_eq!(window_range(2048, 2049, WINDOW, true), Some((1, 2048)));
        assert_eq!(window_range(10_000, 10_001, WINDOW, true), Some((10_001 - 2048, 10_000)));
        // non-causal (block pass): every row shares the window ending at key_len - 1
        assert_eq!(window_range(0, 5, WINDOW, false), Some((0, 4)));
        assert_eq!(window_range(4, 5, WINDOW, false), Some((0, 4)));
        assert_eq!(window_range(2, 3000, WINDOW, false), Some((3000 - 2048, 2999)));
        // a position past the live keys attends nothing
        assert_eq!(window_range(5, 5, WINDOW, true), None);
        assert_eq!(window_range(0, 0, 10, true), None);
    }

    #[test]
    fn interleaved_rope_rotates_pairs_on_the_leading_64_channels() {
        let inv = rope_inv_freq(ROPE_THETA, RDIM);
        assert_eq!(inv.len(), FREQ);
        assert_eq!(inv[0], 1.0);
        let mut x = vec![0f32; QDIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32) * 0.01;
        }
        let before = x.clone();
        x[NO] = 3.0;
        x[NO + 1] = 4.0; // rope pair 0
        let (c, s) = rope_cos_sin(1, &inv);
        apply_rope_interleave(&mut x[NO..], &c, &s);
        // (3,4) rotated by angle 1: (3 cos 1 - 4 sin 1, 4 cos 1 + 3 sin 1)
        let (c0, s0) = (c[0], s[0]);
        assert!((x[NO] - (3.0 * c0 - 4.0 * s0)).abs() < 1e-6);
        assert!((x[NO + 1] - (4.0 * c0 + 3.0 * s0)).abs() < 1e-6);
        // the nope half is untouched
        assert_eq!(&x[..NO], &before[..NO]);
        // rope pair 32 does not exist: the last rope dims after 64 stay as given (here 63 -> dim 127 relative)
        let _ = before;
    }

    #[test]
    fn rmsnorm_matches_plain_gamma_form() {
        let x = vec![3f32, 4.0];
        let w = vec![2f32, 0.5];
        let y = rmsnorm_host(&x, &w, 0.0);
        // rms = sqrt((9+16)/2) = sqrt(12.5)
        let inv = 1.0 / 12.5f32.sqrt();
        assert!((y[0] - 2.0 * 3.0 * inv).abs() < 1e-6);
        assert!((y[1] - 0.5 * 4.0 * inv).abs() < 1e-6);
    }

    #[test]
    fn swa_attention_softmaxes_over_the_window_and_weights_v() {
        let mut q = [0f32; QDIM];
        q[0] = 1.0;
        let mut k = vec![[0f32; QDIM]; 4];
        let mut v = vec![[0f32; V]; 4];
        for t in 0..4 {
            k[t][0] = t as f32;
            v[t][0] = (t + 1) as f32;
        }
        // causal at pos 2 sees keys 0..2: scores 0, scale, 2*scale; v = 1,2,3
        let out = swa_head_host(&q, &k, &v, 2, WINDOW, true, SCALE);
        let s: Vec<f32> = (0..3).map(|t| t as f32 * SCALE).collect();
        let mx = s[2];
        let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
        let z = e.iter().sum::<f32>();
        let want: f32 = (0..3).map(|t| bf16_round(e[t] / z) * (t + 1) as f32).sum();
        assert!((out[0] - bf16_round(want)).abs() < 1e-2, "{} vs {want}", out[0]);
        assert!(out[0] > 2.0 && out[0] < 3.0);

        // non-causal at pos 0 with key_len 4 sees every key: v mean of 1..4 with peak at key 3
        let out_nc = swa_head_host(&q, &k, &v, 0, WINDOW, false, SCALE);
        assert!(out_nc[0] > out[0]);
    }

    #[test]
    fn swa_window_drops_old_keys_and_keeps_the_recent_2048() {
        let q = {
            let mut q = [0f32; QDIM];
            q[0] = 1.0;
            q
        };
        let n = 2049;
        // every key scores 0 (k is zero), so the weights are uniform over the window
        let k = vec![[0f32; QDIM]; n];
        let mut v = vec![[0f32; V]; n];
        for t in 0..n {
            v[t][0] = if t == 0 { 1000.0 } else { 1.0 }; // an old huge value outside the window must not leak
        }
        // pos 2048: window is keys 1..=2048; key 0 is outside -> every v is 1.0
        let out = swa_head_host(&q, &k, &v, 2048, WINDOW, true, SCALE);
        assert!((out[0] - 1.0).abs() < 0.05, "old key leaked into the window: {}", out[0]);
        // pos 2047: key 0 is still inside the window -> its 1000 raises the mean to ~1.49
        let out_in = swa_head_host(&q, &k, &v, 2047, WINDOW, true, SCALE);
        assert!((out_in[0] - (1000.0 + 2047.0) / 2048.0).abs() < 0.05, "old key missing: {}", out_in[0]);
    }

    #[test]
    fn head_gate_multiplies_by_bf16_sigmoid() {
        let mut out = vec![1f32; V];
        head_gate_host(&mut out, 0.0);
        assert!(out.iter().all(|&x| (x - 0.5).abs() < 1e-6));
        let mut out2 = vec![2f32; V];
        head_gate_host(&mut out2, 0.0);
        assert!(out2.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    }

    #[test]
    fn tap_concat_is_three_4096_rows_in_layer_order() {
        let t0: Vec<f32> = (0..HIDDEN).map(|i| i as f32).collect();
        let t1: Vec<f32> = (0..HIDDEN).map(|i| (HIDDEN + i) as f32).collect();
        let t2: Vec<f32> = (0..HIDDEN).map(|i| (2 * HIDDEN + i) as f32).collect();
        let out = concat_taps_3x4096(&t0, &t1, &t2);
        assert_eq!(out.len(), 3 * HIDDEN);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[HIDDEN], HIDDEN as f32);
        assert_eq!(out[2 * HIDDEN], 2.0 * HIDDEN as f32);
        assert_eq!(TARGET_LAYERS, [55, 63, 71]);
        assert_eq!(2 * HIDDEN, 8192);
        // the drafter's target_proj consumes 3 * 4096 = 12288 wide rows
        assert_eq!(3 * HIDDEN, 12288);
    }

    #[test]
    fn geometry_matches_the_dspark_config() {
        assert_eq!(HEADS, 64);
        assert_eq!(NO, 128);
        assert_eq!(RDIM, 64);
        assert_eq!(QDIM, 192);
        assert_eq!(V, 128);
        assert_eq!(WINDOW, 2048);
        assert_eq!(BLOCK, 5);
        assert_eq!(LATENT, 512);
        assert_eq!(ROPE_THETA, 20_000_000.0);
        assert!((SCALE - 192f32.sqrt().recip()).abs() < 1e-7);
        // 64 heads * (128 k_nope + 128 v) * 512 latent = kv_b_proj [16384, 512]
        assert_eq!(HEADS * 2 * NO, 16384);
        // g_proj is [64, 4096]
        assert_eq!(HEADS, 64);
    }
}
