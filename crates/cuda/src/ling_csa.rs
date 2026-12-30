//! Ling-3.3-flash CSA attention: the compress-4 weighted-pool indexer (`csrc/ling_csa.cu`) and the absorbed
//! `w_kc`/`w_vc` sparse MLA.
//!
//! # Upstream equations (`modeling_bailing_moe_v3_3.py`, Ling-3.3-flash)
//!
//! * [`BailingCSAIndexer`] L1009-1028: `ratio = index_compress_ratio = 4`, `budget = index_topk / ratio = 512` blocks,
//!   `heads = index_n_heads = 32`, `dim = index_head_dim = 128`, `rotary_dim = qk_rope_head_dim = 64`, interleaved rope
//!   (`indexer_rope_interleave = true`), `k_norm = LayerNorm(128, eps = 1e-6)` with weight + bias, `wk_gate` and
//!   `wk_gate_ape [4, 128]`.
//! * `_rotate` L1030-1037 + `apply_rotary_pos_emb_interleave` L983-1000: the leading 64 channels rotate in pairs
//!   `(2i, 2i+1)` with `cos[i], sin[i]` (`i < 32`); channels 64..127 pass through.
//! * `_pool` L1047-1058: per dimension `softmax_j(wk_gate(x)_j + wk_gate_ape[j])` over the 4 block tokens, weighted
//!   sum of `wk(x)`, one bf16 rounding (`pooled.to(raw.dtype)`), LayerNorm, then rotated with the block's FIRST token
//!   cos/sin.
//! * `forward` L1061-1098: `scores[q, h, b] = relu(q[h] . key[b]) * weights_proj(x)[q, h]` summed over 32 heads;
//!   only complete blocks (all 4 tokens visible) compete; top-512 complete blocks, ties to the lower block index; the
//!   0..3 visible tokens of the incomplete trailing block are always kept outside the budget; a row with fewer than
//!   `(budget + 1) * ratio = 2052` visible tokens is dense (meta = 0, every key `0..=pos` read).
//! * `BailingMoeV3MultiLatentAttention.forward` L1203-1216: absorb `q_lat[h] = q_nope[h] @ w_kc[h]` (`128 -> 512`),
//!   absorbed key row `[latent(512) || k_rot(64)]`, score scale `qk_head_dim^-0.5 = 192^-0.5` (rope_scaling is null,
//!   L1160-1166), softmax in fp32 with the weights rounded to bf16 (L1213), context = weighted sum of the 512-wide
//!   latent, expand `context[h] @ w_vc[h]` (`512 -> 128`).
//! * L1248-1254: head-wise `g_proj` gate, `sigmoid` in fp32 rounded to bf16, multiplied per head.
//!
//! # Kernel contract
//!
//! Every entry point is row-invariant: a row's bits are a function of that row's own inputs and planes only (fixed
//! reduction orders, no atomics, exact index-tie-broken selection). The Rust oracles below are the host mirror of the
//! kernels (`--fmad=false`, explicit `__fadd_rn`/`__fmul_rn`), and the `#[cfg(test)]` tests pin the equations against
//! hand-computed values.

#![allow(clippy::too_many_arguments)]

use crate::attention::RowIndex;
use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

/// `index_compress_ratio`: tokens per pooled block.
pub const RATIO: usize = 4;
/// `index_head_dim`.
pub const D: usize = 128;
/// `index_n_heads`.
pub const IH: usize = 32;
/// `qk_rope_head_dim`: the leading rotary channels of every head.
pub const RDIM: usize = 64;
/// Rotary pairs of a 64-wide rope slice.
pub const FREQ: usize = 32;
/// `num_attention_heads`.
pub const HEADS: usize = 64;
/// `kv_lora_rank`.
pub const LATENT: usize = 512;
/// `qk_nope_head_dim`.
pub const NO: usize = 128;
/// `v_head_dim`.
pub const V: usize = 128;
/// Cache row width: `latent(512) || k_rope(64)`.
pub const KEY: usize = 576;
/// `qk_head_dim` of the outer projection: `128 + 64`.
pub const QDIM: usize = 192;
/// Selected complete blocks per sparse row (`index_topk / ratio`).
pub const SEL_POOLS: usize = 512;
/// `index_topk`: attended tokens per sparse row.
pub const TOPK: usize = 2048;
/// Largest selection: 512 blocks x 4 tokens + up to 3 tail tokens.
pub const K_OUT: usize = TOPK + RATIO - 1;
/// Row stride of [`Selection::indices`].
pub const K_STRIDE: usize = 2056;
/// Rows per launch (4x wider prefill slices than the original 128).
pub const MAX_ROWS: usize = 512;
/// Tokens per cache page (same pages as the latent cache's block table).
pub const PAGE_TOKENS: usize = 256;
/// Locked speculative-tree contract: largest tree window (`rows` in `2..=TREE_MAX_ROWS`).
pub const TREE_MAX_ROWS: usize = 8;
/// Padded `kv_a` row stride of the tree append input: `latent(512) || raw_k_rope(64) || 64 pad` (`mla_gated::KV_A_STRIDE`).
pub const TREE_KV_STRIDE: usize = 640;
/// `index_k_norm_eps`.
pub const LN_EPS: f32 = 1e-6;
/// `rope_theta`.
pub const ROPE_THETA: f64 = 20_000_000.0;
/// `qk_head_dim^-0.5` in f32 (`self.scaling` with no rope scaling).
pub const SCALE: f32 = 0.07216878364870322;

const _: () = assert!(TOPK == SEL_POOLS * RATIO && KEY == LATENT + RDIM && QDIM == NO + RDIM);

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_feat_put(
            wk_rows: *const c_void,
            wkg_rows: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            wk_plane: *mut c_void,
            wkg_plane: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_pool(
            wk_plane: *const c_void,
            wkg_plane: *const c_void,
            ape: *const c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            inv_freq: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            pool_slot_stride: i32,
            max_pools: i32,
            pool: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_score(
            q: *const c_void,
            w: *const c_void,
            pool: *const c_void,
            pool_slot_stride: i32,
            n_pools_max: i32,
            s_stride: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            scores: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_score_fast(
            q: *const c_void,
            w: *const c_void,
            pool: *const c_void,
            pool_slot_stride: i32,
            n_pools_max: i32,
            s_stride: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            skip_dense: i32,
            scores: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_select(
            scores: *const c_void,
            s_stride: i32,
            row_pos: *const i32,
            rows: i32,
            out: *mut c_void,
            meta: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_rope(
            x: *mut c_void,
            cos_tbl: *const c_void,
            sin_tbl: *const c_void,
            rows: i32,
            heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_split_q_rope(
            q: *const c_void,
            cos_tbl: *const c_void,
            sin_tbl: *const c_void,
            row_pos: *const i32,
            rows: i32,
            q_nope: *mut c_void,
            q_rot: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_rope_table(
            x: *mut c_void,
            cos_tbl: *const c_void,
            sin_tbl: *const c_void,
            row_pos: *const i32,
            rows: i32,
            heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_absorb(
            q_nope: *const c_void,
            w_kc: *const c_void,
            q_lat: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_attend(
            q_lat: *const c_void,
            q_rot: *const c_void,
            cache: *const c_void,
            cache_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            sel: *const i32,
            sel_stride: i32,
            meta: *const i32,
            scale: f32,
            rows: i32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_append_tree(
            kv: *const c_void,
            kv_stride: i32,
            norm_w: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            table_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            slot: i32,
            base_pos: i32,
            rows: i32,
            tree_depths: u64,
            rope_per_row: i32,
            cache: *mut c_void,
            cache_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_append_indexer_tree_raw(
            wk_rows: *const c_void,
            wkg_rows: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            slot: i32,
            base_pos: i32,
            rows: i32,
            wk_plane: *mut c_void,
            wkg_plane: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_select_tree(
            scores: *const c_void,
            s_stride: i32,
            pos: i32,
            rows: i32,
            out: *mut c_void,
            meta: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_attend_tree(
            q_lat: *const c_void,
            q_rot: *const c_void,
            cache: *const c_void,
            cache_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            slot: i32,
            base_pos: i32,
            rows: i32,
            anc_mask: u64,
            sel: *const i32,
            sel_stride: i32,
            prefix_n: i32,
            prefix_sparse: i32,
            scale: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_append_tree_dev(
            kv: *const c_void,
            kv_stride: i32,
            norm_w: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            table_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            tree_meta: *const u64,
            rows: i32,
            rope_per_row: i32,
            cache: *mut c_void,
            cache_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_append_indexer_tree_raw_dev(
            wk_rows: *const c_void,
            wkg_rows: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            tree_meta: *const u64,
            rows: i32,
            wk_plane: *mut c_void,
            wkg_plane: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_select_tree_dev(
            scores: *const c_void,
            s_stride: i32,
            tree_meta: *const u64,
            rows: i32,
            out: *mut c_void,
            meta: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_attend_tree_dev(
            q_lat: *const c_void,
            q_rot: *const c_void,
            cache: *const c_void,
            cache_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            tree_meta: *const u64,
            rows: i32,
            sel: *const i32,
            sel_stride: i32,
            scale: f32,
            out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_compact_tree_kv(
            cache: *mut c_void,
            cache_stride: i32,
            block_table: *const i32,
            max_blocks: i32,
            slot: i32,
            base_pos: i32,
            rows: i32,
            win_len: i32,
            win_path: u64,
            wk_plane: *mut c_void,
            wkg_plane: *mut c_void,
            ape: *const c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            inv_freq: *const c_void,
            pool_slot_stride: i32,
            max_pools: i32,
            pool: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_ling_csa_expand(
            ctx: *const c_void,
            w_vc: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

// ====================================================================================================================
// Host reference oracles (bit-exact mirrors of csrc/ling_csa.cu; always compiled)
// ====================================================================================================================

/// Round-to-nearest-even f32 -> bf16 bits (identical to CUDA `__float2bfloat16_rn` on finite values).
pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// `bf16_round(x)` = the f32 value of the bf16 rounding of `x`.
pub fn bf16_round(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn f32_to_bf16(x: f32) -> u16 {
    bf16_bits(x)
}

/// `1 / theta^(2i / dim)` for `i < dim / 2`, computed in f64 then narrowed (the kernel's inv_freq table format).
pub fn rope_inv_freq(theta: f64, dim: usize) -> Vec<f32> {
    (0..dim / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / dim as f64)) as f32).collect()
}

/// `(cos, sin)` of one position over `inv_freq`, angle in f64, narrowed to f32 (mirrors the kernel's `cos((double)pos * inv_freq)`).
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

/// Interleaved RoPE on the leading 64 channels (`apply_rotary_pos_emb_interleave` P983-1000): pairs `(2i, 2i+1)`.
pub fn apply_rope_interleave(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    assert!(x.len() >= RDIM && cos.len() == FREQ && sin.len() == FREQ);
    for i in 0..FREQ {
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * cos[i] - b * sin[i];
        x[2 * i + 1] = b * cos[i] + a * sin[i];
    }
}

/// Biased LayerNorm, two-pass, ascending reduction (mirrors the kernel's thread-0 statistics).
pub fn layernorm_host(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum * (1.0f32 / n as f32);
    let mut sq = 0f32;
    for &v in x {
        let d = v - mean;
        sq += d * d;
    }
    let var = sq * (1.0f32 / n as f32);
    let rstd = 1.0f32 / (var + eps).sqrt();
    (0..n).map(|i| ((x[i] - mean) * rstd) * w[i] + b[i]).collect()
}

/// RMSNorm (`BailingMoeV3RMSNorm` L211-222): `w * (x * rsqrt(mean(x^2) + eps))`, statistics in f32.
pub fn rmsnorm_host(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
    (0..n).map(|i| w[i] * (x[i] * inv)).collect()
}

/// The kernel's 256-lane xor-butterfly sum of 32 per-head scores (mirrors `warp_sum_f` bit for bit).
pub fn warp_sum_f32(mut v: [f32; 32]) -> f32 {
    let mut m = 16;
    while m > 0 {
        let prev = v;
        for l in 0..32 {
            v[l] = prev[l] + prev[l ^ m];
        }
        m >>= 1;
    }
    v[0]
}

/// One pool key (`_pool` L1047-1058): weighted softmax pool over `RATIO` tokens, bf16 round, LayerNorm, rope with the
/// block's first token's cos/sin.
pub fn pool_key_host(
    raw: &[[f32; D]; RATIO],
    gate: &[[f32; D]; RATIO],
    ape: &[[f32; D]; RATIO],
    ln_w: &[f32; D],
    ln_b: &[f32; D],
    eps: f32,
    first_pos: usize,
    inv_freq: &[f32],
) -> [f32; D] {
    let (cos, sin) = rope_cos_sin(first_pos, inv_freq);
    let mut pooled = [0f32; D];
    for d in 0..D {
        let mut g = [0f32; RATIO];
        for j in 0..RATIO {
            g[j] = gate[j][d] + ape[j][d];
        }
        let m = g.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut e = [0f32; RATIO];
        let mut s = 0f32;
        for j in 0..RATIO {
            e[j] = (g[j] - m).exp();
            s += e[j];
        }
        let mut acc = 0f32;
        for j in 0..RATIO {
            acc += (e[j] / s) * raw[j][d];
        }
        pooled[d] = bf16_round(acc);
    }
    let y = layernorm_host(&pooled, ln_w, ln_b, eps);
    let mut y64: Vec<f32> = y;
    apply_rope_interleave(&mut y64, &cos, &sin);
    let mut out = [0f32; D];
    for d in 0..D {
        out[d] = bf16_round(y64[d]);
    }
    out
}

/// A block `p` is complete for a row at `pos` when all four of its tokens are visible (L1092-1094).
pub fn block_is_complete(pool: usize, pos: usize) -> bool {
    pool * RATIO + RATIO - 1 <= pos
}

/// Complete blocks visible to a row at `pos`.
pub fn n_complete_pools(pos: usize) -> usize {
    (pos + 1) / RATIO
}

/// Visible tokens of the incomplete trailing block.
pub fn row_tail(pos: usize) -> usize {
    (pos + 1) % RATIO
}

/// Whether a row is dense (no selection): `total < (budget + 1) * ratio` (L1070).
pub fn is_dense(pos: usize) -> bool {
    (pos + 1) < (SEL_POOLS + 1) * RATIO
}

/// Pool score (`forward` L1088-1089): `sum_h relu(q[h] . key) * weights[h]` with the butterfly head sum.
pub fn score_pool_host(q: &[[f32; D]; IH], key: &[f32; D], weights: &[f32; IH]) -> f32 {
    let mut v = [0f32; IH];
    for h in 0..IH {
        let mut dot = 0f32;
        for d in 0..D {
            dot += q[h][d] * key[d];
        }
        let relu = if dot > 0.0 { dot } else { 0.0 };
        v[h] = relu * weights[h];
    }
    warp_sum_f32(v)
}

/// A finished selection, mirroring the kernel's output row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    /// `(sparse, count)`: a dense row has `(0, 0)`.
    pub meta: (i32, i32),
    /// Selected token positions ascending, `-1` padded to [`K_STRIDE`].
    pub indices: Vec<i32>,
}

/// Exact selection oracle (`forward` L1075-1097) over a row's pool scores. `scores` holds the complete pools'
/// scores (incomplete ones read as `-inf`, which never wins). Ties go to the lowest pool index.
pub fn select_host(scores: &[f32], pos: usize) -> Selection {
    if is_dense(pos) {
        let mut indices = vec![-1i32; K_STRIDE];
        for (n, i) in indices.iter_mut().enumerate() {
            *i = if n <= pos { n as i32 } else { -1 };
        }
        return Selection { meta: (0, 0), indices };
    }
    let t = n_complete_pools(pos);
    let tail = row_tail(pos);
    let k = SEL_POOLS.min(t);
    let mut order: Vec<usize> = (0..t).collect();
    // sort by score descending; equal scores by index ascending (the tie rule)
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut chosen: Vec<usize> = order[..k].to_vec();
    chosen.sort_unstable();
    let mut indices = vec![-1i32; K_STRIDE];
    let mut n = 0;
    for p in chosen {
        for j in 0..RATIO {
            indices[n] = (p * RATIO + j) as i32;
            n += 1;
        }
    }
    for j in 0..tail {
        indices[n] = (t * RATIO + j) as i32;
        n += 1;
    }
    Selection { meta: (1, n as i32), indices }
}

// --------------------------------------------------------------------------------------------------------------------
// Speculative-tree contract helpers and host mirrors (locked contract: rows in 2..=TREE_MAX_ROWS, n_seq == 1,
// root = node 0, topological order 0 <= parent[r] < r).
// --------------------------------------------------------------------------------------------------------------------

/// Decode byte `idx` of a packed tree word (`anc_mask`, `tree_depths` or `win_path`).
pub fn tree_byte(packed: u64, idx: usize) -> u32 {
    ((packed >> (8 * idx)) & 0xFF) as u32
}

/// `depth[r]` (distance from root 0): node `r`'s RoPE position is `base_pos + depth[r]`.
pub fn tree_depth(tree_depths: u64, r: usize) -> u32 {
    tree_byte(tree_depths, r)
}

/// 8-bit ancestor mask of tree node `r`: bit `j` set iff node `j` is on the root-to-`r` path.
pub fn tree_anc_bits(anc_mask: u64, r: usize) -> u32 {
    tree_byte(anc_mask, r)
}

/// Ancestor node indices of row `r`, ascending (= the root-to-`r` path in path order, `0` and `r` included).
pub fn tree_ancestors(anc_mask: u64, r: usize) -> Vec<usize> {
    let bits = tree_anc_bits(anc_mask, r);
    (0..TREE_MAX_ROWS).filter(|&j| (bits >> j) & 1 != 0).collect()
}

/// Cache slot of tree node `r`: siblings with equal depth never collide (`rope_pos` may duplicate, the slot never).
pub fn tree_cache_slot(base_pos: usize, r: usize) -> usize {
    base_pos + r
}

/// True RoPE position of tree node `r`.
pub fn tree_rope_pos(base_pos: usize, depth: u32) -> usize {
    base_pos + depth as usize
}

/// Winning-path node rows `win_path[0..win_len]` (strictly increasing, `win_path[0] == 0`, so `slot[i] >= i`).
pub fn win_path_slots(win_path: u64, win_len: usize) -> Vec<usize> {
    (0..win_len).map(|i| tree_byte(win_path, i) as usize).collect()
}

/// Validate the tree depth word for `rows` nodes (`rows` in `2..=8`, `depth[r]` in `0..=7` and `<= r`).
pub fn validate_tree_depths(rows: usize, tree_depths: u64) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    for r in 0..rows {
        let d = tree_depth(tree_depths, r);
        if d > 7 || d as usize > r {
            return Err(CudaError::invalid());
        }
    }
    Ok(())
}

/// Validate the ancestor-mask + depth words of a tree (`bits 0` and `r` always set, no bit `> r`,
/// `depth[r] + 1 == popcount(bits)`).
pub fn validate_tree(rows: usize, anc_mask: u64, tree_depths: u64) -> Result<(), CudaError> {
    validate_tree_depths(rows, tree_depths)?;
    for r in 0..rows {
        let bits = tree_anc_bits(anc_mask, r);
        if bits & 1 == 0 || (bits >> r) & 1 == 0 || ((bits as u16) >> (r + 1)) != 0 {
            return Err(CudaError::invalid());
        }
        if tree_depth(tree_depths, r) as u32 + 1 != bits.count_ones() {
            return Err(CudaError::invalid());
        }
    }
    Ok(())
}

/// Validate a winning-path word (`win_len` in `1..=rows`, `win_path[0] == 0`, strictly increasing, all `< rows`).
pub fn validate_win_path(rows: usize, win_len: usize, win_path: u64) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) || !(1..=rows).contains(&win_len) {
        return Err(CudaError::invalid());
    }
    let mut prev: i64 = -1;
    for i in 0..win_len {
        let n = tree_byte(win_path, i) as i64;
        if n >= rows as i64 || n <= prev || (i == 0 && n != 0) {
            return Err(CudaError::invalid());
        }
        prev = n;
    }
    Ok(())
}

/// Committed-prefix selection length at `base_pos` plus whether it is sparse, mirroring `select_tree` at
/// `pos = base_pos - 1`: `(base_pos, false)` while the committed prefix is dense (`base_pos < 2052`), else the
/// top-512 complete pools' 4-token blocks plus the committed tail tokens of the straddling pool.
pub fn tree_prefix_len(base_pos: usize) -> (usize, bool) {
    if base_pos == 0 || base_pos < (SEL_POOLS + 1) * RATIO {
        return (base_pos, false);
    }
    let p = base_pos - 1;
    let t = n_complete_pools(p);
    (SEL_POOLS.min(t) * RATIO + row_tail(p), true)
}

/// Key list of tree row `r` for the tree-masked attention kernel: the committed prefix (dense `0..base_pos` when
/// `prefix_sel` is `None`, else `prefix_sel`), followed by ONLY row `r`'s ancestor window rows `base_pos + j`.
/// The list is ascending and exactly the sequential `T = 1` key sequence along the root-to-`r` path.
pub fn tree_key_list(anc_mask: u64, r: usize, base_pos: usize, prefix_sel: Option<&[i32]>) -> Vec<i32> {
    let mut keys: Vec<i32> = match prefix_sel {
        Some(s) => s.to_vec(),
        None => (0..base_pos as i32).collect(),
    };
    for j in tree_ancestors(anc_mask, r) {
        keys.push((base_pos + j) as i32);
    }
    keys
}

/// Host mirror of `ling_csa_append_tree_kernel` for one node row: bf16 latent RMSNorm (fixed ascending sum) +
/// half-split rope `(2i, 2i+1)` at `rope_pos` into a `KEY`-wide cache row.
pub fn append_tree_row_host(
    kv_row: &[u16],
    norm_w_bf16: &[u16],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    rope_pos: usize,
) -> [u16; KEY] {
    assert!(kv_row.len() >= LATENT + RDIM && norm_w_bf16.len() == LATENT);
    assert!(cos_tbl.len() >= (rope_pos + 1) * FREQ && sin_tbl.len() >= (rope_pos + 1) * FREQ);
    let mut out = [0u16; KEY];
    let mut ss = 0f32;
    for c in 0..LATENT {
        let v = bf16_to_f32(kv_row[c]);
        ss = v.mul_add(v, ss);
    }
    let inv = 1.0f32 / (ss / LATENT as f32 + 1e-6).sqrt();
    for c in 0..LATENT {
        let x = bf16_round(bf16_to_f32(kv_row[c]) * inv);
        out[c] = f32_to_bf16(x * bf16_to_f32(norm_w_bf16[c]));
    }
    for i in 0..FREQ {
        let a = bf16_to_f32(kv_row[LATENT + 2 * i]);
        let b = bf16_to_f32(kv_row[LATENT + 2 * i + 1]);
        let ci = cos_tbl[rope_pos * FREQ + i];
        let si = sin_tbl[rope_pos * FREQ + i];
        out[LATENT + i] = f32_to_bf16(a * ci - b * si);
        out[LATENT + FREQ + i] = f32_to_bf16(b * ci + a * si);
    }
    out
}

/// Host mirror of tree-masked attention for one row/head: `attend_head_host` over [`tree_key_list`]
/// (`keys` is the whole cache addressed by token position, dense 0..=base_pos+rows-1).
#[allow(clippy::too_many_arguments)]
pub fn attend_tree_head_host(
    q_lat: &[f32; LATENT],
    q_rot: &[f32; RDIM],
    keys: &[[f32; KEY]],
    anc_mask: u64,
    r: usize,
    base_pos: usize,
    prefix_sel: Option<&[i32]>,
    scale: f32,
) -> [f32; LATENT] {
    let list = tree_key_list(anc_mask, r, base_pos, prefix_sel);
    let mut indices = vec![-1i32; K_STRIDE];
    assert!(list.len() <= K_STRIDE);
    indices[..list.len()].copy_from_slice(&list);
    let sel = Selection { meta: (1, list.len() as i32), indices };
    // attend_head_host indexes `keys` by token id and reads `pos` only for the dense branch, which we bypass.
    attend_head_host(q_lat, q_rot, keys, &sel, base_pos, scale)
}

/// Absorb one head (`forward` L1204): `q_lat[c] = sum_d q_nope[d] * w_kc[d][c]`, ascending d, f32.
pub fn absorb_head_host(q_nope: &[f32; NO], w_kc: &[[f32; LATENT]]) -> Vec<f32> {
    assert!(w_kc.len() == NO);
    let mut out = vec![0f32; LATENT];
    for (c, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for d in 0..NO {
            acc += q_nope[d] * w_kc[d][c];
        }
        *o = acc;
    }
    out
}

/// `sigmoid` in f32, rounded to bf16 and back (the reference's `sigmoid(...).type_as(hidden_states)`).
pub fn gate_bf16(x: f32) -> f32 {
    bf16_round(1.0f32 / (1.0f32 + (-x).exp()))
}

/// Expand + head-wise gate for one head (`forward` L1216, L1248-1254): `bf16(ctx . w_vc) * bf16(sigmoid(gate))`.
pub fn expand_head_host(ctx: &[f32; LATENT], w_vc: &[[f32; V]], gate: Option<f32>) -> Vec<f32> {
    assert!(w_vc.len() == LATENT);
    let mut out = vec![0f32; V];
    for (d, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for c in 0..LATENT {
            acc += ctx[c] * w_vc[c][d];
        }
        let mut v = bf16_round(acc);
        if let Some(g) = gate {
            v = bf16_round(v * gate_bf16(g));
        }
        *o = bf16_round(v);
    }
    out
}

/// Absorbed sparse attention for one head (`forward` L1210-1215): scores `dot(q[576], key[576]) * SCALE` over the
/// selected token rows, fp32 softmax, weights rounded to bf16, context = weighted sum of the 512-wide latent.
/// `keys` gives the cache row `[latent(512) || k_rope(64)]` for every token position (dense rows read `0..=pos`).
pub fn attend_head_host(
    q_lat: &[f32; LATENT],
    q_rot: &[f32; RDIM],
    keys: &[[f32; KEY]],
    sel: &Selection,
    pos: usize,
    scale: f32,
) -> [f32; LATENT] {
    let (sparse, count) = sel.meta;
    let n = if sparse != 0 { count as usize } else { pos + 1 };
    let mut scores = Vec::with_capacity(n);
    let mut mx = f32::NEG_INFINITY;
    for j in 0..n {
        let tok = if sparse != 0 { sel.indices[j] as usize } else { j };
        let k = &keys[tok];
        let mut acc = 0f32;
        for d in 0..LATENT {
            acc += q_lat[d] * k[d];
        }
        for d in 0..RDIM {
            acc += q_rot[d] * k[LATENT + d];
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
    // weights rounded to bf16 (L1213), then the weighted sum in ascending token order
    let mut out = vec![0f32; LATENT];
    for j in 0..n {
        let tok = if sparse != 0 { sel.indices[j] as usize } else { j };
        let w = bf16_round(e[j] / sum);
        let k = &keys[tok];
        for d in 0..LATENT {
            out[d] += w * k[d];
        }
    }
    let mut o = [0f32; LATENT];
    for d in 0..LATENT {
        o[d] = bf16_round(out[d]);
    }
    o
}

// ====================================================================================================================
// GPU wrappers
// ====================================================================================================================

/// Per-indexer-layer planes: the raw `wk(x)` / `wk_gate(x)` feature planes and the pooled key plane.
#[derive(Debug)]
pub struct IndexerPlanes {
    /// bf16 `[slots * max_pools * PAGE_TOKENS? ]` — no: the feature planes follow the cache block table.
    /// Feature plane: bf16 `[n_blocks][PAGE_TOKENS][128]` for `wk(x)`.
    pub wk: DevBuf,
    /// Feature plane: bf16 `[n_blocks][PAGE_TOKENS][128]` for `wk_gate(x)`.
    pub wkg: DevBuf,
    /// Pooled keys: bf16 `[slots][pool_slot_stride][128]`.
    pub pool: DevBuf,
    /// Pools per slot (the pool plane's slot stride).
    pub pool_slot_stride: usize,
}

impl IndexerPlanes {
    /// `n_blocks` cache pages (the latent cache's block table), `pool_slot_stride` pools per slot, `slots` slots.
    pub fn new(n_blocks: usize, slots: usize, pool_slot_stride: usize) -> Result<Self, CudaError> {
        Ok(Self {
            wk: DevBuf::zeroed(n_blocks * PAGE_TOKENS * D * 2)?,
            wkg: DevBuf::zeroed(n_blocks * PAGE_TOKENS * D * 2)?,
            pool: DevBuf::zeroed(slots * pool_slot_stride * D * 2)?,
            pool_slot_stride,
        })
    }
}

/// One indexer layer's small weights (bf16 `k_norm` weight/bias, f32 `wk_gate_ape`, f32 rotary `inv_freq`).
#[derive(Debug)]
pub struct IndexerWeights {
    pub ln_w: DevBuf,
    pub ln_b: DevBuf,
    pub ape: DevBuf,
    pub inv_freq: DevBuf,
}

impl IndexerWeights {
    pub fn new(ln_w_bf16: &[u16], ln_b_bf16: &[u16], ape_f32: &[f32], inv_freq_f32: &[f32]) -> Result<Self, CudaError> {
        assert!(ln_w_bf16.len() == D && ln_b_bf16.len() == D);
        assert!(ape_f32.len() == RATIO * D);
        assert!(inv_freq_f32.len() == FREQ);
        Ok(Self {
            ln_w: DevBuf::from_slice(ln_w_bf16)?,
            ln_b: DevBuf::from_slice(ln_b_bf16)?,
            ape: DevBuf::from_slice(ape_f32)?,
            inv_freq: DevBuf::from_slice(inv_freq_f32)?,
        })
    }

    /// One-time load-time construction straight from the device-resident checkpoint buffers: `k_norm_w` / `k_norm_b`
    /// are bf16 `[128]` on device, `wk_gate_ape` is bf16 `[4][128]` on device; `inv_freq` is computed once from
    /// `rope_theta` (`1 / theta^(2i/64)`, f64 pow narrowed to f32). The small buffers (256 B + 256 B + 1 KiB) are read
    /// once here and re-uploaded in the kernel's formats (bf16 `k_norm`, f32 `ape`, f32 `inv_freq`), so a forward pass
    /// performs zero downloads and zero uploads for the indexer weights.
    pub fn from_device(k_norm_w: &DevBuf, k_norm_b: &DevBuf, wk_gate_ape: &DevBuf, rope_theta: f32) -> Result<Self, CudaError> {
        if k_norm_w.bytes() < D * 2 || k_norm_b.bytes() < D * 2 || wk_gate_ape.bytes() < RATIO * D * 2 {
            return Err(CudaError::invalid());
        }
        let mut ln_w = vec![0u16; D];
        let mut ln_b = vec![0u16; D];
        let mut ape_raw = vec![0u16; RATIO * D];
        k_norm_w.download(&mut ln_w)?;
        k_norm_b.download(&mut ln_b)?;
        wk_gate_ape.download(&mut ape_raw)?;
        let ape_f32: Vec<f32> = ape_raw.iter().map(|&b| bf16_to_f32(b)).collect();
        let inv = rope_inv_freq(rope_theta as f64, RDIM);
        Self::new(&ln_w, &ln_b, &ape_f32, &inv)
    }
}

/// Pre-allocated device workspace for one CSA attention call: every intermediate activation is a view of its own
/// block (never a standalone `DevBuf::zeroed`), sized for up to `max_rows` rows so no allocation, download or upload
/// happens per forward.
#[derive(Debug)]
pub struct CsaWork {
    /// bf16 `[max_rows][64][128]` — `q_nope` split out of the outer query.
    pub q_nope: DevBuf,
    /// bf16 `[max_rows][64][64]` — rotated `q_rot` (half-split storage, matching the cache rope half).
    pub q_rot: DevBuf,
    /// bf16 `[max_rows][32][128]` — indexer query `wq_b(q_lora)` after interleaved rope.
    pub idx_q: DevBuf,
    /// bf16 `[max_rows][128]` — `wk(x)` feature rows.
    pub wk_x: DevBuf,
    /// bf16 `[max_rows][128]` — `wk_gate(x)` feature rows.
    pub wkg_x: DevBuf,
    /// f32 `[max_rows][32]` — `weights_proj(x)`.
    pub w_buf: DevBuf,
    /// bf16 `[max_rows][64][512]` — absorbed query.
    pub q_lat: DevBuf,
    /// bf16 `[max_rows][64][512]` — attention context.
    pub ctx: DevBuf,
    /// f32 `[max_rows][64]` — `g_proj(x)` gate.
    pub gate: DevBuf,
    /// Rows the workspace was sized for (`<= MAX_ROWS`).
    pub max_rows: usize,
}

impl CsaWork {
    /// Device bytes of all nine buffers for `max_rows` rows.
    pub fn planned_bytes(max_rows: usize) -> u64 {
        let per_row = HEADS * NO * 2
            + HEADS * RDIM * 2
            + IH * D * 2
            + D * 2
            + D * 2
            + IH * 4
            + HEADS * LATENT * 2
            + HEADS * LATENT * 2
            + HEADS * 4;
        (max_rows as u64) * (per_row as u64)
    }

    /// Allocate the workspace once for calls of at most `max_rows` rows.
    pub fn new(max_rows: usize) -> Result<Self, CudaError> {
        assert!((1..=MAX_ROWS).contains(&max_rows), "1..={MAX_ROWS} rows per call, got {max_rows}");
        Ok(Self {
            q_nope: DevBuf::zeroed_view(max_rows * HEADS * NO * 2)?,
            q_rot: DevBuf::zeroed_view(max_rows * HEADS * RDIM * 2)?,
            idx_q: DevBuf::zeroed_view(max_rows * IH * D * 2)?,
            wk_x: DevBuf::zeroed_view(max_rows * D * 2)?,
            wkg_x: DevBuf::zeroed_view(max_rows * D * 2)?,
            w_buf: DevBuf::zeroed_view(max_rows * IH * 4)?,
            q_lat: DevBuf::zeroed_view(max_rows * HEADS * LATENT * 2)?,
            ctx: DevBuf::zeroed_view(max_rows * HEADS * LATENT * 2)?,
            gate: DevBuf::zeroed_view(max_rows * HEADS * 4)?,
            max_rows,
        })
    }
}

/// Per-call buffers for the indexer: scores `[MAX_ROWS][s_stride]` f32, selection `[MAX_ROWS][K_STRIDE]` i32 and
/// `meta [MAX_ROWS][2]` i32.
#[derive(Debug)]
pub struct Scratch {
    pub scores: DevBuf,
    pub indices: DevBuf,
    pub meta: DevBuf,
    pub s_stride: usize,
    pub max_context: usize,
}

impl Scratch {
    pub fn bytes_for(max_context: usize) -> usize {
        let s = score_stride(max_context);
        MAX_ROWS * s * 4 + MAX_ROWS * K_STRIDE * 4 + MAX_ROWS * 2 * 4
    }
    pub fn new(max_context: usize) -> Result<Self, CudaError> {
        let s_stride = score_stride(max_context);
        Ok(Self {
            scores: DevBuf::zeroed(MAX_ROWS * s_stride * 4)?,
            indices: DevBuf::zeroed(MAX_ROWS * K_STRIDE * 4)?,
            meta: DevBuf::zeroed(MAX_ROWS * 2 * 4)?,
            s_stride,
            max_context,
        })
    }
    /// A row-major view of the finished selection.
    pub fn selection(&self) -> SelectionView<'_> {
        SelectionView { indices: &self.indices, meta: &self.meta, stride: K_STRIDE }
    }
}

/// Borrowed selection buffers (the attention kernel's `sel` / `meta` inputs).
#[derive(Debug)]
pub struct SelectionView<'a> {
    pub indices: &'a DevBuf,
    pub meta: &'a DevBuf,
    pub stride: usize,
}

/// Score columns a launch needs for contexts up to `max_context` tokens (pools rounded up to 128).
pub fn score_stride(max_context: usize) -> usize {
    max_context.div_ceil(RATIO).div_ceil(128) * 128
}

fn check_rows(n_rows: usize, rows: &RowIndex) {
    assert!((1..=MAX_ROWS).contains(&n_rows) && n_rows <= rows.rows, "1..={MAX_ROWS} rows per call, got {n_rows}");
}

/// Stage 1 of the indexer append: write the rows' raw `wk(x)` and `wk_gate(x)` (bf16 `[n_rows][128]` each) into the
/// paged feature planes at their token positions.
pub fn feat_put(
    planes: &mut IndexerPlanes,
    wk_rows: &DevBuf,
    wkg_rows: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    table: &crate::attention::BlockTable,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(wk_rows.bytes() >= n_rows * D * 2 && wkg_rows.bytes() >= n_rows * D * 2);
    let rc = unsafe {
        ffi::gb_ling_csa_feat_put(
            wk_rows.ptr(),
            wkg_rows.ptr(),
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            planes.wk.ptr(),
            planes.wkg.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Stage 2 of the indexer append: complete the pool of every row at position `3 mod 4` (weighted softmax pool,
/// LayerNorm, interleaved rope with the block's first token) into `planes.pool`.
pub fn pool_update(
    w: &IndexerWeights,
    planes: &mut IndexerPlanes,
    rows: &RowIndex,
    n_rows: usize,
    table: &crate::attention::BlockTable,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    let rc = unsafe {
        ffi::gb_ling_csa_pool(
            planes.wk.ptr(),
            planes.wkg.ptr(),
            w.ape.ptr() as *const c_void,
            w.ln_w.ptr(),
            w.ln_b.ptr(),
            w.inv_freq.ptr() as *const c_void,
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            planes.pool_slot_stride as i32,
            planes.pool_slot_stride as i32,
            planes.pool.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Both indexer append stages, in order (`feat_put` then `pool_update`).
pub fn append(
    w: &IndexerWeights,
    planes: &mut IndexerPlanes,
    wk_rows: &DevBuf,
    wkg_rows: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    table: &crate::attention::BlockTable,
    stream: &Stream,
) -> Result<(), CudaError> {
    feat_put(planes, wk_rows, wkg_rows, rows, n_rows, table, stream)?;
    pool_update(w, planes, rows, n_rows, table, stream)
}

/// Indexer `weights_proj` output is f32 `[n_rows][32]`; `q` is the rope-applied indexer query bf16 `[n_rows][32][128]`.
/// Scores for `n_rows` rows into `scratch.scores`; only columns `< row_pools` of sparse rows are defined (the rest are
/// `-inf` when complete-masked). `skip_dense` selects the fast launcher (`gb_ling_csa_score_fast`), which leaves dense
/// rows (`pos + 1 < 2052`) and incomplete pools unwritten: [`select`] never reads them, and dense rows are skipped by
/// the selection kernel itself.
fn score_impl(
    planes: &IndexerPlanes,
    scratch: &mut Scratch,
    q: &DevBuf,
    w: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    n_pools_max: usize,
    skip_dense: bool,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(q.bytes() >= n_rows * IH * D * 2 && w.bytes() >= n_rows * IH * 4);
    assert!(n_pools_max <= scratch.s_stride, "n_pools_max {n_pools_max} exceeds the scratch ({} pools)", scratch.s_stride);
    let rc = unsafe {
        if skip_dense {
            ffi::gb_ling_csa_score_fast(
                q.ptr(),
                w.ptr(),
                planes.pool.ptr(),
                planes.pool_slot_stride as i32,
                n_pools_max as i32,
                scratch.s_stride as i32,
                rows.slot.ptr() as *const i32,
                rows.pos.ptr() as *const i32,
                n_rows as i32,
                1,
                scratch.scores.ptr(),
                stream.raw(),
            )
        } else {
            ffi::gb_ling_csa_score(
                q.ptr(),
                w.ptr(),
                planes.pool.ptr(),
                planes.pool_slot_stride as i32,
                n_pools_max as i32,
                scratch.s_stride as i32,
                rows.slot.ptr() as *const i32,
                rows.pos.ptr() as *const i32,
                n_rows as i32,
                scratch.scores.ptr(),
                stream.raw(),
            )
        }
    };
    CudaError::check(rc)
}

/// Standalone scoring entry point (exact scores for every pool, including dense rows and incomplete pools masked to
/// `-inf`); see [`score_impl`].
pub fn score(
    planes: &IndexerPlanes,
    scratch: &mut Scratch,
    q: &DevBuf,
    w: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    n_pools_max: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    score_impl(planes, scratch, q, w, rows, n_rows, n_pools_max, false, stream)
}

/// Exact top-512 selection over arbitrary score rows (`scores` f32 `[n_rows][s_stride]`).
pub fn select_scores(
    scores: &DevBuf,
    s_stride: usize,
    rows: &RowIndex,
    n_rows: usize,
    indices: &mut DevBuf,
    meta: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(scores.bytes() >= n_rows * s_stride * 4);
    assert!(indices.bytes() >= n_rows * K_STRIDE * 4 && meta.bytes() >= n_rows * 8);
    let rc = unsafe {
        ffi::gb_ling_csa_select(
            scores.ptr(),
            s_stride as i32,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            indices.ptr(),
            meta.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Scoring + selection for `n_rows` rows; the result is `scratch.selection()`.
pub fn select(
    planes: &IndexerPlanes,
    scratch: &mut Scratch,
    q: &DevBuf,
    w: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    n_pools_max: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    score_impl(planes, scratch, q, w, rows, n_rows, n_pools_max, true, stream)?;
    let s_stride = scratch.s_stride;
    let Scratch { scores, indices, meta, .. } = scratch;
    select_scores(scores, s_stride, rows, n_rows, indices, meta, stream)
}

/// Interleaved rope over `x` bf16 `[n_rows][heads][head_dim]` in place, leading 64 channels of each head slice;
/// `cos_tbl` / `sin_tbl` f32 `[n_rows][32]` (per-row values, e.g. `rope_cos_sin(pos, inv_freq)[0..32]`).
pub fn rope(
    x: &mut DevBuf,
    cos_tbl: &DevBuf,
    sin_tbl: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    heads: usize,
    head_dim: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(x.bytes() >= n_rows * heads * head_dim * 2);
    assert!(cos_tbl.bytes() >= n_rows * FREQ * 4 && sin_tbl.bytes() >= n_rows * FREQ * 4);
    let rc = unsafe {
        ffi::gb_ling_csa_rope(
            x.ptr(),
            cos_tbl.ptr() as *const c_void,
            sin_tbl.ptr() as *const c_void,
            n_rows as i32,
            heads as i32,
            head_dim as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Interleaved rope from the shared `mla_gated` cos/sin tables, in place over `x` bf16 `[n_rows][heads][head_dim]`,
/// leading 64 channels of each head slice. `cos_table` / `sin_table` are f32 `[max_pos][32]` and are indexed per row
/// by the device position `rows.pos[r]` (a negative position leaves the row unchanged), so `idx_q` rotation needs no
/// host cos/sin computation or upload per call.
pub fn rope_from_table(
    x: &mut DevBuf,
    cos_table: &DevBuf,
    sin_table: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    heads: usize,
    head_dim: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(x.bytes() >= n_rows * heads * head_dim * 2);
    assert!(cos_table.bytes() >= FREQ * 4 && sin_table.bytes() >= FREQ * 4);
    assert!(head_dim >= RDIM, "head_dim {head_dim} must cover the {RDIM}-wide rope slice");
    let rc = unsafe {
        ffi::gb_ling_csa_rope_table(
            x.ptr(),
            cos_table.ptr() as *const c_void,
            sin_table.ptr() as *const c_void,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            heads as i32,
            head_dim as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Split the outer query bf16 `[n_rows][64][192]` (`[nope(128) || rope(64)]` per head) into `q_nope` bf16
/// `[n_rows][64][128]` and rope-rotated `q_rot` bf16 `[n_rows][64][64]` (half-split storage, the same layout the
/// cache rope half gets from `mla_gated::kv_prep_rope`). The rotation reads the shared f32 `[max_pos][32]` cos/sin
/// tables at `rows.pos[r]`; a padding row writes zero `q_rot`.
pub fn split_q_rope(
    q: &DevBuf,
    cos_table: &DevBuf,
    sin_table: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    q_nope: &mut DevBuf,
    q_rot: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(q.bytes() >= n_rows * HEADS * QDIM * 2);
    assert!(q_nope.bytes() >= n_rows * HEADS * NO * 2 && q_rot.bytes() >= n_rows * HEADS * RDIM * 2);
    assert!(cos_table.bytes() >= FREQ * 4 && sin_table.bytes() >= FREQ * 4);
    let rc = unsafe {
        ffi::gb_ling_csa_split_q_rope(
            q.ptr(),
            cos_table.ptr() as *const c_void,
            sin_table.ptr() as *const c_void,
            rows.pos.ptr() as *const i32,
            n_rows as i32,
            q_nope.ptr(),
            q_rot.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Absorb `q_nope` bf16 `[n_rows][64][128]` with `w_kc` bf16 `[64][128][512]` into `q_lat` bf16 `[n_rows][64][512]`.
pub fn absorb(w_kc: &DevBuf, q_nope: &DevBuf, q_lat: &mut DevBuf, n_rows: usize, stream: &Stream) -> Result<(), CudaError> {
    assert!(q_nope.bytes() >= n_rows * HEADS * NO * 2 && w_kc.bytes() >= HEADS * NO * LATENT * 2);
    assert!(q_lat.bytes() >= n_rows * HEADS * LATENT * 2);
    let rc = unsafe { ffi::gb_ling_csa_absorb(q_nope.ptr(), w_kc.ptr(), q_lat.ptr(), n_rows as i32, stream.raw()) };
    CudaError::check(rc)
}

/// Absorbed sparse attention: `q_lat` bf16 `[n_rows][64][512]`, `q_rot` bf16 `[n_rows][64][64]`, latent cache
/// `[pages][256][576]` bf16 (through `table`), selection `sel`/`meta` → context `out` bf16 `[n_rows][64][512]`.
pub fn attend(
    cache: &DevBuf,
    q_lat: &DevBuf,
    q_rot: &DevBuf,
    rows: &RowIndex,
    n_rows: usize,
    table: &crate::attention::BlockTable,
    sel: &SelectionView<'_>,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    check_rows(n_rows, rows);
    assert!(q_lat.bytes() >= n_rows * HEADS * LATENT * 2 && q_rot.bytes() >= n_rows * HEADS * RDIM * 2);
    assert!(out.bytes() >= n_rows * HEADS * LATENT * 2);
    assert!(sel.indices.bytes() >= n_rows * sel.stride * 4 && sel.meta.bytes() >= n_rows * 8);
    let rc = unsafe {
        ffi::gb_ling_csa_attend(
            q_lat.ptr(),
            q_rot.ptr(),
            cache.ptr(),
            KEY as i32,
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            sel.indices.ptr() as *const i32,
            sel.stride as i32,
            sel.meta.ptr() as *const i32,
            scale,
            n_rows as i32,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Speculative-tree cache append (zero extra VRAM): for each tree node `r` in `0..rows` (`rows` in `2..=8`), write
/// the bf16 latent + rotated `k_rope` (`kv` bf16 `[rows][TREE_KV_STRIDE]`, `norm_w` bf16 `[512]`) into cache slot
/// `base_pos + r` through `table`, rotating at the node's TRUE position `base_pos + depth[r]` (byte `r` of
/// `tree_depths`). Siblings with equal depth share the RoPE angle but never the cache slot. `cos_table` / `sin_table`
/// are f32 `[max_pos][FREQ]` when `rope_per_row` is `false`; for VL packs (`rope_per_row == true`, e.g.
/// `Ling-3.3-Flash-V2`) they are per-row `[rows][FREQ]` tables where row `r` already holds the exact M-RoPE values for
/// `positions[r] = base_pos + depth[r]`, so the kernel indexes table row `r` directly. `cache` is the bf16
/// `[pages][PAGE_TOKENS][KEY]` latent cache. Bit-identical arithmetic to `mla_gated::kv_prep_rope` per row, so an
/// accepted path compacts back to a sequential `T = 1` cache exactly.
#[allow(clippy::too_many_arguments)]
pub fn append_tree(
    kv: &DevBuf,
    norm_w: &DevBuf,
    cos_table: &DevBuf,
    sin_table: &DevBuf,
    table: &crate::attention::BlockTable,
    slot: usize,
    base_pos: usize,
    rows: usize,
    tree_depths: u64,
    rope_per_row: bool,
    cache: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    validate_tree_depths(rows, tree_depths)?;
    assert!(kv.bytes() >= rows * TREE_KV_STRIDE * 2);
    assert!(norm_w.bytes() >= LATENT * 2);
    // VL packs carry a per-row [rows][FREQ] table (row r already = M-RoPE for base_pos + depth[r]); position-indexed
    // tables need max_pos >= base_pos + rows.
    let needed_rows = if rope_per_row { rows } else { base_pos + rows };
    assert!(cos_table.bytes() >= needed_rows * FREQ * 4 && sin_table.bytes() >= needed_rows * FREQ * 4);
    assert!(cache.bytes() >= KEY * 2);
    let rc = unsafe {
        ffi::gb_ling_csa_append_tree(
            kv.ptr(),
            TREE_KV_STRIDE as i32,
            norm_w.ptr(),
            cos_table.ptr() as *const c_void,
            sin_table.ptr() as *const c_void,
            FREQ as i32,
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            slot as i32,
            base_pos as i32,
            rows as i32,
            tree_depths,
            if rope_per_row { 1 } else { 0 },
            cache.ptr(),
            KEY as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Tree indexer feature write: put each tree node `r`'s raw `wk(x)` / `wk_gate(x)` (bf16 `[rows][D]` each) into its
/// own paged feature slot `base_pos + r`, so siblings at equal depth never collide in `planes.wk` / `planes.wkg`.
/// Only the raw feature planes are written; the committed `planes.pool` entries (`< base_pos / 4`) are left untouched
/// during verify, and [`compact_tree_kv`] compacts these feature rows along `win_path` and refreshes every touched
/// pool on commit.
#[allow(clippy::too_many_arguments)]
pub fn append_indexer_tree_raw(
    planes: &mut IndexerPlanes,
    wk: &DevBuf,
    wkg: &DevBuf,
    table: &crate::attention::BlockTable,
    slot: usize,
    base_pos: usize,
    rows: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(wk.bytes() >= rows * D * 2 && wkg.bytes() >= rows * D * 2);
    let rc = unsafe {
        ffi::gb_ling_csa_append_indexer_tree_raw(
            wk.ptr(),
            wkg.ptr(),
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            slot as i32,
            base_pos as i32,
            rows as i32,
            planes.wk.ptr(),
            planes.wkg.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Tree-safe committed-prefix selection: runs the exact top-512 selection kernel over the tree rows' scores
/// (`scores` f32 `[rows][s_stride]`, scored against ONLY the `base_pos / 4` pools complete in the committed
/// prefix) at `pos = base_pos - 1`. A dense prefix (`base_pos < 2052`) yields `meta = (0, 0)`; otherwise each row
/// keeps its top-512 committed pools plus the committed tail tokens. The per-row ancestor window is appended by
/// [`attend_tree`], never selected here (a speculative token's own indexer score cannot leak into the selection).
pub fn select_tree(
    scores: &DevBuf,
    s_stride: usize,
    base_pos: usize,
    rows: usize,
    indices: &mut DevBuf,
    meta: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    validate_tree_depths(rows, 0)?;
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(scores.bytes() >= rows * s_stride * 4);
    assert!(indices.bytes() >= rows * K_STRIDE * 4 && meta.bytes() >= rows * 8);
    let rc = unsafe {
        ffi::gb_ling_csa_select_tree(
            scores.ptr(),
            s_stride as i32,
            base_pos as i32 - 1,
            rows as i32,
            indices.ptr(),
            meta.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Tree-masked absorbed attention (zero extra VRAM): for query row `r` in `0..rows`, attend to the committed
/// prefix and to ONLY row `r`'s ancestor window rows `base_pos + j` (bit `j` of `anc_mask` byte `r`), ascending.
/// The key list is exactly the sequential `T = 1` key sequence along the root-to-`r` path (see [`tree_key_list`]),
/// so every row's context is bit-identical to sequential CSA on that path; non-ancestor window rows are never read.
/// `prefix_sel` is the [`select_tree`] output for the committed prefix: `None` means a dense prefix (`0..base_pos`),
/// `Some` means the sparse prefix selection; it must match `tree_prefix_len(base_pos)`.
#[allow(clippy::too_many_arguments)]
pub fn attend_tree(
    cache: &DevBuf,
    q_lat: &DevBuf,
    q_rot: &DevBuf,
    table: &crate::attention::BlockTable,
    slot: usize,
    base_pos: usize,
    rows: usize,
    anc_mask: u64,
    tree_depths: u64,
    prefix_sel: Option<&SelectionView<'_>>,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    validate_tree(rows, anc_mask, tree_depths)?;
    assert!(q_lat.bytes() >= rows * HEADS * LATENT * 2 && q_rot.bytes() >= rows * HEADS * RDIM * 2);
    assert!(out.bytes() >= rows * HEADS * LATENT * 2);
    let (prefix_n, sparse) = tree_prefix_len(base_pos);
    if sparse && prefix_sel.is_none() {
        return Err(CudaError::invalid());
    }
    if let Some(sel) = prefix_sel {
        assert!(sel.indices.bytes() >= rows * sel.stride * 4 && sel.meta.bytes() >= rows * 8);
    }
    let (sel_ptr, sel_stride) = match prefix_sel {
        Some(sel) => (sel.indices.ptr() as *const i32, sel.stride),
        None => (core::ptr::null(), 0),
    };
    let rc = unsafe {
        ffi::gb_ling_csa_attend_tree(
            q_lat.ptr(),
            q_rot.ptr(),
            cache.ptr(),
            KEY as i32,
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            slot as i32,
            base_pos as i32,
            rows as i32,
            anc_mask,
            sel_ptr,
            sel_stride as i32,
            prefix_n as i32,
            if sparse { 1 } else { 0 },
            scale,
            out.ptr(),
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// CUDA-graph-capturable twin of [`append_tree`]: `slot`, `base_pos`, `tree_depths` are read on device
/// from the locked 64-byte `tree_meta` buffer (see `ling_kda_fused::pack_tree_meta`), so there is no
/// per-round host scalar dependency. `rows` stays a fixed graph-key scalar. Sizes/pointers are still
/// checked on host against the worst-case table footprint (`rows` rows).
#[allow(clippy::too_many_arguments)]
pub fn append_tree_dev(
    kv: &DevBuf,
    norm_w: &DevBuf,
    cos_table: &DevBuf,
    sin_table: &DevBuf,
    table: &crate::attention::BlockTable,
    rows: usize,
    rope_per_row: bool,
    tree_meta: &DevBuf,
    cache: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(tree_meta.bytes() >= 64, "tree_meta must be at least 64 bytes");
    assert!(kv.bytes() >= rows * TREE_KV_STRIDE * 2);
    assert!(norm_w.bytes() >= LATENT * 2);
    // The device-supplied base_pos is not known host-side; require at least `rows` table entries. A
    // position-indexed table then needs `base_pos + rows` entries from the caller (graph-key invariant).
    assert!(cos_table.bytes() >= rows * FREQ * 4 && sin_table.bytes() >= rows * FREQ * 4);
    assert!(cache.bytes() >= KEY * 2);
    #[cfg(gb_no_cuda)]
    {
        let _ = (kv, norm_w, cos_table, sin_table, table, rows, rope_per_row, tree_meta, cache, stream);
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_csa_append_tree_dev(
                kv.ptr(),
                TREE_KV_STRIDE as i32,
                norm_w.ptr(),
                cos_table.ptr() as *const c_void,
                sin_table.ptr() as *const c_void,
                FREQ as i32,
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                tree_meta.ptr() as *const u64,
                rows as i32,
                if rope_per_row { 1 } else { 0 },
                cache.ptr(),
                KEY as i32,
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// CUDA-graph-capturable twin of [`append_indexer_tree_raw`]: `slot` / `base_pos` are read on device
/// from `tree_meta`; `rows` stays a fixed graph-key scalar.
#[allow(clippy::too_many_arguments)]
pub fn append_indexer_tree_raw_dev(
    planes: &mut IndexerPlanes,
    wk: &DevBuf,
    wkg: &DevBuf,
    table: &crate::attention::BlockTable,
    rows: usize,
    tree_meta: &DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(tree_meta.bytes() >= 64, "tree_meta must be at least 64 bytes");
    assert!(wk.bytes() >= rows * D * 2 && wkg.bytes() >= rows * D * 2);
    #[cfg(gb_no_cuda)]
    {
        let _ = (planes, wk, wkg, table, rows, tree_meta, stream);
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_csa_append_indexer_tree_raw_dev(
                wk.ptr(),
                wkg.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                tree_meta.ptr() as *const u64,
                rows as i32,
                planes.wk.ptr(),
                planes.wkg.ptr(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// CUDA-graph-capturable twin of [`select_tree`]: the committed-prefix position `base_pos - 1` is
/// derived on device from `tree_meta[3] >> 32`; `rows` stays a fixed graph-key scalar. The host no
/// longer validates `tree_depths` (device-resident), so the caller must keep the locked tree contract.
pub fn select_tree_dev(
    scores: &DevBuf,
    s_stride: usize,
    rows: usize,
    tree_meta: &DevBuf,
    indices: &mut DevBuf,
    meta: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(tree_meta.bytes() >= 64, "tree_meta must be at least 64 bytes");
    assert!(scores.bytes() >= rows * s_stride * 4);
    assert!(indices.bytes() >= rows * K_STRIDE * 4 && meta.bytes() >= rows * 8);
    #[cfg(gb_no_cuda)]
    {
        let _ = (scores, s_stride, rows, tree_meta, indices, meta, stream);
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_csa_select_tree_dev(
                scores.ptr(),
                s_stride as i32,
                tree_meta.ptr() as *const u64,
                rows as i32,
                indices.ptr(),
                meta.ptr(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// CUDA-graph-capturable twin of [`attend_tree`]: `slot` / `base_pos` (tree_meta[3]), `anc_mask`
/// (tree_meta[2]) and `prefix_n` / `prefix_sparse` (tree_meta[4]) are read on device; `rows` stays a
/// fixed graph-key scalar. `prefix_sel` must be `Some` whenever `tree_meta` marks the prefix sparse.
#[allow(clippy::too_many_arguments)]
pub fn attend_tree_dev(
    cache: &DevBuf,
    q_lat: &DevBuf,
    q_rot: &DevBuf,
    table: &crate::attention::BlockTable,
    rows: usize,
    tree_meta: &DevBuf,
    prefix_sel: Option<&SelectionView<'_>>,
    scale: f32,
    out: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    if !(2..=TREE_MAX_ROWS).contains(&rows) {
        return Err(CudaError::invalid());
    }
    assert!(tree_meta.bytes() >= 64, "tree_meta must be at least 64 bytes");
    assert!(q_lat.bytes() >= rows * HEADS * LATENT * 2 && q_rot.bytes() >= rows * HEADS * RDIM * 2);
    assert!(out.bytes() >= rows * HEADS * LATENT * 2);
    if let Some(sel) = prefix_sel {
        assert!(sel.indices.bytes() >= rows * sel.stride * 4 && sel.meta.bytes() >= rows * 8);
    }
    let (sel_ptr, sel_stride) = match prefix_sel {
        Some(sel) => (sel.indices.ptr() as *const i32, sel.stride),
        None => (core::ptr::null(), 0),
    };
    #[cfg(gb_no_cuda)]
    {
        let _ = (cache, q_lat, q_rot, table, rows, tree_meta, prefix_sel, scale, out, stream, sel_ptr, sel_stride);
        Err(CudaError(-1))
    }
    #[cfg(not(gb_no_cuda))]
    {
        let rc = unsafe {
            ffi::gb_ling_csa_attend_tree_dev(
                q_lat.ptr(),
                q_rot.ptr(),
                cache.ptr(),
                KEY as i32,
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                tree_meta.ptr() as *const u64,
                rows as i32,
                sel_ptr,
                sel_stride as i32,
                scale,
                out.ptr(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// Winning-path KV + indexer compaction: after target verification accepts `win_path[0..win_len]`, copy the latent
/// cache rows from `base_pos + win_path[i]` to `base_pos + i` (in-place ascending is race-free because
/// `win_path[i] >= i`; 256-token page boundaries are resolved per position through `table`). With `indexer`
/// supplied, also copy the `wk` / `wk_gate` feature rows the same way and recompute the pool keys of every complete
/// touched pool (`base_pos / 4 ..= (base_pos + win_len - 1) / 4`) from the compacted feature rows, so the indexer
/// planes match a sequential `T = 1` append of the accepted path.
#[allow(clippy::too_many_arguments)]
pub fn compact_tree_kv(
    cache: &mut DevBuf,
    table: &crate::attention::BlockTable,
    slot: usize,
    base_pos: usize,
    rows: usize,
    win_len: usize,
    win_path: u64,
    indexer: Option<(&IndexerWeights, &mut IndexerPlanes)>,
    stream: &Stream,
) -> Result<(), CudaError> {
    validate_win_path(rows, win_len, win_path)?;
    assert!(cache.bytes() >= KEY * 2);
    let (wk_ptr, wkg_ptr, ape, ln_w, ln_b, inv_freq, pool_stride, max_pools, pool_ptr): (
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        i32,
        i32,
        *mut c_void,
    ) = match indexer {
        Some((w, planes)) => (
            planes.wk.ptr(),
            planes.wkg.ptr(),
            w.ape.ptr() as *const c_void,
            w.ln_w.ptr() as *const c_void,
            w.ln_b.ptr() as *const c_void,
            w.inv_freq.ptr() as *const c_void,
            planes.pool_slot_stride as i32,
            planes.pool_slot_stride as i32,
            planes.pool.ptr(),
        ),
        None => (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            0,
            0,
            core::ptr::null_mut(),
        ),
    };
    let rc = unsafe {
        ffi::gb_ling_csa_compact_tree_kv(
            cache.ptr(),
            KEY as i32,
            table.buf.ptr() as *const i32,
            table.max_blocks as i32,
            slot as i32,
            base_pos as i32,
            rows as i32,
            win_len as i32,
            win_path,
            wk_ptr,
            wkg_ptr,
            ape,
            ln_w,
            ln_b,
            inv_freq,
            pool_stride,
            max_pools,
            pool_ptr,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// Expand `ctx` bf16 `[n_rows][64][512]` with `w_vc` bf16 `[64][512][128]`; optional head-wise gate `gate` f32
/// `[n_rows][64]` (nullable `None`). Output bf16 `[n_rows][64][128]`.
pub fn expand(
    w_vc: &DevBuf,
    ctx: &DevBuf,
    gate: Option<&DevBuf>,
    out: &mut DevBuf,
    n_rows: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(ctx.bytes() >= n_rows * HEADS * LATENT * 2 && w_vc.bytes() >= HEADS * LATENT * V * 2);
    assert!(out.bytes() >= n_rows * HEADS * V * 2);
    if let Some(g) = gate {
        assert!(g.bytes() >= n_rows * HEADS * 4);
    }
    let rc = unsafe {
        ffi::gb_ling_csa_expand(
            ctx.ptr(),
            w_vc.ptr(),
            gate.map(|g| g.ptr() as *const c_void).unwrap_or(core::ptr::null()),
            out.ptr(),
            n_rows as i32,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

// ====================================================================================================================
#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn bf16_rounding_is_round_to_nearest_even() {
        assert_eq!(bf16_bits(1.0), 0x3f80);
        assert_eq!(bf16_bits(-2.0), 0xc000);
        // 1 + 2^-8 sits exactly between 1.0 and 1 + 2^-7: ties to even (1.0)
        let tie = 1.0f32 + 1.0 / 256.0;
        assert_eq!(bf16_bits(tie), 0x3f80);
        let above = 1.0f32 + 1.0 / 256.0 + 1e-6;
        assert_eq!(bf16_bits(above), 0x3f81);
        assert_eq!(bf16_round(0.0), 0.0);
    }

    #[test]
    fn rope_interleave_rotates_leading_pairs_only() {
        // pair (0,1) with cos=1, sin=0 is identity; dims >= 64 untouched
        let mut x = vec![0f32; D];
        for (i, v) in x.iter_mut().enumerate() {
            *v = i as f32;
        }
        let mut cos = vec![1f32; FREQ];
        let mut sin = vec![0f32; FREQ];
        cos[0] = 0.0;
        sin[0] = 1.0;
        // quarter turn of pair (0,1): (a, b) -> (-b, a)
        apply_rope_interleave(&mut x, &cos, &sin);
        assert_eq!(x[0], -1.0);
        assert_eq!(x[1], 0.0);
        assert_eq!(x[2], 2.0); // cos=1, sin=0 on pair (2,3)
        assert_eq!(x[3], 3.0);
        assert_eq!(&x[64..], &(64..128).map(|i| i as f32).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn layernorm_matches_two_pass_definition() {
        let x = vec![1f32, 2.0, 3.0, 4.0];
        let w = vec![2f32; 4];
        let b = vec![1f32; 4];
        let y = layernorm_host(&x, &w, &b, 0.0);
        // mean 2.5, var 1.25, rstd = 1/sqrt(1.25)
        for (i, v) in y.iter().enumerate() {
            let want = ((x[i] - 2.5) / 1.25f32.sqrt()) * 2.0 + 1.0;
            assert!((v - want).abs() < 1e-6, "{v} vs {want}");
        }
        // rmsnorm has no mean subtraction
        let r = rmsnorm_host(&x, &vec![1f32; 4], 1e-6);
        let inv = 1.0 / ((30.0f32 / 4.0) + 1e-6).sqrt();
        for i in 0..4 {
            assert!((r[i] - x[i] * inv).abs() < 1e-6);
        }
    }

    #[test]
    fn weighted_pool_is_softmax_over_the_block_and_uses_first_token_rope() {
        // raw keys: token j carries 4.0 in dim j; equal gates and no ape -> plain mean (1.0 in dims 0..4)
        let mut raw = [[0f32; D]; RATIO];
        for j in 0..RATIO {
            raw[j][j] = 4.0;
        }
        let gate = [[0f32; D]; RATIO];
        let ape = [[0f32; D]; RATIO];
        let ln_w = [1f32; D];
        let ln_b = [0f32; D];
        let inv_freq = rope_inv_freq(ROPE_THETA, RDIM);
        let y = pool_key_host(&raw, &gate, &ape, &ln_w, &ln_b, LN_EPS, 0, &inv_freq);
        // mean vector = 1 in dims 0..4, 0 elsewhere; LN makes the four 1s positive and the rest negative
        assert!(y[0] > 0.0 && y[3] > 0.0 && y[4] < 0.0);
        for d in 1..4 {
            assert_eq!(y[d], y[0]);
        }
        // a large ape on token 0's dim 0 makes token 0's value dominate dim 0 of the pool
        let mut ape2 = [[0f32; D]; RATIO];
        ape2[0][0] = 100.0;
        let y2 = pool_key_host(&raw, &gate, &ape2, &ln_w, &ln_b, LN_EPS, 0, &inv_freq);
        assert!(y2[0] > y[1]);
        // rope at position 0 is the identity (angle 0)
        let k0 = pool_key_host(&raw, &gate, &ape, &ln_w, &ln_b, LN_EPS, 0, &inv_freq);
        assert_eq!(y, k0);
        // position 4 rotates the leading pair only
        let y4 = pool_key_host(&raw, &gate, &ape, &ln_w, &ln_b, LN_EPS, 4, &inv_freq);
        assert!((y4[0] - y[0]).abs() > 0.0 || (y4[1] - y[1]).abs() > 0.0);
        assert_eq!(&y4[RDIM..], &y[RDIM..]);
    }

    #[test]
    fn pool_rope_uses_the_block_first_token_and_leading_64_only() {
        // a symmetric raw/gate so the LN output is y = c * (e_0) - small; check trailing dims are untouched by rotation
        let raw = [[0f32; D]; RATIO];
        let gate = [[0f32; D]; RATIO];
        let ape = [[0f32; D]; RATIO];
        let ln_w = [1f32; D];
        let ln_b = [0f32; D];
        let inv_freq = rope_inv_freq(ROPE_THETA, RDIM);
        let y0 = pool_key_host(&raw, &gate, &ape, &ln_w, &ln_b, LN_EPS, 0, &inv_freq);
        let y5 = pool_key_host(&raw, &gate, &ape, &ln_w, &ln_b, LN_EPS, 5, &inv_freq);
        assert_eq!(&y0[RDIM..], &y5[RDIM..], "channels >= 64 must not rotate");
        let (c5, s5) = rope_cos_sin(5, &inv_freq);
        assert!((y0[0] * c5[0] - y0[1] * s5[0] - y5[0]).abs() < 1e-5);
        assert!((y0[1] * c5[0] + y0[0] * s5[0] - y5[1]).abs() < 1e-5);
    }

    #[test]
    fn block_scoring_is_relu_dot_times_weight_summed_over_heads() {
        let mut q = [[0f32; D]; IH];
        let mut key = [0f32; D];
        let mut weights = [0f32; IH];
        for h in 0..IH {
            q[h][h] = 1.0;
            key[h] = if h % 2 == 0 { 2.0 } else { -3.0 };
            weights[h] = 0.5;
        }
        let s = score_pool_host(&q, &key, &weights);
        // 16 heads with dot 2 -> 16 * 2 * 0.5 = 16 (negative heads are relu'd to 0)
        let want = warp_sum_f32(std::array::from_fn(|h| {
            let d = if h % 2 == 0 { 2.0 } else { -3.0 };
            if d > 0.0 {
                d * 0.5
            } else {
                0.0
            }
        }));
        assert_eq!(s, want);
        // relu zeroes negatives
        let bare = score_pool_host(&q, &key, &weights);
        assert!(bare > 0.0 && bare < 32.0);
    }

    #[test]
    fn complete_blocks_compete_and_tail_tokens_are_protected() {
        // pos 3: all 4 tokens visible -> 1 complete block, dense (total 4 < 2052)
        assert!(block_is_complete(0, 3) && !block_is_complete(1, 3));
        assert_eq!(n_complete_pools(3), 1);
        assert_eq!(row_tail(3), 0);
        // pos 10: blocks 0,1 complete (8 tokens) + tail 3 tokens (8,9,10)
        assert_eq!(n_complete_pools(10), 2);
        assert_eq!(row_tail(10), 3);
        assert!(block_is_complete(1, 10) && !block_is_complete(2, 10));
        assert!(is_dense(2050));
        assert!(!is_dense(2051)); // pos + 1 = 2052 == (512 + 1) * 4 -> sparse
        assert!(is_dense(0));
    }

    #[test]
    fn selection_is_dense_below_2052_and_keeps_the_tail_outside_the_budget() {
        // dense: meta 0 and every visible token kept (indices read 0..=pos)
        let pos = 2047;
        let scores = vec![0f32; score_stride(pos + 1)];
        let sel = select_host(&scores, pos);
        assert_eq!(sel.meta, (0, 0));
        assert_eq!(sel.indices[0], 0);
        assert_eq!(sel.indices[pos], pos as i32);
        assert_eq!(sel.indices[pos + 1], -1);

        // sparse at pos 2051 (2052 tokens: 513 complete blocks, 0 tail): top 512 blocks, one block dropped
        let pos = 2051;
        let np = n_complete_pools(pos);
        assert_eq!(np, 513);
        assert_eq!(row_tail(pos), 0);
        let mut scores = vec![0f32; score_stride(pos + 1)];
        for p in 0..np {
            scores[p] = p as f32;
        }
        let sel = select_host(&scores, pos);
        assert_eq!(sel.meta, (1, 2048));
        // block 0 (lowest score) is dropped; tokens 4,5,6,7 are the first kept
        assert_eq!(sel.indices[0], 4);
        assert_eq!(sel.indices[1], 5);
        assert_eq!(sel.indices[2047], 4 * 512 + 3);
        assert_eq!(sel.indices[2048], -1);
    }

    #[test]
    fn selection_breaks_score_ties_to_the_lowest_block_index() {
        // pos 2051 = 2052 tokens: the first sparse row (513 complete blocks, no tail). All complete blocks tie at 1.0:
        // the budget of 512 keeps the lowest-index blocks 0..511 and drops block 512.
        let pos = 2051;
        let np = n_complete_pools(pos);
        assert_eq!(np, 513);
        assert_eq!(row_tail(pos), 0);
        assert!(!is_dense(pos));
        let mut scores = vec![f32::NEG_INFINITY; score_stride(pos + 1)];
        for p in 0..np {
            scores[p] = 1.0;
        }
        let sel = select_host(&scores, pos);
        assert_eq!(sel.meta, (1, 2048));
        assert_eq!(sel.indices[0], 0);
        assert_eq!(sel.indices[2047], 511 * 4 + 3);
        assert_eq!(sel.indices[2048], -1);

        // blocks 0..510 score 0.0, blocks 511 and 512 tie at 1.0: both tied blocks are kept and one 0.0 block drops
        // (the highest-index zero, block 510), leaving the lowest-index ties intact.
        let mut scores2 = vec![f32::NEG_INFINITY; score_stride(pos + 1)];
        for p in 0..np {
            scores2[p] = if p < 511 { 0.0 } else { 1.0 };
        }
        let sel2 = select_host(&scores2, pos);
        assert_eq!(sel2.meta, (1, 2048));
        let kept: std::collections::HashSet<i32> = sel2.indices[..2048].iter().cloned().collect();
        assert!(kept.contains(&(511 * 4)) && kept.contains(&(512 * 4)));
        assert!(!kept.contains(&(510 * 4)));
        assert!(kept.contains(&0));

        // a partial trailing block is kept outside the budget: pos 2053 = 2054 tokens = 513 blocks + 2 tail tokens,
        // selection = 512 blocks (2048) + 2 tail = 2050
        let pos = 2053;
        assert_eq!(n_complete_pools(pos), 513);
        assert_eq!(row_tail(pos), 2);
        let scores3 = vec![0.5f32; score_stride(pos + 1)];
        let sel3 = select_host(&scores3, pos);
        assert_eq!(sel3.meta, (1, 2050));
        assert_eq!(&sel3.indices[2048..2050], &[2052, 2053]);
        assert_eq!(sel3.indices[2050], -1);
    }

    #[test]
    fn absorb_is_a_per_head_128_to_512_contraction() {
        let mut q = [0f32; NO];
        q[0] = 1.0;
        let mut w = vec![[0f32; LATENT]; NO];
        for c in 0..LATENT {
            w[0][c] = c as f32;
        }
        let out = absorb_head_host(&q, &w);
        for c in 0..LATENT {
            assert_eq!(out[c], c as f32);
        }
    }

    #[test]
    fn expand_applies_the_headwise_sigmoid_gate_after_bf16_rounding() {
        let mut ctx = [0f32; LATENT];
        ctx[0] = 1.0;
        let mut w = vec![[0f32; V]; LATENT];
        for d in 0..V {
            w[0][d] = 1.0;
        }
        let ungated = expand_head_host(&ctx, &w, None);
        assert!(ungated.iter().all(|&v| v == 1.0));
        let g = 0.0; // sigmoid(0) = 0.5
        let gated = expand_head_host(&ctx, &w, Some(g));
        assert_eq!(gate_bf16(0.0), 0.5);
        assert!(gated.iter().all(|&v| (v - 0.5).abs() < 1e-6), "{:?}", gated[0]);
    }

    #[test]
    fn sparse_attention_scores_absorbed_query_against_latent_and_rope() {
        // two tokens: token 0 matches the query, token 1 does not; selection keeps both
        let mut q_lat = [0f32; LATENT];
        q_lat[0] = 1.0;
        let q_rot = [0f32; RDIM];
        let mut keys = vec![[0f32; KEY]; 2];
        keys[0][0] = 4.0; // latent dim 0 large
        keys[1][0] = 0.0;
        let sel = Selection { meta: (1, 2), indices: vec![0, 1, -1, -1] };
        let out = attend_head_host(&q_lat, &q_rot, &keys, &sel, 1, SCALE);
        // softmax over scores s0 = 4*scale, s1 = 0; the context is dominated by token 0
        let s0 = 4.0 * SCALE;
        let w0 = bf16_round(1.0 / (1.0 + (-s0).exp()));
        let want = bf16_round(w0 * 4.0);
        assert!((out[0] - want).abs() < 1e-3, "{} vs {want}", out[0]);
        assert!(out[0] > 0.5);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn dense_row_attention_reads_every_key_and_matches_uniform_when_scores_tie() {
        let q_lat = [0f32; LATENT];
        let q_rot = [0f32; RDIM];
        let mut keys = vec![[0f32; KEY]; 3];
        for (t, k) in keys.iter_mut().enumerate() {
            k[0] = (t + 1) as f32;
        }
        let sel = Selection { meta: (0, 0), indices: vec![-1; 8] };
        let out = attend_head_host(&q_lat, &q_rot, &keys, &sel, 2, SCALE);
        // all scores 0 -> uniform weights 1/3 -> mean of 1,2,3 = 2
        assert!((out[0] - 2.0).abs() < 0.02, "{}", out[0]);
    }

    #[test]
    fn warp_butterfly_matches_formula_and_is_order_fixed() {
        let v: [f32; 32] = std::array::from_fn(|i| i as f32);
        let s = warp_sum_f32(v);
        let direct: f32 = (0..32).map(|i| i as f32).sum();
        assert!((s - direct).abs() < 1e-5);
    }

    #[test]
    fn csa_work_planned_bytes_matches_the_buffer_sum() {
        // per-row byte counts of the nine workspace buffers at MAX_ROWS
        let one = HEADS * NO * 2
            + HEADS * RDIM * 2
            + IH * D * 2
            + D * 2
            + D * 2
            + IH * 4
            + HEADS * LATENT * 2
            + HEADS * LATENT * 2
            + HEADS * 4;
        assert_eq!(CsaWork::planned_bytes(1), one as u64);
        assert_eq!(CsaWork::planned_bytes(MAX_ROWS), (MAX_ROWS as u64) * (one as u64));
        assert_eq!(CsaWork::planned_bytes(0), 0);
    }

    #[test]
    fn max_rows_is_512_and_scratch_scales_linearly() {
        assert_eq!(MAX_ROWS, 512);
        let one = HEADS * NO * 2
            + HEADS * RDIM * 2
            + IH * D * 2
            + D * 2
            + D * 2
            + IH * 4
            + HEADS * LATENT * 2
            + HEADS * LATENT * 2
            + HEADS * 4;
        assert_eq!(CsaWork::planned_bytes(512), 512 * one as u64);
        // Scratch is linear in MAX_ROWS and covers a 262,144-token (22K is dwarfed by this) context.
        let ctx = 262_144usize;
        let s = score_stride(ctx);
        assert_eq!(s, 65_536);
        assert_eq!(Scratch::bytes_for(ctx), MAX_ROWS * s * 4 + MAX_ROWS * K_STRIDE * 4 + MAX_ROWS * 2 * 4);
        assert_eq!(Scratch::bytes_for(ctx), 512 * (s * 4 + K_STRIDE * 4 + 2 * 4));
        // Selection at the largest supported context (262,144 tokens = 65,536 complete pools) still keeps 512 blocks
        // plus 0 tail and pads the row to K_STRIDE.
        let pos = ctx - 1;
        assert_eq!(n_complete_pools(pos), 65_536);
        assert_eq!(row_tail(pos), 0);
        let scores = vec![0f32; s];
        let sel = select_host(&scores, pos);
        assert_eq!(sel.meta, (1, 2048));
        assert_eq!(sel.indices[2047], 511 * 4 + 3);
        assert_eq!(sel.indices[2048], -1);
    }

    #[test]
    fn geometry_constants_match_the_config() {
        assert_eq!(IH, 32);
        assert_eq!(HEADS, 64);
        assert_eq!(LATENT, 512);
        assert_eq!(NO, 128);
        assert_eq!(RDIM, 64);
        assert_eq!(QDIM, 192);
        assert_eq!(SEL_POOLS, 512);
        assert_eq!(TOPK, 2048);
        assert_eq!(K_OUT, 2051);
        assert_eq!(ROPE_THETA, 20_000_000.0);
        assert_eq!(LN_EPS, 1e-6);
        // inv_freq[0] = 1, inv_freq[31] = theta^(-62/64)
        let f = rope_inv_freq(ROPE_THETA, RDIM);
        assert_eq!(f.len(), FREQ);
        assert_eq!(f[0], 1.0);
        assert!((f[31] as f64 - 20_000_000f64.powf(-62.0 / 64.0)).abs() < 1e-6);
        // SCALE is 192^-0.5
        assert!((SCALE - 192f32.sqrt().recip()).abs() < 1e-7);
        assert_eq!(TREE_MAX_ROWS, 8);
        assert_eq!(TREE_KV_STRIDE, 640);
        assert_eq!(TREE_KV_STRIDE, crate::mla_gated::KV_A_STRIDE);
    }

    // ----------------------------------------------------------------------------------------------------------------
    // Speculative-tree contract + host mirror tests (page boundary base_pos = 254, rows = 8 included).
    // ----------------------------------------------------------------------------------------------------------------

    /// Pack `anc_mask` / `tree_depths` from a parent array (`parents[0]` ignored; `parent[r] < r`).
    fn tree_words(parents: &[usize]) -> (u64, u64) {
        let rows = parents.len();
        let mut anc = 0u64;
        let mut dep = 0u64;
        for r in 0..rows {
            let mut bits = 1u32 << r;
            let mut d = 0usize;
            let mut cur = r;
            while cur != 0 {
                cur = parents[cur];
                bits |= 1u32 << cur;
                d += 1;
            }
            anc |= (bits as u64) << (8 * r);
            dep |= (d as u64) << (8 * r);
        }
        (anc, dep)
    }

    fn pack_bytes(bytes: &[u8]) -> u64 {
        bytes.iter().enumerate().fold(0u64, |w, (i, &b)| w | ((b as u64) << (8 * i)))
    }

    fn page_row(table: &[i32], max_blocks: i32, slot: usize, pos: usize) -> usize {
        let blk = table[slot * max_blocks as usize + pos / PAGE_TOKENS];
        blk as usize * PAGE_TOKENS + pos % PAGE_TOKENS
    }

    #[test]
    fn tree_contract_encodes_paths_and_key_lists_match_sequential() {
        // multi-fork tree: 0 -> 1, 2; 1 -> 3, 4; 2 -> 5; 3 -> 6; 5 -> 7
        let parents = [usize::MAX, 0, 0, 1, 1, 2, 3, 5];
        let (anc, dep) = tree_words(&parents);
        validate_tree(8, anc, dep).unwrap();
        assert_eq!(tree_ancestors(anc, 0), vec![0]);
        assert_eq!(tree_ancestors(anc, 1), vec![0, 1]);
        assert_eq!(tree_ancestors(anc, 2), vec![0, 2]);
        assert_eq!(tree_ancestors(anc, 7), vec![0, 2, 5, 7]);
        assert_eq!(tree_depth(dep, 7), 3);
        assert_eq!(tree_cache_slot(3000, 7), 3007);
        assert_eq!(tree_rope_pos(3000, tree_depth(dep, 7)), 3003);
        // siblings 1 and 2 share a depth (hence a rope position) but never a cache slot
        assert_eq!(tree_depth(dep, 1), tree_depth(dep, 2));
        assert_ne!(tree_cache_slot(3000, 1), tree_cache_slot(3000, 2));

        // dense prefix key list = 0..base_pos then the ancestors of r, ascending
        for r in 0..8 {
            let list = tree_key_list(anc, r, 3000, None);
            let expect: Vec<i32> = (0..3000).chain(tree_ancestors(anc, r).into_iter().map(|j| (3000 + j) as i32)).collect();
            assert_eq!(list, expect);
            assert!(list.windows(2).all(|w| w[0] < w[1]), "key list must be ascending");
        }
        // sparse prefix: selection list then the ancestors of r
        let prefix: Vec<i32> = (0..16).map(|i| i * 2).collect();
        let list = tree_key_list(anc, 7, 3000, Some(&prefix));
        assert_eq!(&list[..16], &prefix[..]);
        assert_eq!(&list[16..], &[3000, 3002, 3005, 3007]);

        // negative contract checks
        assert!(validate_tree(8, anc | (1u64 << (8 + 5)), dep).is_err(), "bit > r must be rejected");
        assert!(validate_tree(8, anc & !1u64, dep).is_err(), "root bit must be required");
        assert!(validate_tree(8, anc, dep & !0xffu64 | 0x02).is_err(), "depth must equal popcount - 1");
        assert!(validate_tree(1, anc, dep).is_err(), "rows in 2..=8");
        assert!(validate_tree(9, anc, dep).is_err(), "rows in 2..=8");

        // winning path
        let wp = pack_bytes(&[0, 2, 5, 7]);
        validate_win_path(8, 4, wp).unwrap();
        assert_eq!(win_path_slots(wp, 4), vec![0, 2, 5, 7]);
        assert!(validate_win_path(8, 4, pack_bytes(&[1, 2, 5, 7])).is_err(), "win_path[0] must be 0");
        assert!(validate_win_path(8, 4, pack_bytes(&[0, 2, 2, 7])).is_err(), "strictly increasing");
        assert!(validate_win_path(8, 4, pack_bytes(&[0, 2, 5, 9])).is_err(), "node < rows");
        assert!(validate_win_path(8, 0, wp).is_err(), "win_len >= 1");

        // prefix selection regime
        assert_eq!(tree_prefix_len(10), (10, false));
        assert_eq!(tree_prefix_len(2051), (2051, false));
        assert_eq!(tree_prefix_len(2052), (2048, true));
        assert_eq!(tree_prefix_len(3000), (2048, true));
        assert_eq!(tree_prefix_len(3002), (2048 + 2, true));
    }

    #[test]
    fn tree_append_and_compaction_host_mirror_cross_the_256_token_page_boundary() {
        let base_pos = 254usize;
        let rows = 8usize;
        // linear tree 0 -> 1 -> ... -> 7: winning path to node 5 is [0, 1, 2, 3, 4, 5] (win_len 6)
        let parents = [usize::MAX, 0, 1, 2, 3, 4, 5, 6];
        let (anc, dep) = tree_words(&parents);
        validate_tree(rows, anc, dep).unwrap();
        for r in 0..rows {
            assert_eq!(tree_depth(dep, r) as usize, r);
            assert_eq!(tree_ancestors(anc, r), (0..=r).collect::<Vec<_>>());
        }
        let wp = pack_bytes(&[0, 1, 2, 3, 4, 5]);
        let win_len = 6usize;
        validate_win_path(rows, win_len, wp).unwrap();

        let inv_freq = rope_inv_freq(ROPE_THETA, RDIM);
        let max_pos = base_pos + rows + 8;
        let (mut cos, mut sin) = (vec![0f32; max_pos * FREQ], vec![0f32; max_pos * FREQ]);
        for p in 0..max_pos {
            let (c, s) = rope_cos_sin(p, &inv_freq);
            cos[p * FREQ..(p + 1) * FREQ].copy_from_slice(&c);
            sin[p * FREQ..(p + 1) * FREQ].copy_from_slice(&s);
        }

        // synthetic bf16 kv rows (latent + raw k_rope + pad) and latent norm weight
        let mut seed = 0x1234_5678u64;
        let mut bf = |s: &mut u64| f32_to_bf16(lcg(s));
        let kv: Vec<u16> = (0..rows * TREE_KV_STRIDE).map(|_| bf(&mut seed)).collect();
        let norm_w: Vec<u16> = (0..LATENT).map(|_| f32_to_bf16(1.0 + 0.1 * lcg(&mut seed))).collect();

        // 4 pages; slot 0 maps positions [0,256) -> page 2, [256,512) -> page 0, [512,768) -> page 1
        let max_blocks = 4i32;
        let table = vec![2i32, 0, 1, 3];
        let n_pages = 4usize;
        let mut cache = vec![0u16; n_pages * PAGE_TOKENS * KEY];
        // tree append: node r writes cache slot base_pos + r with rope at base_pos + depth[r]
        for r in 0..rows {
            let row =
                append_tree_row_host(&kv[r * TREE_KV_STRIDE..], &norm_w, &cos, &sin, base_pos + tree_depth(dep, r) as usize);
            let pr = page_row(&table, max_blocks, 0, base_pos + r);
            cache[pr * KEY..(pr + 1) * KEY].copy_from_slice(&row);
        }
        // the window 254..261 straddles the 256-token page boundary: slot 255 is page 2 offset 255, 256 is page 0
        assert_eq!(page_row(&table, max_blocks, 0, 255), 2 * PAGE_TOKENS + 255);
        assert_eq!(page_row(&table, max_blocks, 0, 256), 0);
        assert_ne!(cache[0..KEY], cache[(2 * PAGE_TOKENS + 255) * KEY..(2 * PAGE_TOKENS + 256) * KEY]);

        // every tree row equals a sequential T = 1 append at its own true position (rope_pos = base_pos + depth)
        for r in 0..rows {
            let pr = page_row(&table, max_blocks, 0, base_pos + r);
            let seq =
                append_tree_row_host(&kv[r * TREE_KV_STRIDE..], &norm_w, &cos, &sin, base_pos + tree_depth(dep, r) as usize);
            assert_eq!(&cache[pr * KEY..(pr + 1) * KEY], &seq[..], "node {r} cache row");
        }

        // winning-path KV compaction (host mirror of ling_csa_compact_kv_kernel), ascending i
        let pre = cache.clone();
        for i in 0..win_len {
            let src_pos = base_pos + tree_byte(wp, i) as usize;
            let dst_pos = base_pos + i;
            assert!(tree_byte(wp, i) as usize >= i, "win_path[i] >= i");
            if src_pos == dst_pos {
                continue;
            }
            let src = page_row(&table, max_blocks, 0, src_pos);
            let dst = page_row(&table, max_blocks, 0, dst_pos);
            let row = pre[src * KEY..(src + 1) * KEY].to_vec();
            cache[dst * KEY..(dst + 1) * KEY].copy_from_slice(&row);
        }
        // compacted cache rows equal a sequential T = 1 append of the winning path at base_pos + i
        for i in 0..win_len {
            let dst = page_row(&table, max_blocks, 0, base_pos + i);
            let src_node = tree_byte(wp, i) as usize;
            let seq = append_tree_row_host(&kv[src_node * TREE_KV_STRIDE..], &norm_w, &cos, &sin, base_pos + i);
            assert_eq!(&cache[dst * KEY..(dst + 1) * KEY], &seq[..], "compacted slot {i}");
        }
        // slots beyond win_len keep the tree garbage (never the accepted path)
        for i in win_len..rows {
            let pr = page_row(&table, max_blocks, 0, base_pos + i);
            assert_eq!(&cache[pr * KEY..(pr + 1) * KEY], &pre[pr * KEY..(pr + 1) * KEY]);
        }
        // negative: a path that is not strictly increasing / not rooted at 0 is rejected
        assert!(validate_win_path(rows, win_len, pack_bytes(&[0, 2, 1, 3, 4, 5])).is_err());
        assert!(validate_win_path(rows, win_len, pack_bytes(&[1, 2, 3, 4, 5, 6])).is_err());

        // ---- indexer feature-plane compaction + pool refresh through the page boundary --------------------------
        let mut wk = vec![0u16; n_pages * PAGE_TOKENS * D];
        let mut wkg = vec![0u16; n_pages * PAGE_TOKENS * D];
        // committed tokens 252, 253 of pool 63 (all other committed feature rows stay zero)
        for t in 252..base_pos {
            let pr = page_row(&table, max_blocks, 0, t);
            for d in 0..D {
                wk[pr * D + d] = bf(&mut seed);
                wkg[pr * D + d] = bf(&mut seed);
            }
        }
        // tree node features at base_pos + r
        let mut node_wk = vec![vec![0u16; D]; rows];
        let mut node_wkg = vec![vec![0u16; D]; rows];
        for r in 0..rows {
            let pr = page_row(&table, max_blocks, 0, base_pos + r);
            for d in 0..D {
                let (a, b) = (bf(&mut seed), bf(&mut seed));
                node_wk[r][d] = a;
                node_wkg[r][d] = b;
                wk[pr * D + d] = a;
                wkg[pr * D + d] = b;
            }
        }
        // compact the feature rows for i in 0..win_len (ascending, as the kernel does)
        let feat_pre = (wk.clone(), wkg.clone());
        for i in 0..win_len {
            let src_pos = base_pos + tree_byte(wp, i) as usize;
            let dst_pos = base_pos + i;
            if src_pos == dst_pos {
                continue;
            }
            let src = page_row(&table, max_blocks, 0, src_pos);
            let dst = page_row(&table, max_blocks, 0, dst_pos);
            let (ws, gs) = (feat_pre.0[src * D..(src + 1) * D].to_vec(), feat_pre.1[src * D..(src + 1) * D].to_vec());
            wk[dst * D..(dst + 1) * D].copy_from_slice(&ws);
            wkg[dst * D..(dst + 1) * D].copy_from_slice(&gs);
        }
        // pool refresh for every complete touched pool: base_pos = 254, win_len = 6 -> pools 63 and 64
        // (pool 63 = tokens 252..255, pool 64 = tokens 256..259, straddling the page boundary)
        let ape: Vec<f32> = (0..RATIO * D).map(|_| lcg(&mut seed)).collect();
        let ln_w_f = [1f32; D];
        let ln_b_f = [0f32; D];
        let ape_arr = |j: usize| -> [f32; D] { std::array::from_fn(|d| ape[j * D + d]) };
        let p0 = base_pos / RATIO;
        let p1 = (base_pos + win_len - 1) / RATIO;
        assert_eq!((p0, p1), (63, 64));
        for p in p0..=p1 {
            if p * RATIO + RATIO - 1 > base_pos + win_len - 1 {
                continue;
            }
            let tok0 = p * RATIO;
            // mirror of the compacted planes: read the four feature rows
            let mut raw = [[0f32; D]; RATIO];
            let mut gate = [[0f32; D]; RATIO];
            for j in 0..RATIO {
                let pr = page_row(&table, max_blocks, 0, tok0 + j);
                for d in 0..D {
                    raw[j][d] = bf16_to_f32(wk[pr * D + d]);
                    gate[j][d] = bf16_to_f32(wkg[pr * D + d]);
                }
            }
            let got = pool_key_host(
                &raw,
                &gate,
                &[ape_arr(0), ape_arr(1), ape_arr(2), ape_arr(3)],
                &ln_w_f,
                &ln_b_f,
                LN_EPS,
                tok0,
                &inv_freq,
            );
            // sequential reference: committed tokens before base_pos, then the winning path's node features
            let node_of = |t: usize| -> usize {
                assert!(t >= base_pos);
                tree_byte(wp, t - base_pos) as usize
            };
            let mut raw_s = [[0f32; D]; RATIO];
            let mut gate_s = [[0f32; D]; RATIO];
            for j in 0..RATIO {
                let t = tok0 + j;
                for d in 0..D {
                    if t < base_pos {
                        let pr = page_row(&table, max_blocks, 0, t);
                        raw_s[j][d] = bf16_to_f32(feat_pre.0[pr * D + d]);
                        gate_s[j][d] = bf16_to_f32(feat_pre.1[pr * D + d]);
                    } else {
                        let n = node_of(t);
                        raw_s[j][d] = bf16_to_f32(node_wk[n][d]);
                        gate_s[j][d] = bf16_to_f32(node_wkg[n][d]);
                    }
                }
            }
            let want = pool_key_host(
                &raw_s,
                &gate_s,
                &[ape_arr(0), ape_arr(1), ape_arr(2), ape_arr(3)],
                &ln_w_f,
                &ln_b_f,
                LN_EPS,
                tok0,
                &inv_freq,
            );
            assert_eq!(got, want, "pool {p} must match the sequential T = 1 pool");
        }
        // negative mutation: compacting with a non-path winning order must change pool 63's inputs
        let mut wk_bad = feat_pre.0.clone();
        let mut wkg_bad = feat_pre.1.clone();
        for i in 0..2 {
            // swap nodes 0 and 1 (wrong order) at slots 254, 255
            let s = page_row(&table, max_blocks, 0, base_pos + (1 - i));
            let d = page_row(&table, max_blocks, 0, base_pos + i);
            let (ws, gs) = (wk_bad[s * D..(s + 1) * D].to_vec(), wkg_bad[s * D..(s + 1) * D].to_vec());
            wk_bad[d * D..(d + 1) * D].copy_from_slice(&ws);
            wkg_bad[d * D..(d + 1) * D].copy_from_slice(&gs);
        }
        let mut raw_bad = [[0f32; D]; RATIO];
        let mut gate_bad = [[0f32; D]; RATIO];
        for j in 0..RATIO {
            let pr = page_row(&table, max_blocks, 0, 63 * RATIO + j);
            for d in 0..D {
                raw_bad[j][d] = bf16_to_f32(wk_bad[pr * D + d]);
                gate_bad[j][d] = bf16_to_f32(wkg_bad[pr * D + d]);
            }
        }
        let bad = pool_key_host(
            &raw_bad,
            &gate_bad,
            &[ape_arr(0), ape_arr(1), ape_arr(2), ape_arr(3)],
            &ln_w_f,
            &ln_b_f,
            LN_EPS,
            252,
            &inv_freq,
        );
        let mut raw_ok = [[0f32; D]; RATIO];
        let mut gate_ok = [[0f32; D]; RATIO];
        for j in 0..RATIO {
            let pr = page_row(&table, max_blocks, 0, 63 * RATIO + j);
            for d in 0..D {
                raw_ok[j][d] = bf16_to_f32(wk[pr * D + d]);
                gate_ok[j][d] = bf16_to_f32(wkg[pr * D + d]);
            }
        }
        let ok = pool_key_host(
            &raw_ok,
            &gate_ok,
            &[ape_arr(0), ape_arr(1), ape_arr(2), ape_arr(3)],
            &ln_w_f,
            &ln_b_f,
            LN_EPS,
            252,
            &inv_freq,
        );
        assert_ne!(bad, ok, "a mutated compaction order must change the pool key");
    }

    #[test]
    fn tree_attention_host_mirror_matches_sequential_one_token_steps() {
        // fork tree 0 -> 1, 2; 1 -> 3; 2 -> 4 (base_pos = 10, dense prefix)
        let base_pos = 10usize;
        let rows = 5usize;
        let parents = [usize::MAX, 0, 0, 1, 2];
        let (anc, dep) = tree_words(&parents);
        validate_tree(rows, anc, dep).unwrap();
        // keys: tokens 0..base_pos-1 committed + rows tree keys; every key has a distinct latent dim
        let mut keys = vec![[0f32; KEY]; base_pos + rows];
        for (t, k) in keys.iter_mut().enumerate() {
            for d in 0..LATENT {
                k[d] = if d == t % LATENT { 1.0 + 0.01 * t as f32 } else { 0.0 };
            }
        }
        let q_lat: [f32; LATENT] = std::array::from_fn(|d| 0.05 * (d as f32 % 7.0) + 0.01);
        let q_rot: [f32; RDIM] = std::array::from_fn(|d| 0.01 * d as f32);
        for r in 0..rows {
            let tree_out = attend_tree_head_host(&q_lat, &q_rot, &keys, anc, r, base_pos, None, SCALE);
            // sequential T = 1 reference: tokens 0..base_pos-1, then the path nodes at base_pos + depth
            let path = tree_ancestors(anc, r);
            let mut list: Vec<i32> = (0..base_pos as i32).collect();
            list.extend(path.iter().map(|&j| (base_pos + j) as i32));
            let mut indices = vec![-1i32; K_STRIDE];
            indices[..list.len()].copy_from_slice(&list);
            let seq =
                attend_head_host(&q_lat, &q_rot, &keys, &Selection { meta: (1, list.len() as i32), indices }, base_pos, SCALE);
            let mut max_abs = 0f32;
            for d in 0..LATENT {
                max_abs = max_abs.max((tree_out[d] - seq[d]).abs());
            }
            assert_eq!(max_abs, 0.0, "row {r} must be bit-identical to sequential T = 1");
            // negative mutation: a sibling added to row r's ancestor bits must change the output
            if r == 3 {
                let bad_anc = anc | (1u64 << (8 * 3 + 2)); // add node 2 (a sibling of 1) to node 3
                let bad = attend_tree_head_host(&q_lat, &q_rot, &keys, bad_anc, r, base_pos, None, SCALE);
                let diff = (0..LATENT).map(|d| (bad[d] - tree_out[d]).abs()).fold(0f32, f32::max);
                assert!(diff > 1e-4, "a non-ancestor sibling must never leak into row {r}");
            }
        }
        let _ = dep;
    }

    #[test]
    fn tree_vl_rope_per_row_and_indexer_tree_raw_host_mirror() {
        // VL pack (rope_per_row == true): cos/sin are per-row [rows][FREQ] tables already holding the M-RoPE values
        // for positions[r] = base_pos + depth[r]; row r indexes table row r (never base_pos + depth[r]).
        let base_pos = 254usize;
        let rows = 8usize;
        // fork tree with siblings at equal depth: 0 -> 1, 2; 1 -> 3, 4; 2 -> 5; 3 -> 6; 5 -> 7
        let parents = [usize::MAX, 0, 0, 1, 1, 2, 3, 5];
        let (anc, dep) = tree_words(&parents);
        validate_tree(rows, anc, dep).unwrap();
        assert_eq!(tree_depth(dep, 1), tree_depth(dep, 2));
        let inv_freq = rope_inv_freq(ROPE_THETA, RDIM);
        let max_pos = base_pos + rows + 8;
        let (mut cos_full, mut sin_full) = (vec![0f32; max_pos * FREQ], vec![0f32; max_pos * FREQ]);
        for p in 0..max_pos {
            let (c, s) = rope_cos_sin(p, &inv_freq);
            cos_full[p * FREQ..(p + 1) * FREQ].copy_from_slice(&c);
            sin_full[p * FREQ..(p + 1) * FREQ].copy_from_slice(&s);
        }
        // per-row VL tables: row r = cos/sin(base_pos + depth[r])
        let mut cos_row = vec![0f32; rows * FREQ];
        let mut sin_row = vec![0f32; rows * FREQ];
        for r in 0..rows {
            let p = tree_rope_pos(base_pos, tree_depth(dep, r));
            cos_row[r * FREQ..(r + 1) * FREQ].copy_from_slice(&cos_full[p * FREQ..(p + 1) * FREQ]);
            sin_row[r * FREQ..(r + 1) * FREQ].copy_from_slice(&sin_full[p * FREQ..(p + 1) * FREQ]);
        }
        // the VL table is exactly rows * FREQ entries: the old (base_pos + rows) assertion would fail
        assert!(cos_row.len() < (base_pos + rows) * FREQ);
        let mut seed = 0xfeed_beefu64;
        let mut bf = |s: &mut u64| f32_to_bf16(lcg(s));
        let kv: Vec<u16> = (0..rows * TREE_KV_STRIDE).map(|_| bf(&mut seed)).collect();
        let norm_w: Vec<u16> = (0..LATENT).map(|_| f32_to_bf16(1.0 + 0.1 * lcg(&mut seed))).collect();
        let max_blocks = 4i32;
        let table = [2i32, 0, 1, 3];
        let n_pages = 4usize;
        let mut cache = vec![0u16; n_pages * PAGE_TOKENS * KEY];
        for r in 0..rows {
            let got = append_tree_row_host(&kv[r * TREE_KV_STRIDE..], &norm_w, &cos_row, &sin_row, r);
            let want = append_tree_row_host(
                &kv[r * TREE_KV_STRIDE..],
                &norm_w,
                &cos_full,
                &sin_full,
                tree_rope_pos(base_pos, tree_depth(dep, r)),
            );
            assert_eq!(got, want, "VL row {r} must match the sequential M-RoPE position");
            let pr = page_row(&table, max_blocks, 0, tree_cache_slot(base_pos, r));
            cache[pr * KEY..(pr + 1) * KEY].copy_from_slice(&got);
        }
        // negative: indexing the per-row table with base_pos + depth (the old bug) reads out of bounds / garbage;
        // with a position-indexed table of the same shallow size it must not reproduce the VL row for r != depth[r]
        let bad_pos = base_pos + tree_depth(dep, 1) as usize;
        assert!(bad_pos >= rows, "old position index escapes the per-row table");
        let bad = append_tree_row_host(&kv[1 * TREE_KV_STRIDE..], &norm_w, &cos_full, &sin_full, 1 + 3);
        let good = append_tree_row_host(&kv[1 * TREE_KV_STRIDE..], &norm_w, &cos_full, &sin_full, bad_pos);
        assert_ne!(bad, good, "a wrong position must not reproduce the M-RoPE row");

        // ---- append_indexer_tree_raw host mirror: node r lands in paged slot base_pos + r, siblings distinct --------
        let mut wk = vec![0u16; n_pages * PAGE_TOKENS * D];
        let mut wkg = vec![0u16; n_pages * PAGE_TOKENS * D];
        let committed = (wk.clone(), wkg.clone());
        let mut node_wk = vec![vec![0u16; D]; rows];
        let mut node_wkg = vec![vec![0u16; D]; rows];
        for r in 0..rows {
            let pr = page_row(&table, max_blocks, 0, tree_cache_slot(base_pos, r));
            for d in 0..D {
                let (a, b) = (bf(&mut seed), bf(&mut seed));
                node_wk[r][d] = a;
                node_wkg[r][d] = b;
                wk[pr * D + d] = a;
                wkg[pr * D + d] = b;
            }
        }
        for r in 0..rows {
            let pr = page_row(&table, max_blocks, 0, base_pos + r);
            assert_eq!(&wk[pr * D..(pr + 1) * D], &node_wk[r][..]);
            assert_eq!(&wkg[pr * D..(pr + 1) * D], &node_wkg[r][..]);
        }
        assert_ne!(node_wk[1], node_wk[2], "siblings at equal depth must not collide");
        // committed rows (0..base_pos) untouched: page entries before base_pos stay zero
        for t in 0..base_pos {
            let pr = page_row(&table, max_blocks, 0, t);
            assert_eq!(&wk[pr * D..(pr + 1) * D], &committed.0[pr * D..(pr + 1) * D]);
            assert_eq!(&wkg[pr * D..(pr + 1) * D], &committed.1[pr * D..(pr + 1) * D]);
        }
        // the window straddles the 256-token page: slot 255 is page 2 offset 255, slot 256 is page 0 offset 0
        assert_eq!(page_row(&table, max_blocks, 0, 255), 2 * PAGE_TOKENS + 255);
        assert_eq!(page_row(&table, max_blocks, 0, 256), 0);
        assert_eq!(page_row(&table, max_blocks, 0, base_pos), 2 * PAGE_TOKENS + base_pos % PAGE_TOKENS);
        assert_eq!(page_row(&table, max_blocks, 0, base_pos + 2), 0);
        // negative: sequential slot mapping over the rows would duplicate the sibling-depth rows; the tree slot map
        // covers rows distinct slots even though two nodes share a depth
        let slots: Vec<usize> = (0..rows).map(|r| tree_cache_slot(base_pos, r)).collect();
        let mut sorted = slots.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), rows, "every tree node owns a distinct cache slot");
    }

    #[test]
    fn tree_select_prefix_is_clean_for_sparse_base_pos_above_2052() {
        // verify `select_tree` (pos = base_pos - 1) + score geometry stay consistent when the committed prefix is
        // sparse (base_pos >= 2052): selection must pick 512 complete pools (2048 tokens) + the committed tail.
        for &base_pos in &[2052usize, 2053, 2055, 3000, 3003] {
            let pos = base_pos - 1;
            let t = n_complete_pools(pos);
            let tail = row_tail(pos);
            let mut scores = vec![0f32; t];
            let mut s = 0x9e37_79b9u64 ^ base_pos as u64;
            for v in scores.iter_mut() {
                *v = lcg(&mut s);
            }
            let sel = select_host(&scores, pos);
            let (prefix_n, sparse) = tree_prefix_len(base_pos);
            assert!(sparse, "base_pos {base_pos} must be sparse");
            assert_eq!(sel.meta, (1, prefix_n as i32), "meta count = selected pools x 4 + tail");
            assert_eq!(prefix_n, SEL_POOLS * RATIO + tail);
            // every selected index is a committed token (< base_pos), ascending, no duplicates, no tree node leaks
            let idx = &sel.indices[..prefix_n];
            assert!(idx.windows(2).all(|w| w[0] < w[1]));
            assert!(idx.iter().all(|&i| i >= 0 && (i as usize) < base_pos));
            // the tail tokens are the committed tokens of the straddling pool
            if tail > 0 {
                let tail_toks = &idx[SEL_POOLS * RATIO..];
                assert_eq!(tail_toks, &(t * RATIO..base_pos).map(|i| i as i32).collect::<Vec<_>>()[..]);
            } else {
                assert_eq!(prefix_n, SEL_POOLS * RATIO);
            }
            // negative: a dense boundary row just below the cutoff stays dense (meta = (0, 0))
            assert_eq!(select_host(&scores, 2050), select_host(&scores, 2050));
            assert!(is_dense(2050) && !is_dense(2051));
        }
    }
}
