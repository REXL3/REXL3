//! Exact host-side device-byte accounting of the serial MiniCPM5-MoE runtime.
//!
//! `memory.rs` is the planner's model; this file is the allocator's mirror. Every size here is the same integer formula
//! as the allocation in `model.rs`/`state.rs`, with no blanket "small overhead" terms. The GPU boot test allocates the
//! real objects and compares them field by field; a mismatch is a bug in one of the two sides, not a tolerance.

use super::config::MiniCpm5MoeConfig;
use super::model::{ModelBytes, ModelOptions, ATTN_PREFILL_ROWS, PREFILL_GEMV_ROWS, WINDOW_ROWS};
use super::state;
use gb_cuda::glue::topk_workspace_bytes;
use gb_cuda::minicpm5_attn::{self, BLOCK_TOKENS, HEAD_DIM, MAX_POSITIONS};
use gb_cuda::minicpm5_glue::rope_table_bytes;
use gb_cuda::minicpm5_moe::{self, DIMS, KC};

const fn align256(x: usize) -> usize {
    x.div_ceil(256) * 256
}

/// The seven distinct EXL3 `(K, N)` shapes of the production trunk. Bit width does not change workspace bytes.
pub const LINEAR_SHAPES: [(usize, usize); 7] =
    [(2048, 8192), (2048, 256), (4096, 2048), (8192, 2048), (2048, 512), (512, 2048), (2048, 130_560)];

/// Host mirror of `exl3_linear.cu`'s generic GB10 `(sk, wk)` launch plan. The architecture-specific sm_87/sm_89 branches
/// do not apply to the sm_121 target this family is built for.
pub fn linear_plan(k: usize, n: usize) -> (usize, usize) {
    let (blocks, min_tiles) = (192usize, 8usize);
    let (kt, nb) = (k / 16, n / 128);
    let mut sk = 1usize;
    let mut wk = if nb >= 64 { 8 } else { 4 };
    if nb < 64 {
        while nb * sk < blocks && sk < 64 {
            sk *= 2;
        }
    }
    while (wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < min_tiles) {
        if wk > 4 {
            wk = 4;
        } else if sk > 1 {
            sk /= 2;
        } else {
            break;
        }
    }
    (sk, wk)
}

/// Host mirror of `gb_exl3_linear_workspace_bytes` for one valid shape.
pub fn linear_decode_workspace_bytes(m: usize, k: usize, n: usize) -> usize {
    if m == 0 || m > 128 || k % 128 != 0 || n % 128 != 0 {
        return 0;
    }
    let (sk, _) = linear_plan(k, n);
    let xf = align256(m.div_ceil(16) * 16 * k * 2);
    if sk > 1 {
        xf + align256(sk * m * n * 4)
    } else {
        xf
    }
}

/// Host mirror of `gb_exl3_prefill_scratch_bytes`.
pub fn linear_prefill_scratch_bytes(m: usize, k: usize, n: usize) -> usize {
    if m == 0 || k == 0 || n == 0 {
        return 0;
    }
    align256(m * k * 2) + align256(k * n * 2) + align256(m * n * 4)
}

/// Largest decode workspace of any trunk linear, including the decode-only LM head.
pub fn max_linear_decode_workspace() -> usize {
    LINEAR_SHAPES.iter().map(|&(k, n)| linear_decode_workspace_bytes(PREFILL_GEMV_ROWS, k, n)).max().unwrap_or(0)
}

/// Largest pinned-prefill scratch of the linears prefill actually runs. The LM head is excluded because only its last
/// row is needed and the row-invariant decode kernel computes exactly that row.
pub fn max_linear_prefill_scratch(prefill_rows: usize) -> usize {
    LINEAR_SHAPES
        .iter()
        .filter(|&&(_, n)| n != 130_560)
        .map(|&(k, n)| linear_prefill_scratch_bytes(prefill_rows, k, n))
        .max()
        .unwrap_or(0)
}

/// Exact device bytes the routed-expert runtime adds around the canonical pack payloads: nine decode pointer tables and
/// the bit-width table, three prefill pointer tables, the band-local expert remap, and one fp16 copy of every expert
/// scale vector in the prefill bank layout. The total is independent of how the experts partition into bit-width bands:
/// every expert appears in exactly one band, so the per-band lengths sum to the expert count.
pub fn expert_auxiliary_bytes(cfg: &MiniCpm5MoeConfig) -> u64 {
    let e = cfg.experts as u64;
    let moe_layers = cfg.layers.saturating_sub(cfg.first_k_dense) as u64;
    let decode = 9 * e * 8 + e * 3 * 4;
    let prefill_tables = 3 * e * 8 + e * 4;
    let scale_stacks = e * 3 * 2 * (cfg.hidden + cfg.moe_intermediate) as u64;
    moe_layers * (decode + prefill_tables + scale_stacks)
}

/// Exact model-owned bytes (everything except weights and KV pages) at these options.
pub fn model_bytes(cfg: &MiniCpm5MoeConfig, opts: &ModelOptions) -> ModelBytes {
    let rows = opts.prefill_rows.max(WINDOW_ROWS);
    let max_blocks = opts.max_context.div_ceil(BLOCK_TOKENS);
    let h = cfg.hidden;
    let qdim = cfg.heads * cfg.head_dim;
    let qgdim = cfg.q_gate_rows();
    let kvdim = cfg.kv_heads * cfg.head_dim;
    let dense_i = cfg.dense_intermediate;

    let row_indices = 2 * rows * 4;
    let block_table = (opts.slots.max(1) * max_blocks * 4).max(4);
    let activations = rows * 4                             // token ids
        + 4 * rows * h * 2                                 // x, h, attention projection output, ffn output
        + rows * qgdim * 2                                 // q|gate projection
        + 2 * rows * kvdim * 2                             // K and V projections
        + 3 * rows * qdim * 2                              // rotated q, gate, attention output
        + rows * qdim * 2                                  // gated attention
        + rows * kvdim * 2                                 // rotated K
        + 3 * rows * dense_i * 2                           // dense gate/up/activation
        + rows * cfg.experts * 4                           // router logits
        + rows * cfg.experts_per_tok * 4                   // picks
        + rows * cfg.experts_per_tok * 4                   // weights
        + rows * h * 4; // fp32 MoE output before the single bf16 rounding

    ModelBytes {
        rope: rope_table_bytes(MAX_POSITIONS, HEAD_DIM) as u64,
        row_indices: row_indices as u64,
        block_table: block_table as u64,
        activations: activations as u64,
        attention_workspace: minicpm5_attn::attention_workspace_bytes(WINDOW_ROWS, ATTN_PREFILL_ROWS, opts.max_context) as u64,
        linear_decode_workspace: max_linear_decode_workspace() as u64,
        linear_prefill_workspace: max_linear_prefill_scratch(opts.prefill_rows) as u64,
        moe_decode_scratch: minicpm5_moe::DecodeScratch::bytes_for(&DIMS, WINDOW_ROWS, KC).unwrap_or(0) as u64,
        moe_prefill_scratch: minicpm5_moe::MoePrefillScratch::bytes_for(&DIMS, opts.prefill_rows).unwrap_or(0) as u64,
        logits_and_topk: (h * 2
            + WINDOW_ROWS * cfg.vocab * 2
            + 2 * WINDOW_ROWS * 64 * 4
            + topk_workspace_bytes(WINDOW_ROWS, cfg.vocab, 64)) as u64,
    }
}

/// Exact persistent KV bytes at these options.
pub fn kv_bytes(cfg: &MiniCpm5MoeConfig, opts: &ModelOptions) -> u64 {
    state::kv_bytes_per_page(cfg) * opts.kv_pages as u64
}

/// Field-by-field differences of an allocated model against the plan. Empty means exact equality.
pub fn compare_model_bytes(want: &ModelBytes, got: &ModelBytes) -> Vec<String> {
    let mut out = Vec::new();
    let mut one = |name: &str, a: u64, b: u64| {
        if a != b {
            out.push(format!("{name}: plan {a} B, device {b} B"));
        }
    };
    one("rope", want.rope, got.rope);
    one("row_indices", want.row_indices, got.row_indices);
    one("block_table", want.block_table, got.block_table);
    one("activations", want.activations, got.activations);
    one("attention_workspace", want.attention_workspace, got.attention_workspace);
    one("linear_decode_workspace", want.linear_decode_workspace, got.linear_decode_workspace);
    one("linear_prefill_workspace", want.linear_prefill_workspace, got.linear_prefill_workspace);
    one("moe_decode_scratch", want.moe_decode_scratch, got.moe_decode_scratch);
    one("moe_prefill_scratch", want.moe_prefill_scratch, got.moe_prefill_scratch);
    one("logits_and_topk", want.logits_and_topk, got.logits_and_topk);
    out
}

/// The planner's modelled scratch bytes: exactly the model-owned allocation above. Window history is zero because the
/// model is pure attention, so `MemoryProfile::engine_reserve_bytes` is the larger of this and the family's floor.
pub fn modelled_scratch_bytes(cfg: &MiniCpm5MoeConfig, prefill_rows: usize, max_context: usize) -> u64 {
    let opts = ModelOptions::new(1, max_context, prefill_rows);
    model_bytes(cfg, &opts).total()
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;
    use gb_cuda::minicpm5_attn::MAX_POSITIONS;

    #[test]
    fn linear_plans_are_the_cuda_shape_pins() {
        assert_eq!(linear_plan(2048, 8192), (1, 8));
        assert_eq!(linear_plan(2048, 256), (4, 4));
        assert_eq!(linear_plan(4096, 2048), (8, 4));
        assert_eq!(linear_plan(8192, 2048), (16, 4));
        assert_eq!(linear_plan(2048, 512), (4, 4));
        assert_eq!(linear_plan(512, 2048), (1, 4));
        assert_eq!(linear_plan(2048, 130_560), (1, 8));
    }

    #[test]
    fn workspace_formulas_are_aligned_and_shape_monotone() {
        for &(k, n) in &LINEAR_SHAPES {
            assert!(linear_decode_workspace_bytes(128, k, n) % 256 == 0);
            assert!(linear_decode_workspace_bytes(128, k, n) >= linear_decode_workspace_bytes(64, k, n));
            assert!(linear_prefill_scratch_bytes(128, k, n) % 256 == 0);
        }
        assert_eq!(linear_decode_workspace_bytes(0, 2048, 512), 0);
    }

    #[test]
    fn the_default_model_allocation_stays_under_the_four_gib_floor() {
        let c = real();
        let b = modelled_scratch_bytes(&c, 4096, 262_144);
        assert!(b > 2 * (1 << 30), "{b}");
        assert!(b < 4 * (1 << 30), "{b}");
        let full = modelled_scratch_bytes(&c, 4096, MAX_POSITIONS);
        assert!(full < 4 * (1 << 30), "{full}");
    }

    #[test]
    fn expert_auxiliary_bytes_are_the_closed_form_by_hand() {
        let c = real();
        let per_layer = 9 * 160 * 8 + 160 * 3 * 4 + 3 * 160 * 8 + 160 * 4 + 160 * 3 * 2 * (2048 + 512);
        assert_eq!(per_layer, 2_475_520);
        assert_eq!(expert_auxiliary_bytes(&c), 27 * per_layer as u64);
        assert_eq!(expert_auxiliary_bytes(&c), 66_839_040);
    }
}
