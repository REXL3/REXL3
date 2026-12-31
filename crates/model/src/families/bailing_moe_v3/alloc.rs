//! The arithmetic behind the Bailing-3.1 memory model: what a slot holds, what a speculative window keeps per row, what a forward
//! scratches, what a KV page costs and what the backend allocates after the plan. Each item is a device allocation of
//! `BailingModel::new` (or `BailingDevice::build`) under the same name: the planner (`memory.rs`) prices the per-slot, per-row and
//! scratch items, `engine::post_alloc_reserve_bytes` the after-plan ones, and `BailingModel::allocations` lists the real buffers so a
//! GPU test (`tests/ling31_alloc.rs`) can check that the two agree byte for byte.

use super::config::{BailingConfig, LingDsparkConfig};
use gb_cuda::exl3_linear::linear_workspace_bytes;
use gb_cuda::{fmoe, kda, mla_gated};
/// Rows of the widest decode/verify window (all sequences together).
pub const WINDOW_ROWS: usize = 64;
/// The decode kernels' window plus its drafts, and therefore the rows kept in each KDA window record.
pub const MAX_ROWS: usize = 128;
/// Default prefill chunk rows: wide chunks amortize MoE weight reads and the tensor-core EXL3 prefill GEMMs. The ONE shared
/// prefill KDA record (instead of one per KDA layer) is what makes them fit.
pub const DEFAULT_PREFILL_CHUNK: usize = 4096;
/// The widest chunk the boot planner's default staircase tries (`PLAN_CHUNKS`); an explicit `--prefill-chunk` may ask
/// up to [`HARD_PREFILL_CHUNK`]. The default stays 4096 (safe on every Spark profile).
pub const MAX_PREFILL_CHUNK: usize = 4096;
/// The absolute widest prefill chunk the runtime accepts (`--prefill-chunk 8192`): the shared prefill arena keeps a
/// chunk-8192 plan inside the 1x DGX Spark budget at the full 262,144-token window with VLM + DSpark.
pub const HARD_PREFILL_CHUNK: usize = 8192;
/// Smallest prefill chunk (a narrower one only multiplies host round-trips).
pub const MIN_PREFILL_CHUNK: usize = 128;
/// `kda::window_chunked`'s chunk grid (16-row parallel recurrence): prefill chunks snap to it so a prefix cut never splits
/// a chunk, which is also the prefix cache's `cut_align`.
pub const PREFILL_ALIGN: usize = 16;
/// FrostMoE K chunks of the decode MoE for a hidden width: the first of `8, 5, 4` that divides the `hidden / 128` blocks
/// (`(H / 128) % KC == 0` is the kernel's requirement), else 1. H = 4096 (32 blocks) takes 8, bit-identical to Ling-3.1.
/// H = 2560 (20 blocks, the Ling-3.2 width) takes 5. KC 4 also fits the 48 KiB staged-token check in `ling_fmoe.cu` (33,280 B at
/// KC 5, 41,472 B at KC 4), so the choice is the order here, not the budget.
pub fn moe_kc(hidden: usize) -> usize {
    let blocks = hidden / 128;
    [8, 5, 4].into_iter().find(|&kc| blocks > 0 && blocks % kc == 0).unwrap_or(1)
}
/// Top-k depth of the decode/verify head's candidates (the most a request may ask for).
pub const MAX_CANDIDATES: usize = 64;
/// Committed trunk hidden rows kept per slot for MTP drafting (a device ring per slot).
pub const CAP_TAPS: usize = 8192;
/// Rows of the DSpark draft's target-tap ring per slot: its SWA window is only 2,048 tokens, so keeping the trunk's
/// 8,192-row ring wasted 132 MiB/slot (528 MiB at `--slots 4`). 2,048 window + 512 headroom covers every row the
/// draft can read while leaving the trunk MTP ring at [`CAP_TAPS`].
pub const DSPARK_CAP_TAPS: usize = 2560;
/// Rows of one `kda::Record` kept per KDA layer for decode/verify windows. A window runs at most `MAX_ROWS` rows (the
/// verify window of `WINDOW_ROWS` plus its drafts, one per row): the commit replays accepted prefixes from these records,
/// so each KDA layer must keep its own. Prefill uses the ONE shared prefill record instead.
pub const KDA_WINDOW_RECORD_ROWS: usize = MAX_ROWS;

/// The prefill chunk the family runs at, from the requested rows: clamped into `MIN..=MAX` and snapped down to the KDA
/// chunk grid (`0` means the default).
pub fn prefill_chunk_for(rows: usize) -> usize {
    let rows = if rows == 0 { DEFAULT_PREFILL_CHUNK } else { rows };
    let c = rows.clamp(MIN_PREFILL_CHUNK, HARD_PREFILL_CHUNK);
    (c / PREFILL_ALIGN * PREFILL_ALIGN).max(MIN_PREFILL_CHUNK)
}

pub fn max_prefill_chunk() -> usize {
    HARD_PREFILL_CHUNK
}

/// The KDA geometry of the pack (as `BailingModel::new` builds its pools, records and workspace).
pub fn kda_dims(cfg: &BailingConfig) -> kda::Dims {
    kda::Dims { heads: cfg.kda.heads, hidden: cfg.hidden }
}

/// The 128-column strips of the trunk `lm_head` the restricted MTP draft head keeps: frequent tokens, the numeric block and
/// the final special-token strip.
pub fn draft_head_strips(cfg: &BailingConfig) -> [(usize, usize); 3] {
    let strips_full = cfg.vocab / 128;
    [(0, 512), (768, 810), (strips_full - 1, strips_full)]
}

/// The EXL3 decode workspace a window forward needs: the largest of every linear the forward runs, at `rows` rows,
/// including the fused KDA f/g decode launch (which rotates the input twice, one buffer per projection's `suh`).
pub fn exl3_workspace_bytes(cfg: &BailingConfig, rows: usize) -> usize {
    let h = cfg.hidden;
    let ch = cfg.kda.channels();
    let m = &cfg.mla;
    let ffn = &cfg.ffn;
    // the MLA query: a LoRA pair (`q_a` [h -> rank], `q_b` [rank -> heads x qk]) or one direct `q_proj` [h -> heads x qk]
    let q_shapes: Vec<(usize, usize, usize)> = match m.q_lora_rank {
        Some(r) => vec![(h, r, 5), (r, m.q_out(), 4)],
        None => vec![(h, m.q_out(), 5)],
    };
    let mut shapes: Vec<(usize, usize, usize)> = vec![
        (h, 3 * ch, 4),
        (h, ch, 4),
        (ch, h, 5),
        (h, m.kv_a_group_n(), 5),
        (m.heads * m.v_head_dim, h, 5),
        (h, ffn.dense_intermediate, 4),
        (ffn.dense_intermediate, h, 4),
        // the pack's own head width (`lm_head.bits`), never a constant
        (h, cfg.vocab, cfg.lm_head_bits),
    ];
    shapes.extend(q_shapes);
    let lin = shapes.into_iter().map(|(k, n, bits)| linear_workspace_bytes(rows, k, n, bits)).max().unwrap_or(0);
    // the fused KDA f/g pair and qkv+f+g triple rotate the input once per projection into their own buffers (three xf
    // at most); the fused MLA q_a/kv_a pair (LoRA only) adds the two split-partial buffers of its split-K plan
    let mut fused = gb_cuda::ling_kda_proj_fused::workspace_bytes(rows, h);
    // the KDA f/g pair (`fused_decode_pair`) splits K on a narrow channel width too (Ling-3.2-Air: 4096 channels plan SK = 4);
    // its split partials are the pair's workspace, and a decode window must fit them
    fused = fused.max(gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(rows, h, ch, ch));
    if let Some(r) = m.q_lora_rank {
        fused = fused.max(gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(rows, h, r, m.kv_a_group_n()));
    }
    lin.max(fused)
}

/// Whether the Ling-3.3 MoE prefill FP8 path is selected (`REXL3_LING_FMOE_PREFILL_FP8`, default ON; `=0` forces the
/// larger fp16 workspace layout). Cached once per process, like the kernel's own switch.
pub fn ling_fmoe_prefill_fp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_LING_FMOE_PREFILL_FP8").ok().as_deref() != Some("0"))
}

/// Bytes of the MoE prefill workspace for `chunk` rows. With the FP8 prefill path (default on sm_89+) the compact layout
/// (`gb_cuda::ling_fmoe::prefill_fp8_workspace_bytes`) saves ~531 MiB at chunk 4096; it is additionally floored by the
/// largest dense-linear FP8 scratch need of the chunk (`prefill_fp8_scratch_bytes`) so that every dense prefill linear
/// can take its FP8 arm at `rows >= 64` instead of falling back to the P2 path's `prefill_ws`. Without FP8 the legacy
/// `fmoe::prefill_workspace_bytes` layout is used. Must match `model::Scratch::new`'s `moe_pws` allocation exactly.
pub fn moe_prefill_workspace_bytes(cfg: &BailingConfig, chunk: usize) -> usize {
    let topk = cfg.ffn.experts_per_token;
    let e = cfg.ffn.routed_experts;
    let h = cfg.hidden;
    let i = cfg.ffn.moe_intermediate;
    if !ling_fmoe_prefill_fp8_enabled() {
        return fmoe::prefill_workspace_bytes(chunk, topk, e, h, i);
    }
    let compact = gb_cuda::ling_fmoe::prefill_fp8_workspace_bytes(chunk, topk, e, h, i);
    // Every dense prefill projection the `bailing_moe_v3` forward runs on `rows >= 64`: KDA qkv/f/g/o, MLA q_a/q_b/kv_a/
    // dense, and the dense SwiGLU gate/up/down. The FP8 arm's scratch need grows monotonically with rows, so pricing
    // the chunk covers every shorter call too.
    let ch = cfg.kda.channels();
    let m = &cfg.mla;
    let dense = cfg.ffn.dense_intermediate;
    let q_rank = m.q_lora_rank.unwrap_or(h);
    let shapes = [
        (h, 3 * ch),
        (h, ch),
        (ch, h),
        (h, q_rank),
        (h, m.q_out()),
        (q_rank, m.q_out()),
        (h, m.kv_a_group_n()),
        (m.heads * m.v_head_dim, h),
        (h, dense),
        (dense, h),
    ];
    let need = shapes.into_iter().map(|(k, n)| gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(chunk, k, n)).max().unwrap_or(0);
    compact.max(need)
}

/// The direct-to-MMA prefill workspace: the rotated fp16 input of the widest trunk linear. The head stays on the decode
/// kernels, whose workspace is [`exl3_workspace_bytes`]. The LP4 reconstruct-once path's two additional buffers are priced
/// separately in `AllocPlan::scratch_items`.
///
/// With the dense E4M3 prefill arm active ([`ling_prefill_fp8_enabled` in `model`]) every `rows >= 64` projection is run
/// by that arm with `moe_pws` as its scratch, and the P2 path only ever runs below 64 rows, so the buffer is sized for
/// `min(rows, 64)` — saving the chunk-sized rotation buffer (~79 MiB at chunk 4096).
pub fn exl3_prefill_workspace_bytes(cfg: &BailingConfig, rows: usize) -> usize {
    let h = cfg.hidden;
    let ch = cfg.kda.channels();
    let m = &cfg.mla;
    let ffn = &cfg.ffn;
    let rows = if super::model::ling_prefill_fp8_enabled_for(cfg.is_csa()) { rows.min(WINDOW_ROWS) } else { rows };
    // the widest input of a trunk linear: hidden (KDA, direct q_proj, kv_a, dense), the LoRA rank, or the MLA value width
    let ks = [h, ch, m.q_lora_rank.unwrap_or(h), m.heads * m.v_head_dim, ffn.dense_intermediate];
    ks.into_iter().map(|k| gb_cuda::glm_p2::workspace_bytes(rows, k)).max().unwrap_or(0)
}

/// The DSpark draft's quantization form for weight pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DSparkQuant {
    /// The released `Ling-3.3-flash-dspark` bundle: every tensor BF16 except 3 F32 expert biases.
    Bf16,
    /// An EXL3-quantized draft: the 2-D layer linears at `bits`, everything else kept BF16/F32.
    Exl3 { bits: u32 },
}

/// Bytes the 3-layer SWA-2048 draft K/V cache holds for one sequence slot: `layers * swa_window * (kv_lora + qk_rope) * 2`.
pub fn dspark_swa_kv_bytes_per_slot(d: &LingDsparkConfig) -> u64 {
    d.swa_kv_bytes_per_slot()
}

/// The target tap ring bytes per slot: one ring per `target_layer_id` (`[55, 63, 71]`), `DSPARK_CAP_TAPS` rows of
/// `hidden` bf16 (60 MiB/slot, not the trunk's 192 MiB/slot).
pub fn dspark_tap_ring_bytes_per_slot(d: &LingDsparkConfig) -> u64 {
    d.target_layer_ids.len() as u64 * DSPARK_CAP_TAPS as u64 * d.hidden as u64 * 2
}

/// The DSpark draft's per-slot state: its SWA-2048 K/V plus the target tap rings.
pub fn dspark_state_bytes_per_slot(d: &LingDsparkConfig) -> u64 {
    dspark_swa_kv_bytes_per_slot(d) + dspark_tap_ring_bytes_per_slot(d)
}

/// The DSpark draft's per-call scratch: `block_size` rows of hidden + attention + MLP activations, plus the Markov/confidence
/// heads' fp32 rows.
pub fn dspark_scratch_bytes(d: &LingDsparkConfig) -> u64 {
    // Sized for the widest block the drafter may run: the pack block, plus one row when adaptive block promotion
    // (`REXL3_DSPARK_ADAPT_BLOCK`, default ON) is enabled (~48 KiB for one extra row on Ling-3.3).
    let b = super::dspark::dspark_max_block(d.block_size) as u64;
    let h = d.hidden as u64;
    let q = d.heads as u64 * d.qk_head_dim() as u64;
    let mlp = 3 * d.moe_intermediate as u64;
    b * (h * 2 + q * 2 + mlp * 2) + b * (h + d.markov_rank as u64) * 4
}

/// The DSpark draft's weight bytes: exact for the released BF16 bundle (`12,857,202,690 B`) and the EXL3 formula for a
/// quantized draft (trellis `n*k*bits/8` + fp16 `suh`/`svh` scales `2*(n+k)` per 2-D linear group).
pub fn dspark_weight_bytes(d: &LingDsparkConfig, quant: DSparkQuant) -> u64 {
    let lin = |n: usize, k: usize| -> u64 {
        match quant {
            DSparkQuant::Bf16 => n as u64 * k as u64 * 2,
            DSparkQuant::Exl3 { bits } => (n as u64 * k as u64 * bits as u64) / 8 + 2 * (n as u64 + k as u64),
        }
    };
    let h = d.hidden;
    let mut p: u64 = 0;
    // fixed plain BF16 / F32 tensors (always plain, whatever the linear quantization)
    p += h as u64 * (d.target_layer_ids.len() * h) as u64 * 2; // target_proj
    p += h as u64 * 2; // target_norm
    p += 2 * d.vocab as u64 * d.markov_rank as u64 * 2; // markov_w1, markov_w2
    p += d.confidence_in() as u64 * 2 + 2; // confidence proj.weight + .bias
    p += h as u64 * 2; // final_layernorm
    let mut per_layer_plain: u64 = 0;
    per_layer_plain += 2 * h as u64 * 2; // input/post_attention layernorms
    per_layer_plain += d.q_lora_rank as u64 * 2 + d.kv_lora_rank as u64 * 2; // q_a / kv_a layernorms
    per_layer_plain += d.routed_experts as u64 * h as u64 * 2; // router
    per_layer_plain += d.routed_experts as u64 * 4; // expert_bias f32
    let mut per_layer_lin: u64 = 0;
    per_layer_lin += lin(d.q_lora_rank, h);
    per_layer_lin += lin(d.q_out(), d.q_lora_rank);
    per_layer_lin += lin(d.kv_lora_rank + d.qk_rope_head_dim, h);
    per_layer_lin += lin(d.heads * (d.qk_nope_head_dim + d.v_head_dim), d.kv_lora_rank);
    per_layer_lin += lin(h, d.heads * d.v_head_dim);
    per_layer_lin += lin(d.heads, h); // g_proj
    let expert = lin(d.moe_intermediate, h) * 2 + lin(h, d.moe_intermediate);
    per_layer_lin += (d.routed_experts as u64 + 1) * expert; // routed + one shared expert
    p += d.layers as u64 * (per_layer_plain + per_layer_lin);
    p
}

/// Device bytes of the DSpark draft's opt-in restricted-prefix head (`REXL3_DSPARK_SUBHEAD`): the trellis, `suh` and
/// `svh` of the kept strips of `lm_head` (`0` when the switch is off or the pack has no draft head).
pub fn subhead_bytes(cfg: &BailingConfig) -> u64 {
    if cfg.dspark.is_none() {
        return 0;
    }
    let Some(strips) = super::dspark::subhead_strips_from_env(cfg.vocab) else {
        return 0;
    };
    let h = cfg.hidden as u64;
    let bits = cfg.lm_head_bits as u64;
    let cols = strips as u64 * 128;
    (h / 16) * strips as u64 * 64 * bits * 4 + h * 2 + cols * 2
}

/// Bytes of the pooled CSA indexer KV plane per token across all CSA layers: `layers * head_dim * 2 / compress_ratio`
/// (`9 * 128 * 2 / 4 = 576 B/token`).
pub fn csa_indexer_kv_bytes_per_token(cfg: &BailingConfig) -> u64 {
    match &cfg.csa {
        Some(c) if cfg.is_csa() => cfg.csa_layers().len() as u64 * c.kv_bytes_per_token_per_layer(),
        _ => 0,
    }
}

/// The CSA indexer's per-chunk scratch workspace: `rows` rows of per-head fp32 scores plus the top-k/weight rows.
pub fn csa_indexer_scratch_bytes(cfg: &BailingConfig, rows: usize) -> u64 {
    match &cfg.csa {
        Some(c) if cfg.is_csa() => {
            let r = rows as u64;
            let heads = cfg.csa_layers().len() as u64 * c.n_heads as u64;
            // scores [rows, n_heads, head_dim] fp32 + per-head weights [rows, n_heads] fp32 + top-k index rows [rows, topk] i32
            r * heads * c.head_dim as u64 * 4 + r * heads * 4 + r * c.topk as u64 * 4
        }
        _ => 0,
    }
}

/// Device bytes of the CSA indexer's shared per-call `Scratch` the runtime actually allocates (`ling_csa::Scratch`):
/// one buffer set for the whole model, sized by the pack's maximum context (`score_stride(max_positions)` pooled keys
/// per row of `MAX_ROWS` rows), not by the prefill chunk. `csa_indexer_scratch_bytes` prices the chunk-scaled shape.
pub fn csa_indexer_workspace_bytes(cfg: &BailingConfig) -> u64 {
    match &cfg.csa {
        Some(_) if cfg.is_csa() => gb_cuda::ling_csa::Scratch::bytes_for(cfg.max_positions) as u64,
        _ => 0,
    }
}

/// The MLA-layer-exclusive part of `mla_acts` (`q_a`, `q`, `kv`, and the Gated-MLA intermediates when a Gated-MLA
/// layer exists): the buffers only an MLA layer writes, so they can share memory with the KDA-only buffers (a layer
/// is either KDA or MLA, never both, and finishes before the next starts). `mla_acts` also carries the mixer output
/// `gated` (`max(heads * v_head_dim, ch)` rows of the hidden/conv width), which EVERY mixer writes and which must
/// therefore stay outside the shared arena.
fn mla_exclusive_bytes(cfg: &BailingConfig, chunk: usize) -> u64 {
    let r = chunk as u64;
    let m = &cfg.mla;
    let heads = m.heads as u64;
    let csa_only = cfg.is_csa() && !cfg.has_mtp();
    let elems = m.q_lora_rank.unwrap_or(0) as u64
        + heads * m.qk_head_dim() as u64
        + m.kv_a_group_n() as u64
        + if csa_only {
            0
        } else {
            2 * heads * m.kv_lora_rank as u64 + heads * m.qk_rope_head_dim as u64 + heads * m.v_head_dim as u64
        };
    r * 2 * elems
}

/// Bytes of the KDA qkv prefill buffer. The P2 prefill arm writes BF16 (`2 B/elem`) for the whole chunk; FP32
/// (`4 B/elem`) is only written by the decode/verify window kernels (at most `WINDOW_ROWS` rows), except under the P1
/// scalar contract, whose prefill runs those decode kernels over the whole chunk (so P1 keeps the chunk-sized fp32
/// buffer). Must match `model::Scratch::new`'s `qkv` allocation byte for byte.
pub fn kda_qkv_prefill_bytes(cfg: &BailingConfig, rows: usize) -> usize {
    let r = rows.max(1);
    let ch = cfg.kda.channels();
    if super::contract::current() == super::contract::PrefillContract::P1 {
        r * 3 * ch * 4
    } else {
        (r * 3 * ch * 2).max(r.min(WINDOW_ROWS) * 3 * ch * 4)
    }
}

/// The three KDA-only prefill buffer sizes: `(record, qkv, fg)`.
fn kda_prefill_side_bytes(cfg: &BailingConfig, chunk: usize) -> (u64, u64, u64) {
    let r = chunk as u64;
    let ch = cfg.kda.channels() as u64;
    let per_row = kda_dims(cfg).record_bytes_per_row() as u64;
    let rec = r * per_row;
    let qkv = kda_qkv_prefill_bytes(cfg, chunk) as u64;
    let fg = 2 * r * ch * 2;
    (rec, qkv, fg)
}

/// Largest context the prefill arena's CSA indexer scratch is sized for: the 262,144-token serving window the planner
/// caps at. The pack's architectural `max_positions` can be 1,048,576 (4x wider stride), which would make the 512-row
/// slice exceed `moe_pws`; a call with a wider `kv_tokens` falls back to a standalone scratch in `Scratch::csa_scratch`
/// (same bits, not arena-aliased).
pub const CSA_PREFILL_ARENA_CONTEXT: usize = 262_144;

/// Score stride of the arena's CSA indexer scratch (the pack's max context capped at the served window).
pub fn csa_arena_score_stride(cfg: &BailingConfig) -> usize {
    gb_cuda::ling_csa::score_stride(cfg.max_positions.min(CSA_PREFILL_ARENA_CONTEXT))
}

/// Device bytes of the CSA indexer `Scratch` carved for `rows` prefill rows: `csa_work_rows(rows)` score/selection rows
/// of the arena's stride (matches the arena slots in [`prefill_arena_layout`] exactly).
fn csa_indexer_scratch_bytes_for_rows(cfg: &BailingConfig, rows: usize) -> u64 {
    match &cfg.csa {
        Some(_) if cfg.is_csa() => {
            let rc = csa_work_rows(rows) as u64;
            let s = csa_arena_score_stride(cfg) as u64;
            rc * (s * 4 + gb_cuda::ling_csa::K_STRIDE as u64 * 4 + 2 * 4)
        }
        _ => 0,
    }
}

/// The CSA/MLA-only prefill scratch the `kda_prefill_shared_items` arena shares with the KDA side: `CsaWork`, the
/// indexer `Scratch` and the MLA-only part of `mla_acts`.
fn csa_prefill_side_bytes(cfg: &BailingConfig, chunk: usize) -> u64 {
    csa_work_scratch_bytes(cfg, chunk) + csa_indexer_scratch_bytes_for_rows(cfg, chunk) + mla_exclusive_bytes(cfg, chunk)
}

/// Bytes to price for the three KDA-only prefill buffers (`kda_prefill_record`, `kda_qkv`, `kda_fg`) when they share
/// one mixer arena with the CSA/MLA-only prefill buffers (`csa_work_scratch`, `csa_indexer_workspace` and the
/// MLA-only part of `mla_acts`) and with the dense FFN buffers (`dense_mlp`). A layer is either KDA or MLA, never
/// both, and each layer's mixer kernels finish on the stream before its FFN starts, so the KDA, CSA/MLA and dense-FFN
/// groups are never live at the same time: the arena is `max(kda_side, csa_side, dense_side)`.
/// The CSA and dense-FFN items are priced in full (or at their excess, see [`dense_mlp_shared_bytes`]), so only the
/// KDA excess beyond the CSA side is priced here (0 when the CSA group covers it, which is the Ling-3.3 pack at every
/// chunk). A non-CSA pack has no CSA side and prices the full sizes, byte-identical to the pre-arena layout.
pub fn kda_prefill_shared_items(cfg: &BailingConfig, chunk: usize) -> (u64, u64, u64) {
    let (rec, qkv, fg) = kda_prefill_side_bytes(cfg, chunk);
    if !cfg.is_csa() {
        return (rec, qkv, fg);
    }
    let kda_side = rec + qkv + fg;
    let csa_side = csa_prefill_side_bytes(cfg, chunk);
    let mut excess = kda_side.saturating_sub(csa_side);
    let rec_out = excess.min(rec);
    excess -= rec_out;
    let qkv_out = excess.min(qkv);
    excess -= qkv_out;
    let fg_out = excess.min(fg);
    (rec_out, qkv_out, fg_out)
}

/// Bytes to price for the dense FFN's `g`, `u` and `a` buffers when they share the CSA mixer arena: an FFN only runs
/// after its layer's mixer has finished, so the three buffers can occupy the same bytes as the mixer-exclusive group.
/// The arena is `max(kda_side, csa_side, dense_side)`, so only the dense group's excess beyond the mixer sides is
/// priced here (0 for Ling-3.3). A non-CSA pack prices the full `3 * rows * max(dense_intermediate, hidden) * 2`.
pub fn dense_mlp_shared_bytes(cfg: &BailingConfig, chunk: usize) -> u64 {
    let r = chunk as u64;
    let h = cfg.hidden as u64;
    let dense = cfg.ffn.dense_intermediate as u64;
    let side = 3 * r * dense.max(h) * 2;
    if !cfg.is_csa() {
        return side;
    }
    let (rec, qkv, fg) = kda_prefill_side_bytes(cfg, chunk);
    let mixer = (rec + qkv + fg).max(csa_prefill_side_bytes(cfg, chunk));
    side.saturating_sub(mixer)
}

/// Rows per CSA prefill slice (`CsaWork` + indexer scratch) for a prefill `chunk`.
///
/// The default is **128 rows** (~20 MiB, L2-resident): the live A/B of the 512-row slice (`208 MiB`, 4x wider than the
/// L2) lost `+1.13 s` at 11K and `+0.95 s` at 22K prefill (the indexer work buffers stream out of L2 every slice) and
/// added `+1.0 GiB` to `model_drop_gib`. `chunk < 128` clamps down.
///
/// `REXL3_LING_CSA_PREFILL_SLICE` opts into a wider slice (`128..=ling_csa::MAX_ROWS` = 512, capped at `chunk`): when
/// the variable is set the allocation (`CsaWork`, the indexer scratch and the arena slots, all priced from this
/// function) is sized to the requested slice so the override is real; unset or unparseable takes the 128-row default.
pub fn csa_work_rows(chunk: usize) -> usize {
    let chunk = chunk.max(1);
    match std::env::var("REXL3_LING_CSA_PREFILL_SLICE").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(128, gb_cuda::ling_csa::MAX_ROWS).min(chunk.max(128)),
        None => 128.min(chunk),
    }
}

/// Pure parser for `REXL3_LING_CSA_PREFILL_SLICE`: an unset/garbage value takes `default`; a number is clamped to
/// `128..=default` (never wider than the allocated `CsaWork`/scratch, never below one 128-row batch). So the same binary
/// can A/B 512 vs 128 rows on the exact same pack.
pub fn parse_csa_prefill_slice(raw: Option<&str>, default: usize) -> usize {
    let cap = default.max(1);
    match raw.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(128.min(cap), cap),
        None => cap,
    }
}

/// The CSA prefill slice rows actually used at this moment: `csa_work_rows(chunk)` (already sized to the
/// `REXL3_LING_CSA_PREFILL_SLICE` opt-in when its variable is set), clamped once more `128..=default`.
pub fn csa_prefill_slice(chunk: usize) -> usize {
    let default = csa_work_rows(chunk);
    parse_csa_prefill_slice(std::env::var("REXL3_LING_CSA_PREFILL_SLICE").ok().as_deref(), default)
}

/// The pre-allocated CSA attention work buffers (`CsaWork`) for `rows` rows: the per-call row buffers of the absorbed MLA
/// (`q_nope` [heads, qk_nope], `q_rot` [heads, qk_rope], `wk_x`/`wkg_x` [index_head_dim] each, `q_lat` and `ctx`
/// [heads, kv_lora] bf16) plus the indexer's per-head weights `w` fp32 [index_n_heads] and the `g_proj` gate fp32 [heads].
pub fn csa_work_scratch_bytes(cfg: &BailingConfig, rows: usize) -> u64 {
    match &cfg.csa {
        Some(c) if cfg.is_csa() => {
            // `CsaWork` holds the prefill slice (`csa_work_rows`: 128 rows by default, up to `ling_csa::MAX_ROWS` = 512
            // under `REXL3_LING_CSA_PREFILL_SLICE`): `csa_attention_rows` slices a prefill chunk into `work.max_rows`-row
            // batches, so a wider chunk needs no wider work buffers.
            let r = csa_work_rows(rows) as u64;
            let heads = cfg.mla.heads as u64;
            let nope = cfg.mla.qk_nope_head_dim as u64;
            let rope = cfg.mla.qk_rope_head_dim as u64;
            let latent = cfg.mla.kv_lora_rank as u64;
            let ih = c.n_heads as u64;
            let d = c.head_dim as u64;
            let bf16_elems = heads * nope + heads * rope + ih * d + 2 * d + 2 * heads * latent;
            let f32_elems = ih + heads;
            r * (bf16_elems * 2 + f32_elems * 4)
        }
        _ => 0,
    }
}

/// Device bytes of the CSA indexer's per-layer `IndexerPlanes` that depend on the sequence count: the runtime allocates
/// ONE full-context pooled-key plane per slot (`[slots][score_stride(max_context)][D]` bf16 per CSA layer), while the
/// memory profile's KV layout prices one shared `indexer_k` plane across the pool. This is the slots-scaled excess
/// (`slots * per-slot` less the one shared plane the KV pages already price) that the plan must reserve after the KV
/// pool is sized; zero for a non-CSA pack or one slot. The two paged feature planes (`wk` / `wkg`) are slots-independent
/// (one per CSA layer, sized by the KV page count) and are not part of the per-slot scaling.
pub fn csa_indexer_pool_plane_bytes_per_slot(cfg: &BailingConfig, kv_tokens: usize) -> u64 {
    match &cfg.csa {
        Some(c) if cfg.is_csa() => {
            let stride = gb_cuda::ling_csa::score_stride(kv_tokens.max(256)) as u64;
            cfg.csa_layers().len() as u64 * stride * gb_cuda::ling_csa::D as u64 * 2
        }
        _ => 0,
    }
}

/// The slots-scaled CSA indexer pool excess over the one shared `indexer_k` plane the KV profile prices:
/// `slots * per_slot - kv_tokens * csa_indexer_kv_bytes_per_token`, clamped at 0 (zero at one slot).
pub fn csa_indexer_pool_slots_bytes(cfg: &BailingConfig, slots: usize, kv_tokens: usize) -> u64 {
    if slots <= 1 || !cfg.is_csa() {
        return 0;
    }
    let full = csa_indexer_pool_plane_bytes_per_slot(cfg, kv_tokens).saturating_mul(slots as u64);
    let priced = kv_tokens as u64 * csa_indexer_kv_bytes_per_token(cfg);
    full.saturating_sub(priced)
}

/// The CSA indexer's two paged feature planes `wk` / `wkg` (`[n_pages][PAGE_TOKENS][D]` bf16 each, one pair per CSA
/// layer, slots-independent): zero for a non-CSA pack.
pub fn csa_indexer_feature_planes_bytes(cfg: &BailingConfig, kv_tokens: usize) -> u64 {
    match &cfg.csa {
        Some(_) if cfg.is_csa() => {
            let layers = cfg.csa_layers().len() as u64;
            let n_pages = kv_tokens.max(256).div_ceil(gb_cuda::ling_csa::PAGE_TOKENS) as u64;
            let page = gb_cuda::ling_csa::PAGE_TOKENS as u64;
            let d = gb_cuda::ling_csa::D as u64;
            layers * 2 * n_pages * page * d * 2
        }
        _ => 0,
    }
}

/// Device bytes of the CSA indexer's per-layer `IndexerPlanes` built at load (one per CSA layer): the two paged feature
/// planes `wk` / `wkg` (`[n_pages][PAGE_TOKENS][D]` bf16 each) plus the pooled-key plane (`[slots][stride][D]` bf16).
pub fn csa_indexer_planes_bytes(cfg: &BailingConfig, slots: usize, kv_tokens: usize) -> u64 {
    match &cfg.csa {
        Some(_) if cfg.is_csa() => {
            csa_indexer_feature_planes_bytes(cfg, kv_tokens)
                + csa_indexer_pool_plane_bytes_per_slot(cfg, kv_tokens) * slots.max(1) as u64
        }
        _ => 0,
    }
}

/// Device bytes of the CSA indexer's per-layer `IndexerWeights` built at load (one per CSA layer): bf16 `k_norm` weight and
/// bias (`2 * head_dim` bf16 each), fp32 gate `ape` (`compress_ratio * head_dim` f32) and the fp32 rotary `inv_freq`
/// (`qk_rope_head_dim / 2` f32).
pub fn csa_indexer_weights_bytes(cfg: &BailingConfig) -> u64 {
    match &cfg.csa {
        Some(c) if cfg.is_csa() => {
            let d = c.head_dim as u64;
            let per_layer = 2 * d * 2 + (c.compress_ratio as u64 * d) * 4 + (cfg.mla.qk_rope_head_dim as u64 / 2) * 4;
            cfg.csa_layers().len() as u64 * per_layer
        }
        _ => 0,
    }
}

/// Alignment of every buffer carved from the shared prefill arena (mirrors `model::MIXER_ALIGN`).
pub const ARENA_ALIGN: usize = 256;

fn arena_align_up(v: usize) -> usize {
    (v + ARENA_ALIGN - 1) & !(ARENA_ALIGN - 1)
}

fn arena_place(off: &mut usize, size: usize) -> (usize, usize) {
    let at = *off;
    *off = arena_align_up(*off + size);
    (at, size)
}

/// One named buffer carved out of the shared prefill arena, at `offset` (bytes from the arena base, 256-aligned) with
/// `size` bytes. Buffers on different sides of a region intentionally share offsets (they are never live together).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaSlot {
    pub name: &'static str,
    pub offset: usize,
    pub size: usize,
}

/// Layout of the shared prefill arena of a CSA pack (`model::Scratch::prefill_arena`): two strictly disjoint regions
/// whose buffers alias within each region across mutually exclusive kernel phases.
///
/// - the **output region** (`output_bytes`), `max(kda outputs, MLA-exclusive outputs, dense FFN g/u/a)`: the mixer
///   projection outputs of a KDA layer (`qkv`, `f_out`, `g_out`), of an MLA/CSA layer (`q_a`, `q`, `kv`, and the
///   Gated-MLA intermediates when a Gated-MLA layer exists), and the dense FFN's `g`/`u`/`a` (written only after the
///   layer's mixer finished, or as the shared expert's scratch during a MoE layer);
/// - the **scratch region** (`scratch_bytes`), `max(moe prefill workspace, CSA attention work + indexer scratch,
///   KDA prefill record, decode attention split partials)`: the `ling_fmoe` prefill workspace (`moe_pws`, which is also
///   the E4M3 prefill arm's scratch for every dense projection and the dense FFN), the CSA attention work buffers
///   (`CsaWork` at `min(rows, MAX_ROWS)` rows) plus the indexer selection scratch, the one shared KDA prefill record,
///   and `ling_mla_attn::SPLIT_WS_BYTES` (decode/verify only). A projection kernel that writes the output region uses
///   `moe_pws` as its scratch at the same time, so the output and scratch regions stay disjoint; within the scratch
///   region the `moe_pws` lifetime (projections, dense FFN, MoE) never overlaps the KDA record (prep/window), the CSA
///   attention buffers (attention), or the decode-only split partials.
///
/// The `gated` mixer output (every layer writes it; read by the k-o projection and written while `CsaWork` is live) and
/// the KDA workspace stay standalone. `None` for a pack with no CSA layers, whose buffers remain standalone
/// allocations (byte-identical to the pre-arena layout).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillArenaLayout {
    pub output_bytes: usize,
    pub scratch_bytes: usize,
    /// `output_bytes + scratch_bytes`, the single `DevBuf` the runtime allocates.
    pub total_bytes: usize,
    pub slots: Vec<ArenaSlot>,
}

impl PrefillArenaLayout {
    /// The `(offset, size)` of the named carved buffer (panics when the name is not in this layout).
    pub fn slot(&self, name: &str) -> (usize, usize) {
        self.slots
            .iter()
            .find(|s| s.name == name)
            .map_or_else(|| panic!("prefill arena has no slot {name}"), |s| (s.offset, s.size))
    }
}

/// The shared prefill arena layout of a CSA pack at `rows` prefill rows, `None` for a non-CSA pack.
pub fn prefill_arena_layout(cfg: &BailingConfig, rows: usize) -> Option<PrefillArenaLayout> {
    if !cfg.is_csa() {
        return None;
    }
    let r = rows.max(1);
    let m = &cfg.mla;
    let c = cfg.csa.as_ref()?;
    let heads = m.heads;
    let nope = m.qk_nope_head_dim;
    let rope = m.qk_rope_head_dim;
    let latent = m.kv_lora_rank;
    let ih = c.n_heads;
    let d = c.head_dim;
    let ch = cfg.kda.channels();
    let dims = kda_dims(cfg);
    let csa_only = !cfg.has_mtp();
    let dense_w = cfg.ffn.dense_intermediate.max(cfg.hidden);
    let mut slots: Vec<ArenaSlot> = Vec::new();

    // Output region: three mutually exclusive sides, each carved from offset 0.
    let mut o = 0usize;
    let qkv = arena_place(&mut o, kda_qkv_prefill_bytes(cfg, r));
    let f_out = arena_place(&mut o, r * ch * 2);
    let g_out = arena_place(&mut o, r * ch * 2);
    let kda_end = o;
    let mut o = 0usize;
    let q_a = arena_place(&mut o, r * m.q_lora_rank.unwrap_or(0) * 2);
    let q = arena_place(&mut o, r * heads * m.qk_head_dim() * 2);
    let kv = arena_place(&mut o, r * m.kv_a_group_n() * 2);
    let r_gated = if csa_only { 0 } else { r };
    let q_lat = arena_place(&mut o, r_gated * heads * latent * 2);
    let q_rot = arena_place(&mut o, r_gated * heads * rope * 2);
    let o_lat = arena_place(&mut o, r_gated * heads * latent * 2);
    let mla_out = arena_place(&mut o, r_gated * heads * m.v_head_dim * 2);
    let mla_end = o;
    let mut o = 0usize;
    let g = arena_place(&mut o, r * dense_w * 2);
    let u = arena_place(&mut o, r * dense_w * 2);
    let a = arena_place(&mut o, r * dense_w * 2);
    let dense_end = o;
    let output_bytes = kda_end.max(mla_end).max(dense_end);
    for (name, (off, size)) in [
        ("qkv", qkv),
        ("f_out", f_out),
        ("g_out", g_out),
        ("q_a", q_a),
        ("q", q),
        ("kv", kv),
        ("q_lat", q_lat),
        ("q_rot", q_rot),
        ("o_lat", o_lat),
        ("mla_out", mla_out),
        ("g", g),
        ("u", u),
        ("a", a),
    ] {
        slots.push(ArenaSlot { name, offset: off, size });
    }

    // Scratch region (`base` = output_bytes, already 256-aligned): five mutually exclusive sides (`moe_pws`, the EXL3
    // prefill workspace, the capped CSA work + indexer scratch, the KDA prefill record and the decode split workspace).
    let base = output_bytes;
    let mut o = base;
    let moe = arena_place(&mut o, moe_prefill_workspace_bytes(cfg, r));
    let moe_end = o;
    let mut o = base;
    let prefill = arena_place(&mut o, exl3_prefill_workspace_bytes(cfg, r));
    let prefill_end = o;
    let mut o = base;
    let rc = csa_work_rows(r);
    let csa_names =
        ["csa.q_nope", "csa.q_rot", "csa.idx_q", "csa.wk_x", "csa.wkg_x", "csa.w_buf", "csa.q_lat", "csa.ctx", "csa.gate"];
    let csa_sizes = [
        rc * heads * nope * 2,
        rc * heads * rope * 2,
        rc * ih * d * 2,
        rc * d * 2,
        rc * d * 2,
        rc * ih * 4,
        rc * heads * latent * 2,
        rc * heads * latent * 2,
        rc * heads * 4,
    ];
    let s_stride = csa_arena_score_stride(cfg);
    let csa_scratch_names = ["csa.scores", "csa.indices", "csa.meta"];
    let csa_scratch_sizes = [rc * s_stride * 4, rc * gb_cuda::ling_csa::K_STRIDE * 4, rc * 2 * 4];
    for (i, name) in csa_names.iter().chain(csa_scratch_names.iter()).enumerate() {
        let size = if i < 9 { csa_sizes[i] } else { csa_scratch_sizes[i - 9] };
        let (off, size) = arena_place(&mut o, size);
        slots.push(ArenaSlot { name, offset: off, size });
    }
    let csa_end = o;
    let mut o = base;
    let rec = arena_place(&mut o, r * dims.record_bytes_per_row());
    let rec_end = o;
    let mut o = base;
    let attn = arena_place(&mut o, gb_cuda::ling_mla_attn::SPLIT_WS_BYTES);
    let attn_end = o;
    slots.push(ArenaSlot { name: "moe_pws", offset: moe.0, size: moe.1 });
    slots.push(ArenaSlot { name: "prefill_ws", offset: prefill.0, size: prefill.1 });
    slots.push(ArenaSlot { name: "kda_rec", offset: rec.0, size: rec.1 });
    slots.push(ArenaSlot { name: "attn_ws", offset: attn.0, size: attn.1 });
    let scratch_end = moe_end.max(prefill_end).max(csa_end).max(rec_end).max(attn_end);
    let scratch_bytes = scratch_end - base;
    let total_bytes = base + scratch_bytes;
    Some(PrefillArenaLayout { output_bytes, scratch_bytes, total_bytes, slots })
}

/// The priced contribution of each shared-arena item at `rows` rows, for a CSA pack (all zero for a non-CSA pack).
/// Contributions sum to the arena's `total_bytes` (with the `gated` mixer output priced separately by the caller):
/// each region's side byte counts are folded in a fixed order (output: KDA, MLA, dense; scratch: `moe_pws`, the
/// EXL3 prefill workspace, CSA,
/// KDA record, decode split workspace), so an item reports the bytes it adds beyond the earlier sides it aliases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaItemBytes {
    pub kda_qkv: u64,
    pub kda_fg: u64,
    pub mla_excl: u64,
    pub dense_mlp: u64,
    pub kda_record: u64,
    pub csa_work: u64,
    pub csa_indexer: u64,
    pub moe_prefill: u64,
    pub prefill_ws: u64,
    pub mla_split: u64,
}

fn arena_fill(contrib: u64, sizes: &[u64]) -> Vec<u64> {
    let mut rem = contrib;
    let mut vals = Vec::with_capacity(sizes.len());
    for &s in sizes {
        let v = rem.min(s);
        vals.push(v);
        rem -= v;
    }
    vals
}

/// Priced per-item bytes of the shared prefill arena of a CSA pack at `rows` rows (see [`ArenaItemBytes`]).
pub fn prefill_arena_items(cfg: &BailingConfig, rows: usize) -> ArenaItemBytes {
    let Some(l) = prefill_arena_layout(cfg, rows) else {
        return ArenaItemBytes::default();
    };
    let sz = |n: &str| l.slot(n).1 as u64;
    let sum = |v: &[u64]| v.iter().sum::<u64>();
    let mut out = ArenaItemBytes::default();
    // Output region: KDA outputs, MLA-exclusive outputs, dense g/u/a.
    let kda_sizes = [sz("qkv"), sz("f_out"), sz("g_out")];
    let mla_sizes = [sz("q_a"), sz("q"), sz("kv"), sz("q_lat"), sz("q_rot"), sz("o_lat"), sz("mla_out")];
    let dense_sizes = [sz("g"), sz("u"), sz("a")];
    let mut covered = 0u64;
    let kda_side = sum(&kda_sizes);
    let vals = arena_fill(kda_side.saturating_sub(covered), &kda_sizes);
    out.kda_qkv = vals[0];
    out.kda_fg = vals[1] + vals[2];
    covered = covered.max(kda_side);
    let mla_side = sum(&mla_sizes);
    let vals = arena_fill(mla_side.saturating_sub(covered), &mla_sizes);
    out.mla_excl = sum(&vals);
    covered = covered.max(mla_side);
    let dense_side = sum(&dense_sizes);
    let vals = arena_fill(dense_side.saturating_sub(covered), &dense_sizes);
    out.dense_mlp = sum(&vals);
    // Scratch region: moe_pws, exl3 prefill workspace, CSA work+scratch, KDA record, decode split workspace.
    let mut covered = 0u64;
    let moe_sizes = [sz("moe_pws")];
    let moe_side = sum(&moe_sizes);
    let vals = arena_fill(moe_side.saturating_sub(covered), &moe_sizes);
    out.moe_prefill = vals[0];
    covered = covered.max(moe_side);
    let pw_sizes = [sz("prefill_ws")];
    let pw_side = sum(&pw_sizes);
    let vals = arena_fill(pw_side.saturating_sub(covered), &pw_sizes);
    out.prefill_ws = vals[0];
    covered = covered.max(pw_side);
    let csa_sizes = [
        sz("csa.q_nope"),
        sz("csa.q_rot"),
        sz("csa.idx_q"),
        sz("csa.wk_x"),
        sz("csa.wkg_x"),
        sz("csa.w_buf"),
        sz("csa.q_lat"),
        sz("csa.ctx"),
        sz("csa.gate"),
        sz("csa.scores"),
        sz("csa.indices"),
        sz("csa.meta"),
    ];
    let csa_side = sum(&csa_sizes);
    let vals = arena_fill(csa_side.saturating_sub(covered), &csa_sizes);
    out.csa_work = sum(&vals[..9]);
    out.csa_indexer = sum(&vals[9..]);
    covered = covered.max(csa_side);
    let rec_sizes = [sz("kda_rec")];
    let rec_side = sum(&rec_sizes);
    let vals = arena_fill(rec_side.saturating_sub(covered), &rec_sizes);
    out.kda_record = vals[0];
    covered = covered.max(rec_side);
    let attn_side = sz("attn_ws");
    out.mla_split = attn_side.saturating_sub(covered);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub name: &'static str,
    /// Bytes, per slot / per page / per row / one-time by the item's class.
    pub bytes: u64,
}

/// What the backend is built for: the inputs every item's size depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocParams {
    pub slots: usize,
    /// Pages of the KV pool (`MemoryPlan::kv_blocks`).
    pub kv_blocks: usize,
    /// Rows of a prefill chunk.
    pub prefill_rows: usize,
    /// The MTP head drafts (its latent cache, tap rings and draft head are allocated).
    pub mtp: bool,
    /// The embedding table is read in place from its shard (no device copy: `load::embed_in_place`).
    pub embed_in_place: bool,
}

/// Every device allocation of the backend, by class (each item's bytes are for one unit of its class).
#[derive(Clone, Debug, Default)]
pub struct AllocPlan {
    pub per_slot: Vec<Item>,
    pub per_page: Vec<Item>,
    pub per_window_row: Vec<Item>,
    pub scratch: Vec<Item>,
    pub post_alloc: Vec<Item>,
}

impl AllocPlan {
    pub fn new(cfg: &BailingConfig, p: &AllocParams) -> Self {
        let dspark = p.mtp && cfg.dspark.is_some();
        Self {
            per_slot: Self::slot_items(cfg),
            per_page: Self::page_items(cfg, p.mtp),
            per_window_row: Self::window_row_items(cfg),
            scratch: Self::scratch_items_with(cfg, p.prefill_rows, dspark),
            post_alloc: Self::post_alloc_items(cfg, p.slots, p.kv_blocks, p.mtp, p.embed_in_place),
        }
    }

    /// Every item multiplied out for `p`: per slot times the slots, per page times the pages, per KDA record row times
    /// [`KDA_WINDOW_RECORD_ROWS`], the rest once. The names are unique.
    pub fn totals(&self, p: &AllocParams) -> Vec<(&'static str, u64)> {
        let times = |v: &[Item], n: usize| v.iter().map(move |i| (i.name, i.bytes * n as u64)).collect::<Vec<_>>();
        let mut out = times(&self.per_slot, p.slots);
        out.extend(times(&self.per_page, p.kv_blocks));
        out.extend(times(&self.per_window_row, KDA_WINDOW_RECORD_ROWS));
        out.extend(times(&self.scratch, 1));
        out.extend(times(&self.post_alloc, 1));
        out
    }

    pub fn total(&self, p: &AllocParams) -> u64 {
        self.totals(p).iter().map(|(_, b)| b).sum()
    }

    /// One slot's state: every KDA layer's two fp32 state buffers, three raw qkv rows of conv history and parity word.
    pub fn slot_items(cfg: &BailingConfig) -> Vec<Item> {
        let kda = cfg.kda_layers().len() as u64;
        vec![Item { name: "kda_pools", bytes: kda * kda_dims(cfg).slot_bytes() as u64 }]
    }

    /// One KV page of the MLA latent caches: the trunk layers', plus the MTP layer's when it drafts.
    pub fn page_items(cfg: &BailingConfig, mtp: bool) -> Vec<Item> {
        let caches = cfg.mla_layers().len() as u64 + u64::from(mtp);
        let block = mla_gated::MlaGatedCache::block_bytes(gb_cuda::exl3_linear::Dtype::BF16) as u64;
        vec![Item { name: "mla_cache", bytes: caches * block }]
    }

    /// One physical row of every KDA layer's decode/verify record. The records have `KDA_WINDOW_RECORD_ROWS` rows each.
    pub fn window_row_items(cfg: &BailingConfig) -> Vec<Item> {
        let kda = cfg.kda_layers().len() as u64;
        vec![Item { name: "kda_window_records", bytes: kda * kda_dims(cfg).record_bytes_per_row() as u64 }]
    }

    /// The EXL3 decode workspace, exposed here for the runtime and its sizing test to share exactly the same shapes.
    pub fn exl3_ws_bytes(cfg: &BailingConfig, rows: usize) -> usize {
        exl3_workspace_bytes(cfg, rows)
    }

    /// The direct-to-MMA prefill workspace, likewise shared with the runtime allocation.
    pub fn prefill_ws_bytes(cfg: &BailingConfig, rows: usize) -> usize {
        exl3_prefill_workspace_bytes(cfg, rows)
    }

    /// The KDA allocation total used by the runtime sizing unit test: all window records, one shared prefill record and one workspace.
    pub fn kda_items(cfg: &BailingConfig, chunk: usize) -> Vec<Item> {
        let layers = cfg.kda_layers().len() as u64;
        let per_row = kda_dims(cfg).record_bytes_per_row() as u64;
        vec![
            Item { name: "kda_window_recs", bytes: layers * KDA_WINDOW_RECORD_ROWS as u64 * per_row },
            Item { name: "kda_prefill_rec", bytes: chunk as u64 * per_row },
            Item { name: "kda_ws", bytes: chunk as u64 * kda_workspace_bytes_per_row(cfg) as u64 },
        ]
    }

    /// Every activation and workspace buffer of a forward, sized for a prefill chunk of `chunk` rows, plus the shared
    /// prefill KDA record and workspace. Decode/verify records are separate `per_window_row` items, not double-counted here.
    pub fn scratch_items(cfg: &BailingConfig, chunk: usize) -> Vec<Item> {
        Self::scratch_items_with(cfg, chunk, false)
    }

    /// As [`AllocPlan::scratch_items`], with the DSpark draft's block scratch when `dspark` is set (the speculating run).
    pub fn scratch_items_with(cfg: &BailingConfig, chunk: usize, dspark: bool) -> Vec<Item> {
        let r = chunk as u64;
        let rw = WINDOW_ROWS as u64;
        let h = cfg.hidden as u64;
        let ch = cfg.kda.channels() as u64;
        let m = &cfg.mla;
        let ffn = &cfg.ffn;
        let heads = m.heads as u64;
        let e = ffn.routed_experts;
        let topk = ffn.experts_per_token;
        let d = kda_dims(cfg);
        // A CSA pack's MLA layers run the absorbed CSA attention out of `CsaWork`/`Scratch` and never the Gated-MLA
        // `mla_gated` path, so `q_lat`, `o_lat`, `q_rot` and `mla_out` are unused unless a Gated-MLA MTP layer exists.
        let csa_only = cfg.is_csa() && !cfg.has_mtp();
        let mla_elems = m.q_lora_rank.unwrap_or(0) as u64
            + heads * m.qk_head_dim() as u64
            + m.kv_a_group_n() as u64
            + if csa_only {
                0
            } else {
                2 * heads * m.kv_lora_rank as u64 + heads * m.qk_rope_head_dim as u64 + heads * m.v_head_dim as u64
            }
            + (heads * m.v_head_dim as u64).max(ch);
        let sc = |name, bytes: u64| Item { name, bytes };
        // On a CSA pack every prefill scratch buffer that is never live with another is aliased in the shared
        // `prefill_arena` (`prefill_arena_items` prices each item's contribution over the sides it shares bytes with):
        // the output region holds the KDA/MLA/dense-FFN outputs, the scratch region the MoE workspace, the CSA work +
        // indexer scratch, the KDA prefill record and the decode split partials. A non-CSA pack keeps the pre-arena
        // layout byte for byte.
        let builtin_mla_acts = r * 2 * mla_elems;
        let builtin_dense_mlp = dense_mlp_shared_bytes(cfg, chunk);
        let (kda_rec, kda_qkv, kda_fg, mla_acts, dense_mlp, moe_prefill, prefill_ws, mla_split, csa_indexer, csa_work) =
            if cfg.is_csa() {
                let a = prefill_arena_items(cfg, chunk);
                let gated = r * (heads * m.v_head_dim as u64).max(ch) * 2;
                (
                    a.kda_record,
                    a.kda_qkv,
                    a.kda_fg,
                    a.mla_excl + gated,
                    a.dense_mlp,
                    a.moe_prefill,
                    a.prefill_ws,
                    a.mla_split,
                    a.csa_indexer,
                    a.csa_work,
                )
            } else {
                let (rec, qkv, fg) = kda_prefill_shared_items(cfg, chunk);
                (
                    rec,
                    qkv,
                    fg,
                    builtin_mla_acts,
                    builtin_dense_mlp,
                    moe_prefill_workspace_bytes(cfg, chunk) as u64,
                    exl3_prefill_workspace_bytes(cfg, chunk) as u64,
                    gb_cuda::ling_mla_attn::SPLIT_WS_BYTES as u64,
                    csa_indexer_workspace_bytes(cfg),
                    csa_work_scratch_bytes(cfg, chunk),
                )
            };
        vec![
            sc("kda_prefill_record", kda_rec),
            sc("kda_workspace", r * kda::Workspace::bytes_per_row(d) as u64),
            sc("row_arrays", r * 4 * 3 + (r + 1) * 4 + r * 4 * 2),
            sc("hidden", 3 * r * h * 2),
            // the KDA qkv projection: bf16 [rows, 3 * channels] from a P2 prefill chunk, f32 from a window and from a
            // P1 prefill chunk (the row-invariant decode path), so the f32 branch is chunk-sized, not window-sized
            sc("kda_qkv", kda_qkv),
            sc("kda_fg", kda_fg),
            sc("mla_acts", mla_acts),
            // The dense MLP's gate, up and SwiGLU outputs, bf16 [rows, intermediate] each; on a CSA pack they share
            // the mixer arena (the FFN only runs after the layer's mixer finished).
            sc("dense_mlp", dense_mlp),
            // Ling's router is fp32; the shared gate and MoE output are bf16.
            sc("moe_acts", r * e as u64 * 4 + r * 2 + r * h * 2),
            sc(
                "moe_window_workspace",
                fmoe::workspace_bytes(WINDOW_ROWS, topk, cfg.hidden, ffn.moe_intermediate, moe_kc(cfg.hidden)) as u64,
            ),
            sc("moe_prefill_workspace", moe_prefill),
            sc("logits", rw * cfg.vocab as u64 * 2),
            sc(
                "topk",
                rw * MAX_CANDIDATES as u64 * 4 * 2
                    + gb_cuda::ling_kda_proj_fused::topk_workspace_bytes(WINDOW_ROWS, cfg.vocab, MAX_CANDIDATES) as u64,
            ),
            sc("exl3_workspace", exl3_workspace_bytes(cfg, WINDOW_ROWS) as u64),
            // the next sub-layer's fused input rotations (three f16 [rows, hidden] buffers at the decode window size)
            // plus a fixed 1024-byte tail of self-resetting per-block counters (the fused dense gate/up epilogue's
            // per-128-column-col silu-rotation counters and the P2 prefill fused chunk kernel's per-head counters)
            sc("prerot_workspace", 3 * rw * h * 2 + 1024),
            sc("exl3_prefill_workspace", prefill_ws),
            // the split-key decode attention's fp32 partials: fixed size, whatever the rows, the context or the chunk
            sc("mla_split_workspace", mla_split),
            // e_next and the two single-row registers (e_next only exists when the pack ships a trunk MTP layer).
            sc("mtp_acts", if cfg.has_mtp() { r * h * 2 + 2 * h * 2 } else { 2 * h * 2 }),
            // the VL variant's per-call rope rows: a cos and a sin row of 32 pairs per chunk row, f32 (`rope.rs`; the rows
            // are rebuilt for every call, so they scale with the chunk and never with the pool)
            sc("rope_rows", if cfg.mrope_section.is_some() { r * (mla_gated::ROPE_DIM / 2) as u64 * 4 * 2 } else { 0 }),
            // the Ling-3.3 CSA indexer's pooled-KV scoring workspace (one shared buffer set sized by max_positions,
            // not by the prefill chunk; see `csa_indexer_workspace_bytes`)
            sc("csa_indexer_workspace", csa_indexer),
            // the Ling-3.3 CSA attention work buffers (`CsaWork`), capped at `ling_csa::MAX_ROWS` rows and aliased in
            // the shared scratch region
            sc("csa_work_scratch", csa_work),
            // the DSpark draft's block / Markov / confidence scratch when the run speculates with it
            sc("dspark_scratch", if dspark { cfg.dspark.as_ref().map_or(0, dspark_scratch_bytes) } else { 0 }),
        ]
    }

    /// What the backend allocates after the plan that the memory profile does not count. A flat pack's position tables scale with
    /// the pool (`[max_context][32]`, cos and sin); a VL pack has none (its rows are per call, see [`scratch_items`]).
    pub fn post_alloc_items(cfg: &BailingConfig, slots: usize, kv_blocks: usize, mtp: bool, embed_in_place: bool) -> Vec<Item> {
        let h = cfg.hidden as u64;
        let ch = cfg.kda.channels() as u64;
        let sc = |name, bytes: u64| Item { name, bytes };
        let tokens = (kv_blocks.max(1) * mla_gated::BLOCK_TOKENS) as u64;
        let nex = cfg.ffn.routed_experts as u64 + 1;
        let moe_layers = cfg.moe_layers().len() as u64 + u64::from(cfg.has_mtp());
        let mut v = vec![
            sc("embedding_table", if embed_in_place { 0 } else { cfg.vocab as u64 * h * 2 }),
            sc("rope_tables", if cfg.mrope_section.is_some() { 0 } else { tokens * (mla_gated::ROPE_DIM / 2) as u64 * 4 * 2 }),
            sc("block_table", ((slots.max(1) * kv_blocks.max(1)) as u64 * 4).max(4)),
            sc("kda_dummies", 2 * 128 * h * 2 + 2 * ch * 128 * 2),
            sc("expert_tables", moe_layers * (9 * nex * 8 + nex * 3 * 4)),
            // the Ling-3.3 CSA indexer's per-layer weights (built once at load, one per CSA layer)
            sc("csa_indexer_weights", csa_indexer_weights_bytes(cfg)),
            // the CSA indexer's per-slot full-context pooled-key planes (`IndexerPlanes::pool`): the runtime allocates
            // `slots x score_stride(max_context)` per CSA layer while the KV layout prices only ONE shared `indexer_k`
            // plane. Zero for a non-CSA pack or one slot (the named item is omitted then so ling31/32 plans stay byte-identical).
            sc("csa_indexer_pool_slots", csa_indexer_pool_slots_bytes(cfg, slots, tokens as usize)),
        ];
        if v.last().is_some_and(|i| i.name == "csa_indexer_pool_slots" && i.bytes == 0) {
            v.pop();
        }
        // the CSA indexer's slots-independent paged feature planes (`wk` + `wkg`): omitted when zero so a non-CSA pack
        // (Ling-3.1 / Ling-3.2) keeps its plan byte-identical.
        let feature_planes = csa_indexer_feature_planes_bytes(cfg, tokens as usize);
        if feature_planes > 0 {
            v.push(sc("csa_indexer_feature_planes", feature_planes));
        }
        // `mtp` here means "speculating": the trunk MTP head's own rings/head are priced only when the pack really has an
        // MTP layer, while a DSpark draft (external, no trunk NextN layer on Ling-3.3) is priced whenever the pack ships
        // `dspark_config`. Ling-3.3 has `has_mtp() == false` and `dspark.is_some()`, so keying DSpark on `mtp` alone
        // silently dropped its state at `--slots 4` (the Wave-11 tap-ring OOM).
        if mtp && cfg.has_mtp() {
            let strips: u64 = draft_head_strips(cfg).iter().map(|&(lo, hi)| (hi - lo) as u64).sum();
            let cols = strips * 128;
            let bits = cfg.lm_head_bits;
            let head = (h / 16) * strips * 64 * bits as u64 * 4 + h * 2 + cols * 2;
            let ws = linear_workspace_bytes(1, cfg.hidden, cols as usize, bits) as u64;
            v.extend([sc("mtp_tap_rings", slots as u64 * CAP_TAPS as u64 * h * 2), sc("mtp_draft_head", head + cols * 2 + ws)]);
        }
        if mtp {
            if let Some(d) = &cfg.dspark {
                // the DSpark draft's per-slot SWA-2048 K/V plus the target tap rings at `target_layer_ids` and its block scratch
                v.push(sc("dspark_state", slots as u64 * dspark_state_bytes_per_slot(d)));
                v.push(sc("dspark_post_scratch", dspark_scratch_bytes(d)));
                // decode/verify tap staging: one WINDOW_ROWS x hidden bf16 buffer per target tap layer (fixed offset copies
                // inside the captured trunk graph; the live-position scatter runs after the graph launch)
                v.push(sc("dspark_tap_stage", d.target_layer_ids.len() as u64 * WINDOW_ROWS as u64 * h * 2));
                // the opt-in restricted-prefix head of the draft (`REXL3_DSPARK_SUBHEAD`): its copies of the kept strips
                // of `lm_head` (trellis + suh + svh); 0 while the switch is off (the full head runs)
                let sub = subhead_bytes(cfg);
                v.push(sc("dspark_subhead", sub));
            }
        }
        v
    }
}

/// Bytes of one `kda::Workspace` row (`Workspace::bytes_per_row`: q/k/z f32, v/y f16, fa/ga f32 at the low-rank width).
pub fn kda_workspace_bytes_per_row(cfg: &BailingConfig) -> usize {
    kda::Workspace::bytes_per_row(kda_dims(cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = include_str!("../../../../../testdata/ling31/config.json");

    fn real() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(REAL).unwrap()).unwrap()
    }

    #[test]
    fn slot_bytes_match_the_kda_pools() {
        let cfg = real();
        let sum: u64 = AllocPlan::slot_items(&cfg).iter().map(|i| i.bytes).sum();
        let layer = 2 * 64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2 + 4;
        assert_eq!(layer, 8_536_068);
        assert_eq!(sum, 63 * layer);
        assert_eq!(sum, 537_772_284);
    }

    #[test]
    fn the_prefill_chunk_clamps_and_snaps_to_the_kda_grid() {
        assert_eq!(prefill_chunk_for(4096), 4096);
        assert_eq!(prefill_chunk_for(2048), 2048);
        assert_eq!(prefill_chunk_for(0), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_for(1), MIN_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_for(2063), 2048);
        assert_eq!(prefill_chunk_for(1040), 1040);
        assert_eq!(prefill_chunk_for(1033), 1024);
        assert_eq!(prefill_chunk_for(usize::MAX), HARD_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_for(8192), 8192, "an operator ceiling of 8192 is honored");
        assert_eq!(prefill_chunk_for(8192 + 4096), HARD_PREFILL_CHUNK);
        for r in [128, 129, 511, 512, 2047, 2048, 4096, 8192] {
            assert_eq!(prefill_chunk_for(r) % PREFILL_ALIGN, 0, "{r}");
        }
    }

    #[test]
    fn a_window_row_is_every_kda_layers_record() {
        let cfg = real();
        let row: u64 = AllocPlan::window_row_items(&cfg).iter().map(|i| i.bytes).sum();
        assert_eq!(row, 63 * (3 * 8192 * 2 + 8192 * 4 + 64 * 4));
        assert_eq!(row * KDA_WINDOW_RECORD_ROWS as u64 >> 20, 631);
    }

    #[test]
    fn the_shared_prefill_record_replaces_63_of_them() {
        let cfg = real();
        let per_row = cfg.kda_record_bytes_per_row_per_layer();
        let old = 63 * 512 * per_row;
        let items = AllocPlan::kda_items(&cfg, 2048);
        assert_eq!(items.iter().find(|i| i.name == "kda_window_recs").unwrap().bytes, 63 * 128 * per_row);
        assert_eq!(items.iter().find(|i| i.name == "kda_prefill_rec").unwrap().bytes, 2048 * per_row);
        let saved = old - (63 * 128 + 2048) * per_row;
        assert!(saved > 1 << 30, "the record change reclaims {saved} bytes");
        assert_eq!(items.iter().find(|i| i.name == "kda_ws").unwrap().bytes, 2048 * kda_workspace_bytes_per_row(&cfg) as u64);
    }

    #[test]
    fn the_prefill_scratch_matches_the_optimized_runtime_layout() {
        let cfg = real();
        let get = |v: &[Item], n: &str| v.iter().find(|i| i.name == n).unwrap().bytes;
        let s = AllocPlan::scratch_items(&cfg, 512);
        let per_layer_row = AllocPlan::window_row_items(&cfg)[0].bytes / 63;
        assert_eq!(get(&s, "kda_prefill_record"), 512 * per_layer_row);
        assert_eq!(get(&s, "kda_qkv"), 512 * 3 * 8192 * 2);
        assert_eq!(get(&AllocPlan::scratch_items(&cfg, 128), "kda_qkv"), 128 * 3 * 8192 * 2);
        assert_eq!(get(&s, "dense_mlp"), 3 * 512 * 10_240 * 2);
        assert!(s.iter().find(|i| i.name == "recon_scratch").is_none());
    }

    #[test]
    fn scratch_is_bounded() {
        let cfg = real();
        let sum: u64 = AllocPlan::scratch_items(&cfg, 2048).iter().map(|i| i.bytes).sum();
        assert!(sum < 4 << 30, "scratch {} MiB", sum >> 20);
    }

    #[test]
    fn the_workspace_sizing_fns_match_the_forward_sites() {
        let cfg = real();
        assert_eq!(AllocPlan::exl3_ws_bytes(&cfg, 64), crate::families::bailing_moe_v3::model::exl3_ws_bytes(&cfg, 64));
        assert_eq!(AllocPlan::prefill_ws_bytes(&cfg, 2048), crate::families::bailing_moe_v3::model::prefill_ws_bytes(&cfg, 2048));
    }

    /// Bug 2 (the decode window's `CUDA error 1`): Ling-3.2-Air's KDA f/g pair splits K (4096 channels, SK = 4), so its split
    /// partials are part of the decode workspace. The Ling-3.1 workspace is unchanged (its pair needs no more than the triple).
    #[test]
    fn the_decode_workspace_holds_the_kda_pair_split_partials() {
        let vl = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling32_air/config.json")).unwrap(),
        )
        .unwrap();
        let ch = vl.kda.channels();
        let pair = gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(WINDOW_ROWS, vl.hidden, ch, ch);
        // the sizes come from the CUDA kernels' planners; the no-CUDA stub reports 0 everywhere, so the comparison runs on CUDA builds
        if pair > 0 {
            assert!(
                pair > gb_cuda::ling_kda_proj_fused::workspace_bytes(WINDOW_ROWS, vl.hidden),
                "the split partials add to the pair"
            );
        }
        assert!(AllocPlan::exl3_ws_bytes(&vl, WINDOW_ROWS) >= pair);
        // `origin/main`'s Ling-3.1 figure, exactly: main sized the decode workspace as
        // `lin.max(fused)` with `lin` the widest trunk linear (the `lm_head`, 9,699,328 B) and `fused` only the KDA f/g triple's
        // rotation buffers plus the *LoRA* MLA q_a/kv_a pair's split partials -- there was no distinct KDA f/g pair term. The
        // head adds one, so the assertion computes main's number here and requires equality: the new term must add 0 bytes to
        // Ling-3.1 (its pair partials fit inside the triple's workspace). Comparing against the triple alone (1,572,864 B) would
        // be wrong: `lin` is the max, not `fused`.
        let flat = real();
        let fch = flat.kda.channels();
        let h = flat.hidden;
        let m = &flat.mla;
        let ffn = &flat.ffn;
        let rank = m.q_lora_rank.expect("a LoRA MLA pack");
        let main_shapes: [(usize, usize, usize); 10] = [
            (h, 3 * fch, 4),
            (h, fch, 4),
            (fch, h, 5),
            (h, rank, 5),
            (rank, m.q_out(), 4),
            (h, m.kv_a_group_n(), 5),
            (m.heads * m.v_head_dim, h, 5),
            (h, ffn.dense_intermediate, 4),
            (ffn.dense_intermediate, h, 4),
            (h, flat.vocab, 6),
        ];
        let main_lin =
            main_shapes.into_iter().map(|(k, n, bits)| linear_workspace_bytes(WINDOW_ROWS, k, n, bits)).max().unwrap_or(0);
        let main_fused = gb_cuda::ling_kda_proj_fused::workspace_bytes(WINDOW_ROWS, h)
            .max(gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(WINDOW_ROWS, h, rank, m.kv_a_group_n()));
        let main_ws = main_lin.max(main_fused);
        assert_eq!(
            AllocPlan::exl3_ws_bytes(&flat, WINDOW_ROWS),
            main_ws,
            "the Ling-3.1 decode workspace is main's (the KDA f/g pair term adds 0 bytes)"
        );
        assert!(
            AllocPlan::exl3_ws_bytes(&flat, WINDOW_ROWS)
                >= gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(WINDOW_ROWS, h, fch, fch),
            "the pair's split partials fit the shipped workspace"
        );
    }

    #[test]
    fn the_after_plan_items_by_hand() {
        let cfg = real();
        let get = |v: &[Item], n: &str| v.iter().find(|i| i.name == n).map(|i| i.bytes);
        let v = AllocPlan::post_alloc_items(&cfg, 1, 129, true, true);
        assert_eq!(get(&v, "embedding_table"), Some(0));
        assert_eq!(get(&AllocPlan::post_alloc_items(&cfg, 1, 129, true, false), "embedding_table"), Some(157_184 * 4096 * 2));
        assert_eq!(get(&v, "rope_tables"), Some(129 * 256 * 32 * 4 * 2));
        assert_eq!(get(&v, "block_table"), Some(129 * 4));
        assert_eq!(get(&v, "mtp_tap_rings"), Some(8192 * 4096 * 2));
        assert_eq!(get(&v, "expert_tables"), Some(69 * (9 * 513 * 8 + 513 * 12)));
        assert_eq!(draft_head_strips(&cfg).iter().map(|&(lo, hi)| hi - lo).sum::<usize>(), 555);
        let head = get(&v, "mtp_draft_head").unwrap();
        assert!(head >= 256 * 555 * 64 * 6 * 4, "{head}");
        assert!(get(&AllocPlan::post_alloc_items(&cfg, 1, 129, false, true), "mtp_draft_head").is_none());
    }

    #[test]
    fn the_vl_rope_rows_are_chunk_sized_and_the_vl_pack_builds_no_position_table() {
        let vl = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling32_air/config.json")).unwrap(),
        )
        .unwrap();
        assert!(vl.mrope_section.is_some(), "the Ling-3.2 testdata is a VL pack");
        let get = |v: &[Item], n: &str| v.iter().find(|i| i.name == n).unwrap().bytes;
        // the row tables scale with the chunk (2 tables of 32 f32 per row) and are not priced per pool token
        assert_eq!(get(&AllocPlan::scratch_items(&vl, 2048), "rope_rows"), 2048 * 32 * 4 * 2);
        assert_eq!(get(&AllocPlan::post_alloc_items(&vl, 1, 129, false, true), "rope_tables"), 0);
        assert_eq!(get(&AllocPlan::post_alloc_items(&vl, 1, 4096, false, true), "rope_tables"), 0, "no page scaling either");
        // the flat pack keeps its position tables (per pool token) and has no row tables
        let flat = real();
        assert_eq!(get(&AllocPlan::scratch_items(&flat, 2048), "rope_rows"), 0);
        assert_eq!(get(&AllocPlan::post_alloc_items(&flat, 1, 129, false, true), "rope_tables"), 129 * 256 * 32 * 4 * 2);
    }

    #[test]
    fn a_csa_packs_mla_acts_omit_the_unused_gated_mla_buffers() {
        let c =
            BailingConfig::from_json(&serde_json::from_str(include_str!("../../../../../testdata/ling33/config.json")).unwrap())
                .unwrap();
        assert!(c.is_csa() && !c.has_mtp(), "the Ling-3.3 pack is CSA with no Gated-MLA MTP layer");
        let get = |cfg: &BailingConfig, rows: usize| {
            AllocPlan::scratch_items(cfg, rows).into_iter().find(|i| i.name == "mla_acts").unwrap().bytes
        };
        let m = &c.mla;
        let heads = m.heads as u64;
        let ch = c.kda.channels() as u64;
        // q_lat/q_rot/o_lat/mla_out are not allocated for a CSA pack with no Gated-MLA layer
        let layout = prefill_arena_layout(&c, 4096).unwrap();
        for n in ["q_lat", "q_rot", "o_lat", "mla_out"] {
            assert_eq!(layout.slot(n).1, 0, "{n} is not priced for a CSA pack");
        }
        for n in ["q_a", "q", "kv"] {
            assert!(layout.slot(n).1 > 0, "{n} is priced for a CSA pack");
        }
        // At chunk 4096 the arena's output region is dominated by the KDA qkv/fg side, so the exclusive MLA buffers
        // are covered and only the standalone `gated` mixer output is priced as `mla_acts`.
        let gated = 4096u64 * 2 * (heads * m.v_head_dim as u64).max(ch);
        assert_eq!(get(&c, 4096), gated);
        // a Gated-MLA MTP layer on the same pack keeps the four Gated-MLA buffers allocated
        let mut with_mtp = c.clone();
        with_mtp.mtp = c.layers[..1].to_vec();
        let lm = prefill_arena_layout(&with_mtp, 4096).unwrap();
        for n in ["q_lat", "q_rot", "o_lat", "mla_out"] {
            assert!(lm.slot(n).1 > 0, "a Gated-MLA MTP layer keeps {n}");
        }
        // a non-CSA pack (Ling-3.1) keeps its full eight-buffer `mla_acts`
        let l31 = real();
        assert!(!l31.is_csa());
        // the Gated-MLA intermediates are priced in the arena's output region: the MLA side dominates the KDA qkv/fg
        // side at chunk 4096, so `mla_acts` is the MLA excess over that side plus the standalone gated output.
        let kda_side = kda_qkv_prefill_bytes(&with_mtp, 4096) as u64 + 4096u64 * (2 * ch * 2);
        let mla_side = lm.output_bytes as u64;
        let expected = mla_side.saturating_sub(kda_side) + gated;
        assert_eq!(get(&with_mtp, 4096), expected, "a Gated-MLA MTP layer keeps the gated-MLA buffers priced");
        assert!(get(&with_mtp, 4096) > gated + (200 << 20));
        assert!(gated < expected);
        let _ = get(&l31, 512);
    }

    /// The Ling-3.3 CSA pack aliases every prefill scratch buffer that is never live with another in one shared arena
    /// (`prefill_arena_layout`): two disjoint regions (outputs, scratch), each `max` over its mutually exclusive sides.
    /// The `CsaWork` buffers are capped at the prefill slice (`csa_work_rows`: 128 rows by default — L2-resident, ~20 MiB
    /// — and up to 512 rows only under the `REXL3_LING_CSA_PREFILL_SLICE` opt-in), the KDA prefill record and the CSA
    /// work/scratch alias `moe_pws`, and the decode split partials alias it too (and the EXL3 prefill workspace aliases
    /// `moe_pws` in the scratch region). Chunk 4096 stub scratch drops from 2.43 GiB to ~1.45 GiB (the pre-arena 2.43
    /// GiB layout).
    #[test]
    fn a_csa_pack_shares_the_prefill_arena_between_disjoint_buffers() {
        let c =
            BailingConfig::from_json(&serde_json::from_str(include_str!("../../../../../testdata/ling33/config.json")).unwrap())
                .unwrap();
        assert!(c.is_csa());
        let chunk = 4096usize;
        let layout = prefill_arena_layout(&c, chunk).unwrap();
        let get = |items: &[Item], n: &str| items.iter().find(|i| i.name == n).unwrap().bytes;
        // output region: KDA outputs, MLA-exclusive outputs and dense FFN buffers alias from offset 0
        for n in ["qkv", "q_a", "g"] {
            assert_eq!(layout.slot(n).0, 0, "{n} starts the output region");
        }
        // scratch region: moe_pws, the exl3 prefill workspace, CSA work, the KDA prefill record and the decode split
        // workspace alias at `output_bytes` (the two regions themselves are strictly disjoint)
        for n in ["moe_pws", "prefill_ws", "csa.q_nope", "kda_rec", "attn_ws"] {
            assert_eq!(layout.slot(n).0, layout.output_bytes, "{n} starts the scratch region");
        }
        assert_eq!(
            layout.slot("prefill_ws").1,
            exl3_prefill_workspace_bytes(&c, chunk),
            "prefill_ws is carved at its own size inside the scratch region"
        );
        assert!(layout.slot("csa.scores").0 > layout.output_bytes, "the indexer scratch follows CsaWork in the CSA side");
        for s in &layout.slots {
            assert_eq!(s.offset % ARENA_ALIGN, 0, "{}: 256-aligned", s.name);
            if s.offset < layout.output_bytes {
                assert!(s.offset + s.size <= layout.output_bytes, "{} overflows the output region", s.name);
            } else {
                assert!(s.offset >= layout.output_bytes && s.offset + s.size <= layout.total_bytes, "{} overflows", s.name);
            }
        }
        // CsaWork is capped at the prefill slice (`csa_work_rows(chunk)`): the 128-row L2-resident default at every
        // chunk (chunk 4096 included), and a wider slice only when `REXL3_LING_CSA_PREFILL_SLICE` explicitly asks.
        let slice = csa_work_rows(chunk);
        assert_eq!(slice, 128);
        let csa_work = csa_work_scratch_bytes(&c, chunk);
        assert_eq!(csa_work, gb_cuda::ling_csa::CsaWork::planned_bytes(slice));
        assert!(csa_work < 32 << 20, "CsaWork at 128 rows: {csa_work} B");
        // Multi-slot chunks (`--slots 2` chunk 1024, `--slots 4` chunk 512) keep the 128-row slice: zero extra VRAM.
        for narrow in [512usize, 1024, 1536] {
            assert_eq!(csa_work_rows(narrow), 128);
            assert_eq!(csa_work_scratch_bytes(&c, narrow), 128 * (csa_work / slice as u64));
            let ln = prefill_arena_layout(&c, narrow).unwrap();
            assert_eq!(
                ln.slot("csa.scores").1,
                128 * csa_arena_score_stride(&c) * 4,
                "narrow chunk indexer scores stay at 128 rows"
            );
        }
        // The env override parser clamps to 128..=default and ignores garbage (pure parser, independent of the env var).
        assert_eq!(parse_csa_prefill_slice(None, slice), slice);
        assert_eq!(parse_csa_prefill_slice(Some("128"), slice), 128);
        assert_eq!(parse_csa_prefill_slice(Some(" 256 "), slice), slice);
        assert_eq!(parse_csa_prefill_slice(Some("4096"), slice), slice);
        assert_eq!(parse_csa_prefill_slice(Some("1"), slice), 128);
        assert_eq!(parse_csa_prefill_slice(Some("bogus"), slice), slice);
        // With a 512-row cap the same parser accepts the 256/512 opt-ins the env var can request.
        assert_eq!(parse_csa_prefill_slice(None, gb_cuda::ling_csa::MAX_ROWS), gb_cuda::ling_csa::MAX_ROWS);
        assert_eq!(parse_csa_prefill_slice(Some("256"), gb_cuda::ling_csa::MAX_ROWS), 256);
        assert_eq!(parse_csa_prefill_slice(Some("4096"), gb_cuda::ling_csa::MAX_ROWS), gb_cuda::ling_csa::MAX_ROWS);
        assert_eq!(parse_csa_prefill_slice(Some("1"), gb_cuda::ling_csa::MAX_ROWS), 128);
        // the priced contributions sum to each region byte for byte
        let a = prefill_arena_items(&c, chunk);
        assert_eq!(a.kda_qkv + a.kda_fg + a.mla_excl + a.dense_mlp, layout.output_bytes as u64);
        assert_eq!(
            a.moe_prefill + a.prefill_ws + a.csa_work + a.csa_indexer + a.kda_record + a.mla_split,
            layout.scratch_bytes as u64
        );
        let items = AllocPlan::scratch_items(&c, chunk);
        let r = chunk as u64;
        let ch = c.kda.channels() as u64;
        let heads = c.mla.heads as u64;
        let gated = r * 2 * (heads * c.mla.v_head_dim as u64).max(ch);
        assert_eq!(get(&items, "kda_qkv"), r * 3 * ch * 2);
        assert_eq!(get(&items, "kda_fg"), 2 * r * ch * 2);
        assert_eq!(get(&items, "mla_acts"), gated);
        assert_eq!(get(&items, "dense_mlp"), 0, "dense FFN buffers alias the output region");
        assert_eq!(get(&items, "moe_prefill_workspace"), moe_prefill_workspace_bytes(&c, chunk) as u64);
        assert_eq!(
            get(&items, "moe_prefill_workspace"),
            gb_cuda::ling_fmoe::prefill_fp8_workspace_bytes(
                chunk,
                c.ffn.experts_per_token,
                c.ffn.routed_experts,
                c.hidden,
                c.ffn.moe_intermediate,
            )
            .max(
                [
                    (c.hidden, 3 * c.kda.channels()),
                    (c.hidden, c.kda.channels()),
                    (c.kda.channels(), c.hidden),
                    (c.hidden, c.mla.q_lora_rank.unwrap_or(c.hidden)),
                    (c.hidden, c.mla.q_out()),
                    (c.mla.q_lora_rank.unwrap_or(c.hidden), c.mla.q_out()),
                    (c.hidden, c.mla.kv_a_group_n()),
                    (c.mla.heads * c.mla.v_head_dim, c.hidden),
                    (c.hidden, c.ffn.dense_intermediate),
                    (c.ffn.dense_intermediate, c.hidden),
                ]
                .into_iter()
                .map(|(k, n)| gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(chunk, k, n))
                .max()
                .unwrap_or(0)
            ) as u64,
            "moe_pws is the compact ling_fmoe FP8 workspace (or the widest dense fp8 scratch floor)"
        );
        assert_eq!(get(&items, "exl3_prefill_workspace"), a.prefill_ws, "prefill_ws aliases moe_pws in the scratch region");
        assert_eq!(get(&items, "kda_prefill_record"), 0, "the prefill record aliases moe_pws");
        assert_eq!(get(&items, "csa_work_scratch"), 0, "CsaWork aliases moe_pws");
        assert_eq!(get(&items, "csa_indexer_workspace"), 0, "the indexer scratch aliases moe_pws");
        assert_eq!(get(&items, "mla_split_workspace"), 0, "decode-split partials alias moe_pws");
        let sum: u64 = items.iter().map(|i| i.bytes).sum();
        assert!(sum <= 2_050 << 20, "chunk 4096 scratch is {} MiB (pre-arena was 2488 MiB)", sum >> 20);
        // the arena layout itself is bounded the same way
        assert!(layout.total_bytes <= 1_300 << 20, "arena {} MiB", layout.total_bytes >> 20);
        // a non-CSA pack is byte-identical to the pre-arena layout (no arena to share with)
        let l31 = real();
        assert!(prefill_arena_layout(&l31, 512).is_none());
        let s31 = AllocPlan::scratch_items(&l31, 512);
        let g31 = |n: &str| get(&s31, n);
        assert_eq!(g31("kda_prefill_record"), 512 * kda_dims(&l31).record_bytes_per_row() as u64);
        assert_eq!(g31("kda_qkv"), 512 * 3 * 8192 * 2);
        assert_eq!(g31("csa_work_scratch"), 0);
        assert_eq!(g31("csa_indexer_workspace"), 0);
        assert_eq!(g31("mla_split_workspace"), gb_cuda::ling_mla_attn::SPLIT_WS_BYTES as u64);
    }

    /// `--prefill-chunk 8192` at the full 262,144-token window + VLM + DSpark on 1x DGX Spark (121.68 GiB usable,
    /// 105.6 GiB Ling-3.3-Flash-1.60bpw pack, 2.0 GiB boot overhead, 1.0 GiB floor): the shared prefill arena keeps the
    /// plan with >= 1.0 GiB spare, and the default ceiling stays 4096.
    #[test]
    fn chunk_8192_fits_the_262k_window_with_vlm_and_dspark_on_one_spark() {
        use crate::families::bailing_moe_v3::{engine, memory};
        use crate::memory::MemoryOptions;
        const GIB: u64 = 1 << 30;
        const SPARK_1X_BYTES: u64 = 121 * GIB + 697_438_699;
        const PACK_1_60BPW_BYTES: u64 = (1056 * GIB) / 10;
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let o = memory::engine_options(&MemoryOptions {
            max_context: 262_144,
            prefill_rows: 8192,
            mtp: true,
            vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT),
            ..MemoryOptions::serving_defaults()
        });
        assert_eq!(o.prefill_rows, 8192, "the operator-ceiling chunk 8192 is accepted");
        assert_eq!(prefill_chunk_for(0), 4096, "the default chunk stays 4096");
        let p = memory::memory_profile(&c, &o).unwrap();
        let reserve = engine::post_alloc_reserve_bytes(&c, 1, true, true, 262_144);
        let vision_reserve =
            p.vision_reserve_bytes(crate::memory::ENCODERS_IN_FLIGHT, o.vision.unwrap().concurrent_images(1)).unwrap();
        let free_after_weights = SPARK_1X_BYTES.saturating_sub(PACK_1_60BPW_BYTES).saturating_sub(engine::BOOT_OVERHEAD_BYTES);
        let floor = GIB;
        let (plan, _) = engine::plan_after_weights(
            &p,
            free_after_weights,
            reserve,
            floor,
            1,
            262_144,
            vision_reserve,
            crate::plan::CacheRequest::Off,
            super::super::backend::snapshot_fixed_bytes(&c, true),
            262_144,
        )
        .unwrap();
        eprintln!(
            "chunk 8192 Spark fit: scratch {:.3} GiB, kv_tokens {}, spare {:.3} GiB",
            p.scratch_bytes() as f64 / GIB as f64,
            plan.kv_tokens,
            plan.spare_bytes as f64 / GIB as f64
        );
        assert_eq!(plan.kv_tokens, 262_144, "the full window must fit at chunk 8192");
        assert!(plan.spare_bytes >= GIB, "spare {:.3} GiB must keep >= 1.0 GiB headroom", plan.spare_bytes as f64 / GIB as f64);
        // the stub layout shrinks from 4.697 GiB at chunk 8192 to under 4.0 GiB (real GPU prefill_ws is <= 0.5 MiB)
        let total: u64 = AllocPlan::scratch_items_with(&c, 8192, true).iter().map(|i| i.bytes).sum();
        assert!(total <= 4_100 << 20, "chunk 8192 scratch is {} MiB", total >> 20);
        assert!(total < 5_043_280_132, "chunk 8192 scratch must shrink below the pre-arena 4.697 GiB layout");
    }

    /// At the measured Wave-8 Spark free memory (9.4 GiB after the post-alloc reserve), 1.49 GiB vision reserve and the
    /// 1.0 GiB floor, chunk 4096 now plans the full 262,144-token window with VLM + DSpark (fits = 1). Before the shared
    /// arena and the max-context indexer workspace it planned 174,848 tokens.
    #[test]
    fn chunk_4096_fits_the_262k_window_with_vlm_and_dspark() {
        use crate::families::bailing_moe_v3::{engine, memory};
        use crate::memory::MemoryOptions;
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let o = memory::engine_options(&MemoryOptions {
            max_context: 262_144,
            prefill_rows: 4096,
            mtp: true,
            vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT),
            ..MemoryOptions::serving_defaults()
        });
        let p = memory::memory_profile(&c, &o).unwrap();
        let reserve = engine::post_alloc_reserve_bytes(&c, 1, true, true, 262_144);
        let vision_reserve =
            p.vision_reserve_bytes(crate::memory::ENCODERS_IN_FLIGHT, o.vision.unwrap().concurrent_images(1)).unwrap();
        let free = (94 * (1u64 << 30)) / 10 + reserve; // 9.4 GiB free after the post-alloc reserve
        let floor = 1u64 << 30;
        let (plan, _) = engine::plan_after_weights(
            &p,
            free,
            reserve,
            floor,
            1,
            262_144,
            vision_reserve,
            crate::plan::CacheRequest::Off,
            super::super::backend::snapshot_fixed_bytes(&c, true),
            262_144,
        )
        .unwrap();
        eprintln!(
            "chunk 4096 Spark fit: scratch {:.3} GiB, kv_tokens {}, spare {:.3} GiB",
            p.scratch_bytes() as f64 / (1u64 << 30) as f64,
            plan.kv_tokens,
            plan.spare_bytes as f64 / (1u64 << 30) as f64
        );
        assert_eq!(plan.kv_tokens, 262_144, "the full window must fit at chunk 4096");
        assert!(
            plan.spare_bytes >= floor / 4,
            "spare {:.3} GiB must stay clear of the 1 GiB floor",
            plan.spare_bytes as f64 / (1u64 << 30) as f64
        );
    }

    /// Wave-12 `--slots 4`: the full 262,144-token window + chunk 4096 + VLM + DSpark on 1x DGX Spark with the 105.6 GiB
    /// Ling-3.3-Flash-1.60bpw pack (121.7 GiB usable -> 14.1 GiB planning free after `BOOT_OVERHEAD_BYTES`, ~9.1 GiB
    /// left after engine + vision reserves for the floor + 4 slots of state + KV). DSpark's tap ring is 2,560 rows/slot
    /// (60 MiB) instead of the trunk's 8,192 (192 MiB), saving 528 MiB across 4 slots, and the engine now prices DSpark
    /// state even though Ling-3.3 has no trunk MTP layer (`has_mtp() == false`). Before the shrink the 4-slot tap-ring
    /// allocation OOM'd (`CUDA error 2`).
    #[test]
    fn slots4_chunk_4096_fits_the_262k_window_with_vlm_and_dspark() {
        use crate::families::bailing_moe_v3::{engine, memory};
        use crate::memory::MemoryOptions;
        const GIB: u64 = 1 << 30;
        const SPARK_1X_BYTES: u64 = 121 * GIB + 697_438_699;
        const PACK_1_60BPW_BYTES: u64 = (1056 * GIB) / 10; // 105.6 GiB target weights
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        assert!(!c.has_mtp() && c.dspark.is_some(), "Ling-3.3 drafts with external DSpark and no trunk NextN layer");
        let slots = 4usize;
        let d = c.dspark.as_ref().unwrap();
        assert_eq!(dspark_tap_ring_bytes_per_slot(d), 60 << 20, "60 MiB/slot");
        assert_eq!(DSPARK_CAP_TAPS, 2560);
        assert_eq!(CAP_TAPS, 8192, "the trunk MTP ring stays 8,192");
        let o = memory::engine_options(&MemoryOptions {
            max_context: 262_144,
            prefill_rows: 4096,
            mtp: true,
            vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT),
            ..MemoryOptions::serving_defaults()
        });
        let p = memory::memory_profile(&c, &o).unwrap();
        let reserve = engine::post_alloc_reserve_bytes(&c, slots, true, true, 262_144);
        let vision_reserve =
            p.vision_reserve_bytes(crate::memory::ENCODERS_IN_FLIGHT, o.vision.unwrap().concurrent_images(slots)).unwrap();
        // Exactly `build_engine`'s planning free: usable memory less the resident weights and the unpriced boot overhead.
        let free_after_weights = SPARK_1X_BYTES.saturating_sub(PACK_1_60BPW_BYTES).saturating_sub(engine::BOOT_OVERHEAD_BYTES);
        let floor = 1u64 << 30;
        let (plan, plan_free) = engine::plan_after_weights(
            &p,
            free_after_weights,
            reserve,
            floor,
            slots,
            262_144,
            vision_reserve,
            crate::plan::CacheRequest::Off,
            super::super::backend::snapshot_fixed_bytes(&c, false),
            262_144,
        )
        .unwrap();
        let kv_state_budget = plan_free.saturating_sub(p.engine_reserve_bytes()).saturating_sub(vision_reserve);
        assert!(
            kv_state_budget >= (85 * GIB) / 10,
            "~9.1 GiB free for state + KV + floor: {:.3} GiB",
            kv_state_budget as f64 / GIB as f64
        );
        eprintln!(
            "slots4 chunk 4096 Spark fit: planning_free {:.2} GiB, kv_state_budget {:.2} GiB, state/slot {:.3} GiB (+dspark {:.3}), scratch {:.3} GiB, kv_tokens {}, spare {:.3} GiB",
            plan_free as f64 / GIB as f64,
            kv_state_budget as f64 / GIB as f64,
            p.state_bytes_per_seq() as f64 / GIB as f64,
            dspark_state_bytes_per_slot(d) as f64 / GIB as f64,
            p.scratch_bytes() as f64 / GIB as f64,
            plan.kv_tokens,
            plan.spare_bytes as f64 / GIB as f64,
        );
        assert_eq!(plan.kv_tokens, 262_144, "the full window must fit at --slots 4");
        assert!(
            plan.spare_bytes >= floor / 4,
            "spare {:.3} GiB must stay clear of the 1 GiB floor",
            plan.spare_bytes as f64 / GIB as f64
        );
    }

    /// Unified-memory multi-slot boot on 1x DGX Spark (GB10) at the measured Wave-15 `ling31_spend`
    /// figures (`plan_avail_gib=118.67`, `weights_planned_gib=105.63`, `weights_drop_gib=107.60`, `model_planned_gib=7.87`,
    /// `model_drop_gib=10.06` => 4.16 GiB unpriced drop, 1.125 GiB of it the now-planned CSA feature planes, leaving
    /// 1.07 GiB unpriced model drop): `BOOT_OVERHEAD_BYTES` (2.0 GiB) stays on every slot count and
    /// `UNIFIED_MULTISLOT_FLOOR_BYTES` (3.0 GiB) sits on top (5.0 GiB total holdback), so `--slots 1` stays chunk 4096 @
    /// 262K, `--slots 2` steps to chunk 1024 @ 262K, `--slots 4` steps to chunk 512 and boot-to-fit grants the widest
    /// safe window, each multi-slot boot leaving >= 1.8 GiB REAL `after_plan_avail_gib` (no Linux OOM kill).
    #[test]
    fn wave13_multislot_keeps_unified_floor_and_steps_chunk_before_window() {
        use crate::families::bailing_moe_v3::{engine, memory};
        use crate::memory::MemoryOptions;
        const GIB: u64 = 1 << 30;
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let base = memory::engine_options(&MemoryOptions {
            max_context: 262_144,
            prefill_rows: 4096,
            mtp: true,
            vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT),
            ..MemoryOptions::serving_defaults()
        });
        let profile_at = |rows: usize| {
            let mem = memory::engine_options(&MemoryOptions { prefill_rows: rows, ..base });
            let p = memory::memory_profile(&c, &mem).map_err(|e| crate::error::ModelError::Config(e.to_string()))?;
            Ok((mem, p))
        };
        let plan_avail = (11_867 * GIB) / 100;
        let weights_planned = (10_563 * GIB) / 100;
        let weights_drop = (10_760 * GIB) / 100;
        let unpriced_model_drop = (107 * GIB) / 100;
        let inputs_at = |slots: usize, floor_bytes: u64| engine::PlanInputs {
            cfg: &c,
            base,
            profile_at: &profile_at,
            free_after_weights: plan_avail
                .saturating_sub(weights_planned)
                .saturating_sub(engine::boot_overhead_bytes(true, slots)),
            floor_bytes,
            slots,
            kv_tokens_cap: 262_144,
            cache: crate::plan::CacheRequest::Off,
            snapshot_bytes: super::super::backend::snapshot_fixed_bytes(&c, false),
            window_tokens: 262_144,
            in_place: true,
            with_mtp: true,
            spill: None,
        };
        // slots 1: the 1 GiB floor + 2 GiB boot overhead is untouched, chunk 4096 plans the full window.
        let f1 = engine::family_floor_bytes_slots(8 << 30, 1, true);
        let i1 = inputs_at(1, f1);
        let p1 = engine::plan_boot(&i1).unwrap();
        assert_eq!(engine::boot_overhead_bytes(true, 1), engine::BOOT_OVERHEAD_BYTES);
        assert_eq!(p1.chosen.chunk, 4096, "--slots 1 stays at chunk 4096");
        assert_eq!(p1.chosen.plan.kv_tokens, 262_144);
        assert_eq!(f1, GIB);
        assert!(p1.chosen.plan.spare_bytes > 0);
        // slots 2: the 3 GiB floor on top of the 2 GiB overhead rejects chunk 4096 and boots chunk 1024 at 262K.
        let f2 = engine::family_floor_bytes_slots(8 << 30, 2, true);
        assert_eq!(engine::boot_overhead_bytes(true, 2), engine::BOOT_OVERHEAD_BYTES, "overhead is never zeroed");
        let i2 = inputs_at(2, f2);
        let p2 = engine::plan_boot(&i2).unwrap();
        assert_eq!(f2, engine::UNIFIED_MULTISLOT_FLOOR_BYTES);
        assert_eq!(p2.chosen.chunk, 1024, "--slots 2 steps to chunk 1024");
        assert_eq!(p2.chosen.plan.kv_tokens, 262_144, "the 262,144-token window is kept at --slots 2");
        assert!(p2.rejected.iter().any(|r| r.chunk == 4096));
        assert!(p2.chosen.plan.spare_bytes > 0);
        assert!(
            i2.free_after_weights - (p2.chosen.plan.planned_bytes(2) + p2.chosen.reserve)
                >= engine::UNIFIED_MULTISLOT_FLOOR_BYTES,
            "slots 2 keeps >= 3.0 GiB planned headroom on top of the 2.0 GiB boot overhead"
        );
        let real2 = plan_avail
            .saturating_sub(weights_drop)
            .saturating_sub(p2.chosen.plan.planned_bytes(2) + p2.chosen.reserve)
            .saturating_sub(unpriced_model_drop);
        assert!(real2 >= (18 * GIB) / 10, "slots 2 real free {:.3} GiB >= 1.8 GiB", real2 as f64 / GIB as f64);
        // slots 4: chunk 4096 / 2048 / 1024 cannot hold the window; chunk 512 does, and boot-to-fit grants the widest
        // safe window (the full 262K does not fit at chunk 512 under the 5 GiB holdback).
        let f4 = engine::family_floor_bytes_slots(8 << 30, 4, true);
        let i4 = inputs_at(4, f4);
        let fit4 = engine::plan_boot_to_fit(&i4, engine::FIT_MIN_WINDOW_TOKENS).unwrap();
        let p4 = &fit4.plan;
        assert_eq!(p4.chosen.chunk, 512, "--slots 4 steps down to chunk 512");
        assert_eq!(p4.chosen.plan.kv_tokens, fit4.granted);
        assert!(fit4.granted >= engine::FIT_MIN_WINDOW_TOKENS && fit4.granted <= 262_144);
        assert!(p4.chosen.plan.spare_bytes > 0);
        assert!(
            i4.free_after_weights - (p4.chosen.plan.planned_bytes(4) + p4.chosen.reserve)
                >= engine::UNIFIED_MULTISLOT_FLOOR_BYTES,
            "slots 4 keeps >= 3.0 GiB planned headroom on top of the 2.0 GiB boot overhead"
        );
        let real4 = plan_avail
            .saturating_sub(weights_drop)
            .saturating_sub(p4.chosen.plan.planned_bytes(4) + p4.chosen.reserve)
            .saturating_sub(unpriced_model_drop);
        assert!(real4 >= (18 * GIB) / 10, "slots 4 real free {:.3} GiB >= 1.8 GiB", real4 as f64 / GIB as f64);
        // The old 1 GiB floor (with the 2 GiB boot overhead) holds the full 262K window at slots 4 but leaves under 1.5 GiB
        // real free (the OOM cliff that killed sshd); the 3 GiB floor on top of the 2 GiB overhead grants the widest safe
        // window with >= 1.8 GiB real free instead.
        let old = engine::plan_boot(&engine::PlanInputs {
            cfg: &c,
            base,
            profile_at: &profile_at,
            free_after_weights: plan_avail.saturating_sub(weights_planned).saturating_sub(engine::BOOT_OVERHEAD_BYTES),
            floor_bytes: engine::family_floor_bytes(8 << 30),
            slots: 4,
            kv_tokens_cap: 262_144,
            cache: crate::plan::CacheRequest::Off,
            snapshot_bytes: super::super::backend::snapshot_fixed_bytes(&c, false),
            window_tokens: 262_144,
            in_place: true,
            with_mtp: true,
            spill: None,
        })
        .unwrap();
        let old_real = plan_avail
            .saturating_sub(weights_drop)
            .saturating_sub(old.chosen.plan.planned_bytes(4) + old.chosen.reserve)
            .saturating_sub(unpriced_model_drop);
        assert!(
            old_real < (15 * GIB) / 10,
            "old 1 GiB floor leaves slots 4 at {:.3} GiB real free (< 1.5 GiB OOM cliff)",
            old_real as f64 / GIB as f64
        );
        // A discrete GPU keeps the operator's 1 GiB floor and the 2 GiB overhead (the multi-slot floor is unified-only).
        assert_eq!(engine::family_floor_bytes_slots(8 << 30, 4, false), GIB);
        assert_eq!(engine::boot_overhead_bytes(false, 4), engine::BOOT_OVERHEAD_BYTES);
    }

    /// Audit of EVERY GPU allocation of the boot that scales with `slots` on 1x DGX Spark (121.68 GiB), itemized for
    /// `slots = 1, 2, 4`: the profile's per-slot KDA pools + DSpark state, the CSA indexer's per-slot pooled-key planes,
    /// the block table and the vision feature buffers (`vision_reserve` with `slots x max_images_per_request`).
    #[test]
    fn slot_scaled_boot_allocations_are_itemized_and_price_exactly_for_slots_1_2_4() {
        use crate::families::bailing_moe_v3::{engine, memory};
        use crate::memory::MemoryOptions;
        const GIB: u64 = 1 << 30;
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let base = memory::engine_options(&MemoryOptions {
            max_context: 262_144,
            prefill_rows: 4096,
            mtp: true,
            vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT),
            ..MemoryOptions::serving_defaults()
        });
        let (_, profile) = engine::profile_at(&c, &base, 4096).unwrap();
        let kda_per_slot = AllocPlan::slot_items(&c).iter().map(|i| i.bytes).sum::<u64>();
        let d = c.dspark.as_ref().unwrap();
        let dspark_per_slot = dspark_state_bytes_per_slot(d);
        let pool_per_slot = csa_indexer_pool_plane_bytes_per_slot(&c, 262_400);
        let feature_per_slot = profile.vision().unwrap().feature_bytes_per_image
            * crate::memory::VisionOptions::SERVER_DEFAULT.max_images_per_request as u64;
        for slots in [1usize, 2, 4] {
            let kv_tokens = 262_144usize;
            let pool_pages = kv_tokens / 256 + slots;
            let post = AllocPlan::post_alloc_items(&c, slots, pool_pages, true, true);
            let get = |n: &str| post.iter().find(|i| i.name == n).map_or(0, |i| i.bytes);
            let block_tbl = get("block_table");
            let pool_excess = get("csa_indexer_pool_slots");
            let pool_at_pages = csa_indexer_pool_plane_bytes_per_slot(&c, pool_pages * 256);
            let vision_reserve = profile
                .vision_reserve_bytes(
                    crate::memory::ENCODERS_IN_FLIGHT,
                    crate::memory::VisionOptions::SERVER_DEFAULT.concurrent_images(slots),
                )
                .unwrap();
            // The exact itemized slots-scaled boot sum from the profile + post-alloc reserve.
            let slots_scaled = kda_per_slot * slots as u64
                + dspark_per_slot * slots as u64
                + pool_at_pages * slots as u64
                + block_tbl
                + feature_per_slot * slots as u64;
            let total = profile.state_bytes_per_slot() * slots as u64
                + profile.engine_reserve_bytes()
                + profile.kv_page_bytes() * kv_tokens as u64 / 256
                + vision_reserve
                + engine::post_alloc_reserve_bytes(&c, slots, true, true, 262_144);
            eprintln!(
                "spark slots={slots}: kda_pools/slot={} dspark_state/slot={} csa_indexer_pool/slot={} (excess over shared={pool_excess}) block_table={block_tbl} vision_feature/slot={feature_per_slot} vision_reserve={vision_reserve} | slots_scaled={} ({:.3} GiB) boot_total={} ({:.3} GiB)",
                kda_per_slot,
                dspark_per_slot,
                pool_per_slot,
                slots_scaled,
                slots_scaled as f64 / GIB as f64,
                total,
                total as f64 / GIB as f64,
            );
            // the CSA indexer pool excess the reserve prices equals the slots-scaled delta over the shared KV plane
            let expected_excess = csa_indexer_pool_slots_bytes(&c, slots, pool_pages * 256);
            assert_eq!(pool_excess, expected_excess, "slots {slots}");
            if slots == 1 {
                assert_eq!(pool_excess, 0, "one slot's pooled plane is the KV profile's indexer_k");
            } else {
                assert_eq!(
                    expected_excess,
                    (pool_at_pages * slots as u64).saturating_sub((pool_pages * 256) as u64 * csa_indexer_kv_bytes_per_token(&c))
                );
                assert!(expected_excess > (120 << 20), "slots {slots}: the per-slot indexer plane exceeds 120 MiB");
            }
        }
        // two vs four slots: the recursive delta is exactly 2 x (state + pool + block_table + vision feature)
        let total_at = |slots: usize| {
            let kv_tokens = 262_144usize;
            let pool_pages = kv_tokens / 256 + slots;
            let vision_reserve = profile
                .vision_reserve_bytes(
                    crate::memory::ENCODERS_IN_FLIGHT,
                    crate::memory::VisionOptions::SERVER_DEFAULT.concurrent_images(slots),
                )
                .unwrap();
            profile.state_bytes_per_slot() * slots as u64
                + profile.engine_reserve_bytes()
                + profile.kv_page_bytes() * kv_tokens as u64 / 256
                + vision_reserve
                + engine::post_alloc_reserve_bytes(&c, slots, true, true, 262_144)
        };
        let delta = total_at(2) - total_at(1);
        let per_extra = kda_per_slot
            + dspark_per_slot
            + csa_indexer_pool_plane_bytes_per_slot(&c, (262_144 / 256 + 2) * 256)
            + crate::memory::VisionOptions::SERVER_DEFAULT.max_images_per_request as u64
                * profile.vision().unwrap().feature_bytes_per_image
            // the extra slot's pool page grows the CSA feature planes too (`wk` + `wkg` per CSA layer)
            + (csa_indexer_feature_planes_bytes(&c, (262_144 / 256 + 2) * 256)
                - csa_indexer_feature_planes_bytes(&c, (262_144 / 256 + 1) * 256))
            + 4;
        assert!(delta > per_extra - (1 << 20) && delta < per_extra + (1 << 20), "delta {delta} vs per_extra {per_extra}");
        assert!(
            csa_indexer_planes_bytes(&c, 4, 262_400) > 1_000_000_000,
            "the CSA feature planes are real (slots-independent) bytes"
        );
    }

    #[test]
    fn the_totals_have_unique_names() {
        let cfg = real();
        let p = AllocParams { slots: 2, kv_blocks: 129, prefill_rows: 512, mtp: true, embed_in_place: true };
        let t = AllocPlan::new(&cfg, &p).totals(&p);
        let mut names: Vec<_> = t.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "{names:?}");
    }

    /// Adaptive DSpark block promotion (`5 -> 6`) sizes the drafter's own block scratch for the promoted row (one
    /// extra row, <= 64 KiB) and adds NOTHING to the target's window records or scratch items: `dspark_state`,
    /// `window_row_items` and every other `AllocPlan` item stay byte-identical.
    #[test]
    fn dspark_scratch_sizes_the_adaptive_promoted_block_without_touching_state() {
        let c = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let d = c.dspark.as_ref().expect("Ling-3.3 ships a dspark config");
        let b = crate::families::bailing_moe_v3::dspark::dspark_max_block(d.block_size);
        assert_eq!(d.block_size, 5);
        assert!(b == d.block_size || b == d.block_size + 1, "adaptive promotion adds at most one row (got {b})");
        let h = d.hidden as u64;
        let q = d.heads as u64 * d.qk_head_dim() as u64;
        let mlp = 3 * d.moe_intermediate as u64;
        let per_row = (h * 2 + q * 2 + mlp * 2) + (h + d.markov_rank as u64) * 4;
        assert_eq!(dspark_scratch_bytes(d), b as u64 * per_row);
        assert!(dspark_scratch_bytes(d) - d.block_size as u64 * per_row <= 64 << 10, "one extra scratch row is <= 64 KiB");
        // Per-slot state (SWA rings + tap rings) is row-count independent.
        assert_eq!(dspark_state_bytes_per_slot(d), dspark_swa_kv_bytes_per_slot(d) + dspark_tap_ring_bytes_per_slot(d));
        // The target's own scratch items are unchanged by the DSpark block width: only `dspark_scratch` is priced.
        let with_ds: Vec<Item> = AllocPlan::scratch_items_with(&c, 512, true);
        let without: Vec<Item> = AllocPlan::scratch_items_with(&c, 512, false);
        let scratch = |v: &[Item]| v.iter().find(|i| i.name == "dspark_scratch").unwrap().bytes;
        assert_eq!(scratch(&without), 0);
        assert_eq!(scratch(&with_ds), dspark_scratch_bytes(d));
        for (a, b) in with_ds.iter().zip(without.iter()) {
            assert_eq!(a.name, b.name);
            if a.name != "dspark_scratch" {
                assert_eq!(a.bytes, b.bytes, "{} differs when DSpark is on", a.name);
            }
        }
        assert_eq!(AllocPlan::window_row_items(&c)[0].name, "kda_window_records");
    }
}
