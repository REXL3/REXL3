//! Muse-Glimmer-1.5-30B drafting with the companion DFlash-2 draft (`--draft DIR`, `meta-models/Muse-Glimmer-1.5-30B-assistant`):
//! the checks the draft pack must pass, its load, and the model's side of it. The draft itself is the engine's shared
//! [`crate::draft::Draft`] at [`DraftGeom::MUSE_GLIMMER`] (the same block, dynamic convolutions, context ring and selector walk
//! the GLM, Flash-Next and Inkling drafts run).
//!
//! **What the draft reads.** Each committed position `p` of the draft's context is `hidden_norm(fc(taps(p)))` with `taps(p)` the
//! five DFlash-2 taps of that row (completed layers 1, 13, 25, 37 and 49 of the 52-layer trunk), each 6,656 wide in bf16, side
//! by side in `Scratch::tap_hiddens`, which is the fc's input as it is. Absorbs are the model's (`crate::draft::Absorb`).
//!
//! **A round.** Block rows are the target's own raw input embedding `embed(ids)` of `[anchor, mask x 15]` — the
//! `get_input_embeddings()` rows upstream DFlash-2 reads, un-normalized — looked up inside the draft's captured round graph
//! (`Draft::propose_batch_scored` embeds the block's ids with `glue::embed` from the target's embedding table, so no eager
//! embedding kernel runs between rounds). The block runs 5 bidirectional layers; rows `1..` go through the target's unembed
//! (all 202,112 columns, the 202,048 sampled ids) and the selector's walk. Upstream's `selector_softcap_mode` is
//! `after_correction` with `select_softcap = 0.0` (and `unary_scale = 1.0`), so the selector scores are not softcapped
//! (`check` refuses any other value).
//!
//! **Exactness.** The draft only proposes: the verify window decides every committed token, so drafted == serial whatever it
//! proposes, and its context is written from the target's taps only, so it changes no target state.

use super::config::MuseGlimmerConfig;
use crate::draft::{Draft, DraftGeom, DraftReq, Picked};
use crate::error::ModelError;
use crate::pack::Pack;
use gb_cuda::dflash2::DraftCtxLayout;
use gb_cuda::rt::{DevBuf, Stream};
use gb_sampling::Sampling;
use std::path::Path;

/// The geometry the Muse-Glimmer family drafts with.
pub const GEOM: DraftGeom = DraftGeom::MUSE_GLIMMER;

/// Rows of one pass the draft absorbs: its last this many (a round reads only the window before its anchor, and one absorb must
/// span fewer positions than the draft's context ring).
pub const ABSORB_ROWS: usize = DraftCtxLayout::WINDOW;
const _: () = assert!(DraftCtxLayout::DEFAULT_CAP > ABSORB_ROWS);

/// The trunk layers the draft taps (its config's `dflash_config.target_layer_ids`), in the order the fc reads them.
pub const TAP_LAYERS: [usize; 5] = GEOM.tap_layers;

/// Which tap column the output of trunk layer `layer` goes to at the draft's taps, if any.
pub fn tap_of(layer: usize) -> Option<usize> {
    tap_of_in(&GEOM, layer)
}

/// Which tap column of a draft of `geom` the output of trunk layer `layer` goes to, if any.
pub fn tap_of_in(geom: &DraftGeom, layer: usize) -> Option<usize> {
    geom.tap_layers.iter().position(|&l| l == layer)
}

/// The draft pack in `dir` checked against [`GEOM`] and this target: its config and every tensor
/// (`crate::draft::config_mismatches`, `tensor_mismatches`), and the target facts the geometry assumes (hidden size, vocabulary,
/// head width, the 52-layer tap space, the softcap, norm epsilon and rope theta). Returns the opened pack, or every mismatch by
/// name.
pub fn check(dir: &Path, cfg: &MuseGlimmerConfig) -> Result<Pack, ModelError> {
    let pack = Pack::open(dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    let mut bad = crate::draft::config_mismatches(&pack.ck.config, &GEOM);
    bad.extend(crate::draft::tensor_mismatches(&pack, &GEOM));
    if cfg.hidden != GEOM.hidden {
        bad.push(format!("the target's hidden size is {}, the draft reads {} wide taps", cfg.hidden, GEOM.hidden));
    }
    if cfg.vocab != GEOM.vocab || cfg.vocab != GEOM.head_valid || cfg.lm_head_width() != GEOM.head_cols {
        bad.push(format!(
            "the target's vocabulary is {} (head {}), the draft's {} ({} sampled, head {})",
            cfg.vocab,
            cfg.lm_head_width(),
            GEOM.vocab,
            GEOM.head_valid,
            GEOM.head_cols
        ));
    }
    if GEOM.taps().iter().any(|&l| l >= cfg.layers) {
        bad.push(format!("the target has {} layers, the draft taps {:?}", cfg.layers, GEOM.taps()));
    }
    if GEOM.n_taps != TAP_LAYERS.len() {
        bad.push(format!("the draft reads {} taps, this family serves {}", GEOM.n_taps, TAP_LAYERS.len()));
    }
    // Upstream DFlash-2 draft config has no output_multiplier or selector softcap (`unary_scale = 1.0`, `select_softcap = 0.0`).
    if GEOM.select_softcap != 0.0 {
        bad.push(format!("the draft's selector softcap is {}, expected 0", GEOM.select_softcap));
    }
    if (cfg.rms_norm_eps as f32 - GEOM.eps).abs() > 1e-9 {
        bad.push(format!("the target's rms_norm_eps is {}, the draft's norms use {}", cfg.rms_norm_eps, GEOM.eps));
    }
    let theta = cfg.rope_theta(0);
    if (theta - GEOM.rope_theta).abs() > 1e-3 {
        bad.push(format!("the target's sliding layers use rope theta {theta}, the draft {}", GEOM.rope_theta));
    }
    if !bad.is_empty() {
        return Err(ModelError::Config(format!(
            "--draft {}: not the {} DFlash2 draft: {}",
            dir.display(),
            GEOM.name,
            bad.join("; ")
        )));
    }
    Ok(pack)
}

/// Draft block rows the Muse-Glimmer draft runs: the trained `GEOM.block_size` (16) by default, overridable to a
/// shorter block (`8..=trained`) with `REXL3_MUSE_DRAFT_BLOCK` for the block-depth A/B. The draft's block attention is
/// bidirectional (`is_causal: false`), so every block row sees every other block row and a shorter block changes what
/// the mask rows see — an opt-in experiment, never the default: at block 8 the A/B measured the draft phase
/// 14.1 -> 11.7 ms per round at C=4 (and 12.1 -> 10.4 ms at C=2) but acceptance fell with it (C=1 3.13 -> 3.02 tok/rnd,
/// -2.3 % tok/s, and only +1.8 % C=4 agg tok/s), so 16 stays the default.
fn muse_draft_block(trained: usize) -> usize {
    match std::env::var("REXL3_MUSE_DRAFT_BLOCK").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(b) if (8..=16).contains(&b) && b <= trained => b,
        _ => trained,
    }
}

/// A loaded draft: what [`load`] returns.
pub struct LoadedDraft {
    pub draft: Draft,
    /// Bytes of the draft's weights and ring (`Draft::declare_geom`).
    pub declared_bytes: u64,
    /// MemAvailable before less after the load (weights, ring, scratch, arena slack), at least `declared_bytes`.
    pub total_bytes: u64,
    /// `exl3` when the pack's projections are EXL3 groups, `bf16` for the draft as published.
    pub form: &'static str,
    /// The pack's fingerprint (`crate::fingerprint::fingerprint`).
    pub fingerprint: String,
}

/// Load the checked draft `pack` for `slots` slots whose passes carry at most `piece_rows` rows, beside a target head of
/// `head_bits`.
pub fn load(
    pack: &Pack,
    cfg: &MuseGlimmerConfig,
    head_bits: usize,
    slots: usize,
    piece_rows: usize,
) -> Result<LoadedDraft, ModelError> {
    let form = if pack.has_group("fc") { "exl3" } else { "bf16" };
    let before = crate::serve::mem_available();
    let mut ctx =
        crate::loadctx::LoadCtx::from_env_with_block(crate::draft::arena_block_bytes(pack, crate::draft::use_fp8_draft(GEOM)));
    let ctx_rows = piece_rows.clamp(1, ABSORB_ROWS);
    let block = muse_draft_block(GEOM.block_size);
    let (draft, bytes) = Draft::declare_geom(&mut ctx, pack, GEOM, head_bits, cfg.vocab, slots, ctx_rows, block)?;
    ctx.finish()?;
    let after = crate::serve::mem_available();
    let total_bytes = match (before, after) {
        (Some(b), Some(a)) => b.saturating_sub(a).max(bytes as u64),
        _ => bytes as u64,
    };
    Ok(LoadedDraft {
        draft,
        declared_bytes: bytes as u64,
        total_bytes,
        form,
        fingerprint: crate::fingerprint::fingerprint(&pack.ck),
    })
}

/// Default restricted draft vocabulary for Muse-Glimmer (`vocab = 202,048`): the first 32,768 frequent BPE tokens plus the
/// 2,048 special-token block `[200,000, 202,048)` (`34,816` columns = `17.2%` of the 6-bit `lm_head`, cutting the draft head
/// from `4.29 ms` to `~0.74 ms` on GB10 while adaptive fallback switches back to the full head whenever recent coverage drops).
pub const DEFAULT_DRAFT_VOCAB: &[(usize, usize)] = &[(0, 32_768), (200_000, 202_048)];

/// The DFlash-2 draft and the model-side buffers of its rounds.
pub struct MuseGlimmerDflash {
    pub draft: Draft,
    /// Rolling 64-token in-vocabulary hit history per slot (for adaptive restricted-head fallback on rare-script text).
    vocab_ranges: Vec<(usize, usize)>,
    /// The adaptive restricted-head threshold (`restrict_vocab`'s `adaptive_min`): `None` always uses the restricted head
    /// when one is configured, `Some(min)` uses it only when every stream of the round has coverage >= `min`. Kept here so
    /// batched rounds can group streams by the head they would take alone (bit-exact per-stream picks).
    vocab_adaptive_min: Option<f32>,
    vocab_hits: Vec<u64>,
    vocab_seen: Vec<u8>,
    /// Rounds drafted and rows absorbed (telemetry).
    pub rounds: u64,
    pub absorbed: u64,
}

impl MuseGlimmerDflash {
    /// Wrap `draft`: each round's block rows (`[anchor, mask x 15]`, the target's raw embedding rows) are embedded inside the
    /// draft's own captured round graph, so nothing is built here.
    pub fn new(draft: Draft) -> Self {
        let slots = draft.max_seqs.max(1);
        Self {
            draft,
            vocab_ranges: Vec::new(),
            vocab_adaptive_min: None,
            vocab_hits: vec![0; slots],
            vocab_seen: vec![0; slots],
            rounds: 0,
            absorbed: 0,
        }
    }

    /// Restrict the draft's `lm_head` to `ranges` (with optional adaptive fallback threshold `adaptive_min`).
    pub fn restrict_vocab(
        &mut self,
        head: &gb_cuda::exl3_linear::Exl3Weights,
        ranges: &[(usize, usize)],
        adaptive_min: Option<f32>,
    ) -> Result<usize, ModelError> {
        let bytes = self.draft.restrict_vocab(head, ranges)?;
        self.draft.set_adaptive(adaptive_min);
        self.vocab_ranges = ranges.to_vec();
        self.vocab_adaptive_min = adaptive_min;
        Ok(bytes)
    }

    /// Quantize the full 202K-vocabulary draft head in Hadamard space to `bits` (4 = Q4, 3 = Q3) for the top-16
    /// candidate pass only (the target's verification head is untouched): see [`Draft::quantize_head`].
    pub fn quantize_head(
        &mut self,
        head: &gb_cuda::exl3_linear::Exl3Weights,
        bits: u8,
        st: &gb_cuda::rt::Stream,
    ) -> Result<usize, ModelError> {
        self.draft.quantize_head(head, bits, st)
    }

    fn record_coverage(&mut self, slot: usize, token: u32) -> f32 {
        if self.vocab_ranges.is_empty() || slot >= self.vocab_hits.len() {
            return 1.0;
        }
        let id = token as usize;
        let hit = self.vocab_ranges.iter().any(|&(lo, hi)| id >= lo && id < hi);
        self.vocab_hits[slot] = (self.vocab_hits[slot] << 1) | u64::from(hit);
        let seen = self.vocab_seen[slot].saturating_add(1).min(64);
        self.vocab_seen[slot] = seen;
        if seen < 8 {
            return 1.0;
        }
        let mask = if seen == 64 { u64::MAX } else { (1u64 << seen) - 1 };
        (self.vocab_hits[slot] & mask).count_ones() as f32 / seen as f32
    }

    /// Draft up to `want` tokens for `slot`, whose anchor `anchor` sits at position `p` (the context `[0, p)` is in the ring).
    /// `sampling` keys the walk's draws (temperature 0: the selector's argmax). The block's rows (`[anchor, mask x 15]`) are
    /// embedded from `embed` inside the round's captured graph. Returns the drafts (one host sync, inside the round).
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        cfg: &MuseGlimmerConfig,
        embed: &DevBuf,
        unembed: &gb_cuda::exl3_linear::Exl3Weights,
        slot: usize,
        p: usize,
        anchor: u32,
        want: usize,
        sampling: &gb_sampling::Sampling,
        st: &Stream,
    ) -> Result<Vec<u32>, ModelError> {
        let ask = DraftAsk { slot, p, anchor, want, sampling };
        let picked = self.propose_batch(cfg, embed, unembed, &[ask], st)?;
        Ok(picked.into_iter().next().map(|p| p.tokens).unwrap_or_default())
    }

    /// Draft for all streams of one batched DFlash-2 round: every stream's block runs together through the draft's shared
    /// layers, vocabulary head and selector walk (one read of the draft weights for all of them, one host sync), in
    /// slices of at most `Draft::max_seqs` streams. Each stream keeps its own `slot`, `p`, anchor, `want`, sampler and
    /// adaptive-vocabulary coverage (`record_coverage`, recorded once per ask in order). Streams whose adaptive restricted
    /// head decision differs are never mixed in one batch (all member asks then take the same head they would alone), so
    /// the picks are bit-identical to drafting that stream alone. Returns one `Picked` per ask, in ask order.
    pub fn propose_batch(
        &mut self,
        cfg: &MuseGlimmerConfig,
        embed: &DevBuf,
        unembed: &gb_cuda::exl3_linear::Exl3Weights,
        asks: &[DraftAsk<'_>],
        st: &Stream,
    ) -> Result<Vec<Picked>, ModelError> {
        if asks.is_empty() {
            return Ok(Vec::new());
        }
        // One ask per slot: a repeated slot would record its coverage twice in one round and advance `vocab_hits` twice.
        for (i, a) in asks.iter().enumerate() {
            if asks[..i].iter().any(|b| b.slot == a.slot) {
                return Err(ModelError::Request(format!("duplicate slot {} in one DFlash-2 round", a.slot)));
            }
        }
        let max_drafts = self.draft.block.saturating_sub(1).max(1);
        let restricted = self.draft.vocab_ranges().is_some();
        let adaptive = self.vocab_adaptive_min;
        let reqs: Vec<(DraftReq<'_>, bool)> = asks
            .iter()
            .map(|a| {
                let coverage = self.record_coverage(a.slot, a.anchor);
                let use_sub = restricted && adaptive.is_none_or(|min| coverage >= min);
                let req = DraftReq {
                    anchor: a.anchor,
                    slot: a.slot,
                    p: a.p,
                    sampling: a.sampling,
                    want: a.want.clamp(1, max_drafts),
                    coverage,
                };
                (req, use_sub)
            })
            .collect();
        let max_seqs = self.draft.max_seqs.max(1);
        let mut out = Vec::with_capacity(reqs.len());
        let mut start = 0usize;
        while start < reqs.len() {
            let head = reqs[start].1;
            let mut end = start + 1;
            while end < reqs.len() && reqs[end].1 == head {
                end += 1;
            }
            for chunk in reqs[start..end].chunks(max_seqs) {
                let batch: Vec<DraftReq<'_>> = chunk.iter().map(|&(r, _)| r).collect();
                let picked = self.draft.propose_batch_scored(embed, unembed, cfg.vocab, &batch, st)?;
                self.rounds += 1;
                out.extend(picked);
            }
            start = end;
        }
        Ok(out)
    }
}

/// One stream of a batched DFlash-2 round: its slot, the anchor token at position `p` of that slot, the drafts wanted
/// and the sequence's sampler.
#[derive(Clone, Copy)]
pub struct DraftAsk<'a> {
    pub slot: usize,
    pub p: usize,
    pub anchor: u32,
    pub want: usize,
    pub sampling: &'a Sampling,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "vocab_size": 202048,
            "is_causal": false,
            "dflash_config": {
                "block_size": 16,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 201818,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [1, 13, 25, 37, 49]
            }
        })
    }

    #[test]
    fn the_muse_geometry_reads_five_taps_and_the_padded_head() {
        assert_eq!(GEOM.name, "muse-glimmer");
        assert_eq!(GEOM.taps(), &[1, 13, 25, 37, 49]);
        assert_eq!(TAP_LAYERS, [1, 13, 25, 37, 49]);
        assert_eq!((0..52).filter_map(tap_of).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
        assert_eq!((tap_of(0), tap_of(1), tap_of(49), tap_of(51)), (None, Some(0), Some(4), None));
        assert_eq!(GEOM.fc_in(), 5 * 6656);
        assert_eq!(GEOM.head_width(), 202112);
        assert_eq!(GEOM.head_valid, 202048);
        assert_eq!(GEOM.vocab, 202048);
        assert_eq!((GEOM.hidden, GEOM.intermediate), (6656, 19968));
        assert_eq!((GEOM.q_heads, GEOM.kv_heads), (32, 8));
        assert_eq!((GEOM.mask_token, GEOM.eps), (201818, 1e-5));
        assert_eq!((GEOM.rope_theta, GEOM.unary_softcap, GEOM.select_softcap), (500000.0, 0.0, 0.0));
        assert!(!GEOM.config_causal && !GEOM.block_causal);
        assert_eq!(GEOM.n_taps, 5);
        let cfg = super::super::config::tests::real();
        assert_eq!(GEOM.unary_scale, 1.0);
        assert_eq!((cfg.hidden, cfg.vocab, cfg.lm_head_width()), (GEOM.hidden, GEOM.vocab, GEOM.head_cols));
        assert_eq!(cfg.layers, 52);
    }

    #[test]
    fn a_draft_config_of_the_geometry_has_no_mismatches_and_one_edited_field_names_itself() {
        let ok = draft_config();
        assert_eq!(crate::draft::config_mismatches(&ok, &GEOM), Vec::<String>::new());
        let mut bad = ok.clone();
        bad["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 13, 25, 37, 50]);
        let mm = crate::draft::config_mismatches(&bad, &GEOM);
        assert!(mm.iter().any(|m| m.contains("target_layer_ids")), "{mm:?}");
        let mut bad = ok;
        bad["mask_token_id"] = serde_json::json!(1);
        bad["dflash_config"]["mask_token_id"] = serde_json::json!(1);
        let mm = crate::draft::config_mismatches(&bad, &GEOM);
        assert!(mm.iter().any(|m| m.contains("mask_token_id")), "{mm:?}");
    }

    #[test]
    fn the_structural_check_reads_the_targets_layer_visits_and_finds_the_muse_geometry() {
        let cfg: serde_json::Value =
            serde_json::from_str(include_str!("../../../../../testdata/muse_glimmer/config.json")).unwrap();
        let e = crate::draft::DraftExpect::from_target_config(&cfg, &GEOM).unwrap();
        assert_eq!((e.hidden, e.vocab, e.target_layers), (6656, 202048, 52));
        assert_eq!(e.tap_layers, [1, 13, 25, 37, 49]);
    }
}
