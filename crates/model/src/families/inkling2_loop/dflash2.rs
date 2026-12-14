//! Inkling-2-Mini drafting with incoai's DFlash2 draft (`--draft DIR`, `incoai/Inkling-2-Mini-DFlash2`): the checks the draft pack must
//! pass, its load, and the model's side of it. The draft itself is the engine's shared [`crate::draft::Draft`] at
//! [`DraftGeom::INKLING2_MINI`] (the same block, dynamic convolutions, context ring and selector walk the GLM and Flash-Next drafts run).
//!
//! **What the draft reads.** Each committed position `p` of the draft's context is `hidden_norm(fc(taps(p)))` with `taps(p)` the four
//! DSpark taps of that row (`Inkling2Model::capture_tap`, `final_norm`): the residual stream entering layer visits 5, 23 and 41 and the
//! post-final-norm state (visit 48), bf16, 2304 wide each, side by side in `scratch.tap_hiddens`, which is the fc's input as it is. Every
//! pass absorbs the last [`ABSORB_ROWS`] of its rows into the slot's ring at their absolute positions, on the device (inside a decode
//! graph for decode passes). The ring is position-indexed (2,560 entries), and a round reads the window `p - 2048 .. p` only, so rows a
//! verify round rejected are overwritten by the next pass at those positions before any round reads them.
//!
//! **A round.** Block rows are the target's own input embedding `embed_norm(embed(ids))` of `[anchor, mask x 7]` (the reference drafts
//! through the target's `get_input_embeddings`), at positions `p .. p + 7`; the block runs 5 bidirectional layers; rows 1.. go through the
//! target's unembed (all 201,088 columns, top-16 over the 200,058 sampled ids) and the selector's walk, scores softcapped at 30 after the
//! correction (`selector_softcap_mode: after_correction`). A sampled request's walk draws with the target's keyed sampler at each draft's
//! position (`REXL3_INKLING2_DRAFT_NOISE=0`: the argmax).
//!
//! **Exactness.** The draft only proposes: the verify window decides every committed token, so drafted == serial whatever it proposes,
//! and its context is written from the target's taps only, so it changes no target state.

use super::config::Inkling2Config;
use crate::draft::{Draft, DraftGeom, DraftReq, BLOCK};
use crate::error::ModelError;
use crate::pack::Pack;
use gb_cuda::dflash2::DraftCtxLayout;
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_cuda::{glue, inkling2_loop};
use std::path::Path;

/// The geometry the Inkling family drafts with.
pub const GEOM: DraftGeom = DraftGeom::INKLING2_MINI;

/// Rows of one pass the draft absorbs: its last this many (a round reads only the window before its anchor, and one absorb must span fewer
/// positions than the 2,560-entry ring).
pub const ABSORB_ROWS: usize = DraftCtxLayout::WINDOW;
const _: () = assert!(DraftCtxLayout::DEFAULT_CAP > ABSORB_ROWS);

/// The draft pack in `dir` checked against [`GEOM`] and this target: its config and every tensor (`crate::draft::config_mismatches`,
/// `tensor_mismatches`), and the target facts the geometry assumes (hidden size, vocabulary, 48 layer visits ending at the final norm,
/// the 4 tap visits the DSpark head reads too). Returns the opened pack, or every mismatch by name.
pub fn check(dir: &Path, cfg: &Inkling2Config) -> Result<Pack, ModelError> {
    let pack = Pack::open(dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    let mut bad = crate::draft::config_mismatches(&pack.ck.config, &GEOM);
    bad.extend(crate::draft::tensor_mismatches(&pack, &GEOM));
    if cfg.hidden != GEOM.hidden {
        bad.push(format!("the target's hidden size is {}, the draft reads {} wide taps", cfg.hidden, GEOM.hidden));
    }
    if cfg.vocab != GEOM.vocab || cfg.unpadded_vocab != GEOM.head_valid || cfg.lm_head_width() != GEOM.head_cols {
        bad.push(format!(
            "the target's vocabulary is {} ({} sampled, head {}), the draft's {} ({} sampled, head {})",
            cfg.vocab,
            cfg.unpadded_vocab,
            cfg.lm_head_width(),
            GEOM.vocab,
            GEOM.head_valid,
            GEOM.head_cols
        ));
    }
    if cfg.mtp.target_layer_ids.as_slice() != GEOM.taps() {
        bad.push(format!("the target taps visits {:?}, the draft reads {:?}", cfg.mtp.target_layer_ids, GEOM.taps()));
    }
    if GEOM.taps().last() != Some(&cfg.logical_passes()) {
        bad.push(format!(
            "the draft's last tap is {:?}, the target's final-norm visit {}",
            GEOM.taps().last(),
            cfg.logical_passes()
        ));
    }
    if (cfg.final_logit_softcapping as f32 - GEOM.select_softcap).abs() > 1e-6 {
        bad.push(format!(
            "the target softcaps at {}, the draft's selector at {}",
            cfg.final_logit_softcapping, GEOM.select_softcap
        ));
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

/// Load the checked draft `pack` for `slots` slots whose passes carry at most `piece_rows` rows, beside a target head of `head_bits`.
pub fn load(
    pack: &Pack,
    cfg: &Inkling2Config,
    head_bits: usize,
    slots: usize,
    piece_rows: usize,
) -> Result<LoadedDraft, ModelError> {
    let form = if pack.has_group("fc") { "exl3" } else { "bf16" };
    let before = crate::serve::mem_available();
    let mut ctx =
        crate::loadctx::LoadCtx::from_env_with_block(crate::draft::arena_block_bytes(pack, crate::draft::use_fp8_draft(GEOM)));
    let ctx_rows = piece_rows.clamp(1, ABSORB_ROWS);
    let (draft, bytes) = Draft::declare_geom(&mut ctx, pack, GEOM, head_bits, cfg.vocab, slots, ctx_rows, BLOCK)?;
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

/// The DFlash2 draft and the model-side buffers of its rounds.
pub struct InklingDflash {
    pub draft: Draft,
    /// bf16 `[BLOCK, hidden]`: one round's block rows. Rows `1..` are `embed_norm(embed(mask))`, set once; row 0 is each round's anchor.
    block_rows: DevBuf,
    /// i32 `[1]`: the anchor id for its embedding lookup.
    anchor_id: DevBuf,
    /// bf16 `[1, hidden]`: the anchor's raw embedding row.
    anchor_raw: DevBuf,
    /// The anchor id's host bytes, queued on the model's stream ([`HostStage`]): the stream is non-blocking, so a pageable
    /// `cudaMemcpy` on the legacy default stream would not be ordered before the embedding lookup that reads it.
    stage: HostStage,
    /// Rounds drafted and rows absorbed (telemetry).
    pub rounds: u64,
    pub absorbed: u64,
}

impl InklingDflash {
    /// Wrap `draft` for a model of `cfg`: the mask rows of the block (`embed_norm(embed(mask_token))`, the target's own arithmetic) are
    /// computed here once. Syncs `st`.
    pub fn new(draft: Draft, cfg: &Inkling2Config, embed: &DevBuf, embed_norm: &DevBuf, st: &Stream) -> Result<Self, CudaError> {
        let h = cfg.hidden;
        let mut block_rows = DevBuf::zeroed_view(BLOCK * h * 2)?;
        let mut anchor_id = DevBuf::zeroed(4)?;
        let mut anchor_raw = DevBuf::zeroed_view(h * 2)?;
        anchor_id.upload(&[GEOM.mask_token])?;
        // the zeroing and the copy above are on the legacy default stream, which `st` (non-blocking) does not wait for
        gb_cuda::rt::device_sync()?;
        embed_row(embed, embed_norm, cfg, &anchor_id, &mut anchor_raw, &mut block_rows, 1, st)?;
        let mask = block_rows.subview(h * 2, h * 2);
        for r in 2..BLOCK {
            block_rows.copy_from_at(r * h * 2, &mask, 0, h * 2, st)?;
        }
        st.sync()?;
        Ok(Self { draft, block_rows, anchor_id, anchor_raw, stage: HostStage::new(), rounds: 0, absorbed: 0 })
    }

    /// Draft up to `want` tokens for `slot`, whose anchor `anchor` sits at position `p` (the context `[0, p)` is in the ring). `sampling`
    /// keys the walk's draws (temperature 0: the selector's argmax). Returns the drafts (one host sync, inside the round).
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        cfg: &Inkling2Config,
        embed: &DevBuf,
        embed_norm: &DevBuf,
        unembed: &gb_cuda::exl3_linear::Exl3Weights,
        slot: usize,
        p: usize,
        anchor: u32,
        want: usize,
        sampling: &gb_sampling::Sampling,
        st: &Stream,
    ) -> Result<Vec<u32>, ModelError> {
        self.stage.upload(&mut self.anchor_id, &[anchor as i32], st)?;
        embed_row(embed, embed_norm, cfg, &self.anchor_id, &mut self.anchor_raw, &mut self.block_rows, 0, st)?;
        let req = DraftReq { anchor, slot, p, sampling, want: want.clamp(1, crate::draft::DRAFTS), coverage: 1.0 };
        let picked = self.draft.propose_batch_scored_rows(&self.block_rows, unembed, cfg.vocab, &[req], st)?;
        // the round read its drafts back, so the stream has run the anchor's copy: release its bytes
        self.stage.sync(st)?;
        self.rounds += 1;
        Ok(picked.into_iter().next().map(|p| p.tokens).unwrap_or_default())
    }
}

/// Row `row` of `block` = `embed_norm(embed(id))` for the id in `id_dev` (the target's input embedding, its own kernels).
#[allow(clippy::too_many_arguments)]
fn embed_row(
    embed: &DevBuf,
    embed_norm: &DevBuf,
    cfg: &Inkling2Config,
    id_dev: &DevBuf,
    raw: &mut DevBuf,
    block: &mut DevBuf,
    row: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let h = cfg.hidden;
    unsafe {
        glue::embed(embed.ptr(), id_dev.ptr(), raw.ptr(), 1, h, cfg.vocab, st)?;
    }
    let mut out = block.subview(row * h * 2, h * 2);
    inkling2_loop::rmsnorm(raw, embed_norm, &mut out, 1, h, cfg.rms_norm_eps as f32, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_inkling_geometry_reads_four_taps_and_the_padded_head() {
        assert_eq!(GEOM.taps(), &[5, 23, 41, 48]);
        assert_eq!(GEOM.fc_in(), 4 * 2304);
        assert_eq!(GEOM.head_width(), 201_088);
        let cfg = super::super::config::tests::real();
        assert_eq!(cfg.mtp.target_layer_ids, GEOM.taps());
        assert_eq!((cfg.hidden, cfg.vocab, cfg.unpadded_vocab, cfg.lm_head_width()), (2304, 201_024, 200_058, 201_088));
        assert_eq!(cfg.logical_passes(), 48);
    }

    /// The published draft's config (`REXL3_INKLING_DFLASH2_DIR`, headers only): no mismatch against the geometry.
    #[test]
    fn the_published_draft_matches_the_geometry() {
        let Ok(dir) = std::env::var("REXL3_INKLING_DFLASH2_DIR") else {
            eprintln!("not run: REXL3_INKLING_DFLASH2_DIR is unset");
            return;
        };
        let cfg = super::super::config::tests::real();
        check(Path::new(&dir), &cfg).unwrap();
    }

    /// The target's config gives the structural check its tap space: 48 layer visits plus the final-norm sentinel, so the draft's taps
    /// 5 / 23 / 41 / 48 fit, and the geometry is the one `DraftGeom::KNOWN` finds for this target's hidden size and vocabulary.
    #[test]
    fn the_structural_check_reads_the_targets_visits_and_finds_the_inkling_geometry() {
        let cfg: serde_json::Value = serde_json::from_str(include_str!("testdata/config.json")).unwrap();
        let e = crate::draft::DraftExpect::from_target_config(&cfg, &GEOM).unwrap();
        assert_eq!((e.hidden, e.vocab, e.target_layers), (2304, 201_024, 49));
        let known: Vec<&str> =
            DraftGeom::KNOWN.iter().filter(|g| g.hidden == e.hidden && g.vocab == e.vocab).map(|g| g.name).collect();
        assert_eq!(known, vec!["inkling2-mini"]);
    }

    /// Our 4.00 bpw pack (`REXL3_INKLING_DFLASH2_Q4_DIR`, headers only) beside the Inkling target config: structurally the Inkling
    /// geometry (no pair is listed, so the boot gate reports it as "structural"), and the family's own check takes it.
    #[test]
    fn the_local_4bpw_draft_passes_the_structural_check() {
        let Ok(dir) = std::env::var("REXL3_INKLING_DFLASH2_Q4_DIR") else {
            eprintln!("not run: REXL3_INKLING_DFLASH2_Q4_DIR is unset");
            return;
        };
        let cfg: serde_json::Value = serde_json::from_str(include_str!("testdata/config.json")).unwrap();
        let pack = Pack::open(Path::new(&dir)).unwrap();
        let g = crate::draft::structural_check(&pack, &cfg).unwrap();
        assert_eq!(g.name, "inkling2-mini");
        // the published 4.00 bpw pack (r0b0tlab/Inkling-2-Mini-DFlash2-EXL3-4.00bpw @4eef0641)
        let fp = crate::fingerprint::fingerprint(&pack.ck);
        assert_eq!(fp, "sha256:79d3e882e51b3e457c0f84b96e6939afaf2017e964f0847e763fb9eb27abbee8");
        let c = crate::draft::DraftCheck { fingerprint: fp, geometry: g.name };
        assert_eq!(
            c.how("sha256:2da04587b4ba3993bcfa419f3041c113aac8c905f430cb3a9429fbc536bb13cd"),
            "structural (inkling2-mini)"
        );
        check(Path::new(&dir), &super::super::config::tests::real()).unwrap();
    }
}
