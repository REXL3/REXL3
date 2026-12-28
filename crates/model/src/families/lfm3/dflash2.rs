//! LFM3-1.7B / LFM3-VL-2B drafting with LiquidAI's DFlash2 draft (`--draft DIR`,
//! `LiquidAI/LFM3-1.7B-DFlash2` / `LiquidAI/LFM3-VL-2B-DFlash2`): the structural check, the
//! load (plain BF16 as published, or an optional K=8 EXL3 draft pack), and the model's side
//! of its rounds.
//!
//! The draft itself is the engine's shared [`crate::draft::Draft`] at
//! [`DraftGeom::LFM3_1_7B`] (`block_size = 16`: 1 verified anchor + 15 drafted tokens,
//! `target_layer_ids = [2, 6, 10, 18, 22]`, `mask_token_id = 124893`, GPT-J interleaved
//! RoPE `rope_neox = false`, no sliding window). The draft has no embedding table and no
//! lm_head of its own: they are the target's (`Lfm3Model` passes `embed_tokens` and the
//! target's EXL3 `lm_head` at runtime).
//!
//! **Block rows.** LFM3 has no `embed_norm`: a block row is the raw target embedding
//! `embed(id)`. Row 0 of each sequence's 16-row block is the anchor; rows `1..16` are
//! `embed(mask_token)` and are computed once at construction.

use super::config::Lfm3Config;
use crate::draft::{Draft, DraftGeom, DraftReq, Picked, MAX_DRAFT_SEQS};
use crate::error::ModelError;
use crate::pack::Pack;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::glue;
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use std::path::Path;

/// The geometry the LFM3 family drafts with (`block_size = 16`, 15 drafted tokens).
pub const GEOM: DraftGeom = DraftGeom::LFM3_1_7B;

/// Rows one absorb call may take: the draft's own context-row scratch width (the prefill piece width is
/// [`super::model::PIECE_ROWS`] = 4,096, so the model loops an absorb over its rows in slices of at most this many).
/// At 2,048 rows the draft's context scratch is `fc_in` (2,048 x 10,240 bf16 = 42 MB) + `ctx` (8 MB) + `pws` (~101 MB).
pub const ABSORB_ROWS: usize = 2048;
/// Drafted tokens per block (`GEOM.block_size - 1 = 15`).
pub const DRAFTS: usize = 16 - 1;

/// Check the draft pack in `dir` against [`GEOM`] and this target: its config and every
/// tensor (`crate::draft::config_mismatches`, `tensor_mismatches`), plus the target facts
/// the geometry assumes (hidden size, vocabulary, tap layers, RoPE theta and eps).
pub fn check(dir: &Path, cfg: &Lfm3Config) -> Result<Pack, ModelError> {
    let pack = Pack::open(dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    let mut bad = crate::draft::config_mismatches(&pack.ck.config, &GEOM);
    bad.extend(crate::draft::tensor_mismatches(&pack, &GEOM));
    if cfg.hidden != GEOM.hidden {
        bad.push(format!("the target's hidden size is {}, the draft reads {} wide taps", cfg.hidden, GEOM.hidden));
    }
    if cfg.vocab != GEOM.vocab {
        bad.push(format!("the target's vocabulary is {}, the draft's head is {}", cfg.vocab, GEOM.vocab));
    }
    let full = cfg.full_attn_layers();
    for &l in GEOM.taps() {
        if !full.contains(&l) {
            bad.push(format!("the draft taps layer {l}, which is not a full_attention layer of the target ({full:?})"));
        }
    }
    if (cfg.rope_full_theta - GEOM.rope_theta).abs() > 1e-6 * GEOM.rope_theta {
        bad.push(format!("the target's full-attention RoPE theta is {}, the draft's {}", cfg.rope_full_theta, GEOM.rope_theta));
    }
    if (cfg.norm_eps - GEOM.eps as f64).abs() > 1e-12 {
        bad.push(format!("the target's norm eps is {}, the draft's {}", cfg.norm_eps, GEOM.eps));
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

/// Load the checked draft `pack` for `slots` slots whose passes carry at most `piece_rows`
/// rows, beside a target head of `head_bits`. Supports both plain BF16 published packs and
/// EXL3 draft packs (`Draft::declare_geom` reads each linear as stored).
pub fn load(pack: &Pack, cfg: &Lfm3Config, head_bits: usize, slots: usize, piece_rows: usize) -> Result<LoadedDraft, ModelError> {
    let form = if pack.has_group("fc") { "exl3" } else { "bf16" };
    let before = crate::serve::mem_available();
    let mut ctx =
        crate::loadctx::LoadCtx::from_env_with_block(crate::draft::arena_block_bytes(pack, crate::draft::use_fp8_draft(GEOM)));
    let ctx_rows = piece_rows.clamp(1, ABSORB_ROWS);
    // passing the generic 8-row default (`BLOCK`) lets `declare_geom` take the geometry's own block (16)
    let (draft, bytes) = Draft::declare_geom(&mut ctx, pack, GEOM, head_bits, cfg.vocab, slots, ctx_rows, crate::draft::BLOCK)?;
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
pub struct Lfm3Dflash {
    pub draft: Draft,
    /// bf16 `[max_seqs * block, hidden]`: each sequence's block rows. Row 0 of a block is
    /// each round's anchor (`embed(anchor_id)`); rows `1..block` are `embed(mask_token)`, set once.
    rows: DevBuf,
    /// i32 `[max_seqs]`: the anchor ids of one batched round.
    anchor_ids: DevBuf,
    /// The block size (`16`) and rows per block.
    block: usize,
    /// Sequences one batched round carries (`Draft::max_seqs`).
    max_seqs: usize,
    /// The anchor ids' host bytes, queued on the model's stream as an async copy: the stream
    /// is non-blocking, so a pageable `cudaMemcpy` on the legacy default stream would not be
    /// ordered before the embedding lookup that reads it. The buffer stays in the struct so
    /// no per-round allocation or `HostStage` drain is needed; `propose_batch_scored_rows`
    /// drains the stream before returning, and the error path drains it too, so the buffer is
    /// never rewritten while an async copy still reads it.
    anchor_host: Vec<i32>,
    /// Rounds drafted (telemetry).
    pub rounds: u64,
}

impl Lfm3Dflash {
    /// Wrap `draft` for a target of `cfg`: the mask rows of every block (`embed(mask_token)`,
    /// raw target embedding, LFM3 has no embed norm) are computed here once. Syncs `st`.
    pub fn new(draft: Draft, cfg: &Lfm3Config, embed: &DevBuf, st: &Stream) -> Result<Self, CudaError> {
        let h = cfg.hidden;
        let block = draft.block.max(2);
        let max_seqs = draft.max_seqs.clamp(1, MAX_DRAFT_SEQS.min(128 / block));
        let mut rows = DevBuf::zeroed_view(max_seqs * block * h * 2)?;
        let anchor_ids = DevBuf::zeroed(max_seqs * 4)?;

        // embed(mask_token) once into a scratch row, then copy into every non-anchor block row
        let mask_id = DevBuf::from_slice(&[GEOM.mask_token])?;
        let mask_raw = DevBuf::zeroed_view(h * 2)?;
        // the copies above are on the legacy default stream, which `st` (non-blocking) does not wait for
        gb_cuda::rt::device_sync()?;
        unsafe {
            glue::embed(embed.ptr(), mask_id.ptr(), mask_raw.ptr(), 1, h, cfg.vocab, st)?;
        }
        for s in 0..max_seqs {
            for r in 1..block {
                rows.copy_from_at(((s * block + r) * h) * 2, &mask_raw, 0, h * 2, st)?;
            }
        }
        st.sync()?;
        Ok(Self { draft, rows, anchor_ids, block, max_seqs, anchor_host: vec![0; max_seqs], rounds: 0 })
    }

    /// Draft up to `want` tokens for `slot`, whose anchor `anchor` sits at position `p` (the
    /// context `[0, p)` is in the ring). `sampling` keys the walk (temperature 0: argmax).
    /// Returns the full [`Picked`] (tokens, confidence, margin and any captured lattice).
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        cfg: &Lfm3Config,
        embed: &DevBuf,
        unembed: &Exl3Weights,
        slot: usize,
        p: usize,
        anchor: u32,
        want: usize,
        sampling: &gb_sampling::Sampling,
        st: &Stream,
    ) -> Result<Picked, ModelError> {
        let req = DraftReq { anchor, slot, p, sampling, want: want.clamp(1, self.block - 1), coverage: 1.0 };
        let mut got = self.propose_batch(cfg, embed, unembed, &[req], st)?;
        Ok(got.pop().unwrap_or_default())
    }

    /// One batched draft round for `reqs` sequences (`<= max_seqs`). Shares every weight read of
    /// the draft and the target head across sequences and captures each round's selector lattice.
    pub fn propose_batch(
        &mut self,
        cfg: &Lfm3Config,
        embed: &DevBuf,
        unembed: &Exl3Weights,
        reqs: &[DraftReq],
        st: &Stream,
    ) -> Result<Vec<Picked>, ModelError> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > self.max_seqs {
            return Err(ModelError::Request(format!("a DFlash2 round of {n} sequences; the draft takes {}", self.max_seqs)));
        }
        let h = cfg.hidden;
        // Anchor ids into the struct-owned host buffer, queued on the model's stream. The
        // matching sync is only on the error path: `propose_batch_scored_rows` already drains
        // the stream to read its `Picked` results before returning `Ok`.
        let nbytes = n * 4;
        for (i, r) in reqs.iter().enumerate() {
            self.anchor_host[i] = r.anchor as i32;
        }
        // SAFETY: `anchor_ids` is a device buffer of at least `max_seqs * 4 >= nbytes` bytes and
        // `anchor_host` is readable for `nbytes` bytes and stays untouched until the stream drains
        // (in `propose_batch_scored_rows` on success, or the explicit sync below on error).
        unsafe {
            st.memcpy_h2d_async(self.anchor_ids.ptr(), self.anchor_host.as_ptr() as *const u8, nbytes)?;
        }
        let mut body = || -> Result<Vec<Picked>, ModelError> {
            let block = self.block;
            for i in 0..n {
                let dst = self.rows.ptr_at((i * block * h) * 2);
                let id = self.anchor_ids.ptr_at(i * 4);
                unsafe {
                    glue::embed(embed.ptr(), id, dst, 1, h, cfg.vocab, st)?;
                }
            }
            self.draft.propose_batch_scored_rows(&self.rows, unembed, cfg.vocab, reqs, st)
        };
        let picked = match body() {
            Ok(p) => p,
            Err(e) => {
                // no async copy may still read `anchor_host` once this call returns
                let _ = st.sync();
                return Err(e);
            }
        };
        self.rounds += n as u64;
        Ok(picked)
    }

    /// The rows buffer's bytes (for telemetry/tests).
    pub fn rows_bytes(&self) -> usize {
        self.rows.bytes()
    }

    /// Block size the draft was loaded with (16 for LFM3-*-DFlash2).
    pub fn block(&self) -> usize {
        self.block
    }

    /// Sequences one batched round carries.
    pub fn max_seqs(&self) -> usize {
        self.max_seqs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lfm3_geometry_is_pinned() {
        assert_eq!(GEOM.name, "lfm3-1.7b");
        assert_eq!(GEOM.block_size, 16);
        assert_eq!(GEOM.drafts(), 15);
        assert_eq!(GEOM.taps(), &[2, 6, 10, 18, 22]);
        assert_eq!(GEOM.mask_token, 124_893);
        assert!(!GEOM.rope_neox);
        assert_eq!(GEOM.arch, "DFlash2DraftLfm3");
        assert_eq!((GEOM.hidden, GEOM.intermediate), (2048, 6144));
        assert_eq!((GEOM.q_heads, GEOM.kv_heads), (16, 4));
        assert_eq!(GEOM.vocab, 128_000);
        assert_eq!(GEOM.fc_in(), 5 * 2048);
        assert_eq!(DRAFTS, GEOM.drafts());
    }

    #[test]
    fn the_target_taps_are_full_attention_layers() {
        let cfg = super::super::config::tests::real();
        let full = cfg.full_attn_layers();
        for &l in GEOM.taps() {
            assert!(full.contains(&l), "tap {l}");
        }
        assert_eq!(cfg.hidden, GEOM.hidden);
        assert_eq!(cfg.vocab, GEOM.vocab);
        assert_eq!(cfg.rope_full_theta, GEOM.rope_theta);
    }

    #[test]
    fn a_draft_pack_with_another_geometry_is_refused_by_name() {
        let cfg = super::super::config::tests::real();
        let dir = std::env::temp_dir().join(format!("rexl3-lfm3-dflash-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // an empty dir: Pack::open fails naming the directory
        let e = check(&dir, &cfg).err().expect("an empty dir is not a draft pack").to_string();
        assert!(e.contains("--draft"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
