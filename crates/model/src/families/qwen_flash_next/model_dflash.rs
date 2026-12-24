//! The Flash-Next model's side of the DFlash2 draft (`dflash.rs` has the design): the tap buffer the forward fills, the absorb of
//! committed rows into each slot's draft context (prompt chunks after their forward, windows once their keep counts are known), the
//! draft window a prefix snapshot keeps, and the draft call.
//!
//! Nothing here touches the trunk's state: the draft has its own ring and scratch, the taps are a copy of the streams, and every launch is
//! on the model's stream after the forward that wrote what it reads. So a draft can change how many tokens a round commits, never which.
//!
//! **The commit.** Flash-Next defers a window's recurrent-state commit into the next window's graph (`gdn::window_owed`). The draft's
//! absorb of the kept rows needs only the taps and the keep counts, not the state, so it never forces that commit: it runs once per window
//! and slot, at the first of a draft round, a flush, or the next window's preparation, always before the next forward overwrites the taps.

use super::super::prefix::CutSink;
use super::FlashNextModel;
use crate::draft::{Absorb, Draft, DraftReq, Picked, TAPS};
use crate::error::ModelError;
use crate::families::qwen_flash_next::config::{Member, TapRead};
use crate::families::qwen_flash_next::dflash::{tap_of_in, CtxBook, WINDOW};
use gb_cuda::dflash2::DraftCtxLayout;
use gb_cuda::{fn_mhc, DevBuf};
use gb_sampling::Sampling;
use std::collections::BTreeSet;

/// The DFlash2 draft and what the model keeps for it.
pub struct DflashState {
    pub draft: Draft,
    /// bf16 `[rows, TAPS * hidden]`: the taps of every row of the last forward (a prompt chunk or a window), until the next forward.
    taps: DevBuf,
    books: Vec<CtxBook>,
    /// Per slot, the first prompt position the draft must absorb (`dflash::ctx_from`; 0 unless the backend says so).
    from: Vec<usize>,
    /// The slots of the last window whose kept rows were absorbed already.
    absorbed_window: BTreeSet<usize>,
    /// Bytes of the draft's weights.
    pub weight_bytes: u64,
    /// The selector margin below which a greedy walk stops (see [`default_min_margin`]: [`GREEDY_MIN_MARGIN`] for Flash-Next,
    /// [`QWEN4_GREEDY_MIN_MARGIN`] for Qwen4-MoE; a test may lower it to 0 to read whole walks).
    pub min_margin: f32,
    /// Rows absorbed and rounds drafted (telemetry).
    pub absorbed: u64,
    pub rounds: u64,
}

/// One sequence asking the draft for drafts.
pub struct DflashAsk<'a> {
    pub slot: usize,
    /// The sequence so far, ending with the one token not yet fed to the trunk (the anchor).
    pub tokens: &'a [u32],
    /// Drafts wanted, 1..=7.
    pub depth: usize,
    /// The request's sampler when the walk draws as the target does (`None`: the selector's argmax).
    pub sampling: Option<Sampling>,
}

/// The largest absorb one call makes: below the ring's capacity, so a write never overwrites a position it also needs.
const ABSORB_PIECE: usize = WINDOW;
const _: () = assert!(DraftCtxLayout::DEFAULT_CAP > ABSORB_PIECE, "one absorb must fit the ring");

impl DflashState {
    /// Bytes this state allocated besides the draft itself (the tap buffer).
    pub fn tap_bytes(&self) -> u64 {
        self.taps.bytes() as u64
    }
}

/// The tap buffer's bytes for a model whose forwards carry at most `rows` rows of `hidden`.
pub fn tap_buffer_bytes(rows: usize, hidden: usize) -> u64 {
    (rows * TAPS * hidden * 2) as u64
}

/// Greedy walks stop paying target verify rows after the first selector margin below two.
/// Sampled walks stay complete: this cutoff was calibrated only for greedy decoding.
const GREEDY_MIN_MARGIN: f32 = 2.0;

/// The greedy cutoff of Qwen4-35B-A3B. [`GREEDY_MIN_MARGIN`] (calibrated on Qwen3.8-27B) truncated 92.5% of the greedy rounds of the
/// RadixArk Qwen4-35B-A3B DFlash2 draft before its 7th position on an RTX 4090 and GB10. A live sweep of `{0.0, 0.5, 1.0, 2.0}` on both
/// GPUs showed `0.0` (no greedy truncation; rely on the arbiter's depth choice) gives the highest overall and code throughput.
const QWEN4_GREEDY_MIN_MARGIN: f32 = 0.0;

/// The greedy cutoff Flash-Next uses on a discrete GPU (L40S): a margin below three quarters ends the greedy walk.
const DISCRETE_MIN_GREEDY_MARGIN: f32 = 0.75;

/// The greedy cutoff a serving boot of `member` uses: [`GREEDY_MIN_MARGIN`] (`2.0`) for Flash-Next,
/// [`DISCRETE_MIN_GREEDY_MARGIN`] (`0.75`) for Flash-Next on a discrete GPU, [`QWEN4_GREEDY_MIN_MARGIN`] (`0.0`) for Qwen4-MoE.
pub fn default_min_margin(member: Member, discrete: bool) -> f32 {
    match member {
        Member::FlashNext if discrete => DISCRETE_MIN_GREEDY_MARGIN,
        Member::FlashNext => GREEDY_MIN_MARGIN,
        Member::Qwen4Moe => QWEN4_GREEDY_MIN_MARGIN,
    }
}

/// Keep at least the first pick, but do not pay target verify rows beyond the first low-margin pick.
fn truncate_low_margin(mut p: Picked, sampling: Sampling, min_margin: f32) -> Picked {
    if sampling.temperature == 0.0 && !p.tokens.is_empty() {
        let keep = p.margin.iter().enumerate().find(|(_, &m)| m < min_margin).map_or(p.tokens.len(), |(i, _)| i + 1);
        p.tokens.truncate(keep);
        p.score.truncate(keep);
        p.margin.truncate(keep);
        p.lattice = None;
    }
    p
}

impl FlashNextModel {
    /// Give the model a DFlash2 draft. Must come before the first forward: every forward (and every captured window graph) carries the
    /// tap launches from then on. A model drafts with its MTP head or with a draft, not both.
    pub fn enable_dflash(&mut self, mut draft: Draft, weight_bytes: u64, sub_head_planned: u64) -> Result<(), ModelError> {
        if self.w.mtp.is_some() {
            return Err(ModelError::Config(
                "a Flash-Next model drafts with its MTP head or with a DFlash2 draft, not both".into(),
            ));
        }
        if !self.graphs.is_empty() {
            return Err(ModelError::Config("the DFlash2 draft joins the model before its first window".into()));
        }
        let (h, layers) = (self.cfg.hidden, self.w.layers.len());
        if draft.geom.hidden != h {
            return Err(ModelError::Config(format!(
                "the draft reads taps of {} but the target's hidden size is {h}",
                draft.geom.hidden
            )));
        }
        let want = self.cfg.member.draft_geom();
        if draft.geom.tap_layers != want.tap_layers || draft.geom.name != want.name {
            return Err(ModelError::Config(format!(
                "a {} draft (taps {:?}) for a {} target, whose draft is {} (taps {:?})",
                draft.geom.name,
                draft.geom.tap_layers,
                self.cfg.member.name(),
                want.name,
                want.tap_layers
            )));
        }
        // a tap reads layer L's output, or the next layer's read of it: that layer must exist
        let reach = usize::from(self.cfg.member.tap_read() == TapRead::NextAttnMix);
        if want.tap_layers.iter().any(|&l| l + reach >= layers) {
            return Err(ModelError::Config(format!("the draft taps layers {:?} of a model of {layers} layers", want.tap_layers)));
        }
        if draft.slots < self.opts.slots {
            return Err(ModelError::Config(format!(
                "the draft has {} context slots for a model of {}",
                draft.slots, self.opts.slots
            )));
        }
        // the draft's head is the target's whole lm_head
        if (self.w.lm_head.k, self.w.lm_head.n) != (h, self.cfg.vocab) {
            return Err(ModelError::Config(format!(
                "the DFlash2 draft's head is the target's lm_head, and this model holds {}x{} of {h}x{}",
                self.w.lm_head.k, self.w.lm_head.n, self.cfg.vocab
            )));
        }
        let vocab = crate::costs::DraftVocab::from_env()?;
        let mut added = 0;
        if let Some(ranges) = vocab.ranges() {
            added = draft.restrict_vocab(&self.w.lm_head, &ranges)?;
            if vocab == crate::costs::DraftVocab::Auto {
                draft.set_adaptive(Some(crate::costs::AUTO_MIN_IN_SET));
            }
            let kept: usize = ranges.iter().map(|(lo, hi)| hi - lo).sum();
            eprintln!(
                "rexl3 event=draft_vocab set={} columns={kept}/{} added_mib={}",
                vocab.name(),
                self.cfg.vocab,
                added / (1 << 20)
            );
        }
        if added as u64 != sub_head_planned {
            return Err(ModelError::Config(format!(
                "the DFlash2 restricted sub-head plan and allocation disagree: planned {sub_head_planned} bytes, allocated {added}"
            )));
        }
        let rows = self.rows;
        self.dflash = Some(DflashState {
            draft,
            taps: DevBuf::zeroed(tap_buffer_bytes(rows, h) as usize)?,
            books: vec![CtxBook::new(); self.opts.slots],
            from: vec![0; self.opts.slots],
            absorbed_window: BTreeSet::new(),
            weight_bytes: weight_bytes + added as u64,
            min_margin: default_min_margin(self.cfg.member, super::super::spec::discrete_gpu()),
            absorbed: 0,
            rounds: 0,
        });
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash(&self) -> Option<&DflashState> {
        self.dflash.as_ref()
    }

    /// Measurement only: the margin below which a greedy walk stops (see [`DflashState::min_margin`]). Serving never calls it.
    pub fn set_dflash_min_margin(&mut self, min_margin: f32) {
        if let Some(d) = self.dflash.as_mut() {
            d.min_margin = min_margin;
        }
    }

    /// The slot's draft context bookkeeping.
    pub fn dflash_book(&self, slot: usize) -> Option<CtxBook> {
        self.dflash.as_ref().map(|d| d.books[slot])
    }

    /// A new sequence in `slot` (`begin_slot`).
    pub(super) fn dflash_begin(&mut self, slot: usize) {
        if let Some(d) = self.dflash.as_mut() {
            d.books[slot] = CtxBook::new();
            d.from[slot] = 0;
        }
    }

    /// The first prompt position of `slot`'s prompt the draft must absorb (`dflash::ctx_from`): the backend says so before each slice.
    pub fn set_dflash_from(&mut self, slot: usize, from: usize) {
        if let Some(d) = self.dflash.as_mut() {
            d.from[slot] = from;
        }
    }

    /// The forward's tap after trunk layer `layer` (a device launch on the model's stream; inside a window graph when one is captured):
    /// the mean of the streams, for a member whose draft reads that ([`TapRead::StreamMean`]). Under sequence parallelism every rank
    /// computes and gathers its slice even though only rank 0 owns the draft: `tap_of_in` depends solely on the layer index, so the
    /// collective sequence stays symmetric.
    pub(super) fn dflash_tap(&mut self, layer: usize, rows: usize, sp: Option<(usize, usize)>) -> Result<(), ModelError> {
        if self.cfg.member.tap_read() != TapRead::StreamMean {
            return Ok(());
        }
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_streams);
        if let Some((r0, nr)) = sp {
            let xs = self.x_streams.slice(r0 * hc * h * 4, nr * hc * h * 4);
            let mut mixed = self.x_mixed.slice(r0 * h * 2, nr * h * 2);
            fn_mhc::hc_tap(&xs, &mut mixed, h, hc, h, 0, nr, &self.stream)?;
            self.tp.as_mut().expect("sp implies tp").allgather_bytes(&mut self.x_mixed, 0, nr * h * 2, &self.stream)?;
            if let Some(d) = self.dflash.as_mut() {
                if let Some(t) = tap_of_in(&d.draft.geom, layer) {
                    d.taps.copy_2d_from(t * h * 2, TAPS * h * 2, &self.x_mixed, 0, h * 2, h * 2, rows, &self.stream)?;
                }
            }
            return Ok(());
        }
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        let Some(t) = tap_of_in(&d.draft.geom, layer) else { return Ok(()) };
        fn_mhc::hc_tap(&self.x_streams, &mut d.taps, h, hc, TAPS * h, t * h, rows, &self.stream)?;
        Ok(())
    }

    /// The tap of trunk layer `layer - 1` for a member whose draft reads the next layer's attention input ([`TapRead::NextAttnMix`]):
    /// called by layer `layer` right after its attention pre-mix, it copies that read (`x_mixed`, bf16 `[rows, hidden]`) into the tap's
    /// column band. An existing kernel as it is (`glue::copy_rows`); nothing is computed for the draft.
    pub(super) fn dflash_tap_mixed(&mut self, layer: usize, rows: usize) -> Result<(), ModelError> {
        if layer == 0 || self.cfg.member.tap_read() != TapRead::NextAttnMix {
            return Ok(());
        }
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        let Some(t) = tap_of_in(&d.draft.geom, layer - 1) else { return Ok(()) };
        let h = self.cfg.hidden;
        assert!(self.x_mixed.bytes() >= rows * h * 2 && d.taps.bytes() >= rows * TAPS * h * 2);
        // SAFETY: `x_mixed` holds `rows` rows of `h` bf16 and `taps` `rows` rows of `TAPS * h` (asserted); the band starts at `t * h`.
        unsafe {
            gb_cuda::glue::copy_rows(
                self.x_mixed.ptr().cast_const(),
                h,
                (d.taps.ptr() as *mut u16).add(t * h).cast(),
                TAPS * h,
                rows,
                h,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// A new window replaces the last one: none of its slots has been absorbed yet.
    pub(super) fn dflash_new_window(&mut self) {
        if let Some(d) = self.dflash.as_mut() {
            d.absorbed_window.clear();
        }
    }

    /// Debug (the tap test): the tap buffer's first `rows` rows, bf16 bits `[rows][TAPS * hidden]`. Synchronises.
    pub fn dflash_tap_rows(&self, rows: usize) -> Result<Vec<u16>, ModelError> {
        let d = self.dflash.as_ref().ok_or_else(|| ModelError::Config("the model has no DFlash2 draft".into()))?;
        self.stream.sync()?;
        let mut v = vec![0u16; rows * TAPS * self.cfg.hidden];
        d.taps.download_range(0, &mut v)?;
        Ok(v)
    }

    /// A prompt chunk of `rows` rows of `slot` from `start` has run (the tap buffer holds its rows): absorb the rows the draft will read.
    /// A chunk that takes snapshots inside itself (`sink`) absorbs in the parts that end at its cuts, each the absorb a slice ending
    /// there makes: after a part the ring is the context of exactly the cut, its window goes to the snapshot, and the rows after the
    /// cut are absorbed from the first position `dflash::ctx_from` names at the cut.
    pub(super) fn dflash_prefill_chunk(
        &mut self,
        slot: usize,
        start: usize,
        rows: usize,
        mut sink: Option<&mut CutSink<'_>>,
    ) -> Result<(), ModelError> {
        let FlashNextModel { dflash, stream, .. } = self;
        let Some(d) = dflash.as_mut() else { return Ok(()) };
        let cuts = sink.as_deref().map_or(0, |s| s.bounds().len());
        let mut first = 0;
        for k in 0..=cuts {
            let end = sink.as_deref().and_then(|s| s.bounds().get(k).copied()).unwrap_or(rows);
            if let Some(range) = d.books[slot].prefill(start + first, end - first, d.from[slot]) {
                let piece = ABSORB_PIECE.min(d.draft.max_ctx_rows());
                let mut at = range.start;
                while at < range.end {
                    let n = (range.end - at).min(piece);
                    d.draft.absorb(&d.taps, at - start, n, slot, at, stream)?;
                    d.absorbed += n as u64;
                    at += n;
                }
            }
            if let Some(s) = sink.as_deref_mut().filter(|_| k < cuts) {
                let (len, book) = (s.len_of(k), d.books[slot]);
                s.save_draft(k, &d.draft, (book.ok && book.end == len).then(|| book.window_of(len)), stream)?;
                d.from[slot] = s.from_after(k);
            }
            first = end;
        }
        Ok(())
    }

    /// The deepest chain the draft block can produce (`min(DRAFTS, block - 1)`): a 4-row block gives 3 picks where the
    /// trained 8-row block gives 7. The arbiter's ask is clamped to this, so a short block is never priced for picks it
    /// cannot return.
    pub fn dflash_draft_depth(&self) -> usize {
        self.dflash.as_ref().map_or(crate::draft::DRAFTS, |d| crate::draft::DRAFTS.min(d.draft.block.saturating_sub(1)))
    }

    /// The kept rows of the last window join their slots' draft contexts, for every slot with a pending keep count not absorbed yet.
    /// Called before anything can overwrite the taps (a flush, the next window's preparation, a draft round); never applies the
    /// recurrent-state commit itself.
    pub(super) fn dflash_absorb_pending(&mut self) -> Result<(), ModelError> {
        let FlashNextModel { dflash, stream, last_window, pending, .. } = self;
        let (Some(d), Some(win)) = (dflash.as_mut(), last_window.as_ref()) else { return Ok(()) };
        let mut items: Vec<Absorb> = Vec::new();
        for (i, &slot) in win.seq_slot.iter().enumerate() {
            let slot = slot as usize;
            let Some(&k) = pending.get(&slot) else { continue };
            if k == 0 || !d.absorbed_window.insert(slot) {
                continue;
            }
            let rows = win.seq_rows(i);
            let n = k.min(rows.len());
            let pos0 = win.positions[rows.start] as usize;
            if d.books[slot].window(pos0, n) {
                items.push(Absorb { row0: rows.start, n, slot, pos0 });
            }
        }
        if !items.is_empty() {
            d.absorbed += items.iter().map(|a| a.n as u64).sum::<u64>();
            d.draft.absorb_batch(&d.taps, &items, stream)?;
        }
        Ok(())
    }

    /// Whether `slot` may draft for a sequence of `tokens` tokens (the last one not yet fed): its context ends right before the anchor and
    /// covers its window. Counts the last window's pending keep, which the round absorbs first.
    pub fn dflash_ready(&self, slot: usize, tokens: usize) -> bool {
        let Some(d) = self.dflash.as_ref() else { return false };
        if tokens == 0 || slot >= d.books.len() {
            return false;
        }
        let mut b = d.books[slot];
        if !d.absorbed_window.contains(&slot) {
            if let (Some(win), Some(&k)) = (self.last_window.as_ref(), self.pending.get(&slot)) {
                if let Some(i) = win.seq_slot.iter().position(|&s| s as usize == slot) {
                    let rows = win.seq_rows(i);
                    if k > 0 && !b.window(win.positions[rows.start] as usize, k.min(rows.len())) {
                        return false;
                    }
                }
            }
        }
        b.ready(tokens - 1)
    }

    /// One draft round for the asking sequences (every one must be [`FlashNextModel::dflash_ready`]): their drafts, in ask order.
    /// Absorbs the last window's kept rows first; leaves the deferred recurrent-state commit to the next window.
    pub fn dflash_draft(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        for a in asks {
            if !self.dflash_ready(a.slot, a.tokens.len()) {
                return Err(ModelError::Request(format!(
                    "slot {} cannot draft at position {}",
                    a.slot,
                    a.tokens.len().saturating_sub(1)
                )));
            }
        }
        self.dflash_absorb_pending()?;
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        let samplings: Vec<Sampling> = asks.iter().map(|a| a.sampling.unwrap_or(greedy)).collect();
        let reqs: Vec<DraftReq> = asks
            .iter()
            .zip(&samplings)
            .map(|(a, s)| DraftReq {
                anchor: *a.tokens.last().expect("checked above"),
                slot: a.slot,
                p: a.tokens.len() - 1,
                sampling: s,
                want: a.depth.clamp(1, crate::draft::DRAFTS),
                coverage: self.dflash.as_ref().map_or(1.0, |d| d.draft.coverage(&a.tokens[a.tokens.len().saturating_sub(64)..])),
            })
            .collect();
        let FlashNextModel { dflash, w, stream, cfg, .. } = self;
        let d = dflash.as_mut().expect("checked by dflash_ready");
        let mut out = Vec::with_capacity(reqs.len());
        for chunk in reqs.chunks(d.draft.max_seqs) {
            let picked = d.draft.propose_batch_scored(&w.embed, &w.lm_head, cfg.vocab, chunk, stream)?;
            out.extend(picked.into_iter().zip(chunk).map(|(p, r)| truncate_low_margin(p, *r.sampling, d.min_margin).tokens));
        }
        d.rounds += 1;
        Ok(out)
    }

    /// The draft window of `slot` after `len` prompt tokens, as a snapshot keeps it: the positions it holds, if its context is sound there.
    pub(crate) fn dflash_window_of(&self, slot: usize, len: usize) -> Option<std::ops::Range<usize>> {
        let b = self.dflash.as_ref()?.books[slot];
        (b.ok && b.end == len).then(|| b.window_of(len))
    }

    /// Copy the draft ring's positions `w` of `slot` into snapshot `snap` of the per-layer buffers `dk` / `dv`.
    pub(crate) fn dflash_save_window(
        &self,
        slot: usize,
        w: std::ops::Range<usize>,
        dk: &mut [DevBuf],
        dv: &mut [DevBuf],
        snap: usize,
    ) -> Result<(), ModelError> {
        let d = self.dflash.as_ref().ok_or_else(|| ModelError::Config("the model has no DFlash2 draft".into()))?;
        d.draft.save_window(slot, w.start, w.len(), dk, dv, snap, &self.stream)
    }

    /// Put a snapshot's draft window (`lo..len`, or none) back into `slot`'s ring (a prefix restore of `len` tokens): the slot's context is
    /// then the snapshot's.
    pub(crate) fn dflash_load_window(
        &mut self,
        slot: usize,
        win: Option<usize>,
        len: usize,
        dk: &[DevBuf],
        dv: &[DevBuf],
        snap: usize,
    ) -> Result<(), ModelError> {
        let FlashNextModel { dflash, stream, .. } = self;
        let Some(d) = dflash.as_mut() else { return Ok(()) };
        d.books[slot] = match win {
            Some(lo) => {
                d.draft.load_window(slot, lo, len - lo, dk, dv, snap, stream)?;
                CtxBook { ok: true, lo, end: len }
            }
            None => CtxBook { ok: false, lo: len, end: len },
        };
        Ok(())
    }
}

#[cfg(test)]
mod margin_tests {
    use super::*;
    use crate::draft::Picked;

    #[test]
    fn margin_truncation_is_automatic_for_greedy_and_sampled_walks_stay_complete() {
        let p = Picked { tokens: vec![10, 11, 12, 13], score: vec![0.0; 4], margin: vec![8.0, 1.0, 7.0, 0.0], lattice: None };
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        let sampled = Sampling { temperature: 1.0, ..Sampling::default() };
        assert_eq!(truncate_low_margin(p.clone(), greedy, GREEDY_MIN_MARGIN).tokens, vec![10, 11]);
        assert_eq!(truncate_low_margin(p, sampled, GREEDY_MIN_MARGIN).tokens, vec![10, 11, 12, 13]);
    }

    #[test]
    fn a_greedy_walk_always_keeps_its_first_draft() {
        let p = Picked { tokens: vec![10, 11], score: vec![0.0; 2], margin: vec![1.0, 0.0], lattice: None };
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        assert_eq!(truncate_low_margin(p, greedy, GREEDY_MIN_MARGIN).tokens, vec![10]);
    }

    /// The same walk under the two cutoffs: a margin of 1.5 or 0.7 is cut by Flash-Next's 2.0 and kept by Qwen4's 0.0.
    #[test]
    fn the_qwen4_cutoff_keeps_the_low_margin_drafts_the_flash_next_cutoff_cuts() {
        let p = Picked { tokens: vec![10, 11, 12], score: vec![0.0; 3], margin: vec![1.5, 0.7, 3.0], lattice: None };
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        assert_eq!(truncate_low_margin(p.clone(), greedy, GREEDY_MIN_MARGIN).tokens, vec![10]);
        assert_eq!(truncate_low_margin(p, greedy, QWEN4_GREEDY_MIN_MARGIN).tokens, vec![10, 11, 12]);
    }

    /// `0` disables the greedy truncation: a margin (a gap, never below zero) is never below it.
    #[test]
    fn a_zero_cutoff_never_truncates_a_greedy_walk() {
        let p = Picked { tokens: vec![10, 11, 12], score: vec![0.0; 3], margin: vec![0.0, 0.0, 0.25], lattice: None };
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        assert_eq!(truncate_low_margin(p, greedy, 0.0).tokens, vec![10, 11, 12]);
    }

    #[test]
    fn default_min_margin_selects_each_members_cutoff() {
        assert_eq!(default_min_margin(Member::Qwen4Moe, false), 0.0);
        assert_eq!(default_min_margin(Member::FlashNext, false), GREEDY_MIN_MARGIN);
        assert_eq!(default_min_margin(Member::FlashNext, true), DISCRETE_MIN_GREEDY_MARGIN);
        assert_eq!(DISCRETE_MIN_GREEDY_MARGIN, 0.75);
        // the discrete cutoff ends the greedy walk at the first margin below 0.75
        let p = Picked {
            tokens: vec![10, 11, 12, 13, 14, 15, 16],
            score: vec![0.0; 7],
            margin: vec![8.0, 1.0, 0.5, 0.0, 7.0, 0.25, 0.1],
            lattice: None,
        };
        let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
        assert_eq!(truncate_low_margin(p, greedy, default_min_margin(Member::FlashNext, true)).tokens, vec![10, 11, 12]);
    }
}
