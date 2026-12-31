//! The `gb_engine::Backend` of the Bailing family: prefill chunks, decode/verify windows, the lazy KDA commit, the
//! native `L72` MTP drafter and the prefix cache (snapshot at a cut, restore from a hit). A prompt is prefilled one model chunk
//! a `prefill_slice` ([`SlicePlan`]): the engine gets control back between chunks, so a cancelled or expired request stops at
//! the next chunk instead of at the prompt's end. The chunks are the ones a whole-prompt call runs (`BailingModel::prefill_chunk`:
//! `prefill_rows` rows from the segment's start, a new segment at the planned snapshot cut). The teacher-forced prompt readout
//! (`prompt_logprobs`, `Backend::score_rows_supported`) runs one prefill chunk a slice and reduces every row of it on the device
//! (`gb_cuda::logprob::rows_f16`: the head writes fp16); last-row scoring (`/v1/decisions`) is not served.

use super::model::BailingModel;
use super::vision::{self, PlaceholderRun, ProjectedImage};
use crate::forward::Candidates;
use crate::rows::RowBatch;
use gb_engine::score::{RowRecords, ScoreStep};
use gb_engine::{
    Backend, BackendError, CacheBudget, Captured, CutStep, ImageSpan, PrefillStep, PrefixCaps, PrefixHandle, Proposal,
    ProposeRequest, RowOutput, RowRequest, TreeRequest,
};
use gb_sampling::Sampling;
use std::collections::BTreeMap;

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> RowOutput {
    let ids = c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect();
    let values = c.vals[r * c.count..r * c.count + n].to_vec();
    RowOutput { ids, values }
}

/// The prefill path id of this family: one arithmetic for every prompt length (a prefill chunk is the trunk
/// kernels' bits at any row count), so a snapshot is interchangeable across totals.
pub const PATH_ID: u32 = 1;

/// Tokens the engine rounds a planned prefix cut down to a multiple of. A KDA prefix snapshot resumes by running
/// `kda::window_chunked` over the tail, whose recurrence advances in 16-row chunks: a cut on that grid means the resumed
/// chunk never re-derives a partial chunk of an already-snapshotted prefix. (KV pages of this family are whole-page
/// snapshots already; this is the KDA chunk grid, not the page size.)
pub const CUT_ALIGN: usize = super::alloc::PREFILL_ALIGN;

/// Bytes of one host-RAM snapshot slot apart from its MLA page copies: every KDA layer's committed state as the pool holds it (both
/// state buffers, the conv history and the parity word: `kda::Dims::slot_bytes`, 8.14 MiB a layer on Ling-3.1) and, when the MTP head
/// drafts, its tap ring (`CAP_TAPS` bf16 rows, 64 MiB): 576.9 MiB for Ling-3.1 with MTP. A snapshot also copies the
/// MLA pages of its prefix to host RAM (one KV page's bytes per 256 tokens, `MlaCacheSnap`); those copies are the cache's pages in the
/// plan (`engine::build_engine`), so this is the plan's snapshot slot.
pub fn snapshot_fixed_bytes(cfg: &super::config::BailingConfig, with_mtp: bool) -> u64 {
    let dims = gb_cuda::kda::Dims { heads: cfg.kda.heads, hidden: cfg.hidden };
    let kda = cfg.kda_layers().len() as u64 * dims.slot_bytes() as u64;
    let mtp = if with_mtp { (super::model::CAP_TAPS * cfg.hidden * 2) as u64 } else { 0 };
    kda + mtp
}

/// Whether a snapshot at `cut` of a prefill segment that starts at `start` lies on the segment's KDA chunk grid (a whole number of
/// `engine::CUT_GRID`-row chunks after `start`): the prefill's chunks start there too, so the snapshot holds a cold prefill's bits.
pub fn on_cut_grid(cut: usize, start: usize) -> bool {
    cut >= start && (cut - start) % super::engine::CUT_GRID == 0
}

/// What a prefill planned at its first slice, kept per slot until the prompt ends, fails or is released: the prompt's length, where the
/// next slice must start, and the snapshot cuts it stops at (ascending). The plan is made ONCE, from the slot's state and the host's
/// memory at the first slice, exactly as a whole-prompt call made it, so the chunk boundaries of a prompt do not depend on how many
/// calls it takes or on what the host's memory does on the way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicePlan {
    pub total: usize,
    pub next: usize,
    pub active: Vec<usize>,
}

/// The snapshot cuts a prefill segment that starts at `start` of a prompt of `total` tokens stops at: the cuts after `start`, on the
/// segment's KDA chunk grid ([`on_cut_grid`]), that `allowed` accepts (the host-memory guard of a capturing call), and of those the
/// last `limit`.
pub fn plan_active_cuts(
    cuts: &[usize],
    start: usize,
    total: usize,
    limit: usize,
    mut allowed: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    let mut eligible: Vec<usize> =
        cuts.iter().copied().filter(|&c| c > start && c <= total && on_cut_grid(c, start)).filter(|&c| allowed(c)).collect();
    if eligible.len() > limit {
        eligible.split_off(eligible.len() - limit)
    } else {
        eligible
    }
}

/// Where the slice that starts at `done` ends: one model chunk (`rows` rows) on, the next planned cut, or the prompt's end, whichever
/// is first. A whole-prompt call cuts a segment into `rows`-row chunks from the segment's start and begins a new segment at every
/// planned cut; `done` is always a segment start plus a whole number of chunks, so these are the same boundaries.
pub fn slice_end(done: usize, total: usize, rows: usize, active: &[usize]) -> usize {
    let chunk_end = done.saturating_add(rows.max(1)).min(total);
    active.iter().copied().find(|&c| c > done).map_or(chunk_end, |c| c.min(chunk_end))
}

/// How a prompt's prefill is handed to the engine. One slot: one chunk a call ([`SlicePlan`]), so the engine gets control back between
/// chunks. More than one slot: the whole prompt in one call (the same chunks, run back to back), because a sliced prefill lets another
/// slot's decode window run between two chunks of this prompt, and no pack test has yet compared that interleaving bit for bit with
/// the whole-prompt call. The shipped profile serves one slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Sliced,
    Whole,
}

impl PrefillMode {
    /// Why the engine's prefill row cap does not reach this mode ([`gb_engine::RowLimit::Unsupported`], printed at boot).
    pub fn row_limit_reason(self) -> &'static str {
        match self {
            PrefillMode::Sliced => "one model chunk a slice (the chunk size is fixed for bit-exact prefill)",
            PrefillMode::Whole => "whole prompt in one call (more than one slot)",
        }
    }
    pub fn for_slots(slots: usize) -> Self {
        if slots <= 1 {
            PrefillMode::Sliced
        } else {
            PrefillMode::Whole
        }
    }

    /// The boot line naming the mode (logged once by the engine builder).
    pub fn boot_line(self) -> &'static str {
        match self {
            PrefillMode::Sliced => "rexl3 event=ling31_prefill sliced=on",
            PrefillMode::Whole => "rexl3 level=info event=ling31_prefill sliced=off reason=\"slots>1, interleaving unproven\"",
        }
    }
}

/// The prefix cache namespace of this pack pair: everything a snapshot's bytes depend on besides the tokens
/// (the pack's fingerprint, whether the MTP drafter is on, the page size, the cache formats, and the
/// Gated-MLA arithmetic contract — P2's tensor-core bits differ from P1's, so a snapshot written under one
/// contract must never be restored under the other).
pub fn prefix_namespace(target_fingerprint: &str, mtp: bool) -> u64 {
    let c = super::contract::current();
    let text = format!(
        "rexl3-bailing-prefix-cache-v1|{target_fingerprint}|mtp={}|page={}|kv=bf16|state=f32+bf16|mla={}{}",
        if mtp { "l72" } else { "none" },
        crate::kvtables::BLOCK_TOKENS,
        c.id(),
        c.arith_tag(),
    );
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

pub struct BailingBackend {
    pub model: BailingModel,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    /// The MTP native drafter is on when the model carries the L72 layer (engine config turns drafting on).
    with_mtp: bool,
    /// The prefix cache this backend reserved (its namespace and budget), when one is enabled.
    prefix: Option<PrefixCaps>,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`): the records of the rows scored so far.
    records: BTreeMap<usize, RowRecords>,
    /// Rows of one readout slice (`None`: the model's `prefill_rows`, the chunk a plain prefill runs). A slice is one prefill
    /// chunk, on the grid of this many rows from the prompt's start. A value is taken as `--prefill-chunk` is
    /// (`alloc::prefill_chunk_for`: 128 to 4096 rows on the 16-row grid), so a readout only runs chunk sizes the server can
    /// run: 16-row chunk grids are not a served configuration and leave other bits now and then (see the real-pack test).
    pub readout_chunk: Option<usize>,
    /// The slot and head-buffer rows of each request of the last `step`, in its order (`RowBatch::seq_rows`): where
    /// [`BailingBackend::step_row`] reads a step row's full logits. Recorded only while some slot is watched.
    last_rows: Vec<(usize, Vec<usize>)>,
    /// The prefills in flight, by slot ([`SlicePlan`]).
    slices: BTreeMap<usize, SlicePlan>,
    /// Sliced or whole-prompt prefill ([`PrefillMode::for_slots`]).
    pub prefill_mode: PrefillMode,
}

/// The token each row of prompt rows `from..to` is asked about: row `i` predicts `prompt[i + 1]`; the prompt's last row has none
/// (-1).
pub fn next_tokens(prompt: &[u32], from: usize, to: usize) -> Vec<i32> {
    (from..to).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect()
}

/// Where a readout slice that starts at `done` ends: the next multiple of `chunk` rows from the prompt's start, or the prompt's end.
pub fn readout_slice_end(done: usize, total: usize, chunk: usize) -> usize {
    let chunk = chunk.max(1);
    (done + chunk - done % chunk).min(total)
}

impl BailingBackend {
    pub fn new(model: BailingModel, with_mtp: bool) -> Self {
        Self {
            error: None,
            fatal: None,
            with_mtp,
            prefix: None,
            records: BTreeMap::new(),
            readout_chunk: None,
            last_rows: Vec::new(),
            slices: BTreeMap::new(),
            prefill_mode: PrefillMode::for_slots(model.slots),
            model,
        }
    }

    /// Enable the prefix cache: allocates `budget.snapshot_slots` snapshot slots. `namespace` binds every key to what
    /// the snapshots depend on (see `serve::prefix_namespace`). The KV pool must already hold `budget.page_blocks`
    /// pages more than admission hands out (the engine's plan does that).
    pub fn with_prefix_cache(mut self, namespace: u64, budget: CacheBudget) -> Result<Self, crate::error::ModelError> {
        if budget.enabled() {
            self.model.enable_prefix_cache(budget.snapshot_slots);
            self.prefix = Some(PrefixCaps { namespace, budget });
        }
        Ok(self)
    }

    fn record(&mut self, what: &str, e: &crate::error::ModelError, fatal_anyway: bool) {
        let fatal = fatal_anyway || e.is_fatal();
        let message = format!("{what}: {e}");
        eprintln!("rexl3 level={} event=backend_error {message}", if fatal { "fatal" } else { "error" });
        if fatal {
            self.fatal.get_or_insert(BackendError::fatal(message));
        } else if self.error.is_none() {
            self.error = Some(BackendError::retryable(message));
        }
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn drop_slot(&mut self, slot: usize) {
        self.slices.remove(&slot);
        self.model.end_slot(slot);
    }

    /// One slice of a `prompt_logprobs` readout: one prefill chunk of the prompt (the trunk's prefill kernels, as a plain prefill
    /// runs them; the KDA recurrence starts its 16-row grid at the chunk's first row, which is on the grid of the prompt's start
    /// because every slice ends on a multiple of the chunk), then the records of the chunk's rows, read while its final-normed
    /// rows are still on the device. No snapshot is taken or restored (the readout is submitted without the prefix cache); the
    /// last slice also returns the last row's logits.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<ScoreStep, crate::error::ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(crate::error::ModelError::Request("empty or completed score slice".into()));
        }
        if done == 0 {
            self.model.begin_slot(slot)?;
        }
        let chunk =
            self.readout_chunk.map_or(self.model.prefill_rows, super::alloc::prefill_chunk_for).min(self.model.prefill_rows);
        let end = readout_slice_end(done, n, chunk);
        self.model.prefill_chunk(slot, done, &prompt[done..end], None)?;
        let rec = self
            .records
            .get_mut(&slot)
            .ok_or_else(|| crate::error::ModelError::Request("no readout was begun in this slot".into()))?;
        self.model.chunk_row_records(&next_tokens(prompt, done, end), rec)?;
        let row = if end == n { Some(self.model.chunk_row_logits(end - done - 1)?) } else { None };
        Ok(ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// One slice of the prefill of `prompt` from `done`: one model chunk, ending early at a planned snapshot cut, where a snapshot of
    /// the slot is taken when this call asks for one (`capture`, and the cut is among its `cuts`: ascending, absolute). The first slice
    /// of a prompt plans its cuts ([`SlicePlan`]); the later ones follow that plan, so the prompt runs the chunks a whole-prompt call
    /// runs (`BailingModel::prefill_chunk` over each segment) whatever the engine does between them. The last slice returns the last
    /// row's candidates.
    fn prefill_at(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        candidates: usize,
        cuts: &[usize],
        capture: bool,
    ) -> CutStep {
        let n = prompt.len();
        if self.dead() {
            return CutStep { step: PrefillStep { done: n, row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        let mut taken: Vec<u32> = Vec::new();
        let mut captured: Vec<Captured> = Vec::new();
        let result = (|| -> Result<PrefillStep, crate::error::ModelError> {
            if done == 0 {
                self.model.begin_slot(slot)?;
            }
            if done >= n {
                // a full hit (restored exactly to the prompt's end): no tokens to prefill, and the restored state already
                // holds the last row, so it must not run again (a window of it would step every KDA state and conv history
                // past it once more and rewrite its MLA rows from those). Its candidates are the head over its normed trunk
                // row, which the restored MTP tap ring holds: the bytes and the kernel of the cold prefill's last row.
                self.slices.remove(&slot);
                let c = self.model.tap_candidates(slot, n - 1, candidates)?;
                self.model.keep_head_row(slot)?;
                return Ok(PrefillStep { done: n, row: Some(row_of(&c, 0, candidates)) });
            }
            // the plan of this prompt: the one its first slice made, or (a first slice: no plan, or one that is not this prompt's
            // next slice) a new one
            let planned = self.slices.get(&slot).filter(|p| p.total == n && p.next == done && done > 0).map(|p| p.active.clone());
            let active = match planned {
                Some(active) => active,
                None => {
                    let has_prefix = self.prefix.is_some();
                    let cap_limit = if !capture {
                        cuts.len()
                    } else if has_prefix {
                        // at most one snapshot cut per prompt: the furthest eligible cut. More cuts would split the prompt into
                        // extra segments and download redundant KDA states (each snapshot is ~540 MiB) for no cache benefit
                        self.model.prefix_free_snapshots().min(1)
                    } else {
                        0
                    };
                    // only cuts on the segment's KDA chunk grid (`engine::CUT_GRID` rows from its first row, `done`): a snapshot off
                    // the grid would resume with other bits than a cold prefill (the engine's cuts are on it already,
                    // `engine::prefix_config`). Cuts the host-memory guard declines (`BailingModel::can_snapshot_prefix`) are
                    // counted, never silent
                    let mut declined = 0u64;
                    let mut first_declined: Option<super::model::SnapshotHeadroom> = None;
                    let model = &self.model;
                    let active = plan_active_cuts(cuts, done, n, cap_limit, |c| {
                        if capture && !model.can_snapshot_prefix(c) {
                            if let Some(h) = model.snapshot_headroom(c).filter(|h| h.avail < h.needed) {
                                declined += 1;
                                first_declined.get_or_insert(h);
                            }
                            return false;
                        }
                        true
                    });
                    if let Some(h) = first_declined {
                        super::counters::note_skipped_low_memory(declined, h.avail, h.needed);
                    }
                    active
                }
            };
            let seg_end = slice_end(done, n, self.model.prefill_rows, &active);
            if seg_end <= done || seg_end > n {
                // never a slice that does not advance: the engine would call again for ever
                return Err(crate::error::ModelError::Request(format!(
                    "prefill slice {done}..{seg_end} of {n} does not advance"
                )));
            }
            if seg_end == n {
                self.slices.remove(&slot);
            } else {
                self.slices.insert(slot, SlicePlan { total: n, next: seg_end, active: active.clone() });
            }
            // the cut is planned once; a snapshot is taken there only for a call that still asks for it (the engine drops a cut it
            // no longer wants and then calls without it: the slice still ends at the planned cut, so the chunks do not move)
            let is_cut = active.contains(&seg_end) && capture && cuts.contains(&seg_end);
            let want = (seg_end == n).then_some(candidates);
            let last = self.model.prefill_chunk(slot, done, &prompt[done..seg_end], want)?;
            if want.is_some() && last.is_some() {
                // the prompt's last row, kept for a watched slot before a snapshot at the prompt's end can absorb the MTP layer
                self.model.keep_head_row(slot)?;
            }
            if is_cut && !self.model.can_snapshot_prefix(seg_end) {
                // the guard passed when the cut was planned and fails now (memory moved while the segment prefilled)
                if let Some(h) = self.model.snapshot_headroom(seg_end).filter(|h| h.avail < h.needed) {
                    super::counters::note_skipped_low_memory(1, h.avail, h.needed);
                }
            }
            if is_cut && self.model.can_snapshot_prefix(seg_end) {
                if let Some(snap) = self.model.alloc_snapshot() {
                    taken.push(snap);
                    // pre-absorb L72 up to the cut so the snapshot's MTP state already has the absorbed pages
                    // (`absorbed = seg_end - 1`, `head_dirty = false`): a warm hit then only re-absorbs the tail,
                    // instead of re-absorbing the whole prompt inside the first `mtp_propose`
                    match self
                        .model
                        .mtp_absorb_up_to(slot, &prompt[..seg_end])
                        .and_then(|_| self.model.prefix_snapshot(slot, snap, seg_end))
                    {
                        Ok(()) => {
                            taken.clear();
                            captured.push(Captured { len: seg_end, handle: PrefixHandle { snap, pages: Vec::new() } });
                        }
                        Err(e) => {
                            // the cut is lost and the prompt goes on cold: counted and logged, not swallowed
                            super::counters::note_capture_failed(&e.to_string());
                            taken.clear();
                            self.model.release_prefix(snap);
                        }
                    }
                }
            }
            Ok(PrefillStep { done: seg_end, row: if seg_end == n { last.map(|c| row_of(&c, 0, candidates)) } else { None } })
        })();
        match result {
            Ok(step) => CutStep { step, captured },
            Err(e) => {
                for snap in taken {
                    self.model.release_prefix(snap);
                }
                for c in &captured {
                    self.model.release_prefix(c.handle.snap);
                }
                self.record(&format!("prefill of slot {slot}"), &e, false);
                self.drop_slot(slot);
                CutStep { step: PrefillStep { done: n, row: Some(nan_row(candidates)) }, captured: Vec::new() }
            }
        }
    }

    /// Prefill `prompt` from `done` to its end when it carries images (`images`: the spans of its placeholder runs, in prompt order).
    /// Each run's rows take the run's encoder rows (`ProjectedImage`), every row takes its 3-D position (`vision::prompt_rope3`), the
    /// slot's rope delta is the prompt's, and the prefill runs in pieces of `prefill_rows` rows. No snapshot is taken for such a prompt
    /// (a snapshot would need its rope delta too), so its cuts are not taken and a prompt is never restored whole.
    fn prefill_mm_at(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        let n = prompt.len();
        if self.dead() {
            return PrefillStep { done: n, row: Some(nan_row(candidates)) };
        }
        let result = (|| -> Result<PrefillStep, crate::error::ModelError> {
            if done == 0 {
                self.model.begin_slot(slot)?;
            }
            if done >= n {
                return Err(crate::error::ModelError::Request(
                    "an image prompt is never restored whole: no snapshot takes one".into(),
                ));
            }
            let (tokens, merge, hidden) = match (self.model.cfg.tokens.clone(), self.model.cfg.vision.as_ref()) {
                (Some(t), Some(v)) => (t, v.spatial_merge_size, self.model.cfg.hidden),
                _ => {
                    return Err(crate::error::ModelError::Request(
                        "this checkpoint has no vision tower: images cannot be prefilled".into(),
                    ))
                }
            };
            let (runs, grids, feats) = image_plan(images, merge, hidden)?;
            for r in &runs {
                let aligned = r.start >= 1
                    && r.start + r.tokens <= n
                    && prompt[r.start - 1] == tokens.vision_start
                    && prompt[r.start..r.start + r.tokens].iter().all(|&t| t == tokens.image);
                if !aligned {
                    return Err(crate::error::ModelError::Request(format!(
                        "the image run at row {} ({} placeholders) is not after a vision start in the prompt",
                        r.start, r.tokens
                    )));
                }
            }
            let (rope3, delta) =
                vision::prompt_rope3(prompt, &grids, &tokens, merge).map_err(crate::error::ModelError::Request)?;
            self.model.set_rope_delta(slot, delta)?;
            // the drafter's absorbed rows read the prompt's own (T, H, W) rows from here (`model::mtp_absorb`)
            self.model.set_mm_rope3(slot, &rope3)?;
            let piece = self.model.prefill_rows;
            let mut cur = done;
            let mut last = None;
            while cur < n {
                let end = (cur + piece).min(n);
                let placed: Vec<(usize, &[u16])> = vision::scatter_runs(&runs, cur..end)
                    .iter()
                    .map(|s| (s.row, &feats[s.image].bf16[s.first * hidden..(s.first + s.rows) * hidden]))
                    .collect();
                let want = (end == n).then_some(candidates);
                last = self.model.prefill_piece_mm(slot, cur, &prompt[cur..end], &placed, &rope3[3 * cur..3 * end], want)?;
                cur = end;
            }
            Ok(PrefillStep { done: n, row: last.map(|c| row_of(&c, 0, candidates)) })
        })();
        match result {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e, false);
                self.drop_slot(slot);
                PrefillStep { done: n, row: Some(nan_row(candidates)) }
            }
        }
    }
}

/// The image spans of an image prompt as the prefill's placeholder runs, each image's `(1, h, w)` patch grid (one frame: the encoder's
/// merged grid times the merge) and its features, checked against the model's width and the span's own token count.
fn image_plan(
    images: &[ImageSpan],
    merge: usize,
    hidden: usize,
) -> Result<(Vec<PlaceholderRun>, Vec<[usize; 3]>, Vec<&ProjectedImage>), crate::error::ModelError> {
    let mut runs = Vec::with_capacity(images.len());
    let mut grids = Vec::with_capacity(images.len());
    let mut feats = Vec::with_capacity(images.len());
    for im in images {
        let f = crate::serve::feature_ref::<ProjectedImage>(&*im.features)
            .ok_or_else(|| crate::error::ModelError::Request("an image span carries no bailing_moe_v3 features".into()))?;
        let (rows, cols) = im.merged;
        if rows * cols != im.tokens || f.tokens != im.tokens || f.hidden != hidden {
            return Err(crate::error::ModelError::Request(format!(
                "an image span of {} tokens ({rows}x{cols}) carries {} rows of {} values; the model takes {hidden}-wide rows",
                im.tokens, f.tokens, f.hidden
            )));
        }
        runs.push(PlaceholderRun { start: im.start, tokens: im.tokens });
        grids.push([1, rows * merge, cols * merge]);
        feats.push(f);
    }
    Ok((runs, grids, feats))
}

impl BailingBackend {
    /// The full logits of row `row` of request `req` of the last `step`, widened to f32 (`full_row::read_row` on the head buffer the
    /// step's top-k read). The engine asks before it calls the backend again.
    pub fn step_row(&mut self, req: usize, row: usize) -> Result<Vec<f32>, String> {
        let (slot, rows) = self.last_rows.get(req).ok_or_else(|| format!("no request {req} in the last step"))?;
        if !self.model.head_rows.watched(*slot) {
            return Err(format!("slot {slot}'s request did not ask for full rows (Backend::watch_full_rows)"));
        }
        let at = *rows.get(row).ok_or_else(|| format!("no row {row} of request {req} in the last step"))?;
        self.model.window_row(at).map_err(|e| e.to_string())
    }

    /// The full logits of the last prompt row of `slot`'s finished prefill, widened to f32 (kept only for a watched slot).
    pub fn prefill_row(&mut self, slot: usize) -> Result<Vec<f32>, String> {
        self.model.head_rows.get(slot, 0)
    }

    /// Host copies of prompt rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.model.head_rows.copies()
    }

    /// [`Self::prefill_at`] under the backend's [`PrefillMode`]: one slice a call, or (more than one slot) every slice of the prompt in
    /// this call, which are the chunks a whole-prompt call runs, with the snapshots it took.
    fn prefill_mode_at(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        candidates: usize,
        cuts: &[usize],
        capture: bool,
    ) -> CutStep {
        let mut step = self.prefill_at(slot, prompt, done, candidates, cuts, capture);
        if self.prefill_mode == PrefillMode::Sliced {
            return step;
        }
        let mut captured = std::mem::take(&mut step.captured);
        while step.step.done < prompt.len() {
            let at = step.step.done;
            let errors_before = (self.error.is_some(), self.fatal.is_some());
            step = self.prefill_at(slot, prompt, at, candidates, cuts, capture);
            if (self.error.is_some(), self.fatal.is_some()) != errors_before {
                // this slice failed (it released its own snapshots and dropped the slot): the earlier slices' snapshots go too, as
                // a failed whole-prompt call hands the engine none
                for c in captured.drain(..) {
                    self.model.release_prefix(c.handle.snap);
                }
            }
            captured.append(&mut step.captured);
        }
        step.captured = captured;
        step
    }
}

impl Backend for BailingBackend {
    fn full_rows(&self) -> gb_engine::FullRows {
        gb_engine::FullRows::Readable
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.model.head_rows.watch(slot, on);
    }
    fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
        let got = match at {
            gb_engine::RowAt::Step { req, row } => self.step_row(req, row),
            gb_engine::RowAt::Prefill { slot } => self.prefill_row(slot),
        };
        match got {
            Ok(v) => gb_engine::FullRow::Row(v),
            Err(why) => {
                eprintln!("rexl3 event=full_row_unavailable family=bailing_moe_v3 at={at:?} reason={why:?}");
                gb_engine::FullRow::Unsupported("bailing_moe_v3: this row is no longer held")
            }
        }
    }
    /// Not supported (the engine prints the reason at boot): this backend slices prefill by a rule of its own.
    /// Not supported in either [`PrefillMode`]: a slice is always one model chunk (or, with more than one slot, the whole prompt),
    /// because the chunk boundaries are what the bit-exactness proofs fix. The reason names the mode this backend runs.
    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> gb_engine::RowLimit {
        gb_engine::RowLimit::Unsupported(self.prefill_mode.row_limit_reason())
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        gb_engine::GraphTelemetry::Counted(self.model.graph_counters())
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        gb_engine::FreePages::NotReported("no page count yet; PR-B1a turns it on")
    }
    fn vocab_size(&self) -> usize {
        self.model.cfg.vocab
    }

    fn quiesce(&mut self) -> Result<(), String> {
        gb_cuda::rt::device_sync().map_err(|e| e.to_string())
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }

    /// The teacher-forced readout only: last-row scoring (`score_supported`) is not served by this family.
    fn score_rows_supported(&self) -> bool {
        true
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.model.cfg.vocab)));
        }
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.remove(&slot)
    }
    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        if let Some(e) = self.fatal.clone() {
            return Err(e);
        }
        if !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        self.score_slice_inner(slot, prompt, done).map_err(|e| {
            if e.is_fatal() {
                self.record(&format!("prompt readout of slot {slot}"), &e, false);
            }
            // a recoverable error fails this request alone, through the returned value (not `take_error`)
            self.records.remove(&slot);
            self.drop_slot(slot);
            self.fatal.clone().unwrap_or_else(|| BackendError::retryable(format!("prompt readout of slot {slot}: {e}")))
        })
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_piece(slot, start, tokens, start as usize + tokens.len(), candidates)
    }

    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], _total: usize, candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        // a whole piece in one call: not a slice of a planned prefill
        self.slices.remove(&(slot as usize));
        let mut run = || -> Result<RowOutput, crate::error::ModelError> {
            if start == 0 {
                self.model.begin_slot(slot as usize)?;
            }
            let c = self
                .model
                .prefill_chunk(slot as usize, start as usize, tokens, Some(candidates))?
                .ok_or_else(|| crate::error::ModelError::Request("empty prefill".into()))?;
            self.model.keep_head_row(slot)?;
            let r = &c;
            Ok(RowOutput {
                ids: r.ids[..candidates.min(r.count)].iter().map(|&x| x as u32).collect(),
                values: r.vals[..candidates.min(r.count)].to_vec(),
            })
        };
        match run() {
            Ok(r) => r,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e, false);
                self.drop_slot(slot as usize);
                nan_row(candidates)
            }
        }
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        if images.is_empty() {
            return self.prefill_mode_at(slot, prompt, done, candidates, &[], false).step;
        }
        self.prefill_mm_at(slot, prompt, images, done, candidates)
    }

    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        if !images.is_empty() {
            // an image prompt takes no snapshot (see `prefill_mm_at`): its cuts are not taken
            return CutStep { step: self.prefill_mm_at(slot, prompt, images, done, candidates), captured: Vec::new() };
        }
        let cuts = if self.prefix.is_some() { cuts } else { &[] };
        self.prefill_mode_at(slot, prompt, done, candidates, cuts, true)
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if images.is_empty() {
            return self.prefill(slot, start, tokens, candidates);
        }
        self.prefill_mm_at(slot, tokens, images, start as usize, candidates).row.unwrap_or_else(|| nan_row(candidates))
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|q| q.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        if self.dead() {
            return nans();
        }
        let b = RowBatch::from_requests(reqs);
        self.last_rows.clear();
        match self.model.window_candidates(&b, candidates) {
            Ok(c) => {
                if self.model.head_rows.any() {
                    self.last_rows = reqs.iter().enumerate().map(|(i, q)| (q.slot, b.seq_rows(i).collect())).collect();
                }
                let out: Vec<Vec<RowOutput>> = (0..reqs.len())
                    .map(|i| {
                        b.seq_rows(i)
                            .map(|r| RowOutput {
                                ids: c.ids[r * c.count..r * c.count + candidates.min(c.count)]
                                    .iter()
                                    .map(|&x| x as u32)
                                    .collect(),
                                values: c.vals[r * c.count..r * c.count + candidates.min(c.count)].to_vec(),
                            })
                            .collect()
                    })
                    .collect();
                out
            }
            Err(e) => {
                self.record("window step", &e, false);
                nans()
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        self.model.commit(slot, keep);
    }

    /// Whether this backend verifies real speculative trees (`REXL3_DSPARK_TREE > 0` with a DSpark drafter). Off by
    /// default so every round keeps the exact linear path until the tree kernels are live-verified.
    fn supports_trees(&self) -> bool {
        super::dspark::dspark_tree_mode() > 0 && self.model.dspark.is_some() && self.model.tree_kernels_ready()
    }

    /// One tree window: a chain delegates to [`Self::step`] (100% graphed); a branching tree (one request, `<= 8`
    /// rows) runs the KDA/CSA tree kernels through [`BailingModel::tree_window_candidates`].
    fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        if reqs.iter().all(TreeRequest::is_chain) {
            let chains: Vec<RowRequest> = reqs
                .iter()
                .map(|r| RowRequest { slot: r.slot, tokens: r.tokens.clone(), first_position: r.first_position })
                .collect();
            return self.step(&chains, candidates);
        }
        if reqs.len() != 1 || self.dead() {
            self.record("tree step", &crate::error::ModelError::Request("one branching tree request per step".into()), false);
            return reqs.iter().map(|r| vec![nan_row(candidates); r.tokens.len()]).collect();
        }
        let req = &reqs[0];
        let rows = req.tokens.len();
        match self.model.tree_window_candidates(req, candidates) {
            Ok(c) => {
                let n = candidates.min(c.count);
                let out = (0..rows)
                    .map(|r| RowOutput {
                        ids: c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect(),
                        values: c.vals[r * c.count..r * c.count + n].to_vec(),
                    })
                    .collect();
                vec![out]
            }
            Err(e) => {
                self.record("tree step", &e, false);
                vec![vec![nan_row(candidates); rows]]
            }
        }
    }

    fn step_tree_verified(&mut self, reqs: &[TreeRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        assert_eq!(reqs.len(), greedy.len(), "step_tree_verified: flags and requests differ in length");
        let c = if !greedy.is_empty() && greedy.iter().all(|&g| g) { 1 } else { candidates };
        self.step_tree(reqs, c)
    }

    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        if let Err(e) = self.model.commit_tree_path(slot, path) {
            self.record(&format!("tree commit of slot {slot}"), &e, false);
        }
    }

    fn release(&mut self, slot: usize) {
        self.records.remove(&slot); // a readout that was cancelled or failed leaves its records behind
        self.drop_slot(slot);
        // the slot's next request says for itself whether it reads full rows
        self.model.head_rows.watch(slot, false);
    }

    fn propose(&mut self, slot: usize, tokens: &[u32], _sampling: &Sampling, max: usize) -> Option<Vec<u32>> {
        if !self.with_mtp && self.model.dspark.is_none() || self.dead() {
            return None;
        }
        if !self.with_mtp {
            // Ling-3.3 DSpark drafter (when no NextN layer is built): propose a block after `tokens`.
            return match self.model.dspark_propose(slot, tokens, max) {
                Ok(Some(d)) if !d.is_empty() => Some(d),
                Ok(_) => None,
                Err(e) => {
                    self.record(&format!("DSpark draft of slot {slot}"), &e, false);
                    None
                }
            };
        }
        match self.model.mtp_propose(slot, tokens, max.min(8)) {
            Ok(Some(d)) => Some(d),
            Ok(None) => None,
            Err(e) => {
                self.record(&format!("MTP draft of slot {slot}"), &e, false);
                None
            }
        }
    }

    /// `propose` for every active stream of a speculative round: with the DSpark drafter (no L72 NextN layer) the
    /// whole batch shares ONE target `lm_head` read (`BailingModel::dspark_propose_batch`, zero extra VRAM), and a
    /// single active stream (or `REXL3_DSPARK_BATCH_HEAD=0`) keeps the exact single-slot captured path.
    fn propose_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Vec<u32>>> {
        if reqs.is_empty() {
            return Vec::new();
        }
        if self.with_mtp || self.model.dspark.is_none() || self.dead() {
            return reqs.iter().map(|r| self.propose(r.slot, r.tokens, r.sampling, r.max)).collect();
        }
        let asks: Vec<super::model::DSparkAsk<'_>> =
            reqs.iter().map(|r| super::model::DSparkAsk { slot: r.slot, tokens: r.tokens, max: r.max }).collect();
        match self.model.dspark_propose_batch(&asks) {
            Ok(out) => out.into_iter().map(|d| d.filter(|v| !v.is_empty())).collect(),
            Err(e) => {
                self.record("DSpark batch draft", &e, false);
                reqs.iter().map(|r| self.propose(r.slot, r.tokens, r.sampling, r.max)).collect()
            }
        }
    }

    /// DSpark single-slot tree proposal: when trees are enabled and one stream asks, return a `Proposal` carrying
    /// the top-4 `gb_spec::tree::Lattice` built from the SAME `lm_head` readout (0 extra head cost); otherwise keep
    /// the exact existing `propose_batch` behaviour.
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        if reqs.len() == 1 && self.supports_trees() && !self.with_mtp && !self.dead() {
            let r = &reqs[0];
            match self.model.dspark_propose_lattice(r.slot, r.tokens, r.max) {
                Ok(Some((tokens, accept, lattice))) => {
                    return vec![Some(Proposal { tokens, accept, lattice, ..Default::default() })];
                }
                Ok(None) => {}
                Err(e) => self.record(&format!("DSpark lattice draft of slot {}", r.slot), &e, false),
            }
        }
        self.propose_batch(reqs).into_iter().map(|o| o.map(|tokens| Proposal { tokens, ..Default::default() })).collect()
    }

    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(self.prefix, "no prefix cache at this boot")
    }

    /// The prefix cache's cut grid (the engine rounds every planned cut down to a multiple of this): the KDA
    /// `window_chunked` 16-row chunk grid, so a restored prefix resumes on a chunk boundary.
    fn prefix_cut_align(&self) -> usize {
        CUT_ALIGN
    }

    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| PATH_ID)
    }

    fn prefix_free_snapshots(&self) -> usize {
        if self.prefix.is_some() {
            self.model.prefix_free_snapshots()
        } else {
            0
        }
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.dead() {
            return Err("the backend has failed".into());
        }
        if self.prefix.is_none() {
            return Err("this backend has no prefix cache".into());
        }
        // a restore begins a new prompt in the slot: whatever was being prefilled there is gone
        self.slices.remove(&slot);
        match self.model.restore_prefix(slot, handle.snap, &handle.pages, len) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record(&format!("prefix restore into slot {slot}"), &e, false);
                self.drop_slot(slot);
                Err(e.to_string())
            }
        }
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.prefix.is_some() {
            self.model.release_prefix(handle.snap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine reads the family's cut grid through the `Backend` trait (`prefix_cut_align`), and the default
    /// `PrefixConfig` leaves `cut_align` off so `Engine::with_prefix_cache` fills it in from here.
    #[test]
    fn the_prefix_cut_align_is_the_kda_chunk_grid() {
        assert_eq!(CUT_ALIGN, 16, "kda::window_chunked's 16-row chunk grid");
        assert_eq!(CUT_ALIGN, super::super::alloc::PREFILL_ALIGN);
        // the Backend impl reports it (the method exists on the trait and is overridden here)
        fn grid_of<B: Backend>(b: &B) -> usize {
            b.prefix_cut_align()
        }
        let _ = grid_of::<BailingBackend>;
        // the engine's default leaves the grid unset, so the backend's grid applies
        assert!(gb_engine::PrefixConfig::default().cut_align <= 1);
    }

    #[test]
    fn a_cut_is_on_the_grid_of_its_segment() {
        // a cold prefill's segment starts at 0: its cuts are the multiples of 16
        assert!(on_cut_grid(1296, 0) && on_cut_grid(16, 0) && on_cut_grid(0, 0));
        assert!(!on_cut_grid(1300, 0) && !on_cut_grid(1, 0));
        // a resumed one starts at its hit (itself a cut, so on the grid): 16-row chunks from there
        assert!(on_cut_grid(2048 + 512, 2048) && !on_cut_grid(2048 + 8, 2048));
        // a segment that started off the grid keeps its own grid
        assert!(on_cut_grid(100 + 32, 100) && !on_cut_grid(128, 100));
        assert!(!on_cut_grid(10, 20));
    }

    /// One forward the model runs for a prompt: rows `start..end`, whether the head runs on its last row, and whether a snapshot is
    /// taken at `end`.
    type Piece = (usize, usize, bool, bool);

    /// What ONE whole-prompt call ran before prefills were sliced, transcribed from that loop: the waypoints are the active cuts and
    /// the prompt's end, each segment goes to `BailingModel::prefill_chunk` (chunks of `rows` rows from the segment's start, the head
    /// on the last chunk of the last segment), and a snapshot follows a segment that ends at an active cut.
    fn whole_call(done: usize, n: usize, rows: usize, cuts: &[usize], limit: usize, declined: &[usize]) -> Vec<Piece> {
        let mut eligible: Vec<usize> = Vec::new();
        for &c in cuts {
            if !(c > done && c <= n && on_cut_grid(c, done)) || declined.contains(&c) {
                continue;
            }
            eligible.push(c);
        }
        let active: Vec<usize> = if eligible.len() > limit { eligible.split_off(eligible.len() - limit) } else { eligible };
        let mut waypoints = active.clone();
        if waypoints.last().copied() != Some(n) {
            waypoints.push(n);
        }
        let mut out = Vec::new();
        let mut cur = done;
        for &seg_end in &waypoints {
            let mut at = cur;
            while at < seg_end {
                let end = (at + rows).min(seg_end);
                out.push((at, end, seg_end == n && end == seg_end, active.contains(&seg_end) && end == seg_end));
                at = end;
            }
            cur = seg_end;
        }
        out
    }

    /// The same prompt through the slices: the plan made at the first slice, then one [`slice_end`] a call. `drop_cuts_after` is the
    /// call from which the engine passes no cuts any more (it does once its own list is empty); `usize::MAX` never.
    fn sliced_calls(
        done: usize,
        n: usize,
        rows: usize,
        cuts: &[usize],
        limit: usize,
        declined: &[usize],
        drop_cuts_after: usize,
    ) -> (Vec<Piece>, usize) {
        let active = plan_active_cuts(cuts, done, n, limit, |c| !declined.contains(&c));
        let mut plan: Option<SlicePlan> = None;
        let (mut out, mut at, mut calls) = (Vec::new(), done, 0usize);
        while at < n {
            // a later call finds the plan of this prompt at its own offset, as `prefill_at` does
            let act = match &plan {
                Some(p) if p.total == n && p.next == at => p.active.clone(),
                _ => active.clone(),
            };
            let end = slice_end(at, n, rows, &act);
            assert!(end > at && end <= n, "a slice must advance and stay inside the prompt ({at} -> {end} of {n})");
            let asked: &[usize] = if calls >= drop_cuts_after { &[] } else { cuts };
            out.push((at, end, end == n, act.contains(&end) && asked.contains(&end)));
            plan = (end < n).then(|| SlicePlan { total: n, next: end, active: act });
            at = end;
            calls += 1;
        }
        (out, calls)
    }

    /// The bit-identity argument at one slot, without weights: a sliced prefill hands the model the same forwards, in the same order,
    /// with the head and the snapshot at the same places, as the whole-prompt call it replaces. Cold prompts, restored starts on and
    /// off the row grid, a cut at the prompt's end, no free snapshot, a cut the memory guard declines, cuts off the KDA grid.
    #[test]
    fn a_sliced_prefill_runs_the_forwards_of_the_whole_prompt_call() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |m: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % m as u64) as usize
        };
        let mut with_cut = 0;
        for case in 0..4000 {
            let rows = [128usize, 256, 512, 1024, 2048, 4096][next(6)];
            let done = if case % 3 == 0 { 0 } else { next(40) * 16 + if case % 7 == 0 { next(16) } else { 0 } };
            let n = done + 1 + next(6 * rows);
            let mut cuts: Vec<usize> = (0..next(4)).map(|_| done + next(n - done + 40)).collect();
            if case % 11 == 0 {
                cuts.push(n); // a cut at the prompt's end
            }
            if case % 5 == 0 {
                cuts.push(done + (1 + next(((n - done) / 16).max(1))) * 16); // one surely on the grid
            }
            cuts.sort_unstable();
            cuts.dedup();
            let limit = [0usize, 1, 1, 1, 2][next(5)];
            let declined: Vec<usize> = if case % 13 == 0 { cuts.iter().copied().rev().take(1).collect() } else { Vec::new() };
            let want = whole_call(done, n, rows, &cuts, limit, &declined);
            let (got, calls) = sliced_calls(done, n, rows, &cuts, limit, &declined, usize::MAX);
            assert_eq!(got, want, "case {case}: done {done} n {n} rows {rows} cuts {cuts:?} limit {limit} declined {declined:?}");
            assert_eq!(calls, want.len(), "one forward a call");
            assert!(got.iter().all(|&(a, b, _, _)| b > a && b - a <= rows), "no slice is wider than a chunk");
            assert_eq!(got.iter().filter(|p| p.2).count(), 1, "the head runs once, on the last row");
            with_cut += usize::from(got.iter().any(|p| p.3));
            // an engine that stops passing its cuts moves no boundary: only the snapshot is not taken
            let (bare, _) = sliced_calls(done, n, rows, &cuts, limit, &declined, 1);
            let ends = |v: &[Piece]| v.iter().map(|&(a, b, h, _)| (a, b, h)).collect::<Vec<_>>();
            assert_eq!(ends(&bare), ends(&want), "case {case}: boundaries without the cuts");
        }
        assert!(with_cut > 200, "the cases must exercise snapshots ({with_cut})");
    }

    #[test]
    fn one_slot_slices_and_more_slots_prefill_the_whole_prompt() {
        assert_eq!(PrefillMode::for_slots(0), PrefillMode::Sliced);
        assert_eq!(PrefillMode::for_slots(1), PrefillMode::Sliced, "the shipped profile serves one slot");
        for slots in [2, 3, 8, 64] {
            assert_eq!(PrefillMode::for_slots(slots), PrefillMode::Whole, "{slots} slots");
        }
        // the engine's row cap reaches neither mode; the boot reason names the one in use, not the pre-slicing "whole prompt"
        let (one, many) = (PrefillMode::Sliced.row_limit_reason(), PrefillMode::Whole.row_limit_reason());
        assert!(one.contains("one model chunk") && many.contains("whole prompt") && one != many);
        assert!(!one.contains("PR-A5") && !many.contains("PR-A5"));
        assert!(PrefillMode::Whole.boot_line().contains("sliced=off"));
        assert!(PrefillMode::Sliced.boot_line().contains("sliced=on"));
    }

    #[test]
    fn a_slice_is_one_chunk_or_ends_at_the_planned_cut() {
        assert_eq!(slice_end(0, 2000, 512, &[]), 512);
        assert_eq!(slice_end(1536, 2000, 512, &[]), 2000);
        assert_eq!(slice_end(0, 2000, 512, &[1296]), 512);
        assert_eq!(slice_end(1024, 2000, 512, &[1296]), 1296, "the slice stops at the cut");
        assert_eq!(slice_end(1296, 2000, 512, &[1296]), 1808, "and the next segment's chunks start there");
        assert_eq!(slice_end(0, 100, 0, &[]), 1, "a zero chunk still moves");
        // the plan keeps the furthest cuts on the segment's grid, and none past the prompt or before the start
        assert_eq!(plan_active_cuts(&[16, 100, 512, 1296, 3000], 0, 2000, 1, |_| true), vec![1296]);
        assert_eq!(plan_active_cuts(&[16, 100, 512, 1296], 0, 2000, 2, |_| true), vec![512, 1296]);
        assert_eq!(plan_active_cuts(&[512, 1296], 0, 2000, 1, |c| c != 1296), vec![512]);
        assert_eq!(plan_active_cuts(&[512, 1296], 512, 2000, 1, |_| true), vec![1296]);
        assert!(plan_active_cuts(&[512, 1296], 0, 2000, 0, |_| true).is_empty());
        assert_eq!(plan_active_cuts(&[2000], 0, 2000, 1, |_| true), vec![2000]);
    }

    /// A readout asks every row about the prompt token after it, across slice boundaries too, and the last row about none; its
    /// slices end on the grid of the chunk from the prompt's start (so each starts on the KDA chunk grid when the chunk is a
    /// multiple of 16), whatever slice resumes them.
    #[test]
    fn a_readout_asks_each_row_about_the_next_token_on_the_chunk_grid() {
        let prompt: Vec<u32> = (0..130).map(|i| i * 3 + 1).collect();
        let mut done = 0;
        let mut asked = Vec::new();
        let mut ends = Vec::new();
        while done < prompt.len() {
            let end = readout_slice_end(done, prompt.len(), 48);
            asked.extend(next_tokens(&prompt, done, end));
            ends.push(end);
            done = end;
        }
        assert_eq!(ends, vec![48, 96, 130]);
        assert!(ends[..ends.len() - 1].iter().all(|&e| on_cut_grid(e, 0)), "every slice starts on the KDA grid");
        let want: Vec<i32> = (1..130).map(|i| prompt[i] as i32).chain([-1]).collect();
        assert_eq!(asked, want);
        // a resumed slice ends at the next absolute boundary; the whole prompt in one slice when it fits
        assert_eq!(readout_slice_end(50, 130, 48), 96);
        assert_eq!(readout_slice_end(0, 130, 4096), 130);
        assert_eq!(next_tokens(&[5], 0, 1), vec![-1], "a one-token prompt's only row has no next token");
    }

    /// The image spans of an image prompt become its placeholder runs and `(1, h, w)` grids, and a span whose rows are not the
    /// model's width, whose grid is not its token count or that carries no bailing features is refused by name.
    #[test]
    fn image_spans_become_runs_and_grids_and_a_bad_span_is_refused_by_name() {
        use super::super::vision::{PlaceholderRun, ProjectedImage};
        let span = |start: usize, merged: (usize, usize), tokens: usize, hidden: usize| ImageSpan {
            start,
            tokens,
            merged,
            features: std::sync::Arc::new(ProjectedImage { tokens, hidden, bf16: vec![0; tokens * hidden], permit: None }),
            key: 1,
        };
        let spans = [span(3, (2, 2), 4, 8), span(10, (2, 3), 6, 8)];
        let (runs, grids, feats) = image_plan(&spans, 2, 8).unwrap();
        assert_eq!(runs, vec![PlaceholderRun { start: 3, tokens: 4 }, PlaceholderRun { start: 10, tokens: 6 }]);
        assert_eq!(grids, vec![[1, 4, 4], [1, 4, 6]], "the merged grid times the merge, one frame");
        assert_eq!(feats.len(), 2);
        assert!(image_plan(&[span(3, (2, 2), 4, 6)], 2, 8).err().unwrap().to_string().contains("8-wide"));
        assert!(image_plan(&[span(3, (2, 3), 4, 8)], 2, 8).is_err(), "a 2x3 grid is not four tokens");
        let text = ImageSpan { start: 0, tokens: 1, merged: (1, 1), features: std::sync::Arc::new(5u8), key: 1 };
        assert!(image_plan(&[text], 2, 8).err().unwrap().to_string().contains("no bailing_moe_v3 features"));
    }
}
