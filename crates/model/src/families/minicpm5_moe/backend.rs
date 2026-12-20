//! The engine backend of MiniCPM5-MoE.
//!
//! The model owns every device byte; this layer owns the serving contract: prefill slicing on an absolute chunk grid,
//! prompt-wide arithmetic selection, per-request validation before a window is launched, NaN-row failure isolation, and
//! error latching. MiniCPM5 is pure attention, so commit rollback is trivially exact (rejected rows are future positions
//! and are overwritten before they can be read), while the prefix cache is page reference counting plus the restore-side
//! copy-on-write implemented in [`super::prefix`].
//!
//! A request that fails host validation is dropped from its window and answered with NaN rows; the other requests run as
//! if it had never been present. Since the forward is row-invariant, their bits are the bits they would have had alone.
//! An error of the launch itself is not one request's: it is recorded, every row of that call is NaN, and a fatal CUDA
//! error latches the backend dead.

use super::model::{MiniCpm5MoeModel, WINDOW_ROWS};
use super::prefix::{self, SliceRequest, SnapshotArena};
use crate::error::ModelError;
use crate::forward::{Candidates, HeadMode};
use crate::rows::RowBatch;
use gb_engine::prefix::PrefixHandle;
use gb_engine::score::RowRecords;
use gb_engine::{
    Backend, BackendError, CutStep, FreePages, FullRow, FullRows, GraphTelemetry, ImageSpan, PoolRoom, PrefillStep, PrefixStore,
    RowAt, RowLimit, RowOutput, RowRequest, StepBudgetSource,
};
use std::collections::{BTreeMap, BTreeSet};

const FULL_ROWS_WHY: &str = "minicpm5_moe: this logits row is not held";
/// Positions a slot's KV may run past its admitted tokens in one round: the most drafts a stream offers (the copy
/// drafter's block of 7 plus the one sampled row is inside the admission cap already; this is the same defensive slack
/// the other paged families report, `qwen_flash_next::model::POOL_WRITE_AHEAD_TOKENS`). The pool planner's write-ahead
/// reserve covers it.
pub const POOL_WRITE_AHEAD_TOKENS: usize = 7;
const _: () = assert!(POOL_WRITE_AHEAD_TOKENS <= crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS);
const FREE_PAGES_WHY: &str = "minicpm5_moe: cache pages are accounted by the prefix index's budget, not reported separately";

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> RowOutput {
    RowOutput {
        ids: c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect(),
        values: c.vals[r * c.count..r * c.count + n].to_vec(),
    }
}

/// A resumed slice ends at the next absolute chunk boundary, not `done + chunk`.
fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

#[derive(Clone, Copy, Debug)]
struct Restored {
    len: usize,
    path: u32,
}

struct PrefixState {
    arena: SnapshotArena,
    fingerprint: String,
    restored: BTreeMap<usize, Restored>,
    /// The attached draft's identity (the namespace and the snapshot draft contexts are keyed by it), `prefix::NO_DRAFT` without one.
    draft: String,
}

/// The CUDA backend. `chunk` is the serving prefill chunk (`--prefill-chunk`); an urgent-step row limit can narrow it
/// without ever moving a slice off the absolute grid.
pub struct MiniCpm5Backend {
    pub m: MiniCpm5MoeModel,
    pub chunk: usize,
    deadline_rows: Option<usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    prefix: Option<PrefixState>,
    pool: bool,
    /// First position of the last accepted window request of each slot, for the model's (validating but otherwise pure-KV) commit hook.
    window_pos: Vec<Option<usize>>,
    /// The `prompt_logprobs` readouts in flight, by slot.
    records: BTreeMap<usize, RowRecords>,
    /// The slot and head-buffer rows of each request of the last step, recorded only while a slot is watched.
    last_rows: crate::full_row::StepRows,
}

impl MiniCpm5Backend {
    pub fn new(m: MiniCpm5MoeModel, chunk: usize) -> Self {
        let window_pos = vec![None; m.opts.slots];
        Self {
            m,
            chunk: chunk.max(1),
            deadline_rows: None,
            error: None,
            fatal: None,
            prefix: None,
            pool: false,
            window_pos,
            records: BTreeMap::new(),
            last_rows: Vec::new(),
        }
    }

    /// Attach a region prefix cache (`--prefix-cache on/auto/MiB`): the cache's extra KV pages were allocated in the
    /// pool at boot, and entries hold them by reference. With a draft attached the budget's page is the target's and
    /// the draft's together, and the namespace carries the draft's identity (`prefix.rs`).
    pub fn with_prefix_cache(mut self, budget: gb_engine::CacheBudget, fingerprint: &str) -> Result<Self, ModelError> {
        let draft_page = self.m.spec().map_or(0, |sp| super::memory::draft_page_bytes(&sp.cfg));
        let page_bytes = super::state::kv_bytes_per_page(&self.m.cfg) + draft_page;
        let arena = SnapshotArena::new(budget, page_bytes)?;
        let draft = self.m.draft_identity().unwrap_or(prefix::NO_DRAFT).to_string();
        prefix::namespace_of(fingerprint, &gb_cuda::exl3_linear::prefill_pin_name(), &draft)?;
        self.prefix = Some(PrefixState { arena, fingerprint: fingerprint.to_string(), restored: BTreeMap::new(), draft });
        self.pool = false;
        Ok(self)
    }

    /// Attach a pool-page prefix cache (`--prefix-cache pool`): it owns no pages of its own; entries keep the KV pool's
    /// idle pages and the engine's room step evicts them before a live sequence can run out.
    pub fn with_pool_prefix_cache(mut self, budget: gb_engine::CacheBudget, fingerprint: &str) -> Result<Self, ModelError> {
        crate::kvtables::refuse_own_pages(&budget)?;
        self = self.with_prefix_cache(budget, fingerprint)?;
        self.pool = true;
        Ok(self)
    }

    pub fn prefix_arena(&self) -> Option<&SnapshotArena> {
        self.prefix.as_ref().map(|p| &p.arena)
    }

    fn record(&mut self, context: &str, e: &ModelError) {
        let message = format!("{context}: {e}");
        eprintln!(
            "rexl3 level={} event=backend_error family=minicpm5_moe context=\"{context}\" error=\"{e}\"",
            if e.is_fatal() { "fatal" } else { "error" }
        );
        if e.is_fatal() {
            self.fatal.get_or_insert_with(|| BackendError::fatal(message));
        } else {
            self.error.get_or_insert_with(|| BackendError::retryable(message));
        }
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn effective_chunk(&self) -> usize {
        self.chunk.min(self.deadline_rows.unwrap_or(usize::MAX)).min(self.m.opts.prefill_rows).max(1)
    }

    fn drop_slot(&mut self, slot: usize) {
        if let Some(p) = self.prefix.as_mut() {
            p.restored.remove(&slot);
        }
        if let Some(pos) = self.window_pos.get_mut(slot) {
            *pos = None;
        }
        self.m.release(slot);
    }

    /// The arithmetic guard of a restored slot: its first slice after the restore must start exactly at the cut and be
    /// in a prompt whose total takes the arithmetic path the snapshot was made under. The restore hook cannot see the
    /// prompt, so the check happens here, where the total is first known.
    fn check_restored(&mut self, slot: usize, total: usize, done: usize) -> Result<(), ModelError> {
        let Some(p) = self.prefix.as_mut() else { return Ok(()) };
        let Some(r) = p.restored.get(&slot).copied() else { return Ok(()) };
        p.restored.remove(&slot);
        if done == 0 {
            return Ok(());
        }
        if done != r.len {
            return Err(ModelError::Request(format!(
                "restored slot {slot}: first slice resumes at {done}, not at the snapshot's {} tokens",
                r.len
            )));
        }
        if prefix::path(total) != Some(r.path) {
            return Err(ModelError::Request(format!(
                "restored slot {slot}: a prompt of {total} rows does not use the snapshot's prefill arithmetic"
            )));
        }
        Ok(())
    }

    fn run_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        total: usize,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let head = match want {
            Some(n) => HeadMode::Candidates(n),
            None => HeadMode::None,
        };
        self.m.prefill_chunk(slot, first, tokens, total, head)
    }

    fn prefill_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        let total = prompt.len();
        if prompt.is_empty() || done >= total || slot >= self.m.opts.slots {
            return Err(ModelError::Request(format!("invalid prefill slice of slot {slot}: {done} of {total}")));
        }
        if done == 0 {
            self.drop_slot(slot);
        } else {
            self.check_restored(slot, total, done)?;
        }
        let end = next_chunk_end(done, total, self.effective_chunk());
        let row = self.run_chunk(slot, done, &prompt[done..end], total, (end == total).then_some(candidates))?;
        Ok(PrefillStep { done: end, row: row.map(|c| row_of(&c, 0, candidates)) })
    }

    fn cached_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ModelError> {
        self.check_restored(slot, prompt.len(), done)?;
        let chunk = self.effective_chunk();
        let Some(p) = self.prefix.as_mut() else {
            return Err(ModelError::Config("prefix arena unavailable".into()));
        };
        let got =
            prefix::slice_with_cuts(&mut self.m, &mut p.arena, SliceRequest { slot, prompt, done, candidates, cuts, chunk })?;
        Ok(CutStep {
            step: PrefillStep { done: got.end, row: got.row.map(|c| row_of(&c, 0, candidates)) },
            captured: got.captured,
        })
    }

    /// One slice of a `prompt_logprobs` readout: the same chunk a plain prefill would run next (same absolute grid,
    /// prompt-wide arithmetic and forward), then the rows' device-side records while the chunk's residual rows are still
    /// on the device. No snapshot is taken or restored; the last slice also returns the last row's full logits.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<gb_engine::score::ScoreStep, ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(ModelError::Request("empty or completed score slice".into()));
        }
        if done == 0 {
            self.drop_slot(slot);
            if let Some(p) = self.prefix.as_mut() {
                p.restored.remove(&slot);
            }
        }
        self.m.flush()?;
        let end = next_chunk_end(done, n, self.effective_chunk().min(self.m.opts.prefill_rows));
        self.run_chunk(slot, done, &prompt[done..end], n, None)?;
        // row `i` predicts token `i + 1`; the prompt's last row has none
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or_else(|| ModelError::Request("no readout was begun in this slot".into()))?;
        self.m.chunk_row_records(&chosen, rec)?;
        let row = if end == n { Some(self.m.chunk_last_row_logits()?) } else { None };
        Ok(gb_engine::score::ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// The host-side check of one request of a step, before anything is launched. `rows_so_far` is what the earlier
    /// accepted requests already take of the window, `slots` the slots they use.
    fn check_request(&mut self, r: &RowRequest, rows_so_far: usize, slots: &BTreeSet<usize>) -> Result<(), ModelError> {
        if r.tokens.is_empty() {
            return Err(ModelError::Request(format!("slot {}: a request with no rows", r.slot)));
        }
        if rows_so_far + r.tokens.len() > WINDOW_ROWS {
            return Err(ModelError::Request(format!(
                "slot {}: {} rows do not fit the {WINDOW_ROWS}-row window ({rows_so_far} already taken)",
                r.slot,
                r.tokens.len()
            )));
        }
        if slots.contains(&r.slot) {
            return Err(ModelError::Request(format!("slot {} appears twice in one step", r.slot)));
        }
        let vocab = self.m.cfg.vocab;
        if let Some(&t) = r.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(ModelError::Request(format!("slot {}: token id {t} is outside the vocabulary of {vocab}", r.slot)));
        }
        let first = usize::try_from(r.first_position)
            .map_err(|_| ModelError::Request(format!("slot {}: position {} overflows", r.slot, r.first_position)))?;
        self.m.reserve(r.slot, first, r.tokens.len())
    }
    /// Host copies of prompt rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.m.prompt_rows.copies()
    }
}

impl Backend for MiniCpm5Backend {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit {
        self.deadline_rows = rows.map(|r| r.max(1));
        RowLimit::Applied
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.m.quiesce().map_err(|e| e.to_string())
    }

    fn vocab_size(&self) -> usize {
        self.m.cfg.vocab
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }

    fn full_row(&mut self, at: RowAt) -> FullRow {
        let got = match at {
            RowAt::Step { req, row } => crate::full_row::step_row_at(&self.last_rows, Some(&self.m.prompt_rows), req, row)
                .and_then(|r| self.m.window_row(r).map_err(|e| e.to_string())),
            RowAt::Prefill { slot } => self.m.prompt_rows.get(slot, 0),
        };
        crate::full_row::answer("minicpm5_moe", FULL_ROWS_WHY, at, got)
    }

    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.m.prompt_rows.watch(slot, on);
    }

    fn score_rows_supported(&self) -> bool {
        true
    }

    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.m.cfg.vocab)));
        }
    }

    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.remove(&slot)
    }

    fn score_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        _cuts: &[usize],
    ) -> Result<gb_engine::score::ScoreStep, BackendError> {
        if let Some(e) = self.fatal.clone() {
            return Err(e);
        }
        if !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        self.score_slice_inner(slot, prompt, done).map_err(|e| {
            self.records.remove(&slot);
            if e.is_fatal() {
                self.record(&format!("prompt readout of slot {slot}"), &e);
            } else if !self.dead() {
                self.drop_slot(slot);
            }
            // a recoverable error fails this request alone, through the returned value (not `take_error`)
            self.fatal.clone().unwrap_or_else(|| BackendError::retryable(format!("prompt readout of slot {slot}: {e}")))
        })
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_piece(slot, start, tokens, (start as usize).saturating_add(tokens.len()), candidates)
    }

    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], total: usize, candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        let run = (|| -> Result<RowOutput, ModelError> {
            let first = usize::try_from(start).map_err(|_| ModelError::Request("prefill position overflows usize".into()))?;
            if tokens.is_empty() || first.checked_add(tokens.len()).is_none_or(|n| n > total) {
                return Err(ModelError::Request("empty prefill piece or piece past prompt total".into()));
            }
            if first == 0 {
                self.drop_slot(slot);
            } else {
                self.check_restored(slot, total, first)?;
            }
            self.m.flush()?;
            let piece_end = first + tokens.len();
            let mut at = first;
            let mut last = None;
            while at < piece_end {
                let end = next_chunk_end(at, piece_end, self.effective_chunk());
                let c =
                    self.run_chunk(slot, at, &tokens[at - first..end - first], total, (end == piece_end).then_some(candidates))?;
                last = c;
                at = end;
            }
            let c = last.ok_or_else(|| ModelError::Request("prefill produced no candidates".into()))?;
            Ok(row_of(&c, 0, candidates))
        })();
        match run {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                if !self.dead() {
                    self.drop_slot(slot);
                }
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
        if self.dead() {
            return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        }
        if !images.is_empty() {
            let e = ModelError::Request("MiniCPM5-MoE is text-only: an image span reached the text backend".into());
            self.record(&format!("prefill slice of slot {slot}"), &e);
            self.drop_slot(slot);
            return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        }
        let result = if self.prefix.is_some() {
            self.cached_slice_inner(slot, prompt, done, candidates, &[]).map(|cut| cut.step)
        } else {
            self.prefill_slice_inner(slot, prompt, done, candidates)
        };
        match result {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill slice of slot {slot}"), &e);
                if !self.dead() {
                    self.drop_slot(slot);
                }
                PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }
            }
        }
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
        if self.dead() {
            return CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        if !images.is_empty() {
            let e = ModelError::Request("MiniCPM5-MoE is text-only: an image span reached the text backend".into());
            self.record(&format!("prefill slice with cuts of slot {slot}"), &e);
            self.drop_slot(slot);
            return CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        match self.cached_slice_inner(slot, prompt, done, candidates, cuts) {
            Ok(cut) => cut,
            Err(e) => {
                self.record(&format!("prefill slice with cuts of slot {slot}"), &e);
                if !self.dead() {
                    self.drop_slot(slot);
                }
                CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() }
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = |reqs: &[RowRequest]| -> Vec<Vec<RowOutput>> {
            reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect()
        };
        for pos in &mut self.window_pos {
            *pos = None;
        }
        if self.dead() {
            return nans(reqs);
        }
        if let Err(e) = self.m.flush() {
            self.record("window step", &e);
            return nans(reqs);
        }
        let (mut run, mut rows, mut slots) = (Vec::with_capacity(reqs.len()), 0usize, BTreeSet::new());
        for (i, r) in reqs.iter().enumerate() {
            match self.check_request(r, rows, &slots) {
                Ok(()) => {
                    rows += r.tokens.len();
                    slots.insert(r.slot);
                    run.push(i);
                }
                Err(e) => eprintln!("rexl3 level=warn event=minicpm5_request_rejected slot={} reason=\"{e}\"", r.slot),
            }
        }
        let mut out = nans(reqs);
        if run.is_empty() {
            return out;
        }
        let batch = RowBatch::from_requests(&run.iter().map(|&i| reqs[i].clone()).collect::<Vec<_>>());
        let entries = (0..reqs.len()).map(|i| {
            let rows = run.iter().position(|&j| j == i).map(|k| batch.seq_rows(k).collect()).unwrap_or_default();
            (reqs[i].slot, rows)
        });
        crate::full_row::record_step(&mut self.last_rows, Some(&self.m.prompt_rows), entries);
        match self.m.window_candidates(&batch, candidates) {
            Ok(c) => {
                for (k, &i) in run.iter().enumerate() {
                    out[i] = batch.seq_rows(k).map(|r| row_of(&c, r, candidates)).collect();
                    if let Some(first) = usize::try_from(reqs[i].first_position).ok() {
                        if let Some(pos) = self.window_pos.get_mut(reqs[i].slot) {
                            *pos = Some(first);
                        }
                    }
                }
                out
            }
            Err(e) => {
                self.last_rows.clear();
                self.record("window step", &e);
                nans(reqs)
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        let Some(pos) = self.window_pos.get(slot).copied().flatten() else { return };
        if let Err(e) = self.m.commit(slot, pos, keep) {
            self.record(&format!("commit of slot {slot}"), &e);
        }
    }

    /// Drafts for the streams of a round (M7): the native DSpark draft answers; a stream it cannot serve (a restored
    /// slot with no valid draft context, a fault) gets `None` and decodes plainly. Without a draft this is the trait's
    /// default `None` for everything, and the copy drafter of the engine core is the only speculation.
    fn propose_batch_scored(&mut self, reqs: &[gb_engine::ProposeRequest]) -> Vec<Option<gb_engine::Proposal>> {
        if self.dead() || !self.m.has_draft() || reqs.is_empty() {
            return vec![None; reqs.len()];
        }
        let asks: Vec<super::spec::SpecAsk<'_>> = reqs
            .iter()
            .map(|r| super::spec::SpecAsk { slot: r.slot, tokens: r.tokens, sampling: r.sampling, max: r.max })
            .collect();
        match self.m.propose_round(&asks) {
            Ok(v) => v
                .into_iter()
                .map(|o| o.map(|p| gb_engine::Proposal { tokens: p.tokens, accept: p.accept, ..Default::default() }))
                .collect(),
            Err(e) => {
                self.record(&format!("drafting for {} sequences", reqs.len()), &e);
                vec![None; reqs.len()]
            }
        }
    }

    fn release(&mut self, slot: usize) {
        self.records.remove(&slot); // a cancelled or failed readout leaves no records behind
        self.m.prompt_rows.watch(slot, false);
        if !self.dead() {
            self.drop_slot(slot);
        } else if let Some(p) = self.prefix.as_mut() {
            p.restored.remove(&slot);
        }
    }

    fn graph_counters(&self) -> GraphTelemetry {
        let mut c = self.m.graph_counters();
        if let Some(sp) = self.m.spec() {
            let d = sp.draft_graph_counters();
            c.draft_replays = d.replays;
            c.draft_captures = d.captures;
            c.draft_eager = d.eager_windows;
            c.evictions += d.evictions;
        }
        GraphTelemetry::Counted(c)
    }

    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::from_caps(
            self.prefix
                .as_ref()
                .and_then(|p| prefix::caps(&p.arena, &p.fingerprint, &gb_cuda::exl3_linear::prefill_pin_name(), &p.draft).ok()),
            "no prefix cache at this boot",
        )
    }

    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.prefix.as_ref().and_then(|_| prefix::path(total))
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.arena.free_count())
    }

    fn prefix_pool_room(&self) -> Option<PoolRoom> {
        (self.pool && self.prefix.is_some()).then(|| crate::kvtables::pool_room_of(&self.m.kv_tab, POOL_WRITE_AHEAD_TOKENS))
    }

    fn prefix_free_pages(&self) -> FreePages {
        FreePages::NotReported(FREE_PAGES_WHY)
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.dead() {
            return Err("the backend has failed".into());
        }
        let result = match self.prefix.as_mut() {
            Some(p) => {
                p.restored.remove(&slot);
                let r = prefix::restore(&mut self.m, &p.arena, slot, handle, len);
                if r.is_ok() {
                    let path = p.arena.meta(handle.snap).map_or(prefix::PATH_ID, |m| m.path);
                    p.restored.insert(slot, Restored { len, path });
                }
                r
            }
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if result.is_err() && !self.dead() {
            self.drop_slot(slot);
        }
        result.map_err(|e| e.to_string())
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        let result = match self.prefix.as_mut() {
            Some(p) => prefix::release(&mut self.m, &mut p.arena, handle),
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if let Err(e) = result {
            self.record("prefix release", &e);
        }
    }
}
