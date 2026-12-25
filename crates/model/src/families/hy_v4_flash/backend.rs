//! `gb_engine::Backend` adapter for the CUDA model.
use super::model::{ForwardRow, Hy4Model};
use super::prefix;
use gb_engine::{
    Backend, BackendError, CacheBudget, Captured, CutStep, FreePages, FullRow, FullRows, GraphCounters, GraphTelemetry,
    ImageSpan, PrefillStep, PrefixCaps, PrefixHandle, PrefixStore, RowAt, RowLimit, RowOutput, StepBudgetSource,
};

pub struct Hy4Backend {
    pub model: Hy4Model,
    error: Option<BackendError>,
    pub drafting: bool,
    /// The prefix cache's namespace and physical size, when the cache is on (`with_prefix_cache`).
    prefix: Option<PrefixCaps>,
}

impl Hy4Backend {
    pub fn new(model: Hy4Model, drafting: bool) -> Self {
        Self { model, error: None, drafting, prefix: None }
    }

    /// Turns the prefix cache on with `budget` snapshot slots and pages, keyed by `namespace` (`prefix::namespace`); `floor` is the
    /// `MemAvailable` every capture leaves. A budget that holds no entry leaves it off.
    pub fn with_prefix_cache(mut self, namespace: u64, budget: CacheBudget, floor: u64) -> Self {
        self.model.enable_prefix_cache(budget.snapshot_slots, floor);
        self.prefix = budget.enabled().then_some(PrefixCaps { namespace, budget });
        self
    }

    fn fail<T>(&mut self, why: String, value: T) -> T {
        eprintln!("HY4-Flash Backend::fail: {why}");
        self.error = Some(BackendError::fatal(format!("HY4-Flash CUDA: {why}")));
        value
    }
    fn bad_row() -> RowOutput {
        RowOutput { ids: vec![0], values: vec![f32::NAN] }
    }

    fn prefill_ext(
        &mut self,
        slot: usize,
        start: u64,
        tokens: &[u32],
        candidates: usize,
        need_output: bool,
        next: Option<&[u32]>,
    ) -> Option<RowOutput> {
        let chunk = self.model.prefill_chunk();
        if tokens.is_empty() || tokens.len() > chunk {
            self.fail(format!("prefill of {} rows exceeds {chunk}", tokens.len()), ());
            return Some(Self::bad_row());
        }
        if start == 0 {
            self.model.begin_prefill(slot);
        }
        let row = ForwardRow { slot, first_position: start, tokens };
        match self.model.forward_ext_with_next(&[row], candidates, true, need_output, next) {
            Ok(mut rows) => {
                if need_output {
                    rows.remove(0).pop()
                } else {
                    None
                }
            }
            Err(e) => {
                self.fail(e, ());
                Some(Self::bad_row())
            }
        }
    }
}

impl Hy4Backend {
    /// Snapshots `slot` at `len` when the model can take one, and returns the capture: `None` when no slot is free, the host has no room
    /// above the floor, or the copy failed (a skipped snapshot is not an error; the prompt still completes).
    fn snapshot_at(&mut self, slot: usize, len: usize) -> Option<Captured> {
        if !self.model.can_snapshot_prefix(len) {
            return None;
        }
        let snap = self.model.alloc_snapshot()?;
        match self.model.prefix_snapshot(slot, snap, len) {
            Ok(pages) => Some(Captured { len, handle: PrefixHandle { snap, pages } }),
            Err(e) => {
                eprintln!("rexl3 level=warn event=hy4_prefix_snapshot_skipped len={len} error=\"{e}\"");
                self.model.release_prefix(snap);
                None
            }
        }
    }
}

impl Backend for Hy4Backend {
    fn vocab_size(&self) -> usize {
        self.model.cfg.vocab
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.error.take()
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.model.stream.sync().map_err(|e| e.to_string())
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_ext(slot, start, tokens, candidates, true, None).unwrap_or_else(Self::bad_row)
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        _images: &[gb_engine::ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        if done >= prompt.len() {
            return PrefillStep { done, row: None };
        }
        let chunk = self.model.prefill_chunk();
        let end = prefix::slice_end(done, prompt.len(), chunk);
        let next_end = prefix::slice_end(end, prompt.len(), chunk);
        let need_output = end == prompt.len();
        let row = self.prefill_ext(slot, done as u64, &prompt[done..end], candidates, need_output, Some(&prompt[end..next_end]));
        PrefillStep { done: end, row }
    }

    fn step(&mut self, reqs: &[gb_engine::RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let rows: Vec<ForwardRow> =
            reqs.iter().map(|r| ForwardRow { slot: r.slot, first_position: r.first_position, tokens: &r.tokens }).collect();
        match self.model.forward(&rows, candidates, false) {
            Ok(out) => out,
            Err(e) => self.fail(e, reqs.iter().map(|r| vec![Self::bad_row(); r.tokens.len()]).collect()),
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if let Err(e) = self.model.commit(slot, keep) {
            self.fail(e, ());
        }
    }
    fn release(&mut self, slot: usize) {
        self.model.release(slot);
    }

    fn propose(&mut self, slot: usize, tokens: &[u32], _sampling: &gb_sampling::Sampling, max: usize) -> Option<Vec<u32>> {
        if !self.drafting || max == 0 {
            return None;
        }
        match self.model.propose(slot, tokens, max.min(self.model.cfg.dfly.max_draft_tokens())) {
            Ok(tokens) => Some(tokens),
            Err(e) => self.fail(e, None),
        }
    }

    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::from_caps(self.prefix, "no prefix cache at this boot")
    }

    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> RowLimit {
        // HY4 prefill slices are sized by the family's chunk tier; an engine-side row cap is not applied.
        RowLimit::Unsupported("hy4_flash prefill slices run in the fixed chunk tier")
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Unsupported("hy4_flash keeps candidate rows only")
    }

    fn full_row(&mut self, _at: RowAt) -> FullRow {
        FullRow::Unsupported("hy4_flash keeps candidate rows only")
    }

    fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}

    fn graph_counters(&self) -> GraphTelemetry {
        let s = self.model.graph_stats();
        GraphTelemetry::Counted(GraphCounters {
            replays: s.replays,
            captures: s.captures,
            eager_windows: s.eager_windows,
            capture_failures: s.capture_failures,
            evictions: s.evictions,
            capture_ms: s.capture_ms,
            draft_replays: s.propose_replays,
            draft_captures: s.propose_captures,
            draft_eager: 0,
        })
    }

    fn prefix_free_pages(&self) -> FreePages {
        FreePages::NotReported("hy4 prefix cache keeps no page count")
    }

    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| prefix::PATH_ID)
    }

    /// A cut is on the pool-group grid (a cut off it is only on the device at the forward's end, `prefix::snapshot_tokens`).
    fn prefix_cut_align(&self) -> usize {
        prefix::POOL_GROUP_ROWS
    }

    /// A warm restore leaves the minimum tail to prefill: the rows a call of this family runs in the same arithmetic as a cold prefill's.
    fn prefix_min_tail(&self) -> usize {
        prefix::PREFIX_MIN_TAIL
    }

    fn prefix_free_snapshots(&self) -> usize {
        if self.prefix.is_some() {
            self.model.prefix_free_snapshots()
        } else {
            0
        }
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.prefix.is_none() {
            return Err("this backend has no prefix cache".into());
        }
        self.model.restore_prefix(slot, handle.snap, len)
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.prefix.is_some() {
            self.model.release_prefix(handle.snap);
        }
    }

    /// `prefill_slice` that also snapshots the slot at each of `cuts` inside the slice. The slice is ONE forward, as `prefill_slice` runs it:
    /// a cut is never a split of that forward (a split is one more forward, and every forward streams the expert weights once: the cold
    /// prompt's regression on the device). The snapshot at a cut is taken after the forward, from the state it leaves, which still holds the
    /// cut's window and its KV, pool and tokens (`prefix::plan_slice`, `prefix::snapshot_tokens`). A snapshot that cannot be taken is
    /// skipped. A prompt with image spans takes none. The rows are the same with or without cuts: nothing about the forward changes.
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        let n = prompt.len();
        if done >= n {
            return CutStep { step: PrefillStep { done, row: None }, captured: Vec::new() };
        }
        let cached = self.prefix.is_some() && images.is_empty();
        // no more snapshots than free slots: the latest cuts are the ones a next turn resumes from
        let free = if cached { self.model.prefix_free_snapshots() } else { 0 };
        let plan = prefix::plan_slice(done, n, self.model.prefill_chunk(), if cached { cuts } else { &[] }, free, |c| {
            self.model.can_snapshot_prefix(c)
        });
        let end = plan.end;
        let need_output = end == n;
        let row = self.prefill_ext(slot, done as u64, &prompt[done..end], candidates, need_output, None);
        if self.error.is_some() {
            return CutStep { step: PrefillStep { done: end, row: Some(Self::bad_row()) }, captured: Vec::new() };
        }
        let captured: Vec<Captured> = plan.captures.iter().filter_map(|&c| self.snapshot_at(slot, c)).collect();
        CutStep { step: PrefillStep { done: end, row }, captured }
    }
}
