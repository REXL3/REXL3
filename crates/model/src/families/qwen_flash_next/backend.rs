//! The engine's text-only Flash-Next backend. The model owns all device state; this layer
//! chooses prompt-wide arithmetic, slices on an absolute grid and translates errors.
use super::dflash::ctx_from;
use super::graph_cache::GraphStats;
use super::model::{DflashAsk, FlashNextModel};
use super::prefix::{self, SliceRequest, SliceResult, SnapshotArena};
use super::spec::{DraftSpec, Pick};
use crate::error::ModelError;
use crate::forward::{Candidates, PrefillPath};
use crate::mrope;
use crate::rows::RowBatch;
use gb_engine::prefix::{CacheBudget, PrefixCaps, PrefixHandle};
use gb_engine::score::RowRecords;
use gb_engine::{Backend, BackendError, CutStep, ImageSpan, PrefillStep, Proposal, ProposeRequest, RowOutput, RowRequest};
use std::collections::BTreeMap;

/// One image's encoder rows spliced into a prefill chunk: `n` rows of `features` from `src_row` replace the chunk's rows from `dst_row`.
/// The features are the family's own type (`ImageEncoder` output, `serve::feature_ref`), so this layer never names a device type: the
/// runtime downcasts them, and checks the row ranges, when it applies the splice.
pub struct ImageSplice<'a> {
    pub features: &'a (dyn std::any::Any + Send + Sync),
    pub dst_row: usize,
    pub src_row: usize,
    pub n: usize,
}

/// The image part of one MTP prefill call: `rope3` is the (T, H, W) rope position of each row (`[rows * 3]`, `None` for a chunk of
/// text) and `splices` the encoder rows that overwrite its placeholder rows. Both empty is a text chunk.
#[derive(Clone, Copy, Default)]
pub struct ImageRows<'a> {
    pub rope3: Option<&'a [i32]>,
    pub splices: &'a [ImageSplice<'a>],
}

/// Narrow adapter so the host scheduling contract can run without a GPU or a model pack.
///
/// The multimodal methods have defaults that serve text exactly as before (`rope3` none and no splices), and refuse anything else
/// by name, so a runtime without vision keeps compiling and its text path is unchanged.
pub trait FlashNextRuntime {
    fn vocab_size(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError>;
    fn end_slot(&mut self, slot: usize);
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError>;
    /// The rope delta of `slot`: a row at cache index `i` of that slot is rotated at position `i + delta` (text after an image
    /// continues at a smaller position than its index). Text-only slots keep 0.
    fn set_rope_delta(&mut self, _slot: usize, _delta: i32) {}
    /// The image runs of the whole prompt in `slot`, given after `begin_slot` and before the rows of each slice. A row's step can need the
    /// position of a token outside its batch (the first token of its indexer block), which the rows' own `rope3` cannot say.
    fn set_image_runs(&mut self, _slot: usize, _runs: &[mrope::Run]) {}
    /// [`FlashNextRuntime::prefill_chunk`] for a chunk with image rows: `rope3` holds the (T, H, W) rope position of each row
    /// (`[rows * 3]`, `None` for a chunk of text) and `splices` overwrite the placeholder rows with encoder output.
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        rope3: Option<&[i32]>,
        splices: &[ImageSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        if rope3.is_none() && splices.is_empty() {
            return self.prefill_chunk(b, path, want);
        }
        Err(ModelError::NotBuilt("this Flash-Next runtime has no multimodal prefill".into()))
    }
    fn mtp_after_prefill(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
    ) -> Result<(), ModelError>;
    /// [`FlashNextRuntime::mtp_after_prefill`] for the MTP rows of an image chunk: `rows` describes the MTP rows (the chunk's tokens
    /// after its first, then `next`), as [`FlashNextRuntime::prefill_chunk_mm`] describes the trunk rows.
    fn mtp_after_prefill_mm(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
        rows: ImageRows<'_>,
    ) -> Result<(), ModelError> {
        if rows.rope3.is_none() && rows.splices.is_empty() {
            return self.mtp_after_prefill(slot, first, chunk, next, path);
        }
        Err(ModelError::NotBuilt("this Flash-Next runtime has no multimodal MTP prefill".into()))
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError>;
    /// The deepest chain the attached DFlash2 draft can propose (`min(DRAFTS, block - 1)`): a 4-row block gives 3 where
    /// the trained 8-row block gives 7. A runtime with no draft keeps `DRAFTS`; the arbiter's ask is clamped to this.
    fn dflash_draft_depth(&self) -> usize {
        crate::draft::DRAFTS
    }
    /// Like [`FlashNextRuntime::window_candidates`], but with the device-side greedy gather: the same
    /// graph runs, and the returned candidates (when `Some`) carry one candidate per row — the greedy
    /// argmax. `None` means the runtime does not support the gather: the caller falls back to the full
    /// `window_candidates` readback. A runtime that supports the gather always returns `Some` — there
    /// is no switch.
    fn window_candidates_dv(&mut self, _b: &RowBatch, _count: usize) -> Result<Option<Candidates>, ModelError> {
        Ok(None)
    }
    fn commit(&mut self, slot: usize, keep: usize);
    fn flush(&mut self) -> Result<(), ModelError>;
    fn mtp_propose(&mut self, slot: usize, tokens: &[u32], k: usize) -> Result<Vec<u32>, ModelError>;
    /// Whether the head can draft `k` tokens for `slot` now, from host state only: a `false` queues no device work. A runtime
    /// without a head keeps the default (`true`) and answers nothing from `mtp_propose`.
    fn mtp_can_draft(&self, _slot: usize, _tokens: usize, _k: usize) -> bool {
        true
    }
    fn cached_slice(&mut self, _arena: &mut SnapshotArena, _req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    fn restore_snapshot(
        &mut self,
        _arena: &SnapshotArena,
        _slot: usize,
        _handle: &PrefixHandle,
        _len: usize,
    ) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    fn release_snapshot(&mut self, _arena: &mut SnapshotArena, _handle: PrefixHandle) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// The snapshot arena of `budget` for this runtime's model (a group's leader sizes every rank's alike).
    fn new_arena(&mut self, _budget: gb_sched::prefix::CacheBudget) -> Result<SnapshotArena, ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Whether the runtime drafts with a DFlash2 draft (`--draft`) instead of the MTP head.
    fn has_dflash(&self) -> bool {
        false
    }
    /// The tokens of the chunk after the one about to be prefilled (two context tokens, then its positions): a runtime with an
    /// n-gram table reads their pages ahead while the chunk runs. The default does nothing.
    fn ple_readahead(&mut self, _history: &[u32]) {}
    /// The first prompt position of `slot`'s prompt the draft must absorb (`dflash::ctx_from`), before each prefill slice.
    fn set_dflash_from(&mut self, _slot: usize, _from: usize) {}
    /// Whether `slot` may draft for a sequence of `tokens` tokens (the last one not yet fed).
    fn dflash_ready(&self, _slot: usize, _tokens: usize) -> bool {
        false
    }
    /// One DFlash2 round for these sequences (each [`FlashNextRuntime::dflash_ready`]): their drafts, in ask order.
    fn dflash_draft(&mut self, _asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        Err(ModelError::Config("this runtime has no DFlash2 draft".into()))
    }
    /// Whether this runtime reads out the log-probability records of a prefill chunk ([`FlashNextRuntime::chunk_row_records`]),
    /// which is what the `prompt_logprobs` readout needs. The single-node model does; a runtime that does not say so (a
    /// tensor-parallel group) has the readout refused by name.
    fn row_records_supported(&self) -> bool {
        false
    }
    /// [`FlashNextModel::chunk_row_records`]: the records of the rows of the prefill chunk that just ran.
    fn chunk_row_records(&mut self, _chosen: &[i32], _out: &mut RowRecords) -> Result<(), ModelError> {
        Err(ModelError::Request("this Flash-Next runtime does not read out prompt log-probabilities".into()))
    }
    /// The full-vocabulary logits of the last row of the prefill chunk that just ran.
    fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Request("this Flash-Next runtime does not read out prompt log-probabilities".into()))
    }
    /// The counters of the runtime's window and chain graph caches; `None` for a runtime that keeps none.
    fn graph_stats(&self) -> Option<GraphStats> {
        None
    }
    /// The KV pool's room for a pool-page prefix cache (`--prefix-cache pool`, [`FlashNextModel::kv_pool_room`]); `None` for a runtime whose
    /// pages are not a shared pool.
    fn kv_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        None
    }
    /// Which member of the Flash-Next engine family this runtime serves (selects the DFlash2 arbiter's verify step table).
    fn member(&self) -> super::config::Member {
        super::config::Member::FlashNext
    }
    /// Row `row` of the last window's logits, widened to f32 (the sampling penalties' full-row read). Refused by default.
    fn window_row(&mut self, _row: usize) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::NotBuilt("this Flash-Next runtime keeps no logits rows".into()))
    }
    /// The prompt rows the runtime keeps on the host for the slots whose request reads full rows (`None`: it keeps none, and full rows
    /// cannot be read: `Backend::full_rows`).
    fn host_rows(&self) -> Option<&crate::full_row::HostRows> {
        None
    }
    fn host_rows_mut(&mut self) -> Option<&mut crate::full_row::HostRows> {
        None
    }
}

impl FlashNextRuntime for FlashNextModel {
    fn member(&self) -> super::config::Member {
        self.cfg.member
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }
    fn has_mtp(&self) -> bool {
        self.has_mtp()
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.begin_slot(slot)
    }
    fn end_slot(&mut self, slot: usize) {
        self.end_slot(slot)
    }
    fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.window_row(row)
    }
    fn host_rows(&self) -> Option<&crate::full_row::HostRows> {
        Some(&self.prompt_rows)
    }
    fn host_rows_mut(&mut self) -> Option<&mut crate::full_row::HostRows> {
        Some(&mut self.prompt_rows)
    }
    fn ple_readahead(&mut self, history: &[u32]) {
        self.ple_readahead(history)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk(b, path, want)
    }
    fn set_rope_delta(&mut self, slot: usize, delta: i32) {
        self.set_rope_delta(slot, delta)
    }
    fn set_image_runs(&mut self, slot: usize, runs: &[mrope::Run]) {
        self.set_image_runs(slot, runs)
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        rope3: Option<&[i32]>,
        splices: &[ImageSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk_mm(b, path, want, rope3, splices)
    }
    fn mtp_after_prefill(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
    ) -> Result<(), ModelError> {
        self.mtp_after_prefill(slot, first, chunk, next, path)
    }
    fn mtp_after_prefill_mm(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
        rows: ImageRows<'_>,
    ) -> Result<(), ModelError> {
        self.mtp_after_prefill_mm(slot, first, chunk, next, path, rows)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.window_candidates(b, count)
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        self.window_candidates_dv(b, count)
    }
    fn dflash_draft_depth(&self) -> usize {
        self.dflash_draft_depth()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.commit(slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        self.flush()
    }
    fn mtp_propose(&mut self, slot: usize, tokens: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        self.mtp_propose(slot, tokens, k)
    }
    fn mtp_can_draft(&self, slot: usize, tokens: usize, k: usize) -> bool {
        self.mtp_can_draft(slot, tokens, k)
    }
    fn cached_slice(&mut self, arena: &mut SnapshotArena, req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        prefix::slice_with_cuts(self, arena, req)
    }
    fn restore_snapshot(
        &mut self,
        arena: &SnapshotArena,
        slot: usize,
        handle: &PrefixHandle,
        len: usize,
    ) -> Result<(), ModelError> {
        prefix::restore(self, arena, slot, handle, len)
    }
    fn release_snapshot(&mut self, arena: &mut SnapshotArena, handle: PrefixHandle) -> Result<(), ModelError> {
        prefix::release(self, arena, handle)
    }
    fn new_arena(&mut self, budget: gb_sched::prefix::CacheBudget) -> Result<SnapshotArena, ModelError> {
        SnapshotArena::new(self, budget)
    }
    fn has_dflash(&self) -> bool {
        self.has_dflash()
    }
    fn set_dflash_from(&mut self, slot: usize, from: usize) {
        self.set_dflash_from(slot, from)
    }
    fn dflash_ready(&self, slot: usize, tokens: usize) -> bool {
        self.dflash_ready(slot, tokens)
    }
    fn dflash_draft(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        self.dflash_draft(asks)
    }
    fn row_records_supported(&self) -> bool {
        true
    }
    fn chunk_row_records(&mut self, chosen: &[i32], out: &mut RowRecords) -> Result<(), ModelError> {
        self.chunk_row_records(chosen, out)
    }
    fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        self.chunk_last_row_logits()
    }
    fn graph_stats(&self) -> Option<GraphStats> {
        Some(self.graph_stats())
    }
    fn kv_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        Some(self.kv_pool_room())
    }
}

pub struct FlashNextBackend<M: FlashNextRuntime = FlashNextModel> {
    pub m: M,
    pub chunk: usize,
    pub mtp_k: usize,
    /// The engine's row limit for a prefill slice while a deadline is near (`Backend::set_prefill_row_limit`): the slices go on the
    /// absolute grid of `min(chunk, limit)` rows, which the chunk-invariant forward makes the same bits (`effective_chunk`).
    deadline_rows: Option<usize>,
    adaptive: bool,
    last_acc: BTreeMap<usize, usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    prefix: Option<(SnapshotArena, String)>,
    /// `--prefix-cache pool` (`with_pool_prefix_cache`): the entries keep the KV pool's idle pages, and the budget holds none of its own.
    prefix_pool: bool,
    /// The DFlash2 draft's arbiter (`spec.rs`), made at the first draft round of a runtime that drafts with one.
    spec: Option<DraftSpec>,
    /// Tensor-parallel group size, used to select the measured verify-cost curve.
    tp_ranks: usize,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`): the records of the rows scored so far.
    records: BTreeMap<usize, RowRecords>,
    /// The slot and logits rows of each request of the last window (`step`, `step_verified`), in its order (`RowBatch::seq_rows`);
    /// recorded only while some slot is watched (`Backend::watch_full_rows`).
    last_rows: crate::full_row::StepRows,
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> RowOutput {
    RowOutput {
        ids: c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect(),
        values: c.vals[r * c.count..r * c.count + n].to_vec(),
    }
}

/// The check [`FlashNextBackend::with_pool_prefix_cache`] runs before anything is allocated: a pool-page budget holds no pages of its own.
/// A budget that did would have the pool hold pages nobody may use.
pub use crate::kvtables::refuse_own_pages;

/// A resumed slice ends at the next absolute chunk boundary, not `done + chunk`.
fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

/// The rope runs of a prompt of `n` tokens with these images, checked before anything runs: each span's placeholder count is its grid,
/// the spans are sorted and disjoint, and each lies inside the prompt (`mrope::positions` asserts all of this, so a bad list is refused here).
fn image_runs(n: usize, images: &[ImageSpan]) -> Result<Vec<mrope::Run>, ModelError> {
    let mut runs = Vec::with_capacity(images.len());
    let mut prev_end = 0usize;
    for im in images {
        if im.tokens == 0 || im.merged.0.checked_mul(im.merged.1) != Some(im.tokens) {
            return Err(ModelError::Request(format!(
                "image at token {} has {} placeholders for a {}x{} grid",
                im.start, im.tokens, im.merged.0, im.merged.1
            )));
        }
        if im.start < prev_end {
            return Err(ModelError::Request(format!(
                "image spans must be sorted and disjoint: the span at token {} starts before token {prev_end}",
                im.start
            )));
        }
        prev_end =
            im.start.checked_add(im.tokens).filter(|&e| e <= n).ok_or_else(|| {
                ModelError::Request(format!("image span at token {} runs past the prompt's {n} tokens", im.start))
            })?;
        runs.push(mrope::Run { start: im.start, tokens: im.tokens, rows: im.merged.0, cols: im.merged.1 });
    }
    Ok(runs)
}

/// Whether an image's placeholder run overlaps the prompt rows `from..to`.
fn overlaps(images: &[ImageSpan], from: usize, to: usize) -> bool {
    images.iter().any(|im| im.start < to && im.start + im.tokens > from)
}

/// The splices of the images over the prompt rows `from..to`: the rows of each overlapping image inside that window, with `dst_row`
/// counted from `from`.
fn splices_over(images: &[ImageSpan], from: usize, to: usize) -> Vec<ImageSplice<'_>> {
    images
        .iter()
        .filter_map(|im| {
            let (lo, hi) = (im.start.max(from), (im.start + im.tokens).min(to));
            (lo < hi).then(|| ImageSplice { features: &*im.features, dst_row: lo - from, src_row: lo - im.start, n: hi - lo })
        })
        .collect()
}

/// The (T, H, W) rope positions of the prompt rows `from..to`, flattened the way the runtime takes them (`[rows * 3]`).
fn rope3_over(pos3: &[[i32; 3]], from: usize, to: usize) -> Vec<i32> {
    pos3[from..to].iter().flatten().copied().collect()
}

impl FlashNextBackend<FlashNextModel> {
    pub fn new(m: FlashNextModel, chunk: usize, mtp_k: usize) -> Self {
        let adaptive = std::env::var("REXL3_MTP_ADAPT").map_or(true, |v| v != "0");
        Self::with_runtime(m, chunk, mtp_k, adaptive)
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    /// The prefix cache over an arena of `budget` (on every rank of a group: the leader's runtime forwards it).
    pub fn with_prefix_cache(mut self, budget: gb_sched::prefix::CacheBudget, fingerprint: String) -> Result<Self, ModelError> {
        self.prefix = Some((self.m.new_arena(budget)?, fingerprint));
        Ok(self)
    }

    /// [`FlashNextBackend::with_prefix_cache`] for a pool-page cache (`--prefix-cache pool`): the budget has no pages of its own
    /// (`plan::plan_memory_pool_cached`), its entries keep idle pages of the KV pool, and the engine's room step evicts them for a live sequence
    /// (`Backend::prefix_pool_room`). Refused by [`refuse_own_pages`] before any snapshot slot is allocated.
    pub fn with_pool_prefix_cache(mut self, budget: CacheBudget, fingerprint: String) -> Result<Self, ModelError> {
        refuse_own_pages(&budget)?;
        self = self.with_prefix_cache(budget, fingerprint)?;
        self.prefix_pool = true;
        Ok(self)
    }

    pub fn with_runtime(m: M, chunk: usize, mtp_k: usize, adaptive: bool) -> Self {
        assert!(chunk > 0, "prefill chunk is nonzero");
        Self {
            m,
            chunk,
            mtp_k,
            deadline_rows: None,
            adaptive,
            last_acc: BTreeMap::new(),
            error: None,
            fatal: None,
            prefix: None,
            prefix_pool: false,
            spec: None,
            tp_ranks: 1,
            records: BTreeMap::new(),
            last_rows: Vec::new(),
        }
    }

    pub fn with_tp_ranks(mut self, ranks: usize) -> Self {
        self.tp_ranks = ranks.max(1);
        self
    }

    /// The rows of the grid the engine-driven slices are cut on: the chunk, or the engine's row limit when it is smaller. Only the
    /// slices of `prefill_slice` / `prefill_slice_cuts` take it (the whole-prompt `prefill_piece` keeps the chunk).
    fn effective_chunk(&self) -> usize {
        self.chunk.min(self.deadline_rows.unwrap_or(usize::MAX)).max(1)
    }

    fn record(&mut self, context: &str, e: &ModelError) {
        let message = format!("{context}: {e}");
        if e.is_fatal() {
            self.fatal.get_or_insert_with(|| BackendError::fatal(message));
        } else {
            self.error.get_or_insert_with(|| BackendError::retryable(message));
        }
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn run_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        next: Option<u32>,
        total: usize,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        let path = PrefillPath::for_prompt(total);
        let c = self.m.prefill_chunk(&b, path, want)?;
        if self.mtp_k > 0 {
            self.m.mtp_after_prefill(slot, first, tokens, next, path)?;
        }
        Ok(c)
    }

    fn cached_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ModelError> {
        if !images.is_empty() {
            // a prompt with images takes no prefix snapshot (`prefill_slice_cuts` and `prefill_slice` send it to the multimodal slice)
            return Err(ModelError::Request("an image prompt takes no prefix snapshot".into()));
        }
        let chunk = self.effective_chunk();
        if done == 0 {
            self.spec_begin(slot);
        }
        let (arena, _) = self.prefix.as_mut().ok_or_else(|| ModelError::Config("prefix arena unavailable".into()))?;
        let result = self.m.cached_slice(arena, SliceRequest { slot, prompt, done, candidates, cuts, chunk })?;
        Ok(CutStep {
            step: PrefillStep { done: result.end, row: result.row.map(|c| row_of(&c, 0, candidates)) },
            captured: result.captured,
        })
    }

    fn prefill_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        if !images.is_empty() {
            return self.prefill_slice_mm(slot, prompt, images, done, candidates);
        }
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.flush()?;
        self.m.set_dflash_from(slot, ctx_from(prompt.len(), &[], done));
        let end = next_chunk_end(done, prompt.len(), self.effective_chunk());
        if end < prompt.len() && end >= 2 {
            let after = next_chunk_end(end, prompt.len(), self.effective_chunk());
            self.m.ple_readahead(&prompt[end - 2..after]);
        }
        let c = self.run_chunk(
            slot,
            done,
            &prompt[done..end],
            prompt.get(end).copied(),
            prompt.len(),
            (end == prompt.len()).then_some(candidates),
        )?;
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    /// One multimodal prefill chunk `[at..end)` of a prompt with images, and the MTP rows that follow it. The chunk's text rows take
    /// the rope delta of its first row (`pos3[at][0] - at`); a chunk an image overlaps passes its rows' 3-D positions and splices
    /// (`prefill_chunk_mm`). With MTP on, the MTP rows are the chunk's tokens after its first, then the prompt's next token: they take
    /// the same treatment one row later (`mtp_after_prefill_mm`).
    fn run_chunk_mm(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        pos3: &[[i32; 3]],
        (at, end): (usize, usize),
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let path = PrefillPath::for_prompt(prompt.len());
        self.m.set_rope_delta(slot, pos3[at][0] - at as i32);
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: at as u64, tokens: prompt[at..end].to_vec() }]);
        let rope3 = overlaps(images, at, end).then(|| rope3_over(pos3, at, end));
        let splices = splices_over(images, at, end);
        let c = self.m.prefill_chunk_mm(&b, path, want, rope3.as_deref(), &splices)?;
        if self.mtp_k > 0 {
            let next = prompt.get(end).copied();
            // the MTP rows are the positions `at + 1 .. end + 1` when a next token exists, `at + 1 .. end` otherwise
            let (lo, hi) = (at + 1, end + usize::from(next.is_some()));
            let mtp_rope3 = (lo < hi && overlaps(images, lo, hi)).then(|| rope3_over(pos3, lo, hi));
            if lo < hi && mtp_rope3.is_none() {
                let mtp_delta = pos3[lo][0] - lo as i32;
                if mtp_delta != pos3[at][0] - at as i32 {
                    // If an image ended at `at + 1`, `lo` sits past the image while `mtp_rope3` is None; align the slot's delta to `lo`.
                    self.m.set_rope_delta(slot, mtp_delta);
                }
            }
            let mtp_splices = splices_over(images, lo, hi);
            let mtp_rows = ImageRows { rope3: mtp_rope3.as_deref(), splices: &mtp_splices };
            self.m.mtp_after_prefill_mm(slot, at, &prompt[at..end], next, path, mtp_rows)?;
        }
        Ok(c)
    }

    /// One slice of a prompt with images, from `done`: the same absolute chunk grid as the text slices, each chunk through
    /// `run_chunk_mm`. Every row's position comes from the whole prompt's layout (`mrope::positions`), so a resumed slice takes
    /// the same rope as the first one would have. The generated tokens continue at the layout's next position.
    fn prefill_slice_mm(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        let runs = image_runs(n, images)?;
        let (pos3, rope_end) = mrope::positions(n, &runs);
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.set_image_runs(slot, &runs);
        self.m.flush()?;
        // The DFlash2 draft stays enabled on an image prompt (it is not refused or disarmed): it drafts at cache-index positions
        // with its own rope and never sees `rope_pos`, so its frame can differ from attention's M-RoPE after an image. Every block
        // it drafts is verified by the trunk, so the mismatch can cost acceptance, never an emitted token
        // (`backend_tests::image_prompts_keep_the_dflash2_draft_and_pass_it_the_multimodal_chunks`).
        self.m.set_dflash_from(slot, ctx_from(n, &[], done));
        let end = next_chunk_end(done, n, self.effective_chunk());
        if end < n && end >= 2 {
            let after = next_chunk_end(end, n, self.effective_chunk());
            self.m.ple_readahead(&prompt[end - 2..after]);
        }
        let c = self.run_chunk_mm(slot, prompt, images, &pos3, (done, end), (end == n).then_some(candidates))?;
        if end == n {
            // generated tokens continue at rope position `rope_end`, which is `rope_end - n` past their cache index
            self.m.set_rope_delta(slot, rope_end - n as i32);
        }
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    /// One slice of a `prompt_logprobs` readout: the chunk a plain prefill would run next (the same absolute grid, the same
    /// forward), then the records of its rows, read out while the collapsed trunk rows are still on the device. No snapshot
    /// is taken or restored (the readout is submitted without the prefix cache) and the MTP head does not run: nothing is
    /// generated from this slot, and the head would overwrite the rows.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<gb_engine::score::ScoreStep, ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(ModelError::Request("empty or completed score slice".into()));
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.flush()?;
        self.m.set_dflash_from(slot, ctx_from(n, &[], done));
        let end = next_chunk_end(done, n, self.effective_chunk());
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: done as u64, tokens: prompt[done..end].to_vec() }]);
        self.m.prefill_chunk(&b, PrefillPath::for_prompt(n), None)?;
        // row `i` predicts token `i + 1`; the prompt's last row has none
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or_else(|| ModelError::Request("no readout was begun in this slot".into()))?;
        self.m.chunk_row_records(&chosen, rec)?;
        let row = if end == n { Some(self.m.chunk_last_row_logits()?) } else { None };
        Ok(gb_engine::score::ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// A new sequence in `slot`: the draft arbiter's estimates for it start again.
    fn spec_begin(&mut self, slot: usize) {
        if let Some(s) = self.spec.as_mut() {
            s.begin(slot);
        }
    }

    /// The window just verified: each sequence's rows and the window's time (the arbiter's verify cost tracks it).
    fn spec_window(&mut self, reqs: &[RowRequest], ms: f64) {
        if let Some(s) = self.spec.as_mut() {
            let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
            for r in reqs {
                s.on_step(r.slot, r.tokens.len());
            }
            s.cost.observe_window(rows, ms);
        }
    }

    /// The DFlash2 round: the arbiter (`spec.rs`, `--spec auto`) picks each sequence's draft depth, the copy drafter's proposal or no drafts
    /// from its measured acceptance and the round's cost; the sequences picked for the draft are drafted in one batched call (the block runs
    /// its 8 rows whatever the depth). A sampled request's walk draws with its sampler. Drafts only decide how many rows the verify window
    /// carries, never which token is committed.
    fn propose_dflash(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        let ready: Vec<bool> = reqs.iter().map(|r| r.max > 0 && self.m.dflash_ready(r.slot, r.tokens.len())).collect();
        let member = self.m.member();
        let ranks = self.tp_ranks;
        let FlashNextBackend { spec, .. } = self;
        let spec = spec.get_or_insert_with(|| {
            DraftSpec::for_device(
                member,
                super::engine::step_ms_for_ranks(member, crate::hostmem::device_integrated(), ranks),
                super::spec::discrete_gpu(),
            )
        });
        let picks = spec.choose(&reqs.iter().zip(&ready).map(|(r, &ok)| (r.slot, r.tokens, r.max, ok)).collect::<Vec<_>>());
        let asked: Vec<usize> = (0..reqs.len()).filter(|&i| matches!(picks[i], Pick::Draft(_))).collect();
        // a short block (REXL3_DRAFT_BLOCK=4) returns at most `block - 1` picks: never ask for more than it can give
        let depth_cap = self.m.dflash_draft_depth();
        let mut drafted: Vec<Vec<u32>> = vec![Vec::new(); reqs.len()];
        if !asked.is_empty() {
            let asks: Vec<DflashAsk<'_>> = asked
                .iter()
                .map(|&i| {
                    let r = &reqs[i];
                    let Pick::Draft(depth) = picks[i] else { unreachable!() };
                    DflashAsk {
                        slot: r.slot,
                        tokens: r.tokens,
                        depth: depth.min(r.max).min(depth_cap),
                        sampling: (r.sampling.temperature > 0.0).then(|| r.sampling.clone()),
                    }
                })
                .collect();
            let t = std::time::Instant::now();
            match self.m.dflash_draft(&asks) {
                Ok(drafts) => {
                    if let Some(s) = self.spec.as_mut() {
                        s.cost.observe_draft(asks.len(), t.elapsed().as_secs_f64() * 1e3);
                    }
                    for (&i, mut tokens) in asked.iter().zip(drafts) {
                        tokens.truncate(reqs[i].max);
                        drafted[i] = tokens;
                    }
                }
                Err(e) => self.record("DFlash2 draft round", &e),
            }
        }
        let spec = self.spec.as_mut().expect("made above");
        for (i, r) in reqs.iter().enumerate() {
            // the arbiter's pick, final: a serial round is no drafts at all (not the engine's copy drafter, which it already weighed)
            let tokens = match &picks[i] {
                Pick::Draft(_) => std::mem::take(&mut drafted[i]),
                Pick::Copy(c) => c.clone(),
                Pick::Serial => Vec::new(),
            };
            spec.offered(r.slot, &picks[i], tokens.len());
            out[i] = Some(Proposal { tokens, ..Default::default() });
        }
        out
    }

    /// The MTP head's drafts for every stream of the round, in one call. Each stream drafts at its own depth (the adaptive one, kept per
    /// slot); a stream the head cannot draft for this round (its trunk rows are no longer on the device, or nothing new to absorb) is left
    /// to its own drafter. The streams that can draft are planned first, from host state, so a round where none can draft runs no head
    /// work at all (`mtp_can_draft` queues nothing). Drafts only decide how many rows the verify window carries, never which token is
    /// committed.
    fn propose_mtp(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        if self.dead() || self.mtp_k == 0 {
            return out;
        }
        let plan: Vec<(usize, usize)> = reqs
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let k = self.mtp_depth(r.slot, r.max);
                (k > 0 && self.m.mtp_can_draft(r.slot, r.tokens.len(), k)).then_some((i, k))
            })
            .collect();
        for (i, k) in plan {
            if self.dead() {
                break;
            }
            let r = &reqs[i];
            match self.m.mtp_propose(r.slot, r.tokens, k) {
                Ok(mut tokens) if !tokens.is_empty() => {
                    tokens.truncate(k);
                    out[i] = Some(Proposal { tokens, ..Default::default() });
                }
                Ok(_) => {}
                Err(e) => self.record(&format!("draft of slot {}", r.slot), &e),
            }
        }
        out
    }

    /// The MTP depth of `slot` for this round: the adaptive one (the last commit's accepted drafts plus two, at most `mtp_k`) or `mtp_k`,
    /// capped by the request's own limit.
    fn mtp_depth(&self, slot: usize, max: usize) -> usize {
        let k = if self.adaptive {
            self.last_acc.get(&slot).copied().unwrap_or(2).saturating_add(2).min(self.mtp_k)
        } else {
            self.mtp_k
        };
        k.min(max)
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    /// Host copies of prompt rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.m.host_rows().map_or(0, |h| h.copies())
    }

    /// Record the rows of the window about to run for `reqs` (`full_row::record_step`: nothing while no slot is watched).
    fn note_window(&mut self, reqs: &[RowRequest], b: &RowBatch) {
        let rows = reqs.iter().enumerate().map(|(i, q)| (q.slot, b.seq_rows(i).collect()));
        crate::full_row::record_step(&mut self.last_rows, self.m.host_rows(), rows);
    }
}

impl<M: FlashNextRuntime> Backend for FlashNextBackend<M> {
    /// Step rows are read from the window's logits buffer (the MTP head writes it in the draft round, before the window); a prompt's
    /// last row is kept on the host by the model as its head writes it, before `mtp_after_prefill` runs the head again.
    fn full_rows(&self) -> gb_engine::FullRows {
        if self.m.host_rows().is_some() {
            gb_engine::FullRows::Readable
        } else {
            gb_engine::FullRows::Unsupported("qwen_flash_next: this runtime keeps no logits rows")
        }
    }
    fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
        let got = match at {
            gb_engine::RowAt::Step { req, row } => crate::full_row::step_row_at(&self.last_rows, self.m.host_rows(), req, row)
                .and_then(|r| self.m.window_row(r).map_err(|e| e.to_string())),
            gb_engine::RowAt::Prefill { slot } => match self.m.host_rows() {
                Some(h) => h.get(slot, 0),
                None => Err("this runtime keeps no logits rows".into()),
            },
        };
        crate::full_row::answer("qwen_flash_next", "qwen_flash_next: this row is not held", at, got)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, on);
        }
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        gb_engine::FreePages::NotReported("no page count yet; PR-B1a turns it on")
    }
    /// Row-invariant slicing: the GDN prefill is chunk-invariant (`gb_cuda::gdn::prefill`), the pinned prefill GEMM row invariant and the
    /// prefill path keyed on the prompt's total, so the engine's slices go on the absolute grid of the limit with the same bits (the
    /// off-grid cuts of the prefix cache rely on the same property).
    /// The teacher-forced readout only: last-row scoring (`score_supported`) is not served by this family.
    fn score_rows_supported(&self) -> bool {
        self.m.row_records_supported()
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows && self.m.row_records_supported() {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.m.vocab_size())));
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
            } else {
                self.m.end_slot(slot);
            }
            // a recoverable error fails this request alone, through the returned value (not `take_error`)
            self.fatal.clone().unwrap_or_else(|| BackendError::retryable(format!("prompt readout of slot {slot}: {e}")))
        })
    }
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> gb_engine::RowLimit {
        self.deadline_rows = rows.map(|r| r.max(1));
        gb_engine::RowLimit::Applied
    }
    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(
            self.prefix
                .as_ref()
                .map(|(arena, fingerprint)| prefix::caps(arena, fingerprint, &gb_cuda::exl3_linear::prefill_pin_name())),
            "no prefix cache at this boot",
        )
    }
    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.prefix.as_ref().and_then(|_| prefix::path(total))
    }
    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |(arena, _)| arena.free_count())
    }
    /// The room a pool-page cache needs from the KV pool. No `prefix_free_pages` override: a pool-page cache holds no pages of its own, so
    /// there is no page count for the engine's page-aware eviction (it stays off, as for GLM).
    fn prefix_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        (self.prefix.is_some() && self.prefix_pool).then(|| self.m.kv_pool_room()).flatten()
    }
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        self.spec_begin(slot);
        let result = match self.prefix.as_ref() {
            Some((arena, _)) => self.m.restore_snapshot(arena, slot, handle, len),
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if result.is_err() {
            self.m.end_slot(slot);
        }
        result.map_err(|e| e.to_string())
    }
    fn prefix_release(&mut self, handle: PrefixHandle) {
        if let Some((arena, _)) = self.prefix.as_mut() {
            if let Err(e) = self.m.release_snapshot(arena, handle) {
                self.record("prefix release", &e);
            }
        } else {
            self.record("prefix release", &ModelError::Config("prefix arena unavailable".into()));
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
        // A prompt with images takes no prefix snapshot in this release: the Flash-Next backend runs every slice of it through
        // `prefill_slice_mm` with no cuts, so an image conversation re-prefills from its first image on every turn. The engine
        // *does* key images (`crates/engine/src/lib.rs`, `cache_tokens`: each placeholder is replaced by a token derived from the
        // image's content key), so the limitation is in this backend, not in the cache. It is a throughput limit only: an image
        // prompt can still restore a *text* prefix (the engine restores it and continues through `prefill_slice_mm` at `done > 0`),
        // and `run_chunk_mm` recomputes the slot's rope delta from the whole-prompt layout before every chunk, so a restored slice
        // takes the same rope and the same splices a cold run from zero would. `restore_before_image_equals_a_cold_run_tail` pins
        // that. Text keeps the cached slice.
        let result = if images.is_empty() {
            self.cached_slice_inner(slot, prompt, images, done, candidates, cuts)
        } else {
            self.prefill_slice_inner(slot, prompt, images, done, candidates).map(|step| CutStep { step, captured: Vec::new() })
        };
        match result {
            Ok(cut) => cut,
            Err(e) => {
                self.record(&format!("prefill slice with cuts of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() }
            }
        }
    }

    fn vocab_size(&self) -> usize {
        self.m.vocab_size()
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
                self.m.begin_slot(slot)?;
                self.spec_begin(slot);
            }
            self.m.flush()?;
            self.m.set_dflash_from(slot, ctx_from(total, &[], first));
            let mut at = first;
            let mut last = None;
            while at < first + tokens.len() {
                let end = next_chunk_end(at, first + tokens.len(), self.chunk);
                let c = self.run_chunk(
                    slot,
                    at,
                    &tokens[at - first..end - first],
                    tokens.get(end - first).copied(),
                    total,
                    (end == first + tokens.len()).then_some(candidates),
                )?;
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
                    self.m.end_slot(slot);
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
        let result = if self.prefix.is_some() && images.is_empty() {
            self.cached_slice_inner(slot, prompt, images, done, candidates, &[]).map(|cut| cut.step)
        } else {
            self.prefill_slice_inner(slot, prompt, images, done, candidates)
        };
        match result {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill slice of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }
            }
        }
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        let run = (|| -> Result<RowOutput, ModelError> {
            if start != 0 {
                return Err(ModelError::Request("a prompt with images must be prefilled from its start".into()));
            }
            let mut done = 0usize;
            let mut row = None;
            while done < tokens.len() {
                let step = self.prefill_slice_mm(slot, tokens, images, done, candidates)?;
                done = step.done;
                row = step.row;
            }
            row.ok_or_else(|| ModelError::Request("multimodal prefill produced no candidates".into()))
        })();
        match run {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("multimodal prefill of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                nan_row(candidates)
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        self.last_rows.clear();
        if self.dead() {
            return nans();
        }
        let t = std::time::Instant::now();
        let run = (|| -> Result<_, ModelError> {
            let b = RowBatch::from_requests(reqs);
            self.note_window(reqs, &b);
            let c = self.m.window_candidates(&b, candidates)?;
            Ok((0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect())
        })();
        match run {
            Ok(rows) => {
                self.spec_window(reqs, t.elapsed().as_secs_f64() * 1e3);
                rows
            }
            Err(e) => {
                self.last_rows.clear();
                self.record("window step", &e);
                nans()
            }
        }
    }

    /// [`Backend::step`] with the device-side greedy gather: when every request is greedy, the window
    /// runs as usual but the candidate table is packed to its argmax column on the device
    /// (`FlashNextRuntime::window_candidates_dv`), so the round reads back `rows * 4` bytes instead of
    /// `rows * count * 8`. The gathered rows are the same candidates the full download would give a
    /// greedy sampler (column 0 of the sorted table), so the engine's accept/counters are untouched.
    /// "Greedy" is the engine's flag, which is clear for a constrained request: its rule may refuse the
    /// argmax, and then its sample is the best ALLOWED candidate, which only the full table has. A window
    /// with any flag clear is exactly [`Backend::step`]. The candidate count does not matter here: an
    /// unconstrained greedy sampler needs column 0 at any count (its default `top_k` asks for 28).
    /// When the runtime does not gather and for any batch with a sampled request, this is exactly
    /// [`Backend::step`].
    fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        self.last_rows.clear();
        if self.dead() {
            return nans();
        }
        let all_greedy = greedy.len() == reqs.len() && greedy.iter().all(|&g| g);
        if !all_greedy {
            return self.step(reqs, candidates);
        }
        let t = std::time::Instant::now();
        let run = (|| -> Result<_, ModelError> {
            let b = RowBatch::from_requests(reqs);
            // the gather packs the top-k table only: the window's logits rows are the same as `step`'s
            self.note_window(reqs, &b);
            if let Some(c) = self.m.window_candidates_dv(&b, candidates)? {
                debug_assert_eq!(c.count, 1, "the gather returns one candidate per row");
                return Ok((0..reqs.len())
                    .map(|i| b.seq_rows(i).map(|r| RowOutput { ids: vec![c.ids[r] as u32], values: vec![c.vals[r]] }).collect())
                    .collect());
            }
            // fallback: the full readback, exactly like `step`
            let c = self.m.window_candidates(&b, candidates)?;
            Ok((0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect())
        })();
        match run {
            Ok(rows) => {
                self.spec_window(reqs, t.elapsed().as_secs_f64() * 1e3);
                rows
            }
            Err(e) => {
                self.last_rows.clear();
                self.record("window step", &e);
                nans()
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        self.last_acc.insert(slot, keep.saturating_sub(1));
        if let Some(s) = self.spec.as_mut() {
            s.on_commit(slot, keep);
        }
        self.m.commit(slot, keep);
    }
    fn release(&mut self, slot: usize) {
        self.records.remove(&slot); // a readout that was cancelled or failed leaves its records behind
        self.last_acc.remove(&slot);
        self.spec_begin(slot);
        if !self.dead() {
            self.m.end_slot(slot);
        }
        // the slot's next request says for itself whether it reads full rows
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, false);
        }
    }

    fn propose_batch(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Vec<u32>>> {
        self.propose_batch_scored(reqs).into_iter().map(|p| p.map(|p| p.tokens)).collect()
    }

    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        gb_engine::GraphTelemetry::from_counters(
            self.m.graph_stats().map(|s| s.counters()),
            "the runtime keeps no graph cache at this boot",
        )
    }

    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        if !self.dead() && self.m.has_dflash() {
            return self.propose_dflash(reqs);
        }
        self.propose_mtp(reqs)
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
