//! The engine's MiniCPM-V-4.7 backend (text only). The model owns all device state; this layer chooses the prompt-wide arithmetic,
//! slices a prefill on an absolute grid, isolates a bad request from the others of its step, and translates errors.
//!
//! What is wired and what is not (E3, E5b, E6b): the serial forward, prefill slices and verify windows of up to 16 rows a stream (64 a
//! step), and image and video prompts (E5b: the spans' feature rows are spliced over the pad tokens of each prefill chunk, positions
//! are the canvas of the whole prompt, `splice.rs`). `has_mtp` is false and no native drafter exists (`propose*` keep the trait's
//! `None`: the copy drafter of the engine core is the only speculation until E4). The prefix cache (E6b, `prefix.rs`) is offered
//! when the engine hands the backend its snapshot arena ([`MiniCpmBackend::with_prefix_arena`]): `prefix_store`, `prefix_path`,
//! `prefix_free_snapshots`, `prefix_restore`, `prefix_release` and `prefill_slice_cuts`, with the same slicing routine for cached and
//! uncached prefill, and the guard that a restored slot only continues into a prompt of the arithmetic its snapshot was made under.
//! Image and video prompts are cached too (E5b: the engine's index keys carry each image's content key, the namespace the
//! preprocessing's identity, and a cut is only taken outside every visual group). The teacher-forced prompt readout
//! (`prompt_logprobs`, `Backend::score_rows_supported`) runs the chunks a plain prefill runs and reduces every row on the device
//! in the head's dtype (`gb_cuda::logprob::rows_f16` for the default fp16 head, `gb_cuda::logprob` under `REXL3_MINICPM_LOGITS=bf16`)
//! over the real vocabulary; last-row scoring (`/v1/decisions`) is not served.
//!
//! **Failure isolation.** A step is validated per request on the host before anything is launched: a slot that does not exist, rows
//! past the context, an id outside the vocabulary, a slot named twice, a window wider than 64 rows or a pool without a page for it. A
//! request that fails is dropped from the batch and answered with NaN rows (the engine fails that sequence alone through its
//! sampler); the others run as if it had never been asked, which is bit-for-bit what they would have got alone (the forward is row
//! invariant), and no backend error is recorded, because a recorded error fails every sequence the call served. An error of the
//! launch itself (a device error) is not one request's: it is recorded and every row of the call is NaN.

use super::model::{MiniCpmModel, WINDOW_ROWS};
use super::prefix::{self, SliceRequest, SliceResult, SnapshotArena};
use super::spec::{SpecAsk, SpecProposal};
use super::splice::Geometry;
use super::vision::MiniCpmFeatures;
use crate::error::ModelError;
use crate::forward::{Candidates, PrefillPath, SpliceOp};
use crate::rows::RowBatch;
use crate::serve::feature_ref;
use gb_engine::prefix::PrefixHandle;
use gb_engine::score::RowRecords;
use gb_engine::{Backend, BackendError, CutStep, ImageSpan, PrefillStep, Proposal, ProposeRequest, RowOutput, RowRequest};
use std::collections::{BTreeMap, BTreeSet};

/// One run of a chunk's rows that take feature rows instead of token embeddings: rows `src_row..src_row + n` of `features` (the span's
/// encoder output, whatever type the runtime's encoder made) replace chunk rows `dst_row..dst_row + n`.
pub struct ChunkSplice<'a> {
    pub features: &'a (dyn std::any::Any + Send + Sync),
    pub dst_row: usize,
    pub src_row: usize,
    pub n: usize,
}

/// What the backend needs of a model, so that its host scheduling contract (slicing, path choice, isolation, error latching) can be
/// run against a fake without a GPU or a pack.
pub trait MiniCpmRuntime {
    /// What the window graph cache has done (`Backend::graph_counters`); a runtime without one reports zeros.
    fn graph_counters(&self) -> gb_engine::GraphCounters {
        gb_engine::GraphCounters::default()
    }
    fn vocab_size(&self) -> usize;
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError>;
    fn end_slot(&mut self, slot: usize);
    /// Whether `n` rows of `slot` from position `first` can run (the slot exists, the context and the pool have room); takes the pages.
    fn reserve(&mut self, slot: usize, first: usize, n: usize) -> Result<(), ModelError>;
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError>;
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError>;
    /// Row `row` of the last window's logits, widened to f32 over the vocabulary (`Backend::full_row`); a runtime without the
    /// buffer refuses by name.
    fn window_row(&mut self, _row: usize) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::NotBuilt("this MiniCPM-V-4.7 runtime keeps no logits rows".into()))
    }
    /// The host rows the runtime keeps for slots whose request reads full rows (`None`: it keeps none).
    fn host_rows(&self) -> Option<&crate::full_row::HostRows> {
        None
    }
    fn host_rows_mut(&mut self) -> Option<&mut crate::full_row::HostRows> {
        None
    }
    fn commit(&mut self, slot: usize, keep: usize);
    fn flush(&mut self) -> Result<(), ModelError>;
    fn quiesce(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    /// Whether a DSpark draft is attached (E4b): without one `propose_batch_scored` answers `None` for every stream, as in E3.
    fn has_draft(&self) -> bool {
        false
    }
    /// The attached draft's identity (the prefix cache's namespace and a snapshot's draft context are keyed by it); `None` without one.
    fn draft_identity(&self) -> Option<String> {
        None
    }
    /// The KV pool's physical state for a pool-page prefix cache (`--prefix-cache pool`, `Backend::prefix_pool_room`); `None` for a model
    /// whose pages are not a shared pool (and for every region cache).
    fn kv_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        None
    }
    /// Drafts for the streams of a round (E4b); `None` for a stream that cannot draft now. Only a fatal error is an `Err`.
    fn propose_round(&mut self, asks: &[SpecAsk<'_>]) -> Result<Vec<Option<SpecProposal>>, ModelError> {
        Ok(vec![None; asks.len()])
    }
    /// [`MiniCpmRuntime::prefill_chunk`] with feature rows spliced over the embedded chunk (E5b); `b.rope3` may carry the chunk's
    /// explicit triples. The default refuses a splice by naming the tower.
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        splice: &[ChunkSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        if !splice.is_empty() || b.rope3.is_some() {
            return Err(ModelError::NotBuilt("this MiniCPM-V-4.7 runtime has no vision_minicpmv splice".into()));
        }
        self.prefill_chunk(b, path, want)
    }
    /// The rope offset of every later text token of `slot` (`rope position - cache index`, all three streams).
    fn set_rope_delta(&mut self, _slot: usize, delta: i32) -> Result<(), ModelError> {
        if delta == 0 {
            Ok(())
        } else {
            Err(ModelError::NotBuilt("this MiniCPM-V-4.7 runtime has no rope delta".into()))
        }
    }
    /// The most rows one prefill chunk may take.
    fn prefill_rows(&self) -> usize {
        usize::MAX
    }
    /// Whether prefill chunks run the grouped prefill MoE (the default arm) or E3's CoopMK: the cache's path ids and namespace carry it.
    fn prefill_moe_grouped(&self) -> bool {
        true
    }
    /// One prefill slice that also snapshots at `req.cuts` (`prefix::slice_with_cuts`); the host tests' fake answers it.
    fn cached_slice(&mut self, _arena: &mut SnapshotArena, _req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Start `slot` over from a snapshot (`prefix::restore`); on error the slot is ended.
    fn restore_snapshot(
        &mut self,
        _arena: &SnapshotArena,
        _slot: usize,
        _handle: &PrefixHandle,
        _len: usize,
    ) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Give back a snapshot slot and its page references (`prefix::release`), exactly once per handle.
    fn release_snapshot(&mut self, _arena: &mut SnapshotArena, _handle: PrefixHandle) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Snapshot `slot`'s state after `len` prefill rows (`prefix::capture`): what a multimodal slice does at a cut, where the chunk is
    /// not the text routine's. `Ok(None)`: no snapshot slot was free.
    fn capture_snapshot(
        &mut self,
        _arena: &mut SnapshotArena,
        _slot: usize,
        _len: usize,
    ) -> Result<Option<gb_engine::prefix::Captured>, ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Whether this runtime reads out the log-probability records of a prefill chunk ([`MiniCpmRuntime::chunk_row_records`]),
    /// which the `prompt_logprobs` readout needs. The model does; a runtime that does not say so has the readout refused by name.
    fn row_records_supported(&self) -> bool {
        false
    }
    /// [`MiniCpmModel::chunk_row_records`]: the records of the rows of the prefill chunk that just ran.
    fn chunk_row_records(&mut self, _chosen: &[i32], _out: &mut RowRecords) -> Result<(), ModelError> {
        Err(ModelError::Request("this MiniCPM-V-4.7 runtime does not read out prompt log-probabilities".into()))
    }
    /// The full-vocabulary logits of the last row of the prefill chunk that just ran, as f32.
    fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Request("this MiniCPM-V-4.7 runtime does not read out prompt log-probabilities".into()))
    }
}

impl MiniCpmRuntime for MiniCpmModel {
    fn graph_counters(&self) -> gb_engine::GraphCounters {
        MiniCpmModel::graph_counters(self)
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }
    fn kv_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        Some(crate::kvtables::pool_room_of(&self.kv_tab, crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS))
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.begin_slot(slot)
    }
    fn end_slot(&mut self, slot: usize) {
        self.end_slot(slot)
    }
    fn reserve(&mut self, slot: usize, first: usize, n: usize) -> Result<(), ModelError> {
        self.reserve(slot, first, n)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk(b, path, want)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.window_candidates(b, count)
    }
    fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        MiniCpmModel::window_row(self, row)
    }
    fn host_rows(&self) -> Option<&crate::full_row::HostRows> {
        Some(&self.prompt_rows)
    }
    fn host_rows_mut(&mut self) -> Option<&mut crate::full_row::HostRows> {
        Some(&mut self.prompt_rows)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.commit(slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        self.flush()
    }
    fn quiesce(&mut self) -> Result<(), ModelError> {
        self.stream.sync()?;
        Ok(())
    }
    fn has_draft(&self) -> bool {
        self.has_draft()
    }
    fn draft_identity(&self) -> Option<String> {
        MiniCpmModel::draft_identity(self).map(String::from)
    }
    fn propose_round(&mut self, asks: &[SpecAsk<'_>]) -> Result<Vec<Option<SpecProposal>>, ModelError> {
        self.propose_round(asks)
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        splice: &[ChunkSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        let mut ops = Vec::with_capacity(splice.len());
        for s in splice {
            let f = feature_ref::<MiniCpmFeatures>(s.features)
                .ok_or_else(|| ModelError::Request("an image span's features are not MiniCPM-V-4.7 projector rows".into()))?;
            ops.push(SpliceOp { feats: &f.buf, dst_row: s.dst_row, src_row: s.src_row, n: s.n });
        }
        self.prefill_chunk_spliced(b, path, want, &ops)
    }
    fn set_rope_delta(&mut self, slot: usize, delta: i32) -> Result<(), ModelError> {
        MiniCpmModel::set_rope_delta(self, slot, delta)
    }
    fn prefill_rows(&self) -> usize {
        self.opts.prefill_rows
    }
    fn prefill_moe_grouped(&self) -> bool {
        self.prefill_moe_grouped()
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
    fn capture_snapshot(
        &mut self,
        arena: &mut SnapshotArena,
        slot: usize,
        len: usize,
    ) -> Result<Option<gb_engine::prefix::Captured>, ModelError> {
        prefix::capture(self, arena, slot, len)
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
}

/// A slot that was restored from a snapshot and has not yet continued: the cut and the arithmetic path its snapshot was made under.
#[derive(Clone, Copy, Debug)]
struct Restored {
    len: usize,
    path: u32,
}

/// The prefix cache of a backend: the snapshot arena, the pack's fingerprint (the namespace of the engine's keys) and the slots a
/// restore left waiting for their suffix.
struct PrefixState {
    arena: SnapshotArena,
    fingerprint: String,
    restored: BTreeMap<usize, Restored>,
    /// The identity of the image and video preprocessing in the namespace (E5b; `prefix::NO_IMAGES` for a text-only engine).
    images: String,
}

pub struct MiniCpmBackend<M: MiniCpmRuntime = MiniCpmModel> {
    pub m: M,
    /// Rows of a prefill chunk (the model's `prefill_rows` or less).
    pub chunk: usize,
    /// The engine's row limit for a prefill slice while a deadline is near (`Backend::set_prefill_row_limit`): the slices go on the
    /// absolute grid of `min(chunk, limit)` rows, which the forward's row invariance makes the same bits (`effective_chunk`).
    deadline_rows: Option<usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    prefix: Option<PrefixState>,
    /// `--prefix-cache pool` (`with_pool_prefix_arena`): the entries keep the KV pool's idle pages, and the arena holds none of its own.
    pool: bool,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`): the records of the rows scored so far.
    records: BTreeMap<usize, RowRecords>,
    /// The slot and logits rows of each request in the last `step`, by request (`None`: the request was dropped before the window);
    /// recorded only while some slot is watched (`Backend::watch_full_rows`).
    last_rows: Vec<Option<(usize, Vec<usize>)>>,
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

/// A resumed slice ends at the next absolute chunk boundary, not `done + chunk`.
fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

impl MiniCpmBackend<MiniCpmModel> {
    pub fn new(m: MiniCpmModel, chunk: usize) -> Self {
        Self::with_runtime(m, chunk)
    }
}

impl MiniCpmBackend<MiniCpmModel> {
    /// Oracle seam (E5b, Leg C): prefill `prompt` with its spans exactly as `prefill_slice` does, chunk by chunk, and hand the raw head
    /// logits of rows `[from, to)` to `sink(first_row, rows, logits)` as their chunk completes (`logits` is `rows x vocab` of the
    /// head's dtype: fp16 bits unless `REXL3_MINICPM_LOGITS=bf16`). The slot is begun and ended here.
    pub fn prefill_logits(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        from: usize,
        to: usize,
        mut sink: impl FnMut(usize, usize, &[u16]),
    ) -> Result<(), ModelError> {
        let geo = Geometry::new(prompt, images)?;
        let total = prompt.len();
        if from >= to || to > total {
            return Err(ModelError::Request(format!("logit rows {from}..{to} of a prompt of {total}")));
        }
        self.m.begin_slot(slot)?;
        let max_rows = self.m.prefill_rows().max(self.chunk);
        let vocab = self.m.vocab_size();
        let mut buf = vec![0u16; WINDOW_ROWS * vocab];
        let mut done = 0;
        let run = (|| -> Result<(), ModelError> {
            while done < total {
                let end = geo.chunk_end(done, total, self.chunk, max_rows);
                self.m.flush()?;
                self.mm_chunk(slot, prompt, images, &geo, done, end, None)?;
                // the rows of this chunk that were asked for, in slices of a window
                let (lo, hi) = (from.max(done), to.min(end));
                let mut at = lo;
                while at < hi {
                    let k = WINDOW_ROWS.min(hi - at);
                    self.m.last_rows_logits(at - done, k, &mut buf)?;
                    sink(at, k, &buf[..k * vocab]);
                    at += k;
                }
                done = end;
            }
            Ok(())
        })();
        self.m.end_slot(slot);
        run
    }
}

impl<M: MiniCpmRuntime> MiniCpmBackend<M> {
    pub fn with_runtime(m: M, chunk: usize) -> Self {
        assert!(chunk > 0, "prefill chunk is nonzero");
        Self {
            m,
            chunk,
            deadline_rows: None,
            error: None,
            fatal: None,
            prefix: None,
            pool: false,
            records: BTreeMap::new(),
            last_rows: Vec::new(),
        }
    }

    /// The rows of the grid the engine-driven slices are cut on: the chunk, or the engine's row limit when it is smaller. Only the
    /// slices of `prefill_slice` / `prefill_slice_cuts` take it (the whole-prompt `prefill_piece` and the oracle seam keep the chunk).
    fn effective_chunk(&self) -> usize {
        self.chunk.min(self.deadline_rows.unwrap_or(usize::MAX)).max(1)
    }

    /// Serve with a prefix cache: `arena` is the snapshot arena the boot allocated for the plan's budget (its KV pages are the
    /// pool's `cache.page_blocks` above the admitted share) and `fingerprint` the pack's (`sha256:` and 64 hex digits), which every
    /// key of the engine's index is bound to.
    pub fn with_prefix_arena(mut self, arena: SnapshotArena, fingerprint: String) -> Result<Self, ModelError> {
        prefix::check_fingerprint(&fingerprint)?;
        self.prefix = Some(PrefixState { arena, fingerprint, restored: BTreeMap::new(), images: prefix::NO_IMAGES.to_string() });
        Ok(self)
    }

    /// [`MiniCpmBackend::with_prefix_arena`] for a pool-page cache (`--prefix-cache pool`): the arena holds no pages of its own
    /// (`budget.page_blocks == 0`, `plan::plan_memory_pool_cached`), its entries keep idle pages of the KV pool, and the engine's room step
    /// evicts them for a live sequence (`Backend::prefix_pool_room`). Refused before the arena is adopted.
    pub fn with_pool_prefix_arena(self, arena: SnapshotArena, fingerprint: String) -> Result<Self, ModelError> {
        crate::kvtables::refuse_own_pages(&arena.budget())?;
        let mut this = self.with_prefix_arena(arena, fingerprint)?;
        this.pool = true;
        Ok(this)
    }

    /// Serve images with this preprocessing identity (E5b: `MiniCpmPreprocessing::id()` of the images and of the video frames): it
    /// joins the cache's namespace, so that a snapshot made under one preprocessing is never found under another, and an engine
    /// that has images never shares an entry with one that has none. A no-op without a cache arena.
    pub fn with_image_preprocessing(mut self, id: String) -> Self {
        if let Some(p) = self.prefix.as_mut() {
            p.images = id;
        }
        self
    }

    /// The snapshot arena's bookkeeping (tests and the engine's boot report).
    pub fn prefix_arena(&self) -> Option<&SnapshotArena> {
        self.prefix.as_ref().map(|p| &p.arena)
    }

    /// The model and the snapshot arena together, for the primitives of `prefix` that take both (tests of capture and restore on a
    /// state the slicing routine does not produce). `None` without a cache.
    pub fn with_model_and_arena<R>(&mut self, f: impl FnOnce(&mut M, &mut SnapshotArena) -> R) -> Option<R> {
        let p = self.prefix.as_mut()?;
        Some(f(&mut self.m, &mut p.arena))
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
        total: usize,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        self.m.prefill_chunk(&b, PrefillPath::for_prompt(total), want)
    }

    /// The arithmetic guard of a restored slot: its first slice after the restore must be at the cut and in a prompt that takes the
    /// arithmetic path the snapshot was made under (the restore hook has no prompt, so this is where the prompt's total is known).
    /// A prompt that starts over (`done == 0`) forgets the restore.
    fn check_restored(&mut self, slot: usize, total: usize, done: usize) -> Result<(), ModelError> {
        let Some(p) = self.prefix.as_mut() else { return Ok(()) };
        let Some(r) = p.restored.get(&slot).copied() else { return Ok(()) };
        p.restored.remove(&slot);
        if done == 0 {
            return Ok(());
        }
        if done != r.len {
            return Err(ModelError::Request(format!(
                "slot {slot} was restored from a snapshot of {} tokens and a slice resumes it at {done}",
                r.len
            )));
        }
        if prefix::path(total, self.m.prefill_moe_grouped()) != Some(r.path) {
            return Err(ModelError::Request(format!(
                "slot {slot}: a snapshot of {} tokens was made on prefill path {} (the pinned GEMM, the {} prefill MoE) and cannot \
                 continue a prompt of {total} tokens, which takes the other arithmetic",
                r.len,
                r.path,
                prefix::arm_name(r.path)
            )));
        }
        Ok(())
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
        self.check_restored(slot, prompt.len(), done)?;
        if !images.is_empty() {
            return self.cached_slice_mm(slot, prompt, images, done, candidates, cuts);
        }
        let chunk = self.effective_chunk();
        let p = self.prefix.as_mut().ok_or_else(|| ModelError::Config("prefix arena unavailable".into()))?;
        let result = self.m.cached_slice(&mut p.arena, SliceRequest { slot, prompt, done, candidates, cuts, chunk })?;
        Ok(CutStep {
            step: PrefillStep { done: result.end, row: result.row.map(|c| row_of(&c, 0, candidates)) },
            captured: result.captured,
        })
    }

    /// One slice of a prompt with spans under the prefix cache (E5b): [`MiniCpmBackend::prefill_slice_mm`] with the planned cuts. The
    /// chunk ends at the first cut inside it, the state is captured there, and a cut is only taken OUTSIDE every visual group (the
    /// canvas rule: a prefix that ends inside a group would hold positions computed for a truncated canvas), whatever the engine
    /// planned: a prompt whose cuts are all inside frames is prefilled with none, never wrongly cached.
    fn cached_slice_mm(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ModelError> {
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        let geo = Geometry::new(prompt, images)?;
        let total = prompt.len();
        let grouped = self.m.prefill_moe_grouped();
        let cuts: Vec<usize> = if prefix::path(total, grouped).is_some() {
            cuts.iter().copied().filter(|&c| c > 0 && c < total && geo.canvas.is_cut_outside_frames(c)).collect()
        } else {
            Vec::new()
        };
        if cuts.windows(2).any(|w| w[0] >= w[1]) {
            return Err(ModelError::Request("invalid MiniCPM-V-4.7 prefill slice or unordered cuts".into()));
        }
        let max_rows = self.m.prefill_rows().max(self.chunk);
        let mut end = geo.chunk_end(done, total, self.effective_chunk(), max_rows);
        if let Some(&c) = cuts.iter().find(|&&c| c > done && c < end) {
            end = c;
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
        }
        self.m.flush()?;
        let row = self.mm_chunk(slot, prompt, images, &geo, done, end, (end == total).then_some(candidates))?;
        let mut captured = Vec::new();
        if end < total && cuts.contains(&end) {
            // the snapshot's host record names the offset the text after the cut will have (the next slice sets its own)
            self.m.set_rope_delta(slot, geo.text_offset(end))?;
            let p = self.prefix.as_mut().ok_or_else(|| ModelError::Config("prefix arena unavailable".into()))?;
            captured.extend(self.m.capture_snapshot(&mut p.arena, slot, end)?);
        }
        Ok(CutStep { step: PrefillStep { done: end, row: row.map(|c| row_of(&c, 0, candidates)) }, captured })
    }

    fn prefill_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        if !images.is_empty() {
            return self.prefill_slice_mm(slot, prompt, images, done, candidates);
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
        }
        self.m.flush()?;
        let end = next_chunk_end(done, prompt.len(), self.effective_chunk());
        let c = self.run_chunk(slot, done, &prompt[done..end], prompt.len(), (end == prompt.len()).then_some(candidates))?;
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }

    /// One slice of a `prompt_logprobs` readout (text only: a score request has no images): the chunk a plain prefill of the
    /// prompt would run next (the same absolute grid, prefill path and forward as `prefill_slice` and the cache's slicing routine
    /// with no cuts), then the records of its rows, read while its normed trunk rows are still on the device. No snapshot is
    /// taken or restored (the readout is submitted without the prefix cache); the last slice also returns the last row's logits.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<gb_engine::score::ScoreStep, ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(ModelError::Request("empty or completed score slice".into()));
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
            if let Some(p) = self.prefix.as_mut() {
                p.restored.remove(&slot);
            }
        }
        self.m.flush()?;
        let end = next_chunk_end(done, n, self.effective_chunk().min(self.m.prefill_rows()));
        self.run_chunk(slot, done, &prompt[done..end], n, None)?;
        // row `i` predicts token `i + 1`; the prompt's last row has none
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or_else(|| ModelError::Request("no readout was begun in this slot".into()))?;
        self.m.chunk_row_records(&chosen, rec)?;
        let row = if end == n { Some(self.m.chunk_last_row_logits()?) } else { None };
        Ok(gb_engine::score::ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// One slice of a prompt with image or video spans (E5b): the chunk ends where [`Geometry::chunk_end`] says, its rows carry the
    /// canvas triples of the whole prompt (explicit when it touches a frame, a plain offset otherwise), the spans' feature rows are
    /// spliced over the pad tokens, and the slot's rope delta is set when the prompt completes. Everything that can be refused is
    /// refused before the first launch of the slice.
    fn prefill_slice_mm(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        let geo = Geometry::new(prompt, images)?;
        let total = prompt.len();
        let max_rows = self.m.prefill_rows().max(self.chunk);
        let end = geo.chunk_end(done, total, self.effective_chunk(), max_rows);
        if done == 0 {
            self.m.begin_slot(slot)?;
        }
        self.m.flush()?;
        let c = self.mm_chunk(slot, prompt, images, &geo, done, end, (end == total).then_some(candidates))?;
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }

    /// Rows `[done, end)` of a prompt with spans as one prefill chunk: positions, splice, and the slot's delta once the prompt is in.
    #[allow(clippy::too_many_arguments)]
    fn mm_chunk(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        geo: &Geometry,
        done: usize,
        end: usize,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let total = prompt.len();
        if end <= done || end > total || end - done > self.m.prefill_rows() {
            return Err(ModelError::Request(format!(
                "a prefill chunk of rows {done}..{end} of {total} (the runtime takes {} a chunk)",
                self.m.prefill_rows()
            )));
        }
        let mut b =
            RowBatch::from_requests(&[RowRequest { slot, first_position: done as u64, tokens: prompt[done..end].to_vec() }]);
        if geo.is_explicit(done, end) {
            b.rope3 = Some(geo.rope3(done, end));
        } else {
            self.m.set_rope_delta(slot, geo.text_offset(done))?;
        }
        let ops = geo.splice(prompt, done, end);
        let splice: Vec<ChunkSplice<'_>> = ops
            .iter()
            .map(|o| ChunkSplice { features: &*images[o.span].features, dst_row: o.dst_row, src_row: o.src_row, n: o.n })
            .collect();
        let c = self.m.prefill_chunk_mm(&b, PrefillPath::for_prompt(total), want, &splice)?;
        if end == total {
            self.m.set_rope_delta(slot, geo.rope_delta())?;
        }
        Ok(c)
    }

    /// The host-side check of one request of a step, before anything is launched: `rows_so_far` is what the earlier accepted requests
    /// of the step already take of the window, `slots` the slots they use.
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
        let vocab = self.m.vocab_size();
        if let Some(&t) = r.tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(ModelError::Request(format!("slot {}: token id {t} is outside the vocabulary of {vocab}", r.slot)));
        }
        let first = usize::try_from(r.first_position)
            .map_err(|_| ModelError::Request(format!("slot {}: position {} overflows", r.slot, r.first_position)))?;
        self.m.reserve(r.slot, first, r.tokens.len())
    }
}

impl<M: MiniCpmRuntime> MiniCpmBackend<M> {
    /// Host copies of prompt rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.m.host_rows().map_or(0, |h| h.copies())
    }
}

impl<M: MiniCpmRuntime> Backend for MiniCpmBackend<M> {
    fn full_rows(&self) -> gb_engine::FullRows {
        if self.m.host_rows().is_some() {
            gb_engine::FullRows::Readable
        } else {
            gb_engine::FullRows::Unsupported("minicpmv4_7: this runtime keeps no logits rows")
        }
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, on);
        }
    }
    fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
        let watched = |m: &M, slot: usize| m.host_rows().is_some_and(|h| h.watched(slot));
        let got = match at {
            gb_engine::RowAt::Step { req, row } => match self.last_rows.get(req).and_then(|r| r.as_ref()) {
                Some((slot, _)) if !watched(&self.m, *slot) => {
                    Err(format!("slot {slot}'s request did not ask for full rows (Backend::watch_full_rows)"))
                }
                Some((_, rows)) => match rows.get(row) {
                    Some(&r) => self.m.window_row(r).map_err(|e| e.to_string()),
                    None => Err(format!("no row {row} of request {req} in the last step")),
                },
                None => Err(format!("no request {req} in the last step")),
            },
            gb_engine::RowAt::Prefill { slot } => match self.m.host_rows() {
                Some(h) => h.get(slot, 0),
                None => Err("this runtime keeps no logits rows".into()),
            },
        };
        crate::full_row::answer("minicpmv4_7", "minicpmv4_7: this row is not held", at, got)
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        gb_engine::GraphTelemetry::Counted(self.m.graph_counters())
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        gb_engine::FreePages::NotReported("no page count yet; PR-B1a turns it on")
    }
    /// Row-invariant slicing (the forward's bits do not depend on the chunk grid, `a_tiled_prefill_leaves_the_same_bits_in_any_chunk_grid`):
    /// the engine's slices go on the absolute grid of the limit. A visual group that fits the model's chunk is still carried whole, so
    /// a slice over an image can be longer than the limit (the geometry rule; the bits do not depend on it either way).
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
            self.prefix.as_ref().map(|p| {
                // the draft's identity is part of the namespace: a snapshot made with one draft is invisible to an engine with another
                let draft = self.m.draft_identity();
                prefix::caps_with_draft(
                    &p.arena,
                    &p.fingerprint,
                    &gb_cuda::exl3_linear::prefill_pin_name(),
                    self.m.prefill_moe_grouped(),
                    &p.images,
                    draft.as_deref().unwrap_or(prefix::NO_DRAFT),
                )
            }),
            "no prefix cache at this boot",
        )
    }

    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.prefix.as_ref().and_then(|_| prefix::path(total, self.m.prefill_moe_grouped()))
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.arena.free_count())
    }
    /// The room a pool-page cache needs from the KV pool (`Backend::prefix_pool_room`). No `prefix_free_pages` override: a capture shares
    /// its slot's pages and a pool-page cache holds none of its own, so the page-aware eviction stays off (as for GLM and Flash-Next).
    fn prefix_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        (self.pool && self.prefix.is_some()).then(|| self.m.kv_pool_room()).flatten()
    }

    /// Restore `slot` from `handle`. Only that slot is touched: on an error it is ended (`restore` has begun it already, and the
    /// recurrent state of every other slot is never written), and the engine drops the entry and prefills cold.
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.dead() {
            return Err("the backend has failed".into());
        }
        let result = match self.prefix.as_mut() {
            Some(p) => {
                p.restored.remove(&slot);
                let r = self.m.restore_snapshot(&p.arena, slot, handle, len);
                if r.is_ok() {
                    let path = p.arena.meta(handle.snap).map_or(prefix::PATH_ID, |m| m.path);
                    p.restored.insert(slot, Restored { len, path });
                }
                r
            }
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if let Err(e) = &result {
            if e.is_fatal() {
                self.record("prefix restore", e);
            }
            if !self.dead() {
                self.m.end_slot(slot);
            }
        }
        result.map_err(|e| e.to_string())
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        let result = match self.prefix.as_mut() {
            Some(p) => self.m.release_snapshot(&mut p.arena, handle),
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if let Err(e) = result {
            self.record("prefix release", &e);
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
        match self.cached_slice_inner(slot, prompt, images, done, candidates, cuts) {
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

    fn quiesce(&mut self) -> Result<(), String> {
        self.m.quiesce().map_err(|e| e.to_string())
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
                if let Some(p) = self.prefix.as_mut() {
                    p.restored.remove(&slot);
                }
            }
            self.m.flush()?;
            let mut at = first;
            let mut last = None;
            while at < first + tokens.len() {
                let end = next_chunk_end(at, first + tokens.len(), self.chunk);
                let c = self.run_chunk(
                    slot,
                    at,
                    &tokens[at - first..end - first],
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
        // with a prefix cache every slice goes through the one routine (with no cuts it is the uncached path)
        let result = if self.prefix.is_some() {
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

    /// A whole multimodal prompt in one call (the engine itself drives `prefill_slice`): slices until the prompt is in.
    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if start != 0 {
            self.record(
                "multimodal prefill",
                &ModelError::Request("a multimodal prefill starts at the beginning of the prompt".into()),
            );
            if !self.dead() {
                self.m.end_slot(slot);
            }
            return nan_row(candidates);
        }
        let mut done = 0;
        loop {
            let step = self.prefill_slice(slot, tokens, images, done, candidates);
            done = step.done;
            if let Some(row) = step.row {
                return row;
            }
            if done >= tokens.len() {
                return nan_row(candidates);
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = |reqs: &[RowRequest]| -> Vec<Vec<RowOutput>> {
            reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect()
        };
        self.last_rows.clear();
        if self.dead() {
            return nans(reqs);
        }
        if let Err(e) = self.m.flush() {
            self.record("window step", &e);
            return nans(reqs);
        }
        // per-request validation: the requests that fail are dropped from the batch and answered with NaN rows alone
        let (mut run, mut rows, mut slots) = (Vec::with_capacity(reqs.len()), 0usize, BTreeSet::new());
        for (i, r) in reqs.iter().enumerate() {
            match self.check_request(r, rows, &slots) {
                Ok(()) => {
                    rows += r.tokens.len();
                    slots.insert(r.slot);
                    run.push(i);
                }
                Err(e) => eprintln!("rexl3 level=warn event=minicpm_request_rejected slot={} reason=\"{e}\"", r.slot),
            }
        }
        let mut out = nans(reqs);
        if run.is_empty() {
            return out;
        }
        let batch = RowBatch::from_requests(&run.iter().map(|&i| reqs[i].clone()).collect::<Vec<_>>());
        if self.m.host_rows().is_some_and(|h| h.any()) {
            self.last_rows = vec![None; reqs.len()];
            for (k, &i) in run.iter().enumerate() {
                self.last_rows[i] = Some((reqs[i].slot, batch.seq_rows(k).collect()));
            }
        }
        match self.m.window_candidates(&batch, candidates) {
            Ok(c) => {
                for (k, &i) in run.iter().enumerate() {
                    out[i] = batch.seq_rows(k).map(|r| row_of(&c, r, candidates)).collect();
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
        self.m.commit(slot, keep);
    }

    /// The DSpark draft's proposals with its calibrated confidences (`Proposal::accept`). A stream the draft cannot serve now (its
    /// context is not the target's, a failure of its own) gets `None` and the engine leaves it at plain decoding; a failure of the
    /// draft is never recorded as a backend error (a recorded error fails every sequence of the call it surfaces in), only a fatal
    /// device error is.
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        if self.dead() || !self.m.has_draft() || reqs.is_empty() {
            return vec![None; reqs.len()];
        }
        let asks: Vec<SpecAsk<'_>> =
            reqs.iter().map(|r| SpecAsk { slot: r.slot, tokens: r.tokens, sampling: r.sampling, max: r.max }).collect();
        match self.m.propose_round(&asks) {
            Ok(v) => {
                v.into_iter().map(|o| o.map(|p| Proposal { tokens: p.tokens, accept: p.accept, ..Default::default() })).collect()
            }
            Err(e) => {
                self.record(&format!("drafting for {} sequences", reqs.len()), &e);
                vec![None; reqs.len()]
            }
        }
    }

    fn release(&mut self, slot: usize) {
        self.records.remove(&slot); // a readout that was cancelled or failed leaves its records behind
                                    // the slot's next request says for itself whether it reads full rows
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, false);
        }
        if let Some(p) = self.prefix.as_mut() {
            p.restored.remove(&slot);
        }
        if !self.dead() {
            self.m.end_slot(slot);
        }
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
