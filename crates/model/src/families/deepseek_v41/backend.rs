//! `gb_engine::Backend` over DeepSeek-V4.1-Flash.
//!
//! The trait's methods cannot fail, so a GPU or request error is logged, answered with NaN candidate rows (the engine's sampler refuses NaN)
//! and recorded for `Backend::take_error`, which the engine reads after every call: a recoverable error fails the sequences the call served,
//! a fatal one (a sticky CUDA error, lost state) stops the engine and the process. Once a fatal error has been seen it is latched and no
//! further call touches the device.
//!
//! A prompt is fed in chunks of [`Dsv41Backend::chunk`] rows (up to the model's chunk capacity), one chunk per `prefill_slice` so the engine
//! can run a decode round for the other sequences in between. Every chunk commits as it goes, and the model's arithmetic is row-invariant, so
//! the bits of a prompt row do not depend on how the prompt was cut.
use super::model::{Dsv41Model, Head, DEFAULT_PREFIX_SNAPSHOTS, MAX_DEFAULT_PREFIX_SNAPSHOTS};
use super::tp_runtime::Dsv41Runtime;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::rows::RowBatch;
use gb_engine::{
    Backend, BackendError, CacheBudget, Captured, CutStep, ImageSpan, PrefillStep, PrefixCaps, PrefixHandle, Proposal,
    ProposeRequest, RowOutput, RowRequest, TreeRequest,
};
use gb_spec::SpecMode;
use std::collections::BTreeMap;

/// The prefix cache path id for DeepSeek-V4.1-Flash.
pub const PATH_ID: u32 = 1;

/// The flat per-slot reservation a runtime that cannot price its own cache keeps (`8 MiB`). A DeepSeek-V4.1 runtime prices its
/// snapshots instead ([`super::plan::snapshot_fixed_bytes`], through [`Dsv41Runtime::snapshot_bytes_per_slot`]).
pub const ESTIMATED_SNAPSHOT_BYTES: u64 = 8 << 20;

/// Compute the prefix cache namespace hash for this pack, KV format, and MTP configuration.
pub fn prefix_namespace(target_fingerprint: &str, kv_fmt: &str, mtp: bool) -> u64 {
    let text =
        format!("rexl3-dsv41-prefix-cache-v1|{target_fingerprint}|kv={kv_fmt}|mtp={}", if mtp { "dspark" } else { "none" });
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// `REXL3_DSV41_PREFIX_SNAPSHOTS`: the snapshot slots the operator asked for.
fn asked_snapshot_slots() -> Option<usize> {
    gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_PREFIX_SNAPSHOTS")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
}

/// Slots of the host-RAM snapshot pool before a measurement can add any: `REXL3_DSV41_PREFIX_SNAPSHOTS`, or
/// [`DEFAULT_PREFIX_SNAPSHOTS`]. Every rank of a group reads its own, says it in the Hello (`Dsv41Facts::cache_slots`), and is then
/// sized to rank 0's count.
pub fn prefix_snapshot_slots() -> usize {
    asked_snapshot_slots().unwrap_or(DEFAULT_PREFIX_SNAPSHOTS)
}

/// Host memory a full prefix cache leaves available on a node that measures its own: the default size grows only into what is above it.
pub const PREFIX_CACHE_KEEP_FREE_BYTES: u64 = 2 << 30;

/// The prefix cache's size in bytes, cut into snapshot slots (`fixed_bytes` each) and shared pages (`page_bytes` each).
///
/// By default it holds one full window and an eighth of one a sequence slot (`WindowRule`), so any prompt the server accepts can be kept.
/// `spare` bytes beyond that go half to more slots, up to [`MAX_DEFAULT_PREFIX_SNAPSHOTS`], and the rest to pages. `explicit` bytes
/// are spent as given, at most a quarter on slots. `REXL3_DSV41_PREFIX_SNAPSHOTS` fixes the slots in every case. A slot can use one
/// window of pages at most. A runtime without pages (`page_bytes` 0) is bounded by slots alone.
pub fn prefix_budget(
    explicit: Option<u64>,
    spare: Option<u64>,
    fixed_bytes: u64,
    page_bytes: u64,
    max_context: usize,
    seq_slots: usize,
) -> CacheBudget {
    budget_for(
        asked_snapshot_slots(),
        explicit,
        spare,
        fixed_bytes,
        page_bytes,
        max_context,
        seq_slots,
        MAX_DEFAULT_PREFIX_SNAPSHOTS,
    )
}

/// The disk pool's size, when there is one ([`super::snap_disk::DISK_ENV`]): `bytes` spent as [`prefix_budget`] spends an explicit
/// size, on up to [`super::snap_disk::MAX_DISK_SNAPSHOTS`] slots, a slot's state rounded up to pages as the file keeps it.
fn disk_budget(
    asked: Option<usize>,
    bytes: u64,
    fixed_bytes: u64,
    page_bytes: u64,
    max_context: usize,
    seq_slots: usize,
) -> CacheBudget {
    let fixed = fixed_bytes.next_multiple_of(page_bytes.max(1));
    budget_for(asked, Some(bytes), None, fixed, page_bytes, max_context, seq_slots, super::snap_disk::MAX_DISK_SNAPSHOTS)
}

#[allow(clippy::too_many_arguments)]
fn budget_for(
    asked: Option<usize>,
    explicit: Option<u64>,
    spare: Option<u64>,
    fixed_bytes: u64,
    page_bytes: u64,
    max_context: usize,
    seq_slots: usize,
    most: usize,
) -> CacheBudget {
    let rule = gb_sched::prefix::WindowRule { window_tokens: max_context as u64, live_slots: seq_slots };
    let (fixed, most) = (fixed_bytes.max(1), most as u64);
    let (mut slots, mut pages) = (asked.unwrap_or(DEFAULT_PREFIX_SNAPSHOTS) as u64, rule.target_pages());
    if page_bytes > 0 {
        if let Some(bytes) = explicit {
            slots = asked.map_or((bytes / 4 / fixed).clamp(1, most), |n| n as u64);
            pages = (bytes.saturating_sub(slots * fixed) / page_bytes).max(1);
        } else if let Some(spare) = spare {
            let mut extra = spare.saturating_sub(slots * fixed + pages * page_bytes);
            if asked.is_none() {
                let more = (extra / 2 / fixed).min(most.saturating_sub(slots));
                slots += more;
                extra -= more * fixed;
            }
            pages += extra / page_bytes;
        }
    } else {
        pages = u64::MAX;
    }
    pages = pages.min(slots * (max_context as u64).div_ceil(gb_sched::prefix::BLOCK_TOKENS as u64));
    CacheBudget { snapshot_slots: slots as usize, page_blocks: pages as usize, snapshot_bytes: fixed_bytes, page_bytes }
}

/// The backend over the model surface a single rank or a group leader shares ([`Dsv41Runtime`]): the plain
/// [`Dsv41Model`] on one node, the lockstep leader on rank 0 of a tensor-parallel group (every state-changing call
/// below is forwarded to the followers and applied on both ranks — the backend is the same code either way).
struct ScoreSlot {
    all_rows: bool,
    records: Option<gb_engine::score::RowRecords>,
}

pub struct Dsv41Backend<R: Dsv41Runtime = Dsv41Model> {
    pub m: R,
    /// The first recoverable error since `take_error` last ran.
    error: Option<BackendError>,
    /// The first fatal error: it never clears.
    fatal: Option<BackendError>,
    /// Rows of one prefill slice.
    chunk: usize,
    /// Score requests in flight by slot. Single-node all-rows requests carry compact records; TP keeps full rows below.
    scores: std::collections::BTreeMap<usize, ScoreSlot>,
    /// Original TP full-row readout, retained separately because the trait's legacy getter has no slot argument.
    score_rows: Vec<Vec<f32>>,
    spec: SpecMode,
    drafting: bool,
    /// The tree round `step_tree` planned and verified, until its `commit_path` (or the next round, or the
    /// slot's release) closes it (T2.5a lane 2).
    tree: Option<super::tree::TreeWindows>,
    prefix: Option<PrefixCaps>,
    /// The non-chain trees verified per root-to-leaf path (`verify_degraded`), by slot, until their commit (`commit_path`).
    degraded: BTreeMap<usize, super::tree::TreeWindows>,
    /// The commits of degraded trees, applied by `settle` before the next forward: the slot, the accepted rows' tokens and
    /// the root's position.
    settles: Vec<(usize, Vec<u32>, u64)>,
    /// The slot and rows of each request of the last `step` or `step_tree`, in its order; recorded only while some slot is watched
    /// (`Backend::watch_full_rows`). After a `step`, a request's rows are rows of the head output; after a `step_tree`, row `j` is the
    /// host's entry `1 + j` of the slot ([`Dsv41Backend::step_tree`] ran several windows, each writing the head output again).
    last_rows: crate::full_row::StepRows,
    /// Whether `last_rows` names host entries (a `step_tree`) rather than head rows (a `step`).
    last_rows_kept: bool,
}

/// Keep, for a watched `slot`, the rows of tree `plan` that path `p`'s window just verified (the designated ones,
/// [`super::tree::TreeWindows::designated`]) as the slot's host entries `1 + row`, read from the head output before the next window
/// writes it. Nothing for a slot not watched.
fn keep_path_rows<R: Dsv41Runtime>(m: &mut R, plan: &super::tree::TreeWindows, slot: usize, p: usize) -> Result<(), ModelError> {
    if !m.host_rows().is_some_and(|h| h.watched(slot)) {
        return Ok(());
    }
    for r in 0..plan.tokens.len() {
        let (path, at) = plan.designated(r);
        if path != p {
            continue;
        }
        let v = m.head_row(at)?;
        if let Some(h) = m.host_rows_mut() {
            h.keep_with(slot, 1 + r, || Ok::<_, ModelError>(v))?;
        }
    }
    Ok(())
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> RowOutput {
    let ids = c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect();
    let values = c.vals[r * c.count..r * c.count + n].to_vec();
    RowOutput { ids, values }
}

/// Why a DeepSeek-V4.1 build refuses the `prompt_logprobs` readout by name: its prefill chunk (`model_chunk_rows`, the model's scratch
/// rows: `--prefill-chunk` at least 32) is below one head tile. The readout is computed in whole [`HEAD_ROWS`]-row tiles that do not
/// depend on the chunk, so the tile is never capped to the chunk (that would change the readout's bits); a build too small to hold one
/// is refused by name instead. The two-node group is refused too: its full-row readout cuts its tiles to the chunk, so below one tile it
/// would not sit on the 64-row grid the contract describes. Generation is unaffected. `None` at [`HEAD_ROWS`] and above.
pub fn readout_refusal(model_chunk_rows: usize) -> Option<String> {
    (model_chunk_rows < super::model::HEAD_ROWS).then(|| {
        format!(
            "--prefill-chunk is below {h}: the DeepSeek-V4.1 readout runs whole {h}-row tiles, and this build's prefill chunk cannot hold one; restart with --prefill-chunk {h} or more (generation is unaffected)",
            h = super::model::HEAD_ROWS
        )
    })
}

/// The whole splice of every image in `images` (in prompt order), checked against the prompt they sit in. Each span must be the family's
/// span for its grid (`num_image_tokens`: IMAGE_START, each aligner row and a row separator after it, IMAGE_END), its features must be this
/// family's encoder output with one row per cell of the grid, every position of the span must carry the image placeholder, and the spans
/// must come in order without overlapping. The splice writes every position of its span, so a span that is shorter than the family's
/// count, or the aligner's row count alone, is refused here instead of being written over the tokens that follow it.
pub fn whole_image_splices(
    prompt: &[u32],
    images: &[ImageSpan],
    placeholder: u32,
) -> Result<Vec<super::vision_serve::Dsv41Splice>, ModelError> {
    let mut whole = Vec::with_capacity(images.len());
    let mut reached = 0usize;
    for im in images {
        let f = std::sync::Arc::clone(&im.features)
            .downcast::<super::vision_serve::Dsv41ImageFeatures>()
            .map_err(|_| ModelError::Request("image features were not produced by this backend's encoder".into()))?;
        let (h, w) = im.merged;
        let span = super::vision::num_image_tokens(h, w);
        if im.tokens != span {
            return Err(ModelError::Request(format!(
                "image span at {} is {} tokens for a {h}x{w} grid; this family's span for that grid is {span} (the aligner rows, a row separator after each row, IMAGE_START and IMAGE_END)",
                im.start, im.tokens
            )));
        }
        if f.merged != (h, w) || f.tokens != h * w {
            return Err(ModelError::Request(format!(
                "image has {} encoder rows ({}x{}) for a {h}x{w} span",
                f.tokens, f.merged.0, f.merged.1
            )));
        }
        if im.start < reached || im.start + im.tokens > prompt.len() {
            return Err(ModelError::Request(format!(
                "image span at {} of {} tokens does not fit the prompt of {} tokens",
                im.start,
                im.tokens,
                prompt.len()
            )));
        }
        if prompt[im.start..im.start + im.tokens].iter().any(|&x| x != placeholder) {
            return Err(ModelError::Request(format!(
                "the {} tokens at {} are not all the image placeholder {placeholder}",
                im.tokens, im.start
            )));
        }
        reached = im.start + im.tokens;
        whole.push(super::vision_serve::Dsv41Splice::whole(f, im.start)?);
    }
    Ok(whole)
}

impl<R: Dsv41Runtime> Dsv41Backend<R> {
    pub fn new(m: R) -> Self {
        let chunk = m.chunk_rows();
        Self {
            m,
            error: None,
            fatal: None,
            chunk,
            scores: Default::default(),
            score_rows: Vec::new(),
            spec: SpecMode::Auto,
            drafting: false,
            tree: None,
            prefix: None,
            degraded: BTreeMap::new(),
            settles: Vec::new(),
            last_rows: Vec::new(),
            last_rows_kept: false,
        }
    }

    /// Host copies of logits rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.m.host_rows().map_or(0, |h| h.copies())
    }

    pub fn with_spec(mut self, spec: SpecMode, drafting: bool) -> Self {
        self.spec = spec;
        self.drafting = drafting;
        self
    }

    pub fn with_prefix_cache(mut self, namespace: u64, budget: CacheBudget) -> Self {
        if budget.enabled() {
            self.m.enable_prefix_cache(budget.snapshot_slots, budget.page_blocks);
            self.prefix = Some(PrefixCaps { namespace, budget });
        } else {
            self.m.enable_prefix_cache(0, 0);
            self.prefix = None;
        }
        self
    }

    pub fn with_default_prefix_cache(self, namespace: u64) -> Self {
        self.with_sized_prefix_cache(namespace, None, None, 1)
    }

    /// The cache at the size [`prefix_budget`] gives it: `explicit` bytes when the operator named them (`--prefix-cache <MiB>`), and
    /// otherwise the default, grown into `spare` host bytes where a rank may measure them (a single node; a group's ranks take the same size).
    pub fn with_sized_prefix_cache(self, namespace: u64, explicit: Option<u64>, spare: Option<u64>, seq_slots: usize) -> Self {
        let (fixed, page, window) = (self.m.snapshot_bytes_per_slot(), self.m.prefix_page_bytes(), self.m.max_context());
        let disk = super::snap_disk::asked_bytes().filter(|_| page > 0);
        let budget = match disk {
            Some(bytes) => disk_budget(asked_snapshot_slots(), bytes, fixed, page, window, seq_slots),
            None => prefix_budget(explicit, spare, fixed, page, window, seq_slots),
        };
        eprintln!(
            "rexl3 event=dsv41_prefix_snapshots slots={} snapshot_bytes={} pages={} page_bytes={} budget_gib={:.3} reach_tokens={} on={}",
            budget.snapshot_slots,
            budget.snapshot_bytes,
            budget.page_blocks,
            budget.page_bytes,
            budget.bytes() as f64 / (1u64 << 30) as f64,
            budget.reach_tokens(),
            if disk.is_some() { "disk" } else { "memory" }
        );
        self.with_prefix_cache(namespace, budget)
    }

    pub fn with_chunk(mut self, rows: usize) -> Self {
        self.chunk = rows.clamp(1, self.m.chunk_rows());
        self
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Change the prefill grid between idle real-pack checks. Serving keeps the build-time value.
    pub fn set_chunk(&mut self, rows: usize) {
        self.chunk = rows.clamp(1, self.m.chunk_rows());
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn record(&mut self, what: &str, e: &ModelError) {
        let fatal = e.is_fatal();
        let message = format!("{what}: {e}");
        eprintln!("rexl3 level={} event=backend_error {message}", if fatal { "fatal" } else { "error" });
        if fatal {
            self.fatal.get_or_insert(BackendError::fatal(message));
        } else if self.error.is_none() {
            self.error = Some(BackendError::retryable(message));
        }
    }

    fn drop_slot(&mut self, slot: usize) {
        self.m.end_slot(slot);
    }

    /// The rows of the window `step` just ran (`last_rows`, head rows), kept as host entries `1 + row` of each watched slot.
    fn keep_chain_rows(&mut self) -> Result<(), ModelError> {
        for (slot, rows) in std::mem::take(&mut self.last_rows) {
            for (j, r) in rows.into_iter().enumerate() {
                if self.m.host_rows().is_some_and(|h| h.watched(slot)) {
                    let v = self.m.head_row(r)?;
                    if let Some(h) = self.m.host_rows_mut() {
                        h.keep_with(slot, 1 + j, || Ok::<_, ModelError>(v))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Apply the commits of degraded trees before a forward runs. The pending commits of the last window go first (each one
    /// applies to the window it names), then every accepted path runs as a window of its own and is committed in turn, so each
    /// commit finds its window as the model's last one. The accepted path is the engine's own choice (`commit_path` records it);
    /// a failed re-run leaves the model state unknown, so it is fatal.
    fn settle(&mut self) {
        if self.settles.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.settles);
        if self.dead() {
            return;
        }
        if let Err(e) = self.m.flush() {
            self.record("commit of a tree path", &e);
            self.fatal.get_or_insert(BackendError::fatal("a tree path commit left the model state out of step"));
            return;
        }
        for (slot, tokens, first_position) in queued {
            let b = RowBatch::from_requests(&[RowRequest { slot, tokens: tokens.clone(), first_position }]);
            match self.m.window_candidates(&b, 1) {
                Ok(_) => self.m.commit(slot, tokens.len()),
                Err(e) => {
                    self.record(&format!("commit of a tree path in slot {slot}"), &e);
                    self.fatal.get_or_insert(BackendError::fatal("a tree path commit left the model state out of step"));
                    return;
                }
            }
        }
    }

    /// One non-chain tree the tree round does not serve (several trees in the step, or a tree on another slot). Each
    /// root-to-leaf path runs as a chain window of its own on the request's slot, and the model is rolled back to the base
    /// after it (`commit(slot, 0)`). Row `r`'s output is read from the path that holds it, as `verify_tree` reads it. The
    /// accepted path is committed later: `commit_path` records it and `settle` re-runs it.
    fn verify_degraded(&mut self, req: &TreeRequest, candidates: usize) -> Result<Vec<RowOutput>, ModelError> {
        if self.degraded.contains_key(&req.slot) {
            return Err(ModelError::Request(format!("two tree windows for slot {} in one step", req.slot)));
        }
        let plan = super::tree::TreeWindows::plan(&req.tokens, &req.parents, req.first_position, super::model::WINDOW_ROWS)
            .map_err(ModelError::Request)?;
        let mut per_path: Vec<Vec<RowOutput>> = Vec::with_capacity(plan.paths.len());
        for p in 0..plan.paths.len() {
            let tokens = plan.window_tokens(p);
            let b = RowBatch::from_requests(&[RowRequest { slot: req.slot, tokens, first_position: req.first_position }]);
            let c = self.m.window_candidates(&b, candidates)?;
            per_path.push((0..b.rows).map(|r| row_of(&c, r, candidates)).collect());
            keep_path_rows(&mut self.m, &plan, req.slot, p)?;
            self.m.commit(req.slot, 0);
        }
        let mut out = Vec::with_capacity(req.tokens.len());
        out.push(per_path[0][0].clone());
        for r in 1..req.tokens.len() {
            let (p, at) = plan.designated(r);
            out.push(per_path[p][at].clone());
        }
        self.degraded.insert(req.slot, plan);
        Ok(out)
    }

    /// The image spans of the chunk `at..end`, as the splices the model writes after its embedding: [`whole_image_splices`] over the
    /// prompt, clipped to the chunk. Empty when the prompt has no images, or none in this chunk.
    fn image_splices(
        &self,
        prompt: &[u32],
        images: &[ImageSpan],
        at: usize,
        end: usize,
    ) -> Result<Vec<super::vision_serve::Dsv41Splice>, ModelError> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let whole = whole_image_splices(prompt, images, self.m.image_token_id())?;
        Ok(whole.into_iter().filter_map(|sp| sp.clip(at, end)).collect())
    }

    fn compute_slice_end(&self, done: usize, n: usize, cuts: &[usize]) -> usize {
        let mut slice_end = (done + self.chunk).min(n);
        if slice_end < n {
            if let Some(&last_in_slice) = cuts.iter().filter(|&&c| c > done && c <= slice_end && c < n).max() {
                return last_in_slice;
            }
            let next_target = cuts.iter().copied().find(|&c| c > slice_end && c < n).unwrap_or(n);
            // Only back up toward a cut that actually has a snapshot (next_target < n). At the prompt's
            // end there is no cut to snapshot; reshaping the tail by the chunk grid produced chunk-size-
            // dependent final slices (incl. a lone 1-row slice at chunk 128) -> tail bits differed. The
            // batched prefill is row-invariant across every alignment, so a plain remainder final slice
            // is exact (and the CED tail splice re-assembles short remainders identically across grids).
            if next_target < n && next_target - slice_end < 128 && next_target > 128 {
                let target = (next_target - 128) & !1;
                if target > done && target < slice_end {
                    slice_end = target;
                }
            }
        }
        slice_end
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_slice_at(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
        capture: bool,
    ) -> CutStep {
        self.settle();
        let n = prompt.len();
        if self.dead() {
            return CutStep { step: PrefillStep { done: n, row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        let slice_end = self.compute_slice_end(done, n, cuts);
        let mut taken: Vec<u32> = Vec::new();
        let mut captured: Vec<Captured> = Vec::new();
        let has_prefix = self.prefix.is_some();
        let mut run = |taken: &mut Vec<u32>, captured: &mut Vec<Captured>| -> Result<PrefillStep, ModelError> {
            if done == 0 {
                self.m.begin_slot(slot)?;
            }
            let cap_limit = if !images.is_empty() {
                0
            } else if !capture {
                cuts.len()
            } else if has_prefix {
                self.m.prefix_free_snapshots()
            } else {
                0
            };
            let mut eligible_cuts: Vec<usize> = cuts
                .iter()
                .copied()
                .filter(|&c| c > done && c <= slice_end && c < n && (!capture || self.m.can_snapshot_prefix(c)))
                .collect();
            let active_cuts: Vec<usize> = if eligible_cuts.len() > cap_limit {
                eligible_cuts.split_off(eligible_cuts.len() - cap_limit)
            } else {
                eligible_cuts
            };
            let mut waypoints = active_cuts.clone();
            if waypoints.last().copied() != Some(slice_end) {
                waypoints.push(slice_end);
            }
            let mut cur = done;
            let mut last_cand = None;
            // A cut needs no upper layers of its own: the prefill that goes on from it, live or restored, runs them over the tail rows the
            // snapshot keeps (`CedTailSnap`), as it does after any other chunk. An image's rows go on without that tail, so a server that
            // takes images still runs them at the cut. The leader decides for the group.
            let upper_at_cut = !super::model::ced_replay_enabled() || self.m.span_embeddings_tuple().is_some();
            for (w, &seg_end) in waypoints.iter().enumerate() {
                let is_cut = active_cuts.contains(&seg_end);
                if images.is_empty() && engram_ahead() {
                    // what the next prefill call takes: this slice's next piece, else the next slice
                    let next = waypoints.get(w + 1).copied().unwrap_or_else(|| self.compute_slice_end(seg_end, n, cuts));
                    self.m.hint_next_chunk(slot, &prompt[seg_end..next.max(seg_end)])?;
                }
                let want = (seg_end == n).then_some(candidates);
                let need_window = is_cut && upper_at_cut;
                let splices = self.image_splices(prompt, images, cur, seg_end)?;
                last_cand = if splices.is_empty() {
                    self.m.prefill_chunk_ex(slot, cur, &prompt[cur..seg_end], want, need_window)?
                } else {
                    self.m.prefill_chunk_mm(slot, cur, &prompt[cur..seg_end], want, splices)?
                };
                if is_cut && capture && self.m.can_snapshot_prefix(seg_end) {
                    if let Some(snap) = self.m.alloc_snapshot() {
                        taken.push(snap);
                        match self.m.prefix_snapshot(slot, snap, seg_end) {
                            Ok(()) => {
                                taken.clear();
                                captured.push(Captured {
                                    len: seg_end,
                                    handle: PrefixHandle { snap, pages: self.m.prefix_pages(snap) },
                                });
                            }
                            Err(_) => {
                                taken.clear();
                                self.m.release_prefix(snap);
                            }
                        }
                    }
                }
                cur = seg_end;
            }
            Ok(PrefillStep { done: slice_end, row: last_cand.map(|c| row_of(&c, 0, candidates)) })
        };
        match run(&mut taken, &mut captured) {
            Ok(step) => CutStep { step, captured },
            Err(e) => {
                for snap in taken {
                    self.m.release_prefix(snap);
                }
                for c in captured {
                    self.m.release_prefix(c.handle.snap);
                }
                self.record(&format!("prefill of slot {slot}"), &e);
                self.drop_slot(slot);
                CutStep { step: PrefillStep { done: n, row: Some(nan_row(candidates)) }, captured: Vec::new() }
            }
        }
    }
}

/// Whether a prefill reads the next chunk's engram rows while it computes the current one (`REXL3_DSV41_ENGRAM_AHEAD=0`: no).
fn engram_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_DSV41_ENGRAM_AHEAD").map_or(true, |v| v.trim() != "0"))
}

impl<R: Dsv41Runtime> Backend for Dsv41Backend<R> {
    /// A step's rows are read from the head output (`head_out`, f16; the DSpark draft round writes buffers of its own); a prompt's last
    /// row and a tree step's rows are kept on the host as their head writes them. On a two-node group all of it is the leader's own
    /// (the `lm_head` is replicated): nothing is forwarded.
    fn full_rows(&self) -> gb_engine::FullRows {
        if self.m.host_rows().is_some() {
            gb_engine::FullRows::Readable
        } else {
            gb_engine::FullRows::Unsupported("deepseek_v41: this runtime keeps no logits rows")
        }
    }
    fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
        let got = match at {
            gb_engine::RowAt::Step { req, row } => crate::full_row::step_row_at(&self.last_rows, self.m.host_rows(), req, row)
                .and_then(|r| {
                    if self.last_rows_kept {
                        let slot = self.last_rows[req].0;
                        self.m
                            .host_rows()
                            .map_or_else(|| Err("this runtime keeps no logits rows".into()), |h| h.get(slot, 1 + row))
                    } else {
                        self.m.head_row(r).map_err(|e| e.to_string())
                    }
                }),
            gb_engine::RowAt::Prefill { slot } => match self.m.host_rows() {
                Some(h) => h.get(slot, 0),
                None => Err("this runtime keeps no logits rows".into()),
            },
        };
        crate::full_row::answer("deepseek_v41", "deepseek_v41: this row is not held", at, got)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, on);
        }
    }
    /// Not supported (the engine prints the reason at boot): this backend slices prefill by a rule of its own.
    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> gb_engine::RowLimit {
        gb_engine::RowLimit::Unsupported("own chunk grid; PR-A5")
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        // the decode step's segmented graphs (`REXL3_DSV41_GRAPH`): real capture/replay/eager counts, or `NoGraphs`
        self.m.graph_telemetry()
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        let count = if self.prefix.is_some() { self.m.prefix_free_pages() } else { None };
        gb_engine::FreePages::from_count(count, "this runtime's snapshots keep no pages")
    }
    fn quiesce(&mut self) -> Result<(), String> {
        gb_cuda::rt::device_sync().map_err(|e| e.to_string())
    }

    fn vocab_size(&self) -> usize {
        self.m.vocab_size()
    }

    /// The span carries IMAGE_START, IMAGE_END and a row separator after each aligner row, not just the rows (`num_image_tokens`).
    fn image_span_tokens(&self, merged: (usize, usize)) -> usize {
        super::vision::num_image_tokens(merged.0, merged.1)
    }

    fn score_supported(&self) -> bool {
        true
    }

    fn score_rows_supported(&self) -> bool {
        // Single-node requests return compact records; a TP group keeps the original full-row readout. Both read out in 64-row
        // tiles, so a build whose chunk cannot hold one refuses the readout (`readout_refusal`); generation is unchanged.
        self.score_rows_refusal().is_none()
    }

    fn score_rows_refusal(&self) -> Option<String> {
        readout_refusal(self.m.chunk_rows())
    }

    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        if all_rows {
            self.score_rows.clear();
        }
        let records = (all_rows && self.m.row_records_supported())
            .then(|| gb_engine::score::RowRecords::new(gb_engine::score::RECORD_TOP.min(self.m.vocab_size())));
        self.scores.insert(slot, ScoreSlot { all_rows, records });
    }

    fn take_score_rows(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.score_rows)
    }

    fn take_score_records(&mut self, slot: usize) -> Option<gb_engine::score::RowRecords> {
        self.scores.remove(&slot).and_then(|s| s.records)
    }

    /// One score slice. A per-slot all-rows request appends compact device records; a last-row request reads only the
    /// prompt's final full row for decisions scoring.
    fn score_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        cuts: &[usize],
    ) -> Result<gb_engine::score::ScoreStep, BackendError> {
        if let Some(e) = self.fatal.clone() {
            return Err(e);
        }
        self.settle();
        let n = prompt.len();
        let cuts = if self.prefix.is_some() { cuts } else { &[] };
        let Some(score) = self.scores.get(&slot) else {
            return Err(gb_engine::score::unsupported_backend());
        };
        let all_rows = score.all_rows;
        if all_rows {
            // Defence in depth: the engine refuses such a request at validation, before any slot is reserved.
            if let Some(why) = self.score_rows_refusal() {
                self.scores.remove(&slot);
                return Err(BackendError::refused(why));
            }
        }
        // DeepSeek readout has its own fixed 64-row trunk below. Do not let the generation prefill grid change its
        // row-count-dependent MoE/MLA arithmetic; the scheduler's chunk applies to generation, not this readout.
        // Keep one readout slice on a whole number of 64-row tiles (the chunk rounded down to a multiple of
        // HEAD_ROWS) so the engine can run other slots and request timeouts between slices while preserving tile
        // alignment and state across slices.
        let slice_end = if all_rows && self.m.row_records_supported() {
            let tiles_per_slice = (self.chunk / super::model::HEAD_ROWS).max(1);
            (done + tiles_per_slice * super::model::HEAD_ROWS).min(n)
        } else {
            self.compute_slice_end(done, n, cuts)
        };
        let has_prefix = self.prefix.is_some();
        let mut taken: Vec<u32> = Vec::new();
        let mut captured: Vec<Captured> = Vec::new();
        let mut run = |taken: &mut Vec<u32>, captured: &mut Vec<Captured>| -> Result<Vec<Vec<f32>>, ModelError> {
            if done == 0 {
                self.m.begin_slot(slot)?;
            }
            let free = if has_prefix { self.m.prefix_free_snapshots() } else { 0 };
            let active_cuts: Vec<usize> = cuts
                .iter()
                .copied()
                .filter(|&c| c > done && c <= slice_end && c < n && self.m.can_snapshot_prefix(c))
                .take(free)
                .collect();
            let mut waypoints = active_cuts.clone();
            if waypoints.last().copied() != Some(slice_end) {
                waypoints.push(slice_end);
            }
            let mut cur = done;
            let mut rows_out = Vec::new();
            for &seg_end in &waypoints {
                let is_cut = active_cuts.contains(&seg_end);
                if all_rows && self.m.row_records_supported() {
                    // A segment may exceed the 64-row head. Each tile runs the same row-invariant prefill and is reduced
                    // on the device before the next tile reuses the head buffers. Only the prompt's final tile downloads
                    // a full row; intermediate tiles return just their compact records.
                    let mut at = cur;
                    while at < seg_end {
                        let end = (at + super::model::HEAD_ROWS).min(seg_end);
                        let chosen: Vec<i32> = (at..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
                        let need_last_logits = seg_end == n && end == seg_end;
                        let rec = self.scores.get_mut(&slot).and_then(|s| s.records.as_mut()).expect("single-node records");
                        let last = self.m.prefill_record_rows(slot, at, &prompt[at..end], &chosen, need_last_logits, rec)?;
                        rows_out.push(last);
                        at = end;
                    }
                } else if all_rows {
                    // Preserve the TP group's original served path: every row comes back in full for host f64 reduction.
                    let mut at = cur;
                    while at < seg_end {
                        let end = (at + super::model::HEAD_ROWS).min(seg_end);
                        rows_out.extend(self.m.prefill_logits_rows(slot, at, &prompt[at..end])?);
                        at = end;
                    }
                } else if seg_end == n {
                    let r = self.m.prefill_logits_last_row(slot, cur, &prompt[cur..seg_end])?;
                    rows_out.push(r);
                } else {
                    let need_window = is_cut;
                    let head = if need_window { Head::WindowOnly } else { Head::None };
                    self.m.prefill_rows(slot, cur, &prompt[cur..seg_end], head)?;
                }
                if is_cut && self.m.can_snapshot_prefix(seg_end) {
                    if let Some(snap) = self.m.alloc_snapshot() {
                        taken.push(snap);
                        match self.m.prefix_snapshot(slot, snap, seg_end) {
                            Ok(()) => {
                                taken.clear();
                                captured.push(Captured {
                                    len: seg_end,
                                    handle: PrefixHandle { snap, pages: self.m.prefix_pages(snap) },
                                });
                            }
                            Err(_) => {
                                taken.clear();
                                self.m.release_prefix(snap);
                            }
                        }
                    }
                }
                cur = seg_end;
            }
            Ok(rows_out)
        };
        match run(&mut taken, &mut captured) {
            Ok(rows) => {
                if all_rows && !self.m.row_records_supported() {
                    self.score_rows.extend(rows.iter().cloned());
                }
                let last = rows.last().cloned().unwrap_or_default();
                Ok(gb_engine::score::ScoreStep { done: slice_end, row: (slice_end == n).then_some(last), captured })
            }
            Err(e) => {
                for snap in taken {
                    self.m.release_prefix(snap);
                }
                for c in captured {
                    self.m.release_prefix(c.handle.snap);
                }
                self.scores.remove(&slot);
                self.record(&format!("score of slot {slot}"), &e);
                self.drop_slot(slot);
                Err(self.fatal.clone().unwrap_or_else(|| BackendError::retryable(e.to_string())))
            }
        }
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_piece(slot, start, tokens, start as usize + tokens.len(), candidates)
    }

    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], total: usize, candidates: usize) -> RowOutput {
        let _ = total; // the arithmetic does not depend on the prompt's length
        if self.dead() {
            return nan_row(candidates);
        }
        let chunk = self.chunk;
        let mut run = || -> Result<RowOutput, ModelError> {
            if start == 0 {
                self.m.begin_slot(slot)?;
            }
            let (mut pos, n) = (start as usize, tokens.len());
            let mut at = 0;
            let mut last = None;
            while at < n {
                let end = (at + chunk).min(n);
                if engram_ahead() {
                    self.m.hint_next_chunk(slot, &tokens[end..(end + chunk).min(n)])?;
                }
                let want = (end == n).then_some(candidates);
                last = self.m.prefill_chunk(slot, pos, &tokens[at..end], want)?;
                pos += end - at;
                at = end;
            }
            let c = last.ok_or_else(|| ModelError::Request("empty prefill".into()))?;
            Ok(row_of(&c, 0, candidates))
        };
        match run() {
            Ok(r) => r,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                self.drop_slot(slot);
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
        let step = self.prefill_slice_at(slot, prompt, images, done, candidates, &[], false).step;
        step
    }

    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(self.prefix, "no prefix cache at this boot")
    }

    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| PATH_ID)
    }

    fn prefix_free_snapshots(&self) -> usize {
        if self.prefix.is_some() {
            self.m.prefix_free_snapshots()
        } else {
            0
        }
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        self.settle();
        if self.dead() {
            return Err("the backend has failed".into());
        }
        if self.prefix.is_none() {
            return Err("this backend has no prefix cache".into());
        }
        match self.m.restore_prefix(slot, handle.snap, len) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.record(&format!("prefix restore into slot {slot}"), &e);
                self.drop_slot(slot);
                Err(e.to_string())
            }
        }
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.prefix.is_some() {
            self.m.release_prefix(handle.snap);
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
        let cuts = if self.prefix.is_some() && images.is_empty() { cuts } else { &[] };
        self.prefill_slice_at(slot, prompt, images, done, candidates, cuts, true)
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.settle();
        let nans = || reqs.iter().map(|q| q.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        self.last_rows.clear();
        self.last_rows_kept = false;
        if self.dead() {
            return nans();
        }
        let b = RowBatch::from_requests(reqs);
        crate::full_row::record_step(
            &mut self.last_rows,
            self.m.host_rows(),
            reqs.iter().enumerate().map(|(i, q)| (q.slot, b.seq_rows(i).collect())),
        );
        match self.m.window_candidates(&b, candidates) {
            Ok(c) => (0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect(),
            Err(e) => {
                self.last_rows.clear();
                self.record("window step", &e);
                nans()
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        self.m.commit(slot, keep);
    }

    /// The trunk verifies DRAFT TREES on this model (T2.5a): every layer's window ring is fp16, the surface
    /// the round's commit surgery runs on. Nothing routes rounds through the trees: the knob that would
    /// (`REXL3_DSV41_SPEC_TREE`) is refused at boot (`engine::refuse_spec_tree`), so the engine keeps chain
    /// rounds and this is never called.
    fn supports_trees(&self) -> bool {
        self.m.trees_capable()
    }

    /// One tree window, as one serial-exact CHAIN window per root-to-leaf path (`super::tree`): the family's
    /// window is chain-causal, so the paths run one after another over the per-round base state (the model's
    /// host isolates each one: the engram ring and the compressor carry restored before it runs), each node's
    /// output read from its designated path's window. The CHAIN requests of the same call run LAST as one
    /// plain window — exactly `step` — so the model's last window serves their own commits.
    fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.settle();
        let nans = || reqs.iter().map(|q| q.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        self.last_rows.clear();
        self.last_rows_kept = false;
        // a watched slot's rows of this step are kept on the host as each window writes them (entries `1 + row`)
        if let Some(h) = self.m.host_rows_mut() {
            for r in reqs {
                h.forget_from(r.slot, 1);
            }
        }
        if self.dead() {
            return nans();
        }
        // a new round supersedes an uncommitted one: put the model's base state back first
        if self.tree.take().is_some() {
            if let Err(e) = super::tree::TreeRoundHost::tree_drop_round(&mut self.m) {
                self.record("tree round drop", &ModelError::Request(e));
            }
        }
        // uncommitted degraded rounds of an earlier step: their windows were rolled back, so only the bookkeeping goes
        self.degraded.clear();
        let mut out: Vec<Option<Vec<RowOutput>>> = vec![None; reqs.len()];
        let trees: Vec<(usize, &TreeRequest)> = reqs.iter().enumerate().filter(|(_, r)| !r.is_chain()).collect();
        // The tree round serves one tree, on slot 0 (the DSpark lattice is single-sequence). Any other non-chain tree is
        // verified per root-to-leaf path as chain windows (`verify_degraded`): exact, and no error is recorded, so the other
        // sequences of the step are not failed with it.
        if trees.len() > 1 || trees.first().is_some_and(|(_, r)| r.slot != 0) {
            for &(i, req) in &trees {
                match self.verify_degraded(req, candidates) {
                    Ok(rows) => out[i] = Some(rows),
                    Err(e) => self.record("tree window step", &e),
                }
            }
        } else if let Some(&(i, req)) = trees.first() {
            let planned =
                super::tree::TreeWindows::plan(&req.tokens, &req.parents, req.first_position, super::model::WINDOW_ROWS)
                    .and_then(|plan| {
                        super::tree::verify_tree_with(&mut self.m, &plan, candidates, |m, p| {
                            keep_path_rows(m, &plan, req.slot, p).map_err(|e| e.to_string())
                        })
                        .map(|rows| (plan, rows))
                    });
            match planned {
                Ok((plan, rows)) => {
                    self.tree = Some(plan);
                    out[i] = Some(rows);
                }
                Err(e) => self.record("tree window step", &ModelError::Request(e)),
            }
        }
        // the chain requests of the same call ride one plain window, LAST (see the method doc)
        let chains: Vec<RowRequest> = reqs
            .iter()
            .filter(|r| r.is_chain())
            .map(|r| RowRequest { slot: r.slot, tokens: r.tokens.clone(), first_position: r.first_position })
            .collect();
        if !chains.is_empty() {
            let chain_out = self.step(&chains, candidates);
            // `step` recorded the chains' head rows (in chain order): keep a watched one's rows as host entries like the trees'
            if let Err(e) = self.keep_chain_rows() {
                self.record("tree step row keep", &e);
            }
            let mut k = 0;
            for (i, r) in reqs.iter().enumerate() {
                if r.is_chain() {
                    out[i] = Some(chain_out[k].clone());
                    k += 1;
                }
            }
        }
        // every request's rows are now host entries `1 + row` of its slot (kept only for a watched slot)
        crate::full_row::record_step(
            &mut self.last_rows,
            self.m.host_rows(),
            reqs.iter().map(|r| (r.slot, (0..r.tokens.len()).collect())),
        );
        self.last_rows_kept = true;
        out.into_iter().zip(reqs).map(|(o, r)| o.unwrap_or_else(|| vec![nan_row(candidates); r.tokens.len().max(1)])).collect()
    }

    /// A chain window's commit is the trait's own (a prefix); a TREE window's is the surgery the model runs
    /// (`tree_commit_window`: the window rings, the engram rings, the compressor carry and the DSpark tap
    /// reconciled to the serial replay of the accepted path). A failed tree commit leaves state out of step
    /// with the committed tokens: fatal, like the Qwen trunk's.
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        if let Some(plan) = self.degraded.remove(&slot) {
            // a degraded tree: its accepted path is re-run and committed by `settle`, before the next forward
            match plan.accept_window(path) {
                Ok((idx, rows)) => self.settles.push((slot, plan.window_tokens(idx)[..rows].to_vec(), plan.first_position)),
                Err(e) => {
                    self.record(&format!("commit of a path in slot {slot}"), &ModelError::Request(e));
                    self.fatal.get_or_insert(BackendError::fatal("a tree path commit that is not a root path of its tree"));
                }
            }
            return;
        }
        if slot == 0 {
            if let Some(plan) = self.tree.take() {
                match super::tree::commit_round(&mut self.m, &plan, path) {
                    Ok(()) => {}
                    Err(e) => {
                        // the state may be half-reconciled: this sequence ends here, and the error is fatal
                        self.record(&format!("commit of a tree path in slot {slot}"), &ModelError::Request(e));
                        self.fatal.get_or_insert(BackendError::fatal("a tree path commit left the model state out of step"));
                    }
                }
                return;
            }
        }
        if !path.iter().enumerate().all(|(i, &r)| i == r) {
            self.record(
                &format!("commit of a path in slot {slot}"),
                &ModelError::Request(format!("not a chain prefix: {path:?}")),
            );
            self.fatal.get_or_insert(BackendError::fatal("a chain commit path that is not a prefix"));
            return;
        }
        self.m.commit(slot, path.len());
    }

    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.settle();
        if self.dead() || !self.drafting || !matches!(self.spec, SpecMode::Auto | SpecMode::Mtp) || !self.m.has_mtp() {
            return vec![None; reqs.len()];
        }
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            let max_d = if reqs.len() <= 1 {
                r.max
            } else {
                ((super::model::WINDOW_ROWS / reqs.len()).saturating_sub(1)).min(super::model::MTP_MAX_DRAFTS).min(r.max)
            };
            match self.m.propose_mtp_sampled(r.slot, r.tokens, r.sampling, max_d) {
                Ok(Some((tokens, accept, lattice))) => {
                    out.push(Some(Proposal { tokens, accept, lattice, ..Default::default() }));
                }
                Ok(None) => out.push(None),
                Err(e) => {
                    self.record("mtp draft", &e);
                    out.push(None);
                }
            }
        }
        out
    }

    fn propose_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Vec<u32>>> {
        self.propose_batch_scored(reqs).into_iter().map(|p| p.map(|p| p.tokens)).collect()
    }

    fn release(&mut self, slot: usize) {
        // A cancelled or failed TP readout leaves its rows in the shared vector: drop them once no other TP readout is in flight
        // (concurrent TP readouts still share the vector; a per-slot map is the follow-up).
        let tp_readout = self.scores.remove(&slot).is_some_and(|s| s.all_rows && s.records.is_none());
        if tp_readout && !self.scores.values().any(|s| s.all_rows && s.records.is_none()) {
            self.score_rows.clear();
        }
        if slot == 0 {
            self.tree = None;
        }
        // a degraded tree never committed is dropped with its slot (its rollback is applied by the next forward's flush)
        self.degraded.remove(&slot);
        self.settles.retain(|(s, _, _)| *s != slot);
        self.drop_slot(slot);
        // the slot's next request says for itself whether it reads full rows
        if let Some(h) = self.m.host_rows_mut() {
            h.watch(slot, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_readout_is_refused_by_name_below_one_head_tile_and_served_at_it() {
        for rows in [1usize, 32, 40, 63] {
            let why = readout_refusal(rows).unwrap_or_else(|| panic!("a {rows}-row build must refuse the readout"));
            assert!(why.contains("--prefill-chunk 64") && why.contains("generation is unaffected"), "{why}");
        }
        assert_eq!(readout_refusal(super::super::model::HEAD_ROWS), None, "one head tile serves the readout");
        for rows in [128usize, 512, 2048] {
            assert_eq!(readout_refusal(rows), None, "{rows} rows serve the readout");
        }
    }

    #[test]
    fn prefix_namespace_separates_packs_formats_and_mtp() {
        let a = prefix_namespace("sha256:aaaa", "q4", true);
        assert_eq!(a, prefix_namespace("sha256:aaaa", "q4", true));
        assert_ne!(a, prefix_namespace("sha256:bbbb", "q4", true));
        assert_ne!(a, prefix_namespace("sha256:aaaa", "f16", true));
        assert_ne!(a, prefix_namespace("sha256:aaaa", "q4", false));
    }

    use crate::families::deepseek_v41::vision::OUT_HIDDEN;
    use crate::families::deepseek_v41::vision_serve::Dsv41ImageFeatures;
    use std::any::Any;
    use std::sync::Arc;

    /// DeepSeek-V4.1's image placeholder id in this pack's vocabulary.
    const PLACEHOLDER: u32 = 129_264;

    /// An image over `merged` grid cells, its span starting at `start` and holding `tokens` placeholders, with the encoder's output for
    /// it (one row per cell).
    fn image(start: usize, merged: (usize, usize), tokens: usize) -> ImageSpan {
        let rows = merged.0 * merged.1;
        let features: Arc<dyn Any + Send + Sync> =
            Arc::new(Dsv41ImageFeatures { rows: vec![0f32; rows * OUT_HIDDEN], tokens: rows, merged, key: 1, permit: None });
        ImageSpan { start, tokens, merged, features, key: 1 }
    }

    /// One 13 x 13 grid is 184 positions (`13 * (13 + 1) + 2`) over 169 aligner rows. The splice writes all 184 from the placeholder's first
    /// position and stops where the chat tokens begin; the aligner's row count, or a span one short, is refused.
    #[test]
    fn a_13x13_image_is_184_positions_and_its_splice_stops_where_the_chat_tokens_begin() {
        let mut ids = vec![1u32];
        ids.extend(std::iter::repeat_n(PLACEHOLDER, 184));
        ids.extend([2, 3]);
        let whole = whole_image_splices(&ids, &[image(1, (13, 13), 184)], PLACEHOLDER).unwrap();
        assert_eq!(whole.len(), 1);
        assert_eq!((whole[0].dst, whole[0].n), (1, 184));
        assert_eq!(whole[0].dst + whole[0].n, ids.len() - 2, "the chat tokens after the span are not written");

        let e = whole_image_splices(&ids, &[image(1, (13, 13), 169)], PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("169 tokens for a 13x13 grid") && e.contains("is 184"), "{e}");
        let e = whole_image_splices(&ids, &[image(1, (13, 13), 183)], PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("183 tokens for a 13x13 grid"), "a truncated span: {e}");

        // a prompt expanded to the row count only (the old layout): the 184-position splice would run 15 positions into the chat tokens
        let mut old = vec![1u32];
        old.extend(std::iter::repeat_n(PLACEHOLDER, 169));
        old.extend([2, 3]);
        let e = whole_image_splices(&old, &[image(1, (13, 13), 184)], PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("does not fit the prompt"), "{e}");
    }

    /// Two images, each over its own placeholder run: both spans are exact, the text between them and the chat tokens after them are not
    /// span positions, and a second span that overlaps the first, runs past the prompt or covers a text token is refused.
    #[test]
    fn two_images_take_their_own_spans_and_the_text_around_them_stays() {
        // [1] [image A: 13 x 13, 184 positions] [5] [image B: 2 x 3, 10 positions] [6, 9]
        let mut ids = vec![1u32];
        ids.extend(std::iter::repeat_n(PLACEHOLDER, 184));
        ids.push(5);
        ids.extend(std::iter::repeat_n(PLACEHOLDER, 10));
        ids.extend([6, 9]);
        let images = [image(1, (13, 13), 184), image(186, (2, 3), 10)];
        let whole = whole_image_splices(&ids, &images, PLACEHOLDER).unwrap();
        assert_eq!(whole.iter().map(|s| (s.dst, s.n)).collect::<Vec<_>>(), vec![(1, 184), (186, 10)]);
        assert_eq!(ids[185], 5, "the text between the two images");
        assert_eq!(&ids[196..], &[6, 9], "the chat tokens after the second image");

        let overlapping = [image(1, (13, 13), 184), image(184, (2, 3), 10)];
        let e = whole_image_splices(&ids, &overlapping, PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("does not fit the prompt"), "overlapping: {e}");
        let past_end = [image(1, (13, 13), 184), image(196, (2, 3), 10)];
        let e = whole_image_splices(&ids, &past_end, PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("does not fit the prompt"), "past the prompt: {e}");
        let mut text_inside = ids.clone();
        text_inside[190] = 5;
        let e = whole_image_splices(&text_inside, &images, PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("not all the image placeholder"), "{e}");
    }

    /// A text-only chunk has no splices, and features that are not this family's encoder output are refused.
    #[test]
    fn a_prompt_without_images_has_no_splices_and_foreign_features_are_refused() {
        assert!(whole_image_splices(&[1, 2, 3], &[], PLACEHOLDER).unwrap().is_empty());
        let foreign = ImageSpan { start: 0, tokens: 1, merged: (1, 1), features: Arc::new(7u8), key: 1 };
        let e = whole_image_splices(&[PLACEHOLDER], &[foreign], PLACEHOLDER).err().unwrap().to_string();
        assert!(e.contains("not produced by this backend's encoder"), "{e}");
    }
}

#[cfg(test)]
mod degraded_tree_tests {
    use super::*;
    use crate::families::deepseek_v41::model::DraftRound;
    use crate::families::deepseek_v41::tree::TreeRoundHost;
    use std::collections::BTreeMap;

    const VOCAB: usize = 512;

    /// A priced snapshot slot, so a test can tell the runtime's own figure from the flat estimate.
    const MOCK_SNAPSHOT_BYTES: u64 = 3 << 20;

    /// The candidates after `prefix`: a pure function of the tokens before a row (the serial-exact contract), so the expected
    /// bits are computed here without the backend.
    fn row_after(prefix: &[u32], candidates: usize) -> RowOutput {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in prefix {
            h = (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3);
        }
        let ids = (0..candidates).map(|k| ((h >> (k * 5)) % VOCAB as u64) as u32).collect();
        let values = (0..candidates).map(|k| 100.0 - k as f32 + ((h >> (k + 8)) & 0xff) as f32 / 1024.0).collect();
        RowOutput { ids, values }
    }

    /// The rows of one window over `base` (the slot's committed tokens): row `r` after `base` and `tokens[..=r]`.
    fn rows_over(base: &[u32], tokens: &[u32], candidates: usize) -> Vec<RowOutput> {
        (0..tokens.len()).map(|r| row_after(&[base, &tokens[..=r]].concat(), candidates)).collect()
    }

    /// An in-memory `Dsv41Runtime` keeping the model's commit contract: `commit(slot, keep)` is pending until the next forward,
    /// applies to the rows of the LAST window of that slot, and a pending commit whose slot the last window did not run is
    /// dropped (`Dsv41Model::flush`). A window's rows are `row_after` of the committed tokens and their own prefix.
    struct MockRt {
        committed: Vec<Vec<u32>>,
        pending: BTreeMap<usize, usize>,
        last: Option<Vec<(usize, Vec<u32>)>>,
    }

    impl TreeRoundHost for MockRt {
        fn tree_path_window(
            &mut self,
            tokens: &[u32],
            _first_position: u64,
            candidates: usize,
        ) -> Result<Vec<RowOutput>, String> {
            Ok(rows_over(&self.committed[0], tokens, candidates))
        }
        fn tree_commit_window(&mut self, _idx: usize, rows: usize, window: &[u32]) -> Result<(), String> {
            self.committed[0].extend_from_slice(&window[..rows]);
            Ok(())
        }
        fn tree_drop_round(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    impl Dsv41Runtime for MockRt {
        fn vocab_size(&self) -> usize {
            VOCAB
        }
        fn has_mtp(&self) -> bool {
            false
        }
        fn chunk_rows(&self) -> usize {
            8
        }
        /// A priced runtime: the prefix pool must be sized from this, not from the flat estimate.
        fn snapshot_bytes_per_slot(&self) -> u64 {
            MOCK_SNAPSHOT_BYTES
        }
        fn trees_capable(&self) -> bool {
            true
        }
        fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
            self.committed[slot].clear();
            Ok(())
        }
        fn end_slot(&mut self, slot: usize) {
            self.pending.remove(&slot);
        }
        fn prefill_chunk(
            &mut self,
            slot: usize,
            _start: usize,
            tokens: &[u32],
            _want: Option<usize>,
        ) -> Result<Option<Candidates>, ModelError> {
            self.committed[slot].extend_from_slice(tokens);
            Ok(None)
        }
        fn window_candidates(&mut self, b: &RowBatch, candidates: usize) -> Result<Candidates, ModelError> {
            self.flush()?;
            let (mut ids, mut vals, mut last) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..b.n_seq() {
                let slot = b.seq_slot[i] as usize;
                let tokens: Vec<u32> = b.ids[b.seq_rows(i)].iter().map(|&t| t as u32).collect();
                for row in rows_over(&self.committed[slot], &tokens, candidates) {
                    ids.extend(row.ids.iter().map(|&t| t as i32));
                    vals.extend(row.values);
                }
                last.push((slot, tokens));
            }
            self.last = Some(last);
            Ok(Candidates { rows: b.rows, count: candidates, ids, vals })
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.pending.insert(slot, keep);
        }
        fn flush(&mut self) -> Result<(), ModelError> {
            if self.pending.is_empty() {
                return Ok(());
            }
            if let Some(last) = self.last.take() {
                for (slot, tokens) in last {
                    if let Some(&keep) = self.pending.get(&slot) {
                        let keep = keep.min(tokens.len());
                        self.committed[slot].extend_from_slice(&tokens[..keep]);
                    }
                }
            }
            self.pending.clear();
            Ok(())
        }
        fn prefill_logits_last_row(&mut self, _slot: usize, _start: usize, _tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
            Err(ModelError::NotBuilt("the mock has no score readout".into()))
        }
        fn prefill_logits_rows(&mut self, _slot: usize, _start: usize, _tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
            Err(ModelError::NotBuilt("the mock has no score readout".into()))
        }
        fn propose_mtp(&mut self, _slot: usize, _tokens: &[u32], _max: usize) -> Result<Option<DraftRound>, ModelError> {
            Ok(None)
        }
    }

    fn backend(committed: Vec<Vec<u32>>) -> Dsv41Backend<MockRt> {
        Dsv41Backend::new(MockRt { committed, pending: BTreeMap::new(), last: None })
    }

    /// **The prefix cache's slot budget is the runtime's own figure.** `with_default_prefix_cache` sizes the pool from
    /// [`Dsv41Runtime::snapshot_bytes_per_slot`] — the cache's format at the reference prefix — and never from the flat
    /// [`ESTIMATED_SNAPSHOT_BYTES`] a runtime that cannot price itself falls back to.
    #[test]
    fn the_prefix_cache_budget_takes_its_snapshot_bytes_from_the_runtime() {
        let be = backend(vec![vec![1, 2, 3]]).with_default_prefix_cache(7);
        let caps = be.prefix.as_ref().expect("the cache is on");
        assert_eq!(caps.namespace, 7);
        assert_eq!(caps.budget.snapshot_bytes, MOCK_SNAPSHOT_BYTES);
        assert_ne!(caps.budget.snapshot_bytes, ESTIMATED_SNAPSHOT_BYTES, "priced, not the flat estimate");
        // the pages are one whole context a slot, in the family's own fixed pool
        assert_eq!(
            caps.budget.page_blocks,
            be.m.max_context().div_ceil(crate::kvtables::BLOCK_TOKENS) * caps.budget.snapshot_slots
        );
    }

    const GIB: u64 = 1 << 30;
    /// The V4.1 pack at q4: 27 MB of fixed state a slot (rounded here) and 280 KiB a page.
    const FIXED: u64 = 27 << 20;
    const PAGE: u64 = 286_720;

    /// **The default holds any prompt the server accepts, and grows only into memory measured to spare.**
    #[test]
    fn the_prefix_budget_is_bounded_in_bytes_and_always_reaches_the_window() {
        let at =
            |asked, explicit, spare| budget_for(asked, explicit, spare, FIXED, PAGE, 262_144, 1, MAX_DEFAULT_PREFIX_SNAPSHOTS);
        // what a group's ranks all take: no measurement in it
        let base = at(None, None, None);
        assert_eq!((base.snapshot_slots, base.page_blocks), (DEFAULT_PREFIX_SNAPSHOTS, 1_024 + 128));
        assert!(base.bytes() < GIB * 6 / 10, "{}", base.bytes());
        assert!(base.reach_tokens() >= 262_144);
        // nothing to spare: still the base (a capture that does not fit is skipped when it is taken)
        assert_eq!(at(None, None, Some(0)), base);
        let grown = at(None, None, Some(GIB * 12 / 10));
        assert!(grown.snapshot_slots > base.snapshot_slots && grown.page_blocks > 2 * 1_024, "{grown:?}");
        assert!(grown.bytes() <= GIB * 12 / 10);
        // plenty: the slots stop at their most, the pages at one window a slot
        let most = at(None, None, Some(100 * GIB));
        assert_eq!((most.snapshot_slots, most.page_blocks), (MAX_DEFAULT_PREFIX_SNAPSHOTS, 32 * 1_024));
        // the environment fixes the slots, and one slot never needs more than one window
        assert_eq!(at(Some(1), None, Some(GIB)).snapshot_slots, 1);
        assert_eq!(at(Some(1), None, Some(GIB)).page_blocks, 1_024);
        // an explicit size is spent, not exceeded
        let one = at(None, Some(GIB), Some(0));
        assert!(one.bytes() <= GIB && one.bytes() > GIB - PAGE, "{one:?}");
        // a disk pool spends its size the same way, on more slots, each rounded up to whole pages of the file
        let disk = disk_budget(None, 32 * GIB, FIXED, PAGE, 1_048_576, 1);
        assert_eq!(disk.snapshot_slots, super::super::snap_disk::MAX_DISK_SNAPSHOTS);
        assert_eq!(disk.snapshot_bytes % PAGE, 0);
        assert!(disk.bytes() <= 32 * GIB && disk.bytes() > 32 * GIB - PAGE, "{disk:?}");
        assert!(disk.reach_tokens() > 16 * 1_048_576, "{disk:?}");
    }

    /// A tree on `slot`: row 0 the root, rows 1-2 one branch, rows 3-4 a second branch off the root (two leaves).
    fn fork(slot: usize, root: u32, first_position: u64) -> TreeRequest {
        TreeRequest { slot, tokens: vec![root, 101 + slot as u32, 102, 103, 104], parents: vec![-1, 0, 1, 0, 3], first_position }
    }

    /// A chain request on `slot`: the window `tokens`, each row the parent of the next.
    fn chain(slot: usize, tokens: &[u32], first_position: u64) -> TreeRequest {
        TreeRequest { slot, tokens: tokens.to_vec(), parents: (0..tokens.len()).map(|i| i as i32 - 1).collect(), first_position }
    }

    /// The expected rows of a tree request over the slot's committed tokens: row `r` after its own root path.
    fn expected(req: &TreeRequest, base: &[u32]) -> Vec<RowOutput> {
        (0..req.tokens.len())
            .map(|r| {
                let mut path = Vec::new();
                let mut at = r as i32;
                while at >= 0 {
                    path.push(req.tokens[at as usize]);
                    at = req.parents[at as usize];
                }
                path.reverse();
                row_after(&[base, &path[..]].concat(), 3)
            })
            .collect()
    }

    #[test]
    fn two_trees_in_one_step_return_exact_rows_and_record_no_error() {
        let committed = vec![vec![1, 2, 3], vec![4, 5]];
        let mut be = backend(committed.clone());
        let reqs = [fork(0, 9, 3), fork(1, 8, 2)];
        let outs = be.step_tree(&reqs, 3);
        for (q, req) in reqs.iter().enumerate() {
            let want = expected(req, &committed[req.slot]);
            assert_eq!(outs[q].len(), want.len());
            for (r, (got, w)) in outs[q].iter().zip(&want).enumerate() {
                assert!(got.bits_eq(w), "slot {} row {r} is not the serial row", req.slot);
            }
        }
        assert!(be.take_error().is_none(), "two trees in one step record no backend error");
        // each stream commits one branch: slot 0 the second leaf (rows 0, 3, 4), slot 1 the first (rows 0, 1, 2)
        be.commit_path(0, &[0, 3, 4]);
        be.commit_path(1, &[0, 1, 2]);
        let next = [
            RowRequest { slot: 0, tokens: vec![7], first_position: 6 },
            RowRequest { slot: 1, tokens: vec![6], first_position: 5 },
        ];
        let got = be.step(&next, 3);
        assert!(got[0][0].bits_eq(&row_after(&[1, 2, 3, 9, 103, 104, 7], 3)), "slot 0 continues from its accepted branch");
        assert!(got[1][0].bits_eq(&row_after(&[4, 5, 8, 102, 102, 6], 3)), "slot 1 continues from its accepted branch");
        assert!(be.take_error().is_none());
    }

    #[test]
    fn a_tree_off_slot_zero_beside_a_chain_commits_in_either_order() {
        let committed = vec![vec![1, 2, 3], vec![4, 5]];
        let mut be = backend(committed.clone());
        let line = chain(0, &[9, 61, 62], 3);
        let reqs = [line.clone(), fork(1, 8, 2)];
        let outs = be.step_tree(&reqs, 3);
        for (q, req) in reqs.iter().enumerate() {
            let want = expected(req, &committed[req.slot]);
            assert_eq!(outs[q].len(), want.len());
            for (r, (got, w)) in outs[q].iter().zip(&want).enumerate() {
                assert!(got.bits_eq(w), "slot {} row {r} is not the serial row", req.slot);
            }
        }
        assert!(be.take_error().is_none());
        // the tree's commit comes first and the chain's second: the tree is re-run after the chain's commit is applied
        be.commit_path(1, &[0, 3, 4]);
        be.commit_path(0, &[0, 1]);
        let next = [
            RowRequest { slot: 0, tokens: vec![7], first_position: 5 },
            RowRequest { slot: 1, tokens: vec![6], first_position: 5 },
        ];
        let got = be.step(&next, 3);
        assert!(got[0][0].bits_eq(&row_after(&[1, 2, 3, 9, 61, 7], 3)), "the chain's commit reached its window");
        assert!(got[1][0].bits_eq(&row_after(&[4, 5, 8, 103, 104, 6], 3)), "the tree's accepted branch reached its window");
        assert!(be.take_error().is_none());
    }

    #[test]
    fn a_single_tree_on_slot_zero_still_verifies_through_the_tree_round() {
        let committed = vec![vec![1, 2, 3], vec![4, 5]];
        let mut be = backend(committed.clone());
        let req = fork(0, 9, 3);
        let outs = be.step_tree(std::slice::from_ref(&req), 3);
        for (r, (got, w)) in outs[0].iter().zip(&expected(&req, &committed[0])).enumerate() {
            assert!(got.bits_eq(w), "row {r} is not the serial row");
        }
        assert!(be.take_error().is_none());
        be.commit_path(0, &[0, 1, 2]);
        let got = be.step(&[RowRequest { slot: 0, tokens: vec![7], first_position: 6 }], 3);
        assert!(got[0][0].bits_eq(&row_after(&[1, 2, 3, 9, 101, 102, 7], 3)));
        assert!(be.take_error().is_none());
    }
}
