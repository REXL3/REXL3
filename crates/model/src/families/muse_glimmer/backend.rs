//! `gb_engine::Backend` adapter for [`super::model::MuseGlimmerModel`]: speculation, the prefix cache and the score readout.
//!
//! * **Speculative rounds.** Muse-Glimmer is pure attention: the 13 global NoPE layers own paged KV and the 39 sliding-window
//!   layers own a 12-page (`3,072`-token) ring. A verify round writes `rows` positions; if the engine keeps only the first `keep`
//!   (`rollback_plan`), the slot's committed length advances by `keep` and nothing has to be rewound: the rejected rows' KV lies
//!   at positions at or past the new committed length, which the next forward writes before it reads them (causal), and the ring
//!   holds `SLIDING_WINDOW + MAX_ROWS` = `2,176 <= 3,072` tokens, so a 128-row round never overwrites a ring slot still inside
//!   the window of its first row. The draft's context ring is position-indexed: after a partial accept its absorbed length is
//!   set to `first + keep`.
//! * **The prefix cache.** A snapshot slot holds the prefix's global KV pages (`ceil(len/256)` pages x 13 layers), the whole
//!   12-page ring of every sliding layer (39 layers; the ring is position-indexed, so the whole ring is the live window at exact
//!   `pos % ring_cap`), and, with a draft, its whole context ring (5 layers x 2,560 entries = 50 MiB). Every copy goes through
//!   one function per part so save and restore walk the same bytes.
//! * The byte and decision functions here are pure, so the host tests pin them without a device.

use super::alloc::{KvMode, State, MAX_ROWS, PREFILL_CHUNK_CAP, SWA_RING_PAGES};
use super::config::MuseGlimmerConfig;
use super::dflash2::MuseGlimmerDflash;
use super::memory::DRAFTER_STATE_BYTES_PER_SLOT;
use super::model::{DflashAsk, MuseGlimmerModel};
use super::vision_serve::{MuseGlimmerImageFeatures, SpliceOp};
use gb_cuda::muse_glimmer::{KvFmt, PAGE_TOKENS};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_engine::prefix::{CacheBudget, Captured, PrefixCaps, PrefixHandle};
use gb_engine::score::{RowRecords, ScoreStep};
use gb_engine::{
    Backend, BackendError, CutStep, FullRow, FullRows, GraphTelemetry, ImageSpan, PrefillStep, Proposal, ProposeRequest, RowAt,
    RowLimit, RowOutput, RowRequest, StepBudgetSource, TreeRequest,
};
use gb_sampling::Sampling;

/// The longest prefix a snapshot may hold, in tokens (the model's whole context, 1,048,576), a whole number of pages.
pub const PREFIX_CAP_TOKENS: usize = 1 << 20;

/// Validate the image spans of a prompt against its placeholder tokens and the encoder's features.
fn mm_image_features(
    prompt: &[u32],
    images: &[ImageSpan],
) -> Result<Vec<std::sync::Arc<MuseGlimmerImageFeatures>>, crate::error::ModelError> {
    let token = super::config::IMAGE_TOKEN_ID;
    let mut out = Vec::with_capacity(images.len());
    let mut at = 0usize;
    for im in images {
        let f = std::sync::Arc::clone(&im.features).downcast::<MuseGlimmerImageFeatures>().map_err(|_| {
            crate::error::ModelError::Request("image features were not produced by the muse_glimmer backend".into())
        })?;
        if f.tokens != im.tokens || f.merged != im.merged {
            return Err(crate::error::ModelError::Request(format!(
                "image has {} encoder rows ({}x{}) for {} placeholders ({}x{})",
                f.tokens, f.merged.0, f.merged.1, im.tokens, im.merged.0, im.merged.1
            )));
        }
        if im.start < at || im.start + im.tokens > prompt.len() {
            return Err(crate::error::ModelError::Request(format!(
                "image span at {} of {} tokens does not fit the prompt of {} tokens",
                im.start,
                im.tokens,
                prompt.len()
            )));
        }
        if prompt[im.start..im.start + im.tokens].iter().any(|&x| x != token) {
            return Err(crate::error::ModelError::Request(format!(
                "the {} tokens at {} are not all image placeholders ({token})",
                im.tokens, im.start
            )));
        }
        at = im.start + im.tokens;
        out.push(f);
    }
    Ok(out)
}

/// The rows of each image inside the prefill chunk `at..end`, as the splice the model writes after the embedding.
fn splice_for(images: &[ImageSpan], feats: &[std::sync::Arc<MuseGlimmerImageFeatures>], at: usize, end: usize) -> Vec<SpliceOp> {
    images
        .iter()
        .zip(feats)
        .filter_map(|(im, f)| {
            let (lo, hi) = (im.start.max(at), (im.start + im.tokens).min(end));
            (lo < hi).then(|| SpliceOp { feats: std::sync::Arc::clone(f), dst_row: lo - at, src_row: lo - im.start, n: hi - lo })
        })
        .collect()
}

/// What a round of `rows` rows does to its slot when the engine keeps `keep` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollback {
    /// Every row ran and is kept: nothing to undo.
    Keep,
    /// Keep the first `n` rows of the round (`1 <= n < rows`): the committed length advances by `n`. The global KV and the
    /// sliding-window rings need no undo: the next forward writes every position before it reads it, and the rejected rows lie
    /// at positions at or past the new committed length.
    Truncate(usize),
}

/// The rollback a round of `rows` rows needs when the engine keeps `keep` of them. `keep` must be in `1..=rows`: the engine
/// always keeps the anchor row, so zero is a bug, and keeping more rows than ran is too.
pub fn rollback_plan(rows: usize, keep: usize) -> Result<Rollback, String> {
    if keep == 0 || keep > rows {
        return Err(format!("commit keeps {keep} of a {rows}-row round (it must keep 1..={rows})"));
    }
    Ok(if keep == rows { Rollback::Keep } else { Rollback::Truncate(keep) })
}

/// Check that every request of one `step` batch owns a distinct slot: the backend keeps per-slot round state and commits
/// each slot at most once a round, so a duplicate slot would silently overwrite `rounds[slot]` and double-commit the
/// slot's state. Returns the repeated slot on failure without touching any state.
fn step_slots_distinct(reqs: &[RowRequest]) -> Result<(), usize> {
    let mut seen = std::collections::BTreeSet::new();
    for r in reqs {
        if !seen.insert(r.slot) {
            return Err(r.slot);
        }
    }
    Ok(())
}

/// Map the requests of one `draft_batch` call to its device batches: `eligibility[i]` says whether request `i` can draft
/// this round. Eligible request indices keep request order and are sliced into batches of at most `max_seqs` streams (the
/// draft's `Draft::max_seqs`); ineligible requests stay `None` in the answer.
fn draft_batch_chunks(eligibility: &[bool], max_seqs: usize) -> Vec<Vec<usize>> {
    let max_seqs = max_seqs.max(1);
    let eligible: Vec<usize> = eligibility.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect();
    eligible.chunks(max_seqs).map(|c| c.to_vec()).collect()
}

/// Bytes of the KV part of one prefix-cache snapshot slot for prefixes of up to `cap_tokens`: `ceil(cap / 256)` pages of K and
/// of V for each of the 13 global layers (`kv_mode` records), and the whole 12-page BF16 ring of K and of V for each of the 39
/// sliding-window layers.
pub fn kv_snapshot_bytes(cfg: &MuseGlimmerConfig, kv_mode: KvMode, cap_tokens: usize) -> u64 {
    let cap_pages = (cap_tokens as u64).div_ceil(PAGE_TOKENS as u64);
    let global_page = kv_mode.page_bytes(cfg.kv_heads) as u64;
    let swa_page = KvFmt::Bf16.page_bytes(cfg.kv_heads) as u64;
    let global = cfg.global_nope_layers().len() as u64;
    let swa = cfg.sliding_window_layers().len() as u64;
    global * 2 * cap_pages * global_page + swa * 2 * SWA_RING_PAGES as u64 * swa_page
}

/// Bytes of the DFlash-2 draft's context ring in one snapshot slot: 5 layers x 2 (K, V) x 2,560 ring entries x 8 kv heads x
/// 128 dims x 2 B = 50 MiB (the draft ring's own `slot_ring_bytes`, [`DRAFTER_STATE_BYTES_PER_SLOT`]).
pub fn draft_ring_snapshot_bytes() -> u64 {
    DRAFTER_STATE_BYTES_PER_SLOT
}

/// Bytes of one prefix-cache snapshot slot: the target KV ([`kv_snapshot_bytes`]) plus, with a draft, the DFlash-2 context
/// ring ([`draft_ring_snapshot_bytes`]).
pub fn prefix_snapshot_bytes(cfg: &MuseGlimmerConfig, kv_mode: KvMode, cap_tokens: usize, with_draft: bool) -> u64 {
    let draft = if with_draft { draft_ring_snapshot_bytes() } else { 0 };
    kv_snapshot_bytes(cfg, kv_mode, cap_tokens) + draft
}

/// The namespace of the prefix cache's snapshots: they are interchangeable only between caches of one layout, dtype, cut size
/// and draft setting, so each of those is hashed in (FNV-1a over a tag and every field, little-endian: stable across runs).
pub fn namespace_of(cfg: &MuseGlimmerConfig, kv_mode: KvMode, cap_tokens: usize, with_draft: bool) -> u64 {
    let parts = [
        cfg.hidden as u64,
        cfg.heads as u64,
        cfg.kv_heads as u64,
        cfg.head_dim as u64,
        cfg.layers as u64,
        kv_mode.to_kv_fmt().code() as u64,
        cap_tokens as u64,
        with_draft as u64,
        PAGE_TOKENS as u64,
        SWA_RING_PAGES as u64,
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"muse_glimmer/prefix/v1" {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for p in parts {
        for b in p.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The speculative round in flight for one slot.
#[derive(Clone, Debug)]
struct Round {
    /// Absolute position of the round's first row.
    first: usize,
    /// The rows the round ran (`[last committed token, drafts..]`).
    tokens: Vec<u32>,
}

/// The prefix cache's device store: the snapshot arena and its bookkeeping.
struct PrefixStore {
    arena: DevBuf,
    /// Bytes of one snapshot slot ([`prefix_snapshot_bytes`]).
    snap_bytes: usize,
    /// Bytes of the KV part of a snapshot slot; the draft ring follows it.
    kv_bytes: usize,
    cap_tokens: usize,
    cap_pages: usize,
    /// Free snapshot slots, and for each one the prefix length it holds (`None` when free).
    free: Vec<u32>,
    len_of: Vec<Option<usize>>,
    caps: PrefixCaps,
}

/// One stream's draft-tree window verified by [`MuseGlimmerBackend::step_tree`] and awaiting its commit: the request's
/// slot, row offset in the pass's window rows, row count, parents and the root's absolute position.
struct TreePlan {
    slot: usize,
    first_position: usize,
    row0: usize,
    n: usize,
    parents: Vec<i32>,
}

pub struct MuseGlimmerBackend {
    pub model: MuseGlimmerModel,
    /// The slot of each request of the last `step`, in its order: where [`MuseGlimmerBackend::step_row`] finds a step row.
    last_slots: Vec<usize>,
    pub prefill_chunk: usize,
    /// Rows a prefill slice may run when the engine sets a limit (`Backend::set_prefill_row_limit`); `None`: `prefill_chunk`.
    row_limit: Option<usize>,
    last_error: Option<BackendError>,
    /// Per slot: the speculative round in flight since its last `step`.
    rounds: Vec<Option<Round>>,
    /// The prefix cache, when the backend was built with one.
    prefix: Option<PrefixStore>,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`).
    records: std::collections::BTreeMap<usize, RowRecords>,
    /// The tree windows verified by the last `step_tree`, by slot, until their `commit_path` (or release).
    tree_plans: std::collections::BTreeMap<usize, TreePlan>,
}

/// One copy between a device buffer and the snapshot arena, in the direction `to_arena` says.
fn move_bytes(
    arena: &mut DevBuf,
    arena_off: usize,
    buf: &mut DevBuf,
    buf_off: usize,
    bytes: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if to_arena {
        arena.copy_from_at(arena_off, buf, buf_off, bytes, st)
    } else {
        buf.copy_from_at(buf_off, arena, arena_off, bytes, st)
    }
}

/// The KV part of `slot` at `base` in `arena`: `pages = ceil(len / 256)` global KV pages per global layer (the layout reserves
/// `cap_pages` per plane, so every snapshot length has the same offsets), then the whole 12-page ring of each sliding layer.
#[allow(clippy::too_many_arguments)]
fn move_kv(
    state: &mut State,
    cfg: &MuseGlimmerConfig,
    slot: usize,
    len: usize,
    cap_pages: usize,
    arena: &mut DevBuf,
    base: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let global_page = state.kv_mode.page_bytes(cfg.kv_heads);
    let swa_page = KvFmt::Bf16.page_bytes(cfg.kv_heads);
    let pages = len.div_ceil(PAGE_TOKENS);
    if pages > cap_pages || slot >= state.slots {
        return Err(CudaError(1));
    }
    let n = pages * global_page;
    let global_slot = state.max_pages * global_page;
    let mut off = base;
    for g in 0..state.global_k.len() {
        move_bytes(arena, off, &mut state.global_k[g], slot * global_slot, n, to_arena, st)?;
        move_bytes(arena, off + cap_pages * global_page, &mut state.global_v[g], slot * global_slot, n, to_arena, st)?;
        off += 2 * cap_pages * global_page;
    }
    let swa_slot = SWA_RING_PAGES * swa_page;
    for s in 0..state.swa_k.len() {
        move_bytes(arena, off, &mut state.swa_k[s], slot * swa_slot, swa_slot, to_arena, st)?;
        move_bytes(arena, off + swa_slot, &mut state.swa_v[s], slot * swa_slot, swa_slot, to_arena, st)?;
        off += 2 * swa_slot;
    }
    Ok(())
}

/// The DFlash-2 draft context ring of `slot` (when a draft is attached): its whole `slot_ring_bytes` at `off`.
fn move_ring(
    dflash: &mut Option<MuseGlimmerDflash>,
    slot: usize,
    arena: &mut DevBuf,
    off: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    match dflash.as_mut() {
        Some(d) => d.draft.move_slot_ring(slot, arena, off, to_arena, st).map_err(|e| {
            eprintln!("muse_glimmer: prefix ring move of slot {slot}: {e}");
            CudaError(1)
        }),
        None => Ok(()),
    }
}

impl MuseGlimmerBackend {
    pub fn new(model: MuseGlimmerModel, prefill_chunk: usize) -> Self {
        let slots = model.state.slots;
        // A prefill slice is capped by the scratch's row count (and the family's prefill cap), so a backend built over a
        // 128-row scratch keeps 128-row slices while one over the prefill scratch takes full prefill chunks.
        let chunk_cap = PREFILL_CHUNK_CAP.min(model.piece_cap().max(1));
        Self {
            model,
            last_slots: Vec::new(),
            prefill_chunk: prefill_chunk.clamp(1, chunk_cap),
            row_limit: None,
            last_error: None,
            rounds: vec![None; slots],
            prefix: None,
            records: std::collections::BTreeMap::new(),
            tree_plans: std::collections::BTreeMap::new(),
        }
    }

    /// Give this backend a prefix cache of `slots` snapshots, each for prefixes of up to `cap_tokens` tokens: a whole number of
    /// pages, at most [`PREFIX_CAP_TOKENS`]. Refused by name otherwise, and for zero slots.
    pub fn with_prefix_cache(mut self, cfg: &MuseGlimmerConfig, slots: usize, cap_tokens: usize) -> Result<Self, String> {
        if slots == 0 {
            return Err("the prefix cache needs at least one snapshot slot".into());
        }
        if cap_tokens == 0 || cap_tokens % PAGE_TOKENS != 0 || cap_tokens > PREFIX_CAP_TOKENS {
            return Err(format!(
                "the prefix cache cap is {cap_tokens} tokens: it must be a whole number of {PAGE_TOKENS}-token pages, at most {PREFIX_CAP_TOKENS}"
            ));
        }
        let with_draft = self.model.has_dflash();
        let kv_mode = self.model.state.kv_mode;
        let st = &self.model.state;
        if st.global_k.len() != cfg.global_nope_layers().len() || st.swa_k.len() != cfg.sliding_window_layers().len() {
            return Err("the prefix cache layout does not match the state's layers".into());
        }
        let kv_bytes = kv_snapshot_bytes(cfg, kv_mode, cap_tokens) as usize;
        let ring = if with_draft { self.model.dflash.as_ref().map_or(0, |d| d.draft.slot_ring_bytes()) } else { 0 };
        if ring as u64 != if with_draft { draft_ring_snapshot_bytes() } else { 0 } {
            return Err(format!("the draft's context ring is {ring} bytes, the snapshot prices {}", draft_ring_snapshot_bytes()));
        }
        let snap_bytes = kv_bytes + ring;
        debug_assert_eq!(snap_bytes as u64, prefix_snapshot_bytes(cfg, kv_mode, cap_tokens, with_draft));
        let arena = DevBuf::zeroed_view(slots * snap_bytes)
            .map_err(|e| format!("the prefix cache arena ({slots} snapshots of {snap_bytes} bytes): {e}"))?;
        // the arena's zeroing is on the legacy default stream: land it before a snapshot copy on the model's stream can land
        gb_cuda::rt::device_sync().map_err(|e| format!("the prefix cache arena: {e}"))?;
        let budget = CacheBudget { snapshot_slots: slots, page_blocks: 0, snapshot_bytes: snap_bytes as u64, page_bytes: 0 };
        let caps = PrefixCaps { namespace: namespace_of(cfg, kv_mode, cap_tokens, with_draft), budget };
        self.prefix = Some(PrefixStore {
            arena,
            snap_bytes,
            kv_bytes,
            cap_tokens,
            cap_pages: cap_tokens / PAGE_TOKENS,
            free: (0..slots as u32).rev().collect(),
            len_of: vec![None; slots],
            caps,
        });
        Ok(self)
    }

    fn slice_rows(&self) -> usize {
        match self.row_limit {
            Some(n) => self.prefill_chunk.min(n.max(1)),
            None => self.prefill_chunk,
        }
    }

    /// The trunk graph cache's telemetry (same counters as `Backend::graph_counters`): `/metrics` exports them and
    /// `backend_caps` reports the backend as graph-counted.
    pub fn graph_telemetry(&self) -> GraphTelemetry {
        self.model.graph_telemetry()
    }

    fn latch(&mut self, msg: String, fatal: bool) {
        if self.last_error.is_none() {
            self.last_error = Some(if fatal { BackendError::fatal(msg) } else { BackendError::retryable(msg) });
        }
    }

    fn nan_row(candidates: usize) -> RowOutput {
        let k = candidates.max(1);
        RowOutput { ids: vec![0; k], values: vec![f32::NAN; k] }
    }

    /// One request as its own device pass (`all_rows` when the round has more than one row).
    fn step_one(&mut self, req: &RowRequest, candidates: usize) -> Vec<RowOutput> {
        let slot = req.slot;
        let first = req.first_position as usize;
        let n = req.tokens.len();
        self.rounds[slot] = if n > 1 { Some(Round { first, tokens: req.tokens.clone() }) } else { None };
        self.model.forget_rows(slot);
        self.model.host_rows.forget_from(slot, 1);
        let rows: Vec<(usize, usize, u32)> = req.tokens.iter().enumerate().map(|(i, &t)| (slot, first + i, t)).collect();
        let all_rows = n > 1;
        match self.model.forward_rows(&rows, candidates, all_rows) {
            Ok(outputs) => {
                if self.model.host_rows.watched(slot) {
                    let kept: Vec<(usize, usize, usize)> = (0..n).map(|i| (slot, i, if all_rows { i } else { 0 })).collect();
                    if let Err(e) = self.model.keep_step_rows(&kept) {
                        self.latch(format!("muse_glimmer step row stash slot={slot}: {e}"), true);
                    }
                }
                outputs
            }
            Err(e) => {
                self.model.forget_rows(slot);
                self.latch(format!("muse_glimmer step slot={slot}: {e}"), e.is_fatal());
                vec![Self::nan_row(candidates); n]
            }
        }
    }

    /// Snapshot `slot`, which holds exactly `len` tokens, into a free snapshot slot. `Ok(None)` when none is free.
    fn capture(&mut self, slot: usize, len: usize) -> Result<Option<Captured>, CudaError> {
        let Some(store) = self.prefix.as_mut() else { return Ok(None) };
        if len == 0 || len > store.cap_tokens {
            return Ok(None);
        }
        let Some(id) = store.free.pop() else { return Ok(None) };
        let base = id as usize * store.snap_bytes;
        let r = move_kv(
            &mut self.model.state,
            &self.model.cfg,
            slot,
            len,
            store.cap_pages,
            &mut store.arena,
            base,
            true,
            &self.model.stream,
        )
        .and_then(|()| {
            move_ring(&mut self.model.dflash, slot, &mut store.arena, base + store.kv_bytes, true, &self.model.stream)
        });
        if let Err(e) = r {
            store.free.push(id);
            return Err(e);
        }
        store.len_of[id as usize] = Some(len);
        Ok(Some(Captured { len, handle: PrefixHandle { snap: id, pages: Vec::new() } }))
    }

    /// Return a snapshot slot to the free list (an evicted entry, or a capture the engine discarded).
    fn free_snapshot(&mut self, snap: u32) {
        if let Some(store) = self.prefix.as_mut() {
            if let Some(l) = store.len_of.get_mut(snap as usize) {
                if l.take().is_some() {
                    store.free.push(snap);
                }
            }
        }
    }

    /// The full logits of row `row` of request `req` of the last `step` (softcapped), widened to f32.
    pub fn step_row(&mut self, req: usize, row: usize) -> Result<Vec<f32>, String> {
        let slot = *self.last_slots.get(req).ok_or_else(|| format!("no request {req} in the last step"))?;
        self.model.host_rows.get(slot, 1 + row)
    }

    /// The full logits of the last prompt row of `slot`'s finished prefill (kept only for a watched slot).
    pub fn prefill_row(&mut self, slot: usize) -> Result<Vec<f32>, String> {
        self.model.host_rows.get(slot, 0)
    }

    /// Host copies of logits rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.model.host_rows.copies()
    }

    /// One slice of a `prompt_logprobs` readout: a plain prefill slice run with every row emitting, then the records of the
    /// slice's rows from their logits. No snapshot is taken or restored; the last slice also returns the last row's logits.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<ScoreStep, String> {
        let n = prompt.len();
        if done >= n {
            return Err("empty or completed score slice".into());
        }
        if done == 0 {
            self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream).map_err(|e| format!("clear slot: {e}"))?;
        }
        self.rounds[slot] = None;
        // one device pass a slice (up to `MAX_ROWS`), so the scratch logits hold every row of it
        let end = (done + self.slice_rows().min(MAX_ROWS)).min(n);
        let rows: Vec<(usize, usize, u32)> = prompt[done..end].iter().enumerate().map(|(i, &t)| (slot, done + i, t)).collect();
        self.model.forward_rows(&rows, 1, true).map_err(|e| format!("readout pass at {done}: {e}"))?;
        self.model.commit(slot, end - done);
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or("no readout was begun in this slot")?;
        let row = self.model.pass_row_records(&chosen, rec, end == n).map_err(|e| format!("readout records: {e}"))?;
        Ok(ScoreStep { done: end, row, captured: Vec::new() })
    }
}

impl Backend for MuseGlimmerBackend {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit {
        self.row_limit = rows.map(|n| n.max(1));
        RowLimit::Applied
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn graph_counters(&self) -> GraphTelemetry {
        self.model.graph_telemetry()
    }

    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        gb_engine::FreePages::NotReported("muse_glimmer keeps prefix snapshots in their own arena; no KV page count")
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.model.quiesce().map_err(|e| format!("muse_glimmer quiesce: {e}"))
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.last_error.take()
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }

    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.model.host_rows.watch(slot, on);
    }

    fn full_row(&mut self, at: RowAt) -> FullRow {
        let got = match at {
            RowAt::Step { req, row } => self.step_row(req, row),
            RowAt::Prefill { slot } => self.prefill_row(slot),
        };
        match got {
            Ok(v) => FullRow::Row(v),
            Err(why) => {
                eprintln!("rexl3 event=full_row_unavailable family=muse_glimmer at={at:?} reason={why:?}");
                FullRow::Unsupported("muse_glimmer: this row is no longer held")
            }
        }
    }

    /// The teacher-forced readout (`prompt_logprobs`) only: last-row scoring is not served by this family.
    fn score_rows_supported(&self) -> bool {
        true
    }

    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.model.vocab_size())));
        }
    }

    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.remove(&slot)
    }

    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        if !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        self.score_slice_inner(slot, prompt, done).map_err(|e| {
            // a failed readout fails this request alone: its records go, the slot is released by the engine
            self.records.remove(&slot);
            BackendError::retryable(format!("muse_glimmer prompt readout of slot {slot}: {e}"))
        })
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_mm(slot, start, tokens, &[], candidates)
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        self.model.forget_rows(slot);
        if start == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        // Validate every image span against the prompt (placeholder ids, token counts, feature dtype) before any state runs.
        let feats = match mm_image_features(tokens, images) {
            Ok(f) => f,
            Err(e) => {
                self.latch(format!("muse_glimmer prefill_mm slot={slot}: {e}"), e.is_fatal());
                return Self::nan_row(candidates);
            }
        };
        let mut pos = start as usize;
        let end_all = start as usize + tokens.len();
        let has_draft = self.model.has_dflash();
        let mut last = Self::nan_row(candidates);
        for chunk in tokens.chunks(self.prefill_chunk) {
            let is_last = pos + chunk.len() == end_all;
            let rows: Vec<(usize, usize, u32)> = chunk.iter().enumerate().map(|(i, &t)| (slot, pos + i, t)).collect();
            let absorb = chunk_needs_draft_absorb(pos, pos + chunk.len(), end_all, has_draft, &[]);
            let splice = splice_for(images, &feats, pos, pos + chunk.len());
            match self.model.forward_rows_emit_mm(&rows, candidates, false, absorb, is_last, &splice) {
                Ok(mut rows_out) => {
                    self.model.commit(slot, chunk.len());
                    if is_last {
                        if let Some(r) = rows_out.pop() {
                            last = r;
                            if let Err(e) = self.model.keep_prompt_row(slot) {
                                self.latch(format!("muse_glimmer prompt row stash slot={slot}: {e}"), true);
                            }
                        }
                    }
                }
                Err(e) => {
                    self.latch(format!("muse_glimmer prefill slot={slot} pos={pos}: {e}"), e.is_fatal());
                    return Self::nan_row(candidates);
                }
            }
            pos += chunk.len();
        }
        last
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.model.forget_rows(slot);
        if done == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        let feats = match mm_image_features(prompt, images) {
            Ok(f) => f,
            Err(e) => {
                self.latch(format!("muse_glimmer prefill_slice slot={slot}: {e}"), e.is_fatal());
                return PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) };
            }
        };
        let rem = prompt.len().saturating_sub(done);
        let cap = self.slice_rows();
        let take = prefill_take(rem, cap, gb_cuda::exl3_linear::prefill_fp8_ok(), gb_cuda::exl3_linear::prefill_fp8_min_rows());
        let end = done + take;
        let chunk = &prompt[done..end];
        let rows: Vec<(usize, usize, u32)> = chunk.iter().enumerate().map(|(i, &t)| (slot, done + i, t)).collect();
        let splice = splice_for(images, &feats, done, end);
        let absorb = chunk_needs_draft_absorb(done, end, prompt.len(), self.model.has_dflash(), &[]);
        let emit = end == prompt.len();
        match self.model.forward_rows_emit_mm(&rows, candidates, false, absorb, emit, &splice) {
            Ok(mut rows_out) => {
                self.model.commit(slot, chunk.len());
                let row = if end == prompt.len() { rows_out.pop() } else { None };
                if row.is_some() {
                    if let Err(e) = self.model.keep_prompt_row(slot) {
                        self.latch(format!("muse_glimmer prompt row stash slot={slot}: {e}"), true);
                    }
                }
                PrefillStep { done: end, row }
            }
            Err(e) => {
                self.latch(format!("muse_glimmer prefill_slice slot={slot} done={done}: {e}"), e.is_fatal());
                PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) }
            }
        }
    }

    /// Several requests of a step: when every row fits one pass of at most [`MAX_ROWS`] rows, one combined pass runs them
    /// side by side (each row with its own `slot` and `pos`), else each request runs as its own pass. Every row's bits are
    /// the same either way.
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        if let Err(slot) = step_slots_distinct(reqs) {
            self.latch(format!("muse_glimmer batched step: slot {slot} appears twice in one batch"), true);
            return reqs.iter().map(|r| vec![Self::nan_row(candidates); r.tokens.len()]).collect();
        }
        self.last_slots.clear();
        self.last_slots.extend(reqs.iter().map(|r| r.slot));
        let total: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        let slots = self.model.state.slots;
        let max_ctx = self.model.state.max_ctx;
        let can_batch = reqs.len() > 1
            && total <= MAX_ROWS
            && reqs
                .iter()
                .all(|r| r.slot < slots && !r.tokens.is_empty() && (r.first_position as usize) + r.tokens.len() <= max_ctx);
        if !can_batch {
            return reqs.iter().map(|r| self.step_one(r, candidates)).collect();
        }
        // One combined pass: record each request's round, forget its watched step rows, run every row together.
        let mut rows: Vec<(usize, usize, u32)> = Vec::with_capacity(total);
        let mut span: Vec<(usize, usize, usize)> = Vec::with_capacity(reqs.len()); // (slot, row0, len)
        for r in reqs {
            let first = r.first_position as usize;
            let n = r.tokens.len();
            self.rounds[r.slot] = if n > 1 { Some(Round { first, tokens: r.tokens.clone() }) } else { None };
            self.model.host_rows.forget_from(r.slot, 1);
            span.push((r.slot, rows.len(), n));
            rows.extend(r.tokens.iter().enumerate().map(|(i, &t)| (r.slot, first + i, t)));
        }
        match self.model.forward_rows(&rows, candidates, true) {
            Ok(outputs) => {
                if self.model.host_rows.any() {
                    let kept: Vec<(usize, usize, usize)> =
                        span.iter().flat_map(|&(slot, row0, n)| (0..n).map(move |i| (slot, i, row0 + i))).collect();
                    if let Err(e) = self.model.keep_step_rows(&kept) {
                        self.latch(format!("muse_glimmer step row stash: {e}"), true);
                    }
                }
                self.model.batched_passes[reqs.len()] += 1;
                let mut out = Vec::with_capacity(reqs.len());
                let mut it = outputs.into_iter();
                for (_, _, n) in span {
                    out.push(it.by_ref().take(n).collect::<Vec<_>>());
                }
                out
            }
            Err(e) => {
                self.latch(format!("muse_glimmer batched step: {e}"), e.is_fatal());
                reqs.iter().map(|r| vec![Self::nan_row(candidates); r.tokens.len()]).collect()
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        let Some(round) = self.rounds.get_mut(slot).and_then(Option::take) else {
            self.model.commit(slot, keep);
            return;
        };
        match rollback_plan(round.tokens.len(), keep) {
            Err(msg) => {
                self.latch(format!("muse_glimmer commit slot={slot}: {msg}"), true);
                self.model.commit(slot, keep);
            }
            Ok(Rollback::Keep) => self.model.commit(slot, keep),
            Ok(Rollback::Truncate(n)) => {
                self.model.commit(slot, n);
                // the draft's context ring held every row of the round; the kept context ends at first + n
                if self.model.dflash.is_some() {
                    if let Some(abs) = self.model.state.dflash_absorbed.get_mut(slot) {
                        if round.first <= *abs {
                            *abs = round.first + n;
                        }
                    }
                }
            }
        }
    }

    fn release(&mut self, slot: usize) {
        self.rounds[slot] = None;
        self.records.remove(&slot);
        self.tree_plans.remove(&slot);
        self.model.host_rows.watch(slot, false);
        self.model.release(slot);
    }

    /// Draft-tree windows: enabled when the model allocated tree buffers (`MuseGlimmerModel::enable_trees`).
    fn supports_trees(&self) -> bool {
        self.model.trees_enabled()
    }

    /// One parallel tree window over every request's rows: each row's context is the committed prefix plus its own
    /// ancestors (the attention kernel reads ancestors from the node buffers by the row's path table; no sibling's keys
    /// are visible), so every node's candidates equal serial decoding of its root path. Every row emits.
    fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|q| vec![Self::nan_row(candidates); q.tokens.len()]).collect();
        if self.last_error.is_some() {
            return nans();
        }
        if !self.model.trees_enabled() {
            self.latch("muse_glimmer tree window: tree buffers are not enabled".into(), true);
            return nans();
        }
        self.last_slots.clear();
        self.last_slots.extend(reqs.iter().map(|r| r.slot));
        let mut tokens: Vec<u32> = Vec::new();
        let mut positions: Vec<usize> = Vec::new();
        let mut slots: Vec<usize> = Vec::new();
        let mut base: Vec<usize> = Vec::new();
        let mut paths: Vec<Vec<i32>> = Vec::new();
        let mut plans: Vec<TreePlan> = Vec::with_capacity(reqs.len());
        for r in reqs {
            let n = r.tokens.len();
            if n == 0 || r.parents.len() != n || r.slot >= self.model.state.slots {
                self.latch(format!("muse_glimmer tree window: invalid request (rows {n}, parents {})", r.parents.len()), true);
                return nans();
            }
            let row0 = tokens.len();
            let first = r.first_position as usize;
            let mut depth = vec![0usize; n];
            for i in 0..n {
                let p = r.parents[i];
                if i == 0 {
                    if p != -1 {
                        self.latch(format!("muse_glimmer tree window: root parent is {p}, not -1"), true);
                        return nans();
                    }
                } else {
                    if p < 0 || p as usize >= i {
                        self.latch(format!("muse_glimmer tree window: row {i} parent {p} is not an earlier row"), true);
                        return nans();
                    }
                    depth[i] = depth[p as usize] + 1;
                }
            }
            for i in 0..n {
                tokens.push(r.tokens[i]);
                positions.push(first + depth[i]);
                slots.push(r.slot);
                base.push(first);
                let mut pth = Vec::with_capacity(depth[i] + 1);
                let mut cur = i as i32;
                while cur >= 0 {
                    pth.push(row0 as i32 + cur);
                    cur = r.parents[cur as usize];
                }
                pth.reverse();
                paths.push(pth);
            }
            self.model.host_rows.forget_from(r.slot, 1);
            if r.slot < self.rounds.len() {
                self.rounds[r.slot] = None;
            }
            plans.push(TreePlan { slot: r.slot, first_position: first, row0, n, parents: r.parents.clone() });
        }
        match self.model.forward_tree_rows(&tokens, &positions, &slots, &base, &paths, candidates) {
            Ok(outputs) => {
                for p in plans {
                    self.tree_plans.insert(p.slot, p);
                }
                let total = outputs.len();
                if total != tokens.len() {
                    self.latch(format!("muse_glimmer tree window: {} rows for {} inputs", total, tokens.len()), true);
                    return nans();
                }
                let mut kept: Vec<(usize, usize, usize)> = Vec::new();
                let mut off = 0usize;
                for r in reqs {
                    if self.model.host_rows.watched(r.slot) {
                        for j in 0..r.tokens.len() {
                            kept.push((r.slot, j, off + j));
                        }
                    }
                    off += r.tokens.len();
                }
                if !kept.is_empty() {
                    if let Err(e) = self.model.keep_step_rows(&kept) {
                        self.latch(format!("muse_glimmer tree step row stash: {e}"), true);
                    }
                }
                let mut out = Vec::with_capacity(reqs.len());
                let mut it = outputs.into_iter();
                for r in reqs {
                    out.push(it.by_ref().take(r.tokens.len()).collect::<Vec<_>>());
                }
                out
            }
            Err(e) => {
                self.latch(format!("muse_glimmer tree window: {e}"), e.is_fatal());
                nans()
            }
        }
    }

    /// Commit the engine's accepted root path (row indices, root 0 first) of `slot`'s tree window: copy the accepted
    /// path's node K/V into the caches at its positions, absorb its taps and advance the committed length.
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        let Some(plan) = self.tree_plans.remove(&slot) else {
            if path.iter().enumerate().all(|(i, &r)| i == r) {
                self.model.commit(slot, path.len());
            } else {
                self.latch(format!("muse_glimmer tree commit slot={slot}: no tree round and not a chain path {path:?}"), true);
            }
            return;
        };
        let mut good = !path.is_empty() && path[0] == 0 && path.iter().all(|&r| r < plan.n);
        if good {
            for k in 1..path.len() {
                if path[k] == 0 || plan.parents[path[k]] != path[k - 1] as i32 {
                    good = false;
                    break;
                }
            }
        }
        if !good {
            self.latch(format!("muse_glimmer tree commit slot={slot}: not a root path of the tree: {path:?}"), true);
            return;
        }
        let rows: Vec<usize> = path.iter().map(|&r| plan.row0 + r).collect();
        if let Err(e) = self.model.commit_tree_path(slot, plan.first_position, &rows) {
            self.latch(format!("muse_glimmer tree commit slot={slot}: {e}"), true);
            return;
        }
        self.rounds[slot] = None;
    }

    /// [`Backend::commit_paths`]: every stream's accepted root path in one commit — one staging upload and one draft
    /// absorb (`fc` projection read once for all the paths) instead of one per stream. Paths are validated as in
    /// [`Backend::commit_path`]; a slot with no tree round falls back to the chain commit there.
    fn commit_paths(&mut self, items: &[(usize, Vec<usize>)]) {
        if items.len() <= 1 {
            for (slot, path) in items {
                self.commit_path(*slot, path);
            }
            return;
        }
        let mut batch: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(items.len());
        let mut fallback: Vec<(usize, Vec<usize>)> = Vec::new();
        for (slot, path) in items {
            let Some(plan) = self.tree_plans.remove(slot) else {
                fallback.push((*slot, path.clone()));
                continue;
            };
            let mut good = !path.is_empty() && path[0] == 0 && path.iter().all(|&r| r < plan.n);
            if good {
                for k in 1..path.len() {
                    if path[k] == 0 || plan.parents[path[k]] != path[k - 1] as i32 {
                        good = false;
                        break;
                    }
                }
            }
            if !good {
                self.latch(format!("muse_glimmer tree commit slot={slot}: not a root path of the tree: {path:?}"), true);
                continue;
            }
            let rows: Vec<usize> = path.iter().map(|&r| plan.row0 + r).collect();
            batch.push((*slot, plan.first_position, rows));
        }
        for (slot, path) in fallback {
            self.commit_path(slot, &path);
        }
        if batch.is_empty() {
            return;
        }
        match self.model.commit_tree_paths(&batch) {
            Ok(()) => {
                for (slot, _, _) in &batch {
                    self.rounds[*slot] = None;
                }
            }
            Err(e) => {
                let slots: Vec<usize> = batch.iter().map(|(s, _, _)| *s).collect();
                self.latch(format!("muse_glimmer tree commit slots={slots:?}: {e}"), true);
            }
        }
    }

    fn propose(&mut self, slot: usize, tokens: &[u32], sampling: &Sampling, max: usize) -> Option<Vec<u32>> {
        if !self.model.has_dflash() || tokens.is_empty() || max == 0 {
            return None;
        }
        let last_tok = *tokens.last()?;
        match self.model.propose_dflash(slot, last_tok, max, sampling) {
            Ok(opt) => opt,
            Err(e) => {
                self.latch(format!("muse_glimmer DFlash2 propose slot={slot}: {e}"), true);
                None
            }
        }
    }

    /// Drafts for every stream of a speculative round in one batched DFlash-2 pass (or one pass per slice of at most
    /// `Draft::max_seqs` <= 8 eligible streams when a wider round asks). Eligibility is checked per stream: an ask with
    /// no tokens, `max == 0`, an invalid slot, or a draft ring that does not cover its committed context
    /// (`dflash_absorbed < seq_lens[slot]`) gets `None` (leaving it to its own drafter) without disturbing the others.
    /// Every eligible stream passes its exact slot, anchor, `p = seq_lens[slot]`, sampler and adaptive-vocabulary coverage
    /// inside the batch, so its proposal is bit-identical to the serial `propose` path; the answer is in request order.
    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        if !self.model.has_dflash() {
            return out;
        }
        let eligibility: Vec<bool> =
            reqs.iter().map(|r| !r.tokens.is_empty() && r.max > 0 && self.model.dflash_ready(r.slot)).collect();
        let max_seqs = self.model.dflash_max_seqs();
        for chunk in draft_batch_chunks(&eligibility, max_seqs) {
            let asks: Vec<DflashAsk<'_>> = chunk
                .iter()
                .map(|&i| {
                    let r = &reqs[i];
                    DflashAsk {
                        slot: r.slot,
                        anchor: *r.tokens.last().expect("eligible requests have tokens"),
                        want: r.max,
                        sampling: r.sampling,
                    }
                })
                .collect();
            match self.model.propose_dflash_batch(&asks) {
                Ok(picked) => {
                    for (&i, got) in chunk.iter().zip(picked) {
                        if let Some(p) = got {
                            out[i] = Some(Proposal {
                                tokens: p.tokens,
                                conf: p.score,
                                margin: p.margin,
                                lattice: p.lattice,
                                ..Default::default()
                            });
                        }
                    }
                }
                Err(e) => {
                    self.latch(format!("muse_glimmer DFlash2 draft batch of {} stream(s): {e}", chunk.len()), true);
                    break;
                }
            }
        }
        out
    }

    // ---- the prefix cache (a region cache; see the module documentation)

    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(self.prefix.as_ref().map(|p| p.caps), "no prefix cache at this boot")
    }

    /// One arithmetic for every prompt length (every prompt row takes the same row-invariant attention kernels), so one path id.
    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| 0)
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.free.len())
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        let Some(store) = self.prefix.as_mut() else {
            return Err("this backend has no prefix cache".into());
        };
        let id = handle.snap as usize;
        if store.len_of.get(id).copied().flatten() != Some(len) {
            return Err(format!("prefix restore: snapshot {id} does not hold {len} tokens"));
        }
        let (base, kv_bytes, cap_pages) = (id * store.snap_bytes, store.kv_bytes, store.cap_pages);
        self.rounds[slot] = None;
        move_kv(&mut self.model.state, &self.model.cfg, slot, len, cap_pages, &mut store.arena, base, false, &self.model.stream)
            .and_then(|()| move_ring(&mut self.model.dflash, slot, &mut store.arena, base + kv_bytes, false, &self.model.stream))
            .map_err(|e| format!("prefix restore slot={slot}: {e}"))?;
        self.model.state.seq_lens[slot] = len;
        self.model.state.pending_rows[slot] = 0;
        self.model.state.dflash_absorbed[slot] = len;
        self.model.host_rows.forget(slot);
        Ok(())
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        self.free_snapshot(handle.snap);
    }

    /// Prefill one slice, taking a snapshot at each cut inside it. A cut is taken exactly: the slice is split there, so the
    /// prompt's bits are the same with or without cuts. A cut past the cap, or with no free snapshot slot, is skipped.
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        if self.prefix.is_none() {
            return CutStep { step: self.prefill_slice(slot, prompt, images, done, candidates), captured: Vec::new() };
        }
        self.model.forget_rows(slot);
        if done == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        let feats = match mm_image_features(prompt, images) {
            Ok(f) => f,
            Err(e) => {
                self.latch(format!("muse_glimmer prefill_slice_cuts slot={slot}: {e}"), e.is_fatal());
                return CutStep {
                    step: PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) },
                    captured: Vec::new(),
                };
            }
        };
        let end = (done + self.slice_rows()).min(prompt.len());
        let cap = self.prefix.as_ref().map_or(0, |p| p.cap_tokens);
        let has_draft = self.model.has_dflash();
        let snap_cuts: Vec<usize> = cuts.iter().copied().filter(|&c| c <= cap).collect();
        let mut stops: Vec<usize> = cuts.iter().copied().filter(|&c| c > done && c <= end).collect();
        stops.sort_unstable();
        stops.dedup();
        if stops.last() != Some(&end) {
            stops.push(end);
        }
        let mut captured: Vec<Captured> = Vec::new();
        let mut pos = done;
        let mut last_row: Option<RowOutput> = None;
        let have_cap = self.slice_rows();
        let (fp8_ok, fp8_min) = (gb_cuda::exl3_linear::prefill_fp8_ok(), gb_cuda::exl3_linear::prefill_fp8_min_rows());
        for stop in stops {
            // a segment between cuts takes the same decomposition `prefill_slice` uses: tails shorter than the FP8 prefill
            // arm run graphed <=MAX_ROWS decode chunks instead of the slow ungraphed fp16 pinned prefill; wider pieces run
            // whole up to the slice cap. Splits are bit-exact (every kernel is row invariant).
            while pos < stop {
                let rem = stop - pos;
                let take = prefill_take(rem, have_cap, fp8_ok, fp8_min);
                let chunk_end = pos + take;
                let seg = &prompt[pos..chunk_end];
                let rows: Vec<(usize, usize, u32)> = seg.iter().enumerate().map(|(i, &t)| (slot, pos + i, t)).collect();
                let absorb = chunk_needs_draft_absorb(pos, chunk_end, prompt.len(), has_draft, &snap_cuts);
                let emit = chunk_end == prompt.len();
                let splice = splice_for(images, &feats, pos, chunk_end);
                match self.model.forward_rows_emit_mm(&rows, candidates, false, absorb, emit, &splice) {
                    Ok(mut rows_out) => {
                        self.model.commit(slot, seg.len());
                        if emit {
                            last_row = rows_out.pop();
                            if last_row.is_some() {
                                // kept before a capture at the prompt's end runs
                                if let Err(e) = self.model.keep_prompt_row(slot) {
                                    self.latch(format!("muse_glimmer prompt row stash slot={slot}: {e}"), true);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        self.latch(format!("muse_glimmer prefill_slice_cuts slot={slot} pos={pos}: {e}"), e.is_fatal());
                        for c in captured.drain(..) {
                            self.free_snapshot(c.handle.snap);
                        }
                        return CutStep {
                            step: PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) },
                            captured: Vec::new(),
                        };
                    }
                }
                pos = chunk_end;
            }
            if stop <= cap && cuts.contains(&stop) {
                match self.capture(slot, stop) {
                    Ok(Some(c)) => captured.push(c),
                    Ok(None) => {}
                    Err(e) => self.latch(format!("muse_glimmer prefix capture slot={slot} len={stop}: {e}"), true),
                }
            }
        }
        let row = if end == prompt.len() { Some(last_row.unwrap_or_else(|| Self::nan_row(candidates))) } else { None };
        CutStep { step: PrefillStep { done: end, row }, captured }
    }
}

#[cfg(test)]
mod tests {
    use super::super::alloc::KvMode;
    use super::super::config::tests::real;
    use super::*;

    #[test]
    fn a_commit_keeps_a_prefix_of_the_round_and_refuses_zero_or_too_many() {
        assert_eq!(rollback_plan(1, 1), Ok(Rollback::Keep));
        assert_eq!(rollback_plan(8, 8), Ok(Rollback::Keep));
        assert_eq!(rollback_plan(8, 1), Ok(Rollback::Truncate(1)));
        assert_eq!(rollback_plan(8, 5), Ok(Rollback::Truncate(5)));
        for keep in 1..=8 {
            assert!(rollback_plan(8, keep).is_ok(), "keep {keep}");
        }
        assert!(rollback_plan(8, 0).unwrap_err().contains("keeps 0 of a 8-row round"));
        assert!(rollback_plan(8, 9).unwrap_err().contains("keeps 9 of a 8-row round"));
        assert!(rollback_plan(0, 0).is_err());
        assert!(rollback_plan(0, 1).is_err());
    }

    #[test]
    fn a_step_batch_refuses_duplicate_slots_before_touching_round_state() {
        let req = |slot: usize, n: usize| RowRequest { slot, tokens: vec![7; n], first_position: 0 };
        assert_eq!(step_slots_distinct(&[req(0, 1), req(1, 2), req(2, 1)]), Ok(()));
        assert_eq!(step_slots_distinct(&[req(0, 1), req(1, 1), req(0, 2)]), Err(0));
        assert_eq!(step_slots_distinct(&[req(3, 1), req(3, 1)]), Err(3));
        assert_eq!(step_slots_distinct(&[]), Ok(()));
    }

    #[test]
    fn draft_batch_chunks_map_mixed_eligibility_to_ordered_device_batches() {
        // Eligible indices 0, 2, 3, 6, 7, 8, 9, 10, 11: nine streams chunk as 8 + 1 at max_seqs 8.
        let eligibility = [true, false, true, true, false, false, true, true, true, true, true, true];
        assert_eq!(
            draft_batch_chunks(&eligibility, 8),
            vec![vec![0, 2, 3, 6, 7, 8, 9, 10], vec![11]],
            "ineligible indices stay None while eligible streams keep request order and chunk at max_seqs"
        );
        assert_eq!(draft_batch_chunks(&eligibility, 3), vec![vec![0, 2, 3], vec![6, 7, 8], vec![9, 10, 11]]);
        assert!(draft_batch_chunks(&[false, false, false], 8).is_empty());
        assert_eq!(draft_batch_chunks(&[true], 0), vec![vec![0]], "max_seqs is clamped to at least one");
        assert!(draft_batch_chunks(&[], 8).is_empty());
    }

    #[test]
    fn a_snapshot_prices_the_prefix_pages_the_rings_and_the_draft_ring() {
        let c = real();
        let cap = 262_144usize;
        let pages = (cap as u64).div_ceil(PAGE_TOKENS as u64);
        assert_eq!(pages, 1_024);
        let swa = 39u64 * 2 * SWA_RING_PAGES as u64 * 131_072;
        let bf16 = 13u64 * 2 * pages * 131_072;
        let q4 = 13u64 * 2 * pages * 34_816;
        assert_eq!(kv_snapshot_bytes(&c, KvMode::Bf16, cap), bf16 + swa);
        assert_eq!(kv_snapshot_bytes(&c, KvMode::Q4, cap), q4 + swa);
        assert_eq!(draft_ring_snapshot_bytes(), 5 * 2 * 2_560 * 8 * 128 * 2);
        assert_eq!(draft_ring_snapshot_bytes(), 52_428_800, "50 MiB");
        assert_eq!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, false), bf16 + swa);
        assert_eq!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true), bf16 + swa + 52_428_800);
        assert_eq!(prefix_snapshot_bytes(&c, KvMode::Q4, cap, true), q4 + swa + 52_428_800);
        // a shorter cap shrinks only the global pages (the rings and the draft ring are fixed)
        let half = prefix_snapshot_bytes(&c, KvMode::Q4, cap / 2, true);
        assert_eq!(half, 13 * 2 * (pages / 2) * 34_816 + swa + 52_428_800);
    }

    #[test]
    fn a_snapshot_namespace_separates_kv_dtypes_draft_settings_and_cap_sizes() {
        let c = real();
        let cap = 32_768;
        let base = namespace_of(&c, KvMode::Bf16, cap, false);
        assert_eq!(base, namespace_of(&c, KvMode::Bf16, cap, false), "stable");
        assert_ne!(base, namespace_of(&c, KvMode::Q4, cap, false), "kv dtype");
        assert_ne!(base, namespace_of(&c, KvMode::Bf16, cap, true), "draft on/off");
        assert_ne!(base, namespace_of(&c, KvMode::Bf16, 65_536, false), "cap size");
        // a mutated config keeps its own namespace
        let mut other = c.clone();
        other.heads += 1;
        assert_ne!(base, namespace_of(&other, KvMode::Bf16, cap, false));
    }

    #[test]
    fn prefill_take_decomposes_into_graphed_power_of_two_chunks_and_decode_tails() {
        // fp16 pinned arm (non-FP8 device): <= 256 uses fast <=128 decode; > 256 runs one rem.min(cap) pass
        assert_eq!(prefill_take(4051, 1024, false, 512), 1024);
        assert_eq!(prefill_take(979, 1024, false, 512), 979);
        assert_eq!(prefill_take(774, 1024, false, 512), 774);
        assert_eq!(prefill_take(257, 1024, false, 512), 257);
        assert_eq!(prefill_take(256, 1024, false, 512), 128);
        assert_eq!(prefill_take(170, 1024, false, 512), 128);
        assert_eq!(prefill_take(83, 1024, false, 512), 83);
        // fp8 prefill arm (GB10 sm_120/sm_121 and RTX 4090 sm_89): < 512 uses <=128 decode; >= 512 runs rem.min(cap)
        // in one pass so each 16.8 GB EXL3 weight dequant is amortized over as many rows as possible (splitting 627 ->
        // 512+115 or 3987 -> 2048+1024+512+403 regressed 627 from 3,205 -> 1,925 tok/s and 3987 from 3,661 -> 3,128 tok/s).
        assert_eq!(prefill_take(4051, 2048, true, 512), 2048);
        assert_eq!(prefill_take(3987, 2048, true, 512), 2048);
        assert_eq!(prefill_take(1939, 2048, true, 512), 1939);
        assert_eq!(prefill_take(2067, 2048, true, 512), 2048);
        assert_eq!(prefill_take(2069, 1024, true, 512), 1024);
        assert_eq!(prefill_take(1107, 2048, true, 512), 1107);
        assert_eq!(prefill_take(774, 1024, true, 512), 774);
        assert_eq!(prefill_take(627, 2048, true, 512), 627);
        assert_eq!(prefill_take(512, 1024, true, 512), 512);
        assert_eq!(prefill_take(2048, 512, true, 512), 512);
        assert_eq!(prefill_take(511, 1024, true, 512), 128);
        assert_eq!(prefill_take(262, 1024, true, 512), 128);
        assert_eq!(prefill_take(193, 1024, true, 512), 128);
        assert_eq!(prefill_take(170, 1024, true, 512), 128);
        assert_eq!(prefill_take(165, 1024, true, 512), 128);
        assert_eq!(prefill_take(83, 1024, true, 512), 83);
        assert_eq!(prefill_take(700, 300, true, 512), 300);
        // 3,987 rows = one graphed 2048 chunk + one 1939 chunk (2 weight reads, 3,661 tok/s on RTX 4090)
        let mut rem = 3987usize;
        let cap = 2048usize;
        let mut takes = Vec::new();
        while rem > 0 {
            let t = prefill_take(rem, cap, true, 512);
            takes.push(t);
            rem -= t;
        }
        assert_eq!(takes, vec![2048, 1939]);
    }

    #[test]
    fn draft_absorb_is_skipped_on_overwritten_early_chunks_and_kept_on_tail_and_snapshot_chunks() {
        let window = gb_cuda::dflash2::DraftCtxLayout::WINDOW;
        assert_eq!(window, 2048);
        // 8,192-token prompt in 2,048-row chunks, no snapshot cuts: only the last chunk (6,144..8,192) absorbs
        let prompt = 8192usize;
        for (start, end) in [(0, 2048), (2048, 4096), (4096, 6144)] {
            assert!(
                !chunk_needs_draft_absorb(start, end, prompt, true, &[]),
                "early chunk {start}..{end} lies outside the draft window and must skip"
            );
        }
        assert!(chunk_needs_draft_absorb(6144, 8192, prompt, true, &[]), "the tail chunk always absorbs");
        // any chunk overlapping the last 2,048 tokens (even a short tail) absorbs
        assert!(chunk_needs_draft_absorb(0, 128, 128, true, &[]), "a prompt shorter than the window absorbs it all");
        assert!(chunk_needs_draft_absorb(6000, 7000, prompt, true, &[]));
        assert!(chunk_needs_draft_absorb(7168, 8192, prompt, true, &[]));
        // snapshot point: a cut at 4,096 needs the window [2,048, 4,096) absorbed, earlier chunks still skip
        let prompt = 16384usize;
        let cuts = [4096usize];
        assert!(!chunk_needs_draft_absorb(0, 2048, prompt, true, &cuts), "before the snapshot window");
        assert!(chunk_needs_draft_absorb(2048, 4096, prompt, true, &cuts), "ends at the snapshot point");
        // a small chunk ending inside the snapshot's window still absorbs
        assert!(chunk_needs_draft_absorb(2048, 3072, prompt, true, &[4096]), "inside the snapshot window");
        assert!(chunk_needs_draft_absorb(3072, 4096, prompt, true, &[4096]));
        assert!(!chunk_needs_draft_absorb(7168, 12288, prompt, true, &[]), "still before the 16,384 prompt's tail");
        assert!(chunk_needs_draft_absorb(14336, 16384, prompt, true, &[]), "0-based tail of a 16,384 prompt");
        // no draft or an empty chunk never absorbs
        assert!(!chunk_needs_draft_absorb(6144, 8192, 8192, false, &[]));
        assert!(!chunk_needs_draft_absorb(6144, 6144, 8192, true, &[]));
    }

    #[test]
    fn mid_prompt_snapshot_on_a_10000_token_prompt_absorbs_its_window_and_the_tail_only() {
        let window = gb_cuda::dflash2::DraftCtxLayout::WINDOW;
        assert_eq!(window, 2048);
        let prompt = 10_000usize;
        let cuts = [4096usize];
        let chunk = 1024usize;
        let absorb_at = |start: usize| chunk_needs_draft_absorb(start, (start + chunk).min(prompt), prompt, true, &cuts);
        // chunks [0..2048) lie before the snapshot's [2048..4096) window and skip
        for start in [0usize, 1024] {
            assert!(!absorb_at(start), "chunk {start}..{} precedes the snapshot window", start + chunk);
        }
        // chunks [2048..3072) and [3072..4096) fill the snapshot's window and both absorb
        for start in [2048usize, 3072] {
            assert!(absorb_at(start), "chunk {start}..{} fills the snapshot window", start + chunk);
        }
        // chunks [4096..7168) are past the snapshot window and before the tail window [7952..10000) and skip
        for start in [4096usize, 5120, 6144] {
            assert!(!absorb_at(start), "chunk {start}..{} lies between snapshot and tail", start + chunk);
        }
        // chunks overlapping the tail window [7952..10000) absorb
        for start in [7168usize, 8192, 9216] {
            assert!(absorb_at(start), "chunk {start}..{} overlaps the tail window", (start + chunk).min(prompt));
        }
    }
}

/// Whether a prefill chunk spanning absolute positions `start..end` must run the DFlash-2 draft absorb. The draft's
/// context ring only reads its last [`DraftCtxLayout::WINDOW`](gb_cuda::dflash2::DraftCtxLayout::WINDOW) (`2,048`)
/// positions, so a chunk must absorb when it lies in the window ending at the prompt's end (`prompt_len`) or at any
/// prefix-cache snapshot point (`snapshot_points`); every earlier chunk skips the absorb, bit-exactly (the ring entries
/// it would write lie outside every window any draft round or snapshot ever reads). `has_draft == false` never absorbs.
pub fn chunk_needs_draft_absorb(start: usize, end: usize, prompt_len: usize, has_draft: bool, snapshot_points: &[usize]) -> bool {
    if !has_draft || end <= start {
        return false;
    }
    let window = gb_cuda::dflash2::DraftCtxLayout::WINDOW;
    let need = |c: usize| start < c && end > c.saturating_sub(window);
    snapshot_points.iter().copied().any(need) || need(prompt_len)
}

/// Pick one prefill slice's row count from `rem` remaining prompt tokens and `cap`:
/// - On the FP8 prefill arm (`sm_89` RTX 4090, `sm_120` / `sm_121` GB10), tails shorter than `fp8_min` (512: `Prose 170p`,
///   `Math 165p`, `SQL 193p`) stay on fast graphed `<= MAX_ROWS` decode passes (~75 ms), while wider chunks (`>= 512`)
///   take `rem.min(cap)` (with full `512`/`1024`/`2048` chunks graphed) so each 16.8 GB EXL3 weight dequant is amortized
///   over as many rows as possible (`3,205–3,661 tok/s` on RTX 4090, `1,238–1,361 tok/s` on GB10).
/// - On a device without that arm, short prompts (`rem <= 256`) stay on fast `<= MAX_ROWS` decode passes (~75 ms vs ~250 ms
///   ungraphed cublas), while anything `> 256` runs in one single `rem.min(cap)` pass.
pub(crate) fn prefill_take(rem: usize, cap: usize, fp8_ok: bool, fp8_min: usize) -> usize {
    if rem == 0 {
        return 0;
    }
    let min_prefill = if fp8_ok { fp8_min } else { 257 };
    if rem < min_prefill {
        rem.min(MAX_ROWS)
    } else {
        rem.min(cap)
    }
}
