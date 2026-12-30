//! `gb_engine::Backend` adapter for [`super::model::Lfm3Model`].
//!
//! * **Serial / batched decode / chain verify**: prefill pieces of at most `PIECE_ROWS` (4,096)
//!   rows, single- and batched multi-slot decode passes, and speculative chain verify rounds
//!   whose short-conv rollback is a zero-replay `conv7_rewind` (`Lfm3Model::commit_round`).
//! * **Exact tree verify** (`supports_trees() == true`): `step_tree` runs one tree window per
//!   request, all in one pass when they fit it, through the exact tree kernels (`conv7_tree`, mode-2 tree KV, path-table GQA);
//!   `commit_tree_path` folds the accepted root-to-leaf path into the committed conv state, KV
//!   caches and (with a drafter) the DFlash2 context ring.
//! * **DFlash2 multi-stream drafting**: `draft_batch` / `propose_batch_scored` drive the
//!   shared [`crate::draft::Draft`] at [`super::dflash2::GEOM`] over all ready streams in one
//!   round and pass through the captured selector [`crate::draft::Lattice`] for tree rounds.
//! * **Prefix cache**, one of two. A region cache (`with_prefix_cache`): each snapshot slot holds the 6
//!   full-attention KV layers' pages, the 5 sliding-window rings (whole 512-token rings), the
//!   13 short-conv states, and (when a drafter is loaded) its context ring. A pool-page cache
//!   (`with_pool_prefix_cache`, `--prefix-cache pool`): the KV layers' pages stay where they are and the
//!   snapshot holds references to them ([`super::pool`]), so only the rest is copied.

use super::alloc::SWA_RING_PAGES;
use super::config::Lfm3Config;
use super::memory::kv_plane_page_bytes;
use super::model::{head_layout, Lfm3Model, Round, UNDO_ROWS};
use crate::forward::PrefillPath;
use crate::head_rows::HeadRows;
use gb_cuda::rt::{CudaError, DevBuf};
use gb_engine::prefix::{CacheBudget, Captured, PrefixCaps, PrefixHandle};
use gb_engine::score::RowRecords;
use gb_engine::{
    Backend, BackendError, CutStep, FreePages, FullRow, FullRows, GraphTelemetry, ImageSpan, PrefillStep, PrefixStore, Proposal,
    ProposeRequest, RowAt, RowLimit, RowOutput, RowRequest, StepBudgetSource, TreeRequest,
};
use gb_sampling::Sampling;

/// The longest prefix a snapshot may hold (the text checkpoint's context window; VL is 128,000).
pub const PREFIX_CAP_TOKENS: usize = 262_144;
/// Tokens a KV page holds (the paged full-attention cache's page).
const PAGE: usize = 256;

/// What a chain verify round of `rows` rows does to its slot when the engine keeps `keep` of
/// `keep == rows`: nothing to undo. Otherwise the conv states are rewound with
/// `conv7_rewind` (zero replay); no KV copy is needed — the full-attention pages hold later
/// writes beyond `seq_len`, and the 512-token sliding ring's 256-token rollback margin covers a
/// verify round of at most [`UNDO_ROWS`] rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollback {
    Keep,
    Rewind(usize),
}

/// The rollback a round of `rows` rows needs when the engine keeps `keep` of them.
pub fn rollback_plan(rows: usize, keep: usize) -> Result<Rollback, String> {
    if keep == 0 || keep > rows {
        return Err(format!("commit keeps {keep} of a {rows}-row round (it must keep 1..={rows})"));
    }
    if rows > UNDO_ROWS {
        return Err(format!("a {rows}-row verify round exceeds the {UNDO_ROWS}-row undo window"));
    }
    Ok(if keep == rows { Rollback::Keep } else { Rollback::Rewind(keep) })
}

/// Bytes of the full-attention KV part of one snapshot slot for prefixes up to `cap_tokens`:
/// `ceil(cap / 256)` pages of K and of V for each of the 6 full-attention layers.
pub fn full_kv_snapshot_bytes(cfg: &Lfm3Config, cap_tokens: usize) -> u64 {
    let cap_pages = cap_tokens.div_ceil(PAGE) as u64;
    cfg.full_attn_count() as u64 * 2 * cap_pages * kv_plane_page_bytes(cfg)
}

/// Bytes of the 5 sliding-window rings in one snapshot slot: each layer's whole 2-page K ring and V ring.
pub fn swa_snapshot_bytes(cfg: &Lfm3Config) -> u64 {
    let cap_pages = SWA_RING_PAGES as u64;
    cfg.swa_count() as u64 * 2 * cap_pages * kv_plane_page_bytes(cfg)
}

/// Bytes of the 13 short-conv decode states in one snapshot slot: `13 x 6 x hidden x 2`.
pub fn conv_snapshot_bytes(cfg: &Lfm3Config) -> u64 {
    cfg.conv_count() as u64 * (cfg.conv_l_cache.saturating_sub(1)) as u64 * cfg.hidden as u64 * 2
}

/// Bytes of one prefix-cache snapshot slot: full-attention KV + sliding rings + conv states +
/// the drafter's whole context ring (`draft_ring` bytes).
pub fn prefix_snapshot_bytes(cfg: &Lfm3Config, cap_tokens: usize, draft_ring: u64) -> u64 {
    full_kv_snapshot_bytes(cfg, cap_tokens) + pool_snapshot_bytes(cfg, draft_ring)
}

/// Bytes of one snapshot slot of a pool-page cache: what every row rewrites, the sliding rings, the conv states and the drafter's
/// whole context ring. The full-attention pages are the pool's.
pub fn pool_snapshot_bytes(cfg: &Lfm3Config, draft_ring: u64) -> u64 {
    swa_snapshot_bytes(cfg) + conv_snapshot_bytes(cfg) + draft_ring
}

/// The namespace of the prefix cache's snapshots (FNV-1a over the layout and active prefill
/// arithmetic arm that make snapshots non-interchangeable).
pub fn namespace_of(cfg: &Lfm3Config, cap_tokens: usize, draft_ring: u64) -> u64 {
    namespace_of_with_fp8(cfg, cap_tokens, draft_ring, super::model::lfm3_prefill_fp8_enabled())
}

/// [`namespace_of`] with the E4M3 prefill switch passed explicitly (for unit testing both arms).
pub fn namespace_of_with_fp8(cfg: &Lfm3Config, cap_tokens: usize, draft_ring: u64, fp8_prefill: bool) -> u64 {
    let parts = [
        cfg.hidden as u64,
        cfg.layers as u64,
        cfg.heads as u64,
        cfg.kv_heads as u64,
        cfg.head_dim as u64,
        cfg.conv_l_cache as u64,
        cfg.sliding_window as u64,
        cap_tokens as u64,
        draft_ring,
        PAGE as u64,
        SWA_RING_PAGES as u64,
        fp8_prefill as u64,
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"lfm3/prefix/v1" {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for p in parts {
        for b in p.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The prefix cache's device store: one contiguous arena of snapshot slots.
struct PrefixSnapshotStore {
    arena: DevBuf,
    snap_bytes: usize,
    cap_tokens: usize,
    /// Pages of each full-attention plane a slot of the arena has room for; 0 for a pool-page cache, whose pages are not in it.
    cap_pages: usize,
    free: Vec<u32>,
    len_of: Vec<Option<usize>>,
    /// A pool-page cache: the pages of the KV pool each snapshot holds a reference to.
    held: Option<Vec<Vec<u32>>>,
    caps: PrefixCaps,
}

/// Copy `slot`'s snapshot parts to/from `arena` at `base` (`to_arena` = save, else restore),
/// walking every buffer in a fixed order: 6 full-attention K/V page runs (none with `cap_pages` 0:
/// the entry holds the pool's pages), 5 sliding-window
/// K/V rings, 13 short-conv states, then the (optional) DFlash2 context ring at the end.
#[allow(clippy::too_many_arguments)]
fn move_snapshot(
    model: &mut Lfm3Model,
    cfg: &Lfm3Config,
    slot: usize,
    len: usize,
    cap_pages: usize,
    arena: &mut DevBuf,
    base: usize,
    to_arena: bool,
) -> Result<(), CudaError> {
    let Lfm3Model { state, dflash, stream: st, .. } = model;
    let plane = kv_plane_page_bytes(cfg) as usize;
    let max_pages = state.max_pages;
    let pages = len.div_ceil(PAGE);
    let full_slot = max_pages * plane;
    let mut off = base;
    let mv = |arena: &mut DevBuf, buf: &mut DevBuf, src_off: usize, n: usize, off: usize| -> Result<(), CudaError> {
        if to_arena {
            arena.copy_from_at(off, buf, src_off, n, st)
        } else {
            buf.copy_from_at(src_off, arena, off, n, st)
        }
    };
    // 6 full-attention layers: K then V, cap_pages pages reserved per plane
    for fi in (0..cfg.full_attn_count()).filter(|_| cap_pages > 0) {
        let n = pages * plane;
        mv(arena, &mut state.full_k[fi], slot * full_slot, n, off)?;
        off += cap_pages * plane;
        mv(arena, &mut state.full_v[fi], slot * full_slot, n, off)?;
        off += cap_pages * plane;
    }
    // 5 sliding-window layers: whole ring (2 pages) of K then V
    let ring_slot = SWA_RING_PAGES * plane;
    for si in 0..cfg.swa_count() {
        mv(arena, &mut state.swa_k[si], slot * ring_slot, ring_slot, off)?;
        off += ring_slot;
        mv(arena, &mut state.swa_v[si], slot * ring_slot, ring_slot, off)?;
        off += ring_slot;
    }
    // 13 short-conv decode states: 6 rows of hidden BF16 each
    let conv_rows = cfg.conv_l_cache.saturating_sub(1);
    let conv_slot = conv_rows * cfg.hidden * 2;
    for ci in 0..cfg.conv_count() {
        mv(arena, &mut state.conv_state[ci], slot * conv_slot, conv_slot, off)?;
        off += conv_slot;
    }
    // optional DFlash2 context ring (the whole slot ring, position-indexed)
    if let Some(d) = dflash.as_mut() {
        let ring = d.draft.slot_ring_bytes();
        if off + ring > arena.bytes() {
            return Err(CudaError(1));
        }
        d.draft.move_slot_ring(slot, arena, off, to_arena, st).map_err(|_| CudaError(1))?;
    }
    Ok(())
}

/// `gb_engine::Backend` over [`Lfm3Model`].
pub struct Lfm3Backend {
    pub model: Lfm3Model,
    /// Rows per prefill slice (`prefill_chunk`).
    pub prefill_chunk: usize,
    last_error: Option<BackendError>,
    prefix: Option<PrefixSnapshotStore>,
    /// The compact records of the `prompt_logprobs` readouts in flight, by slot (`score_slice` appends, `take_score_records` takes).
    records: std::collections::BTreeMap<usize, RowRecords>,
    /// The full logits rows a penalised request may read (`Backend::full_row`).
    head_rows: HeadRows,
}

fn nan_row(candidates: usize) -> RowOutput {
    let k = candidates.clamp(1, 64);
    RowOutput { ids: vec![0; k], values: vec![f32::NAN; k] }
}

/// The slots named more than once in one step: a step may name each sequence slot once (two rows on one slot would
/// race its conv state and verify round), so a repeated slot is refused by name.
pub fn repeated_slots(slots: &[usize]) -> std::collections::BTreeSet<usize> {
    let mut seen = std::collections::BTreeSet::new();
    let mut dup = std::collections::BTreeSet::new();
    for &s in slots {
        if !seen.insert(s) {
            dup.insert(s);
        }
    }
    dup
}

impl Lfm3Backend {
    pub fn new(model: Lfm3Model, prefill_chunk: usize) -> Self {
        let head_rows = HeadRows::new(model.state.slots, head_layout(&model.cfg));
        Self {
            model,
            prefill_chunk: prefill_chunk.clamp(1, 4096),
            last_error: None,
            prefix: None,
            records: Default::default(),
            head_rows,
        }
    }

    /// Host copies of full logits rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.head_rows.copies()
    }

    /// Take the watched rows the next head pass of this step overwrites to the host ([`HeadRows::before_pass`]).
    fn before_pass(&mut self) -> Result<(), CudaError> {
        let Self { head_rows, model, .. } = self;
        head_rows.before_pass(|i| model.head_row(i))
    }

    /// Enable tree verification: allocate the tree buffers and the draft's selector lattice capture.
    pub fn with_trees(mut self) -> Result<Self, crate::error::ModelError> {
        self.model.enable_trees()?;
        Ok(self)
    }

    /// Give this backend a prefix cache of `slots` snapshots, each holding prefixes of up to
    /// `cap_tokens` tokens (whole 256-token pages, at most [`PREFIX_CAP_TOKENS`] and the model's
    /// context length).
    pub fn with_prefix_cache(self, cfg: &Lfm3Config, slots: usize, cap_tokens: usize) -> Result<Self, String> {
        if self.model.state.pool.is_some() {
            return Err("a prefix cache with pages of its own over a page pool".into());
        }
        let max_cap = cfg.max_position_embeddings.min(PREFIX_CAP_TOKENS);
        if cap_tokens == 0 || cap_tokens % PAGE != 0 || cap_tokens > max_cap {
            return Err(format!(
                "the prefix cache cap is {cap_tokens} tokens: it must be a whole number of {PAGE}-token pages and at most {max_cap}"
            ));
        }
        let snap_bytes = prefix_snapshot_bytes(cfg, cap_tokens, self.draft_ring());
        self.with_store(cfg, slots, cap_tokens, cap_tokens / PAGE, snap_bytes)
    }

    /// Give this backend a pool-page prefix cache of `slots` snapshots (`--prefix-cache pool`, [`super::pool`]): prefixes of up to the
    /// whole window, their full-attention pages held by reference in the pool the state was built with ([`super::alloc::State::alloc_pooled`]).
    pub fn with_pool_prefix_cache(self, cfg: &Lfm3Config, slots: usize) -> Result<Self, String> {
        if self.model.state.pool.is_none() {
            return Err("a pool-page prefix cache over slots that own their pages".into());
        }
        let (window, snap_bytes) = (self.model.state.max_pages * PAGE, pool_snapshot_bytes(cfg, self.draft_ring()));
        let mut b = self.with_store(cfg, slots, window, 0, snap_bytes)?;
        if let Some(store) = b.prefix.as_mut() {
            store.held = Some(vec![Vec::new(); slots]);
        }
        Ok(b)
    }

    /// Bytes of the drafter's context ring of one slot.
    fn draft_ring(&self) -> u64 {
        self.model.dflash.as_ref().map_or(0, |d| d.draft.slot_ring_bytes() as u64)
    }

    fn with_store(
        mut self,
        cfg: &Lfm3Config,
        slots: usize,
        cap_tokens: usize,
        cap_pages: usize,
        snap_bytes: u64,
    ) -> Result<Self, String> {
        if slots == 0 {
            return Err("the prefix cache needs at least one snapshot slot".into());
        }
        let snap_bytes = snap_bytes as usize;
        let arena = DevBuf::zeroed(slots * snap_bytes)
            .map_err(|e| format!("the prefix cache arena ({slots} snapshots of {snap_bytes} bytes): {e}"))?;
        // the arena's zeroing went on the legacy default stream: land it before a snapshot copy on the model's stream
        gb_cuda::rt::device_sync().map_err(|e| format!("the prefix cache arena: {e}"))?;
        // the bytes of a page matter to the index only where its entries hold pages
        let page_bytes = if cap_pages == 0 { super::memory::kv_page_bytes(cfg) } else { 0 };
        let budget = CacheBudget { snapshot_slots: slots, page_blocks: 0, snapshot_bytes: snap_bytes as u64, page_bytes };
        let caps = PrefixCaps { namespace: namespace_of(cfg, cap_tokens, self.draft_ring()), budget };
        self.prefix = Some(PrefixSnapshotStore {
            arena,
            snap_bytes,
            cap_tokens,
            cap_pages,
            free: (0..slots as u32).rev().collect(),
            len_of: vec![None; slots],
            held: None,
            caps,
        });
        Ok(self)
    }

    fn latch(&mut self, msg: String, fatal: bool) {
        if self.last_error.is_none() {
            self.last_error = Some(if fatal { BackendError::fatal(msg) } else { BackendError::retryable(msg) });
        }
    }

    fn slice_rows(&self) -> usize {
        self.prefill_chunk
    }

    /// Run a contiguous prefill segment `tokens` at `start_pos` in pieces of at most
    /// `model.piece_cap()` rows, returning the last row's candidates only when `want_logits`
    /// is set (the segment reaches the end of the prompt). Intermediate pieces skip the
    /// `lm_head`, top-k and host readback entirely and stay queued on the stream with no host
    /// bubble. `path` is [`PrefillPath::for_prompt`] of the whole prompt, so every piece of
    /// one prompt takes the same EXL3 path however the prompt is cut. The slot must already be
    /// cleared when `start_pos == 0` (the caller does that).
    #[allow(clippy::too_many_arguments)]
    fn run_segment(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        candidates: usize,
        want_logits: bool,
        path: PrefillPath,
    ) -> Result<Option<RowOutput>, CudaError> {
        let cap = self.model.piece_cap();
        self.head_rows.begin(0);
        let mut pos = start_pos;
        let mut last = None;
        let mut chunks = tokens.chunks(cap).peekable();
        while let Some(chunk) = chunks.next() {
            let last_chunk = chunks.peek().is_none();
            let emit = want_logits && last_chunk;
            let out = self.model.forward_prefill_piece_on_path(slot, pos, chunk, images, candidates, emit, path)?;
            self.model.state.seq_lens[slot] = pos + chunk.len();
            self.model.state.pending_rows[slot] = 0;
            if let Some(r) = out {
                let Self { head_rows, model, .. } = self;
                head_rows.prompt_ended(slot, || model.head_row(0))?;
                last = Some(r);
            }
            pos += chunk.len();
        }
        Ok(last)
    }

    /// One chain-verify request, request `req` of its step.
    fn step_verify(&mut self, req: usize, slot: usize, first: usize, tokens: &[u32], candidates: usize) -> Vec<RowOutput> {
        let rows = tokens.len();
        self.model.rounds[slot] = None;
        self.model.tree_rounds[slot] = None;
        match self.before_pass().and_then(|()| self.model.forward_serial(slot, first, tokens, &[], candidates, true, true)) {
            Ok(out) => {
                self.head_rows.wrote(req, slot, rows, 0);
                self.model.rounds[slot] = Some(Round { first, rows });
                self.model.state.pending_rows[slot] = rows;
                out
            }
            Err(e) => {
                self.latch(format!("lfm3 verify step slot={slot}: {e}"), e.is_fatal());
                vec![nan_row(candidates); rows]
            }
        }
    }

    /// One single decode request, request `req` of its step.
    fn step_single(&mut self, req: usize, slot: usize, first: usize, tok: u32, candidates: usize) -> Vec<RowOutput> {
        self.model.rounds[slot] = None;
        self.model.tree_rounds[slot] = None;
        match self.before_pass().and_then(|()| self.model.forward_serial(slot, first, &[tok], &[], candidates, false, false)) {
            Ok(out) => {
                self.head_rows.wrote(req, slot, 1, 0);
                self.model.state.pending_rows[slot] = 1;
                out
            }
            Err(e) => {
                self.latch(format!("lfm3 step slot={slot}: {e}"), e.is_fatal());
                vec![nan_row(candidates)]
            }
        }
    }

    /// Native DFlash2 drafts for every ready stream in one batched round (split into rounds of at most
    /// `Draft::max_seqs` sequences when the step carries more ready streams).
    fn native_drafts(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        let (want_cap, max_seqs) = match self.model.dflash.as_ref() {
            Some(d) => (d.block().saturating_sub(1), d.max_seqs().max(1)),
            None => return out,
        };
        if want_cap == 0 {
            return out;
        }
        let mut seen = std::collections::BTreeSet::new();
        let ready: Vec<usize> = reqs
            .iter()
            .filter(|r| !r.tokens.is_empty() && r.max > 0 && self.model.dflash_ready(r.slot))
            .map(|r| r.slot)
            .collect();
        let repeated = repeated_slots(&ready);
        let mut idxs: Vec<usize> = Vec::new();
        let mut dreqs: Vec<crate::draft::DraftReq<'_>> = Vec::new();
        for (i, r) in reqs.iter().enumerate() {
            if r.tokens.is_empty() || r.max == 0 || !self.model.dflash_ready(r.slot) {
                continue;
            }
            if !seen.insert(r.slot) && repeated.contains(&r.slot) {
                self.latch(format!("lfm3 DFlash2 drafting: slot {} appears twice in one batch", r.slot), false);
                continue;
            }
            let anchor = *r.tokens.last().unwrap();
            let p = self.model.state.seq_lens[r.slot];
            dreqs.push(crate::draft::DraftReq {
                anchor,
                slot: r.slot,
                p,
                sampling: r.sampling,
                want: r.max.min(want_cap),
                coverage: 1.0,
            });
            idxs.push(i);
        }
        if dreqs.is_empty() {
            return out;
        }
        // the draft takes at most `max_seqs` sequences a round: a step with more ready streams is drafted in rounds
        for (c, chunk) in idxs.chunks(max_seqs).enumerate() {
            let a = c * max_seqs;
            let b = a + chunk.len();
            match self.model.propose_dflash_reqs(&dreqs[a..b]) {
                Ok(picks) => {
                    for (&i, mut p) in chunk.iter().zip(picks) {
                        let max = reqs[i].max.min(want_cap);
                        p.tokens.truncate(max);
                        p.score.truncate(max);
                        p.margin.truncate(max);
                        out[i] = Some(Proposal {
                            tokens: p.tokens,
                            conf: p.score,
                            margin: p.margin,
                            lattice: p.lattice,
                            ..Default::default()
                        });
                    }
                }
                Err(e) => {
                    let fatal = e.is_fatal();
                    self.latch(format!("lfm3 DFlash2 drafting for {} sequences: {e}", chunk.len()), fatal);
                }
            }
        }
        out
    }

    /// Snapshot `slot` (exactly `len` tokens) into a free snapshot slot; `Ok(None)` when none is free.
    fn capture(&mut self, slot: usize, len: usize) -> Result<Option<Captured>, CudaError> {
        let Self { prefix, model, .. } = self;
        let Some(store) = prefix.as_mut() else { return Ok(None) };
        let Some(id) = store.free.pop() else { return Ok(None) };
        let base = id as usize * store.snap_bytes;
        let cap_pages = store.cap_pages;
        let cfg = model.cfg.clone();
        let r = move_snapshot(model, &cfg, slot, len, cap_pages, &mut store.arena, base, true).and_then(|()| {
            let (Some(held), Some(pool)) = (store.held.as_mut(), model.state.pool.as_mut()) else { return Ok(Vec::new()) };
            held[id as usize] = pool.retain(slot, len).map_err(|e| {
                eprintln!("lfm3: page pool: {e}");
                CudaError(1)
            })?;
            Ok(held[id as usize].clone())
        });
        match r {
            Ok(pages) => {
                store.len_of[id as usize] = Some(len);
                Ok(Some(Captured { len, handle: PrefixHandle { snap: id, pages } }))
            }
            Err(e) => {
                store.free.push(id);
                Err(e)
            }
        }
    }

    fn free_snapshot(&mut self, snap: u32) {
        let Self { prefix, model, .. } = self;
        if let Some(store) = prefix.as_mut() {
            if let Some(l) = store.len_of.get_mut(snap as usize) {
                if l.take().is_some() {
                    store.free.push(snap);
                    if let (Some(held), Some(pool)) = (store.held.as_mut(), model.state.pool.as_mut()) {
                        pool.release(&std::mem::take(&mut held[snap as usize]));
                    }
                }
            }
        }
    }

    /// Checks who holds which page of the pool: the slots and the snapshots ([`super::pool::PagePool::audit`]). For the tests.
    pub fn audit_pool(&self) -> Result<(), String> {
        let held = self.prefix.as_ref().and_then(|s| s.held.as_ref());
        match (self.model.state.pool.as_ref(), held) {
            (Some(pool), Some(held)) => pool.audit(held.iter().map(Vec::as_slice)),
            _ => Err("no page pool".into()),
        }
    }

    fn prefill_slice_at(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        if done == 0 {
            if let Err(e) = self.model.clear_slot(slot) {
                self.latch(format!("lfm3 prefill slot={slot}: clearing the slot: {e}"), true);
                return CutStep {
                    step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) },
                    captured: Vec::new(),
                };
            }
        }
        let end = (done + self.slice_rows()).min(prompt.len());
        let cap = self.prefix.as_ref().map_or(0, |p| p.cap_tokens);
        let mut stops: Vec<usize> = cuts.iter().copied().filter(|&c| c > done && c <= end).collect();
        stops.sort_unstable();
        stops.dedup();
        if stops.last() != Some(&end) {
            stops.push(end);
        }
        let mut captured: Vec<Captured> = Vec::new();
        let mut pos = done;
        let mut last_row: Option<RowOutput> = None;
        let path = PrefillPath::for_prompt(prompt.len());
        for stop in stops {
            let want = stop == prompt.len();
            match self.run_segment(slot, pos, &prompt[pos..stop], images, candidates, want, path) {
                Ok(row) => {
                    if want {
                        last_row = Some(row.unwrap_or_else(|| nan_row(candidates)));
                    }
                }
                Err(e) => {
                    self.latch(format!("lfm3 prefill slot={slot} pos={pos}: {e}"), e.is_fatal());
                    for c in captured.drain(..) {
                        self.free_snapshot(c.handle.snap);
                    }
                    return CutStep {
                        step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) },
                        captured: Vec::new(),
                    };
                }
            }
            pos = stop;
            if stop <= cap && cuts.contains(&stop) {
                match self.capture(slot, stop) {
                    Ok(Some(c)) => captured.push(c),
                    Ok(None) => {}
                    Err(e) => self.latch(format!("lfm3 prefix capture slot={slot} len={stop}: {e}"), true),
                }
            }
        }
        let row = if end == prompt.len() { Some(last_row.unwrap_or_else(|| nan_row(candidates))) } else { None };
        CutStep { step: PrefillStep { done: end, row }, captured }
    }
}

impl Backend for Lfm3Backend {
    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> RowLimit {
        RowLimit::Unsupported("lfm3 prefills in its own pieces of at most 4096 rows")
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.model.quiesce().map_err(|e| format!("lfm3 quiesce: {e}"))
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }

    fn full_row(&mut self, at: RowAt) -> FullRow {
        let got = match at {
            RowAt::Prefill { slot } => self.head_rows.prompt_row(slot),
            RowAt::Step { req, row } => {
                let Self { head_rows, model, .. } = self;
                head_rows.step_row(req, row, |i| model.head_row(i).map_err(|e| e.to_string()))
            }
        };
        crate::full_row::answer("lfm3", "lfm3: this row is not held", at, got)
    }

    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.head_rows.watch(slot, on);
    }

    /// The teacher-forced `prompt_logprobs` readout: every prompt row reduced on the device to its log-probability record, sliced
    /// at the logits buffer's row cap (`logit_cap`).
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

    fn score_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        _cuts: &[usize],
    ) -> Result<gb_engine::score::ScoreStep, BackendError> {
        if slot >= self.model.state.slots || !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        let n = prompt.len();
        if done >= n {
            return Err(BackendError::retryable("lfm3 score slice past the prompt"));
        }
        let end = (done + self.slice_rows().min(self.model.logit_cap())).min(n);
        if done == 0 {
            if let Err(e) = self.model.clear_slot(slot) {
                self.latch(format!("lfm3 score slice slot={slot}: clearing the slot: {e}"), true);
                return Err(self.last_error.clone().unwrap_or_else(gb_engine::score::unsupported_backend));
            }
        }
        self.head_rows.begin(0);
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let Self { model, records, .. } = self;
        let rec = records.get_mut(&slot).expect("checked above");
        let read = model
            .forward_row_records(slot, done, &prompt[done..end], &chosen, rec)
            .and_then(|()| (end == n).then(|| model.head_row(end - done - 1)).transpose());
        match read {
            Ok(row) => {
                self.model.state.seq_lens[slot] = end;
                self.model.state.pending_rows[slot] = 0;
                if let Some(r) = &row {
                    let _ = self.head_rows.prompt_ended(slot, || Ok::<_, std::convert::Infallible>(r.clone()));
                }
                Ok(gb_engine::score::ScoreStep { done: end, row, captured: Vec::new() })
            }
            Err(e) => {
                self.records.remove(&slot);
                self.latch(format!("lfm3 score slice slot={slot} done={done}: {e}"), e.is_fatal());
                Err(self.last_error.clone().unwrap_or_else(gb_engine::score::unsupported_backend))
            }
        }
    }

    fn supports_trees(&self) -> bool {
        // trees are built only when `with_trees` ran (`serve::trees_wanted`: a DFlash2 draft is loaded)
        self.model.trees_enabled()
    }

    fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        if !self.model.trees_enabled() {
            self.latch("lfm3 tree step: trees are not enabled (Lfm3Backend::with_trees)".into(), true);
            return reqs.iter().map(|r| vec![nan_row(candidates); r.tokens.len()]).collect();
        }
        let cap = self.model.tree_cap();
        let total: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        if total > cap {
            self.latch(format!("lfm3 tree step: {total} rows exceed the {cap}-row tree window"), false);
            return reqs.iter().map(|r| vec![nan_row(candidates); r.tokens.len()]).collect();
        }
        self.head_rows.begin(reqs.len());
        let slots = self.model.state.slots;
        // One tree request a step (the common round) cannot repeat a slot: skip the per-step sets and their heap.
        let repeated = if reqs.len() > 1 {
            let named: Vec<usize> = reqs.iter().filter(|r| !r.tokens.is_empty()).map(|r| r.slot).collect();
            repeated_slots(&named)
        } else {
            std::collections::BTreeSet::new()
        };
        let check_dup = !repeated.is_empty();
        let mut seen = std::collections::BTreeSet::new();
        // Fast batched multi-stream tree verify when >= 2 valid, distinct-slot requests fit in one window.
        let parents_valid = |parents: &[i32]| -> bool {
            parents.first() == Some(&-1) && parents[1..].iter().enumerate().all(|(i, &p)| p >= 0 && (p as usize) <= i)
        };
        let all_valid = reqs.len() >= 2
            && !check_dup
            && total > 0
            && total <= self.model.batch_tree_cap()
            && reqs.iter().all(|r| {
                !r.tokens.is_empty() && r.tokens.len() == r.parents.len() && r.slot < slots && parents_valid(&r.parents)
            });
        if all_valid {
            for r in reqs {
                self.model.tree_rounds[r.slot] = None;
            }
            let batch_reqs: Vec<(usize, usize, &[u32], &[i32])> =
                reqs.iter().map(|r| (r.slot, r.first_position as usize, r.tokens.as_slice(), r.parents.as_slice())).collect();
            match self.model.forward_tree_batch(&batch_reqs, candidates) {
                Ok(rows_out) => {
                    // one pass wrote every request's rows, each from the base row of its own window
                    for (i, r) in reqs.iter().enumerate() {
                        if let Some(at) = self.model.tree_rounds[r.slot].as_ref().map(|t| t.base_row) {
                            self.head_rows.wrote(i, r.slot, r.tokens.len(), at);
                        }
                    }
                    return rows_out;
                }
                Err(e) => {
                    self.latch(format!("lfm3 batched tree step ({} streams, {total} rows): {e}", reqs.len()), e.is_fatal());
                    return reqs.iter().map(|r| vec![nan_row(candidates); r.tokens.len()]).collect();
                }
            }
        }
        let mut out = Vec::with_capacity(reqs.len());
        let mut base = 0usize;
        for (i, req) in reqs.iter().enumerate() {
            let rows = req.tokens.len();
            if rows > 0 && req.slot < slots && check_dup && !seen.insert(req.slot) && repeated.contains(&req.slot) {
                // one window per slot: two requests on one slot would overwrite its tree round
                self.latch(format!("lfm3 tree step: slot {} appears twice in one step", req.slot), false);
                self.model.tree_rounds.get_mut(req.slot).map(|r| r.take());
                out.push(vec![nan_row(candidates); rows.max(1)]);
                base += rows;
                continue;
            }
            if rows == 0 || rows != req.parents.len() || req.slot >= slots || base + rows > cap {
                self.model.tree_rounds.get_mut(req.slot).map(|r| r.take());
                out.push(vec![nan_row(candidates); rows.max(1)]);
                base += rows;
                continue;
            }
            self.model.tree_rounds[req.slot] = None;
            let first = req.first_position as usize;
            let got = self
                .before_pass()
                .and_then(|()| self.model.forward_tree(req.slot, first, &req.tokens, &req.parents, candidates, base));
            match got {
                Ok(rows_out) => {
                    self.head_rows.wrote(i, req.slot, rows, 0);
                    out.push(rows_out);
                }
                Err(e) => {
                    self.latch(format!("lfm3 tree step slot={}: {e}", req.slot), e.is_fatal());
                    out.push(vec![nan_row(candidates); rows]);
                }
            }
            base += rows;
        }
        out
    }

    fn step_tree_verified(&mut self, reqs: &[TreeRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        assert_eq!(reqs.len(), greedy.len(), "step_tree_verified: flags and requests differ in length");
        let c = if !greedy.is_empty() && greedy.iter().all(|&g| g) { 1 } else { candidates };
        self.step_tree(reqs, c)
    }

    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        if let Err(e) = self.model.commit_tree_path(slot, path) {
            self.latch(format!("lfm3 tree commit slot={slot}: {e}"), true);
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if slot >= self.model.state.slots {
            return;
        }
        if let Err(e) = self.model.commit_round(slot, keep) {
            self.latch(format!("lfm3 commit slot={slot} keep={keep}: {e}"), true);
        }
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.last_error.take()
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_mm(slot, start, tokens, &[], candidates)
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if slot >= self.model.state.slots {
            return nan_row(candidates);
        }
        if start == 0 {
            if let Err(e) = self.model.clear_slot(slot) {
                self.latch(format!("lfm3 prefill slot={slot}: clearing the slot: {e}"), true);
                return nan_row(candidates);
            }
        } else {
            self.model.rounds[slot] = None;
            self.model.tree_rounds[slot] = None;
        }
        // `prefill_mm` carries the prompt from `start` to its end: its total length selects the EXL3 prefill path
        let path = PrefillPath::for_prompt(start as usize + tokens.len());
        match self.run_segment(slot, start as usize, tokens, images, candidates, true, path) {
            Ok(r) => r.unwrap_or_else(|| nan_row(candidates)),
            Err(e) => {
                self.latch(format!("lfm3 prefill slot={slot} pos={start}: {e}"), e.is_fatal());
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
        if slot >= self.model.state.slots {
            return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        }
        // a plain slice takes no snapshots; the cut-aware path is `prefill_slice_cuts`
        if done == 0 {
            if let Err(e) = self.model.clear_slot(slot) {
                self.latch(format!("lfm3 prefill_slice slot={slot}: clearing the slot: {e}"), true);
                return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
            }
        }
        let end = (done + self.slice_rows()).min(prompt.len());
        let want = end == prompt.len();
        let path = PrefillPath::for_prompt(prompt.len());
        match self.run_segment(slot, done, &prompt[done..end], images, candidates, want, path) {
            Ok(r) => {
                let row = if want { Some(r.unwrap_or_else(|| nan_row(candidates))) } else { None };
                PrefillStep { done: end, row }
            }
            Err(e) => {
                self.latch(format!("lfm3 prefill_slice slot={slot} done={done}: {e}"), e.is_fatal());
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
        if slot >= self.model.state.slots {
            return CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        if self.prefix.is_none() {
            return CutStep { step: self.prefill_slice(slot, prompt, images, done, candidates), captured: Vec::new() };
        }
        self.prefill_slice_at(slot, prompt, images, done, candidates, cuts)
    }

    fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        assert_eq!(reqs.len(), greedy.len(), "step_verified: flags and requests differ in length");
        let c = if !greedy.is_empty() && greedy.iter().all(|&g| g) { 1 } else { candidates };
        self.step(reqs, c)
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.head_rows.begin(reqs.len());
        let mut out: Vec<Vec<RowOutput>> = vec![Vec::new(); reqs.len()];
        let mut batched: Vec<usize> = Vec::new();
        // one request per slot a step: two rows on one slot would race its conv state and verify round
        let repeated = if reqs.len() > 1 {
            let named: Vec<usize> = reqs.iter().filter(|r| !r.tokens.is_empty()).map(|r| r.slot).collect();
            repeated_slots(&named)
        } else {
            std::collections::BTreeSet::new()
        };
        let check_dup = !repeated.is_empty();
        let mut seen = std::collections::BTreeSet::new();
        for (i, req) in reqs.iter().enumerate() {
            if req.tokens.is_empty() {
                continue;
            }
            let slot = req.slot;
            if slot >= self.model.state.slots {
                self.latch(format!("lfm3 step: slot {slot} out of range"), false);
                out[i] = vec![nan_row(candidates); req.tokens.len()];
                continue;
            }
            if check_dup && !seen.insert(slot) && repeated.contains(&slot) {
                self.latch(format!("lfm3 step: slot {slot} appears twice in one step"), false);
                out[i] = vec![nan_row(candidates); req.tokens.len()];
                continue;
            }
            let first = req.first_position as usize;
            if req.tokens.len() > 1 {
                if req.tokens.len() > UNDO_ROWS || req.tokens.len() > self.model.piece_cap() {
                    self.latch(
                        format!("lfm3 step slot={slot}: a {}-row verify round exceeds the undo window", req.tokens.len()),
                        true,
                    );
                    out[i] = vec![nan_row(candidates); req.tokens.len()];
                    continue;
                }
                out[i] = self.step_verify(i, slot, first, &req.tokens, candidates);
            } else {
                batched.push(i);
            }
        }
        if batched.len() >= 2 {
            let items: Vec<(usize, usize, u32)> =
                batched.iter().map(|&i| (reqs[i].slot, reqs[i].first_position as usize, reqs[i].tokens[0])).collect();
            for &i in &batched {
                let s = reqs[i].slot;
                self.model.rounds[s] = None;
                self.model.tree_rounds[s] = None;
            }
            match self.before_pass().and_then(|()| self.model.forward_batch_decode(&items, candidates)) {
                Ok(got) if got.len() == items.len() => {
                    for (row, (&i, r)) in batched.iter().zip(got).enumerate() {
                        self.head_rows.wrote(i, reqs[i].slot, 1, row);
                        out[i] = vec![r];
                    }
                }
                Ok(_) => {
                    self.latch("lfm3 batched decode: row count mismatch".into(), false);
                    for &i in &batched {
                        out[i] = vec![nan_row(candidates)];
                    }
                }
                Err(e) => {
                    self.latch(format!("lfm3 batched decode ({} rows): {e}", items.len()), e.is_fatal());
                    for &i in &batched {
                        out[i] = vec![nan_row(candidates)];
                    }
                }
            }
        } else if let Some(&i) = batched.first() {
            out[i] = self.step_single(i, reqs[i].slot, reqs[i].first_position as usize, reqs[i].tokens[0], candidates);
        }
        out
    }

    fn release(&mut self, slot: usize) {
        self.records.remove(&slot);
        self.model.release(slot);
    }

    fn propose(&mut self, slot: usize, tokens: &[u32], sampling: &Sampling, max: usize) -> Option<Vec<u32>> {
        if tokens.is_empty() || max == 0 {
            return None;
        }
        let last = *tokens.last()?;
        match self.model.propose_dflash(slot, last, max, sampling) {
            Ok(opt) => opt.map(|p| p.tokens),
            Err(e) => {
                let fatal = e.is_fatal();
                self.latch(format!("lfm3 DFlash2 propose slot={slot}: {e}"), fatal);
                None
            }
        }
    }

    fn propose_batch(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Vec<u32>>> {
        self.native_drafts(reqs).into_iter().map(|o| o.map(|p| p.tokens)).collect()
    }

    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        self.native_drafts(reqs)
    }

    fn draft_batch(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        self.native_drafts(reqs)
    }

    fn graph_counters(&self) -> GraphTelemetry {
        GraphTelemetry::Counted(self.model.graph_counters())
    }

    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::from_caps(self.prefix.as_ref().map(|p| p.caps), "no prefix cache at this boot")
    }

    /// Prompts above 128 tokens prefill on the pinned GEMM (path 1); a prompt of 128 or fewer runs the decode kernels, whose state
    /// no longer prompt may resume from, so it is not cached at all.
    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.prefix.as_ref()?;
        (PrefillPath::for_prompt(total) == PrefillPath::Tiled).then_some(1)
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.free.len())
    }

    fn prefix_free_pages(&self) -> FreePages {
        FreePages::NotReported("lfm3 prefix snapshots own a contiguous arena, or hold the KV pool's pages")
    }

    fn prefix_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        self.prefix.as_ref().filter(|p| p.held.is_some()).and(self.model.state.pool.as_ref()).map(|p| p.room())
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        let Self { prefix, model, .. } = self;
        let Some(store) = prefix.as_mut() else {
            return Err("this backend has no prefix cache".into());
        };
        let id = handle.snap as usize;
        if slot >= model.state.slots || store.len_of.get(id).copied().flatten() != Some(len) {
            return Err(format!("prefix restore: snapshot {id} does not hold {len} tokens"));
        }
        model.rounds[slot] = None;
        model.tree_rounds[slot] = None;
        let base = id * store.snap_bytes;
        let cap_pages = store.cap_pages;
        let cfg = model.cfg.clone();
        let shared = match &store.held {
            Some(held) => model.adopt_pages(slot, &held[id], len),
            None => Ok(()),
        };
        let done = shared.and_then(|()| {
            move_snapshot(model, &cfg, slot, len, cap_pages, &mut store.arena, base, false).map_err(|e| e.to_string())
        });
        if let Err(e) = done {
            // the engine reads the prompt from its start instead: nothing of the entry may stay in the slot
            let _ = model.clear_slot(slot);
            return Err(format!("prefix restore slot={slot}: {e}"));
        }
        model.state.seq_lens[slot] = len;
        model.state.pending_rows[slot] = 0;
        model.state.dflash_absorbed[slot] = len;
        Ok(())
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        self.free_snapshot(handle.snap);
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::*;

    #[test]
    fn rollback_plan_keeps_or_rewinds_and_refuses_bad_keeps() {
        assert_eq!(rollback_plan(8, 8), Ok(Rollback::Keep));
        assert_eq!(rollback_plan(8, 3), Ok(Rollback::Rewind(3)));
        assert_eq!(rollback_plan(1, 1), Ok(Rollback::Keep));
        assert!(rollback_plan(8, 0).is_err());
        assert!(rollback_plan(8, 9).is_err());
        assert!(rollback_plan(UNDO_ROWS + 1, 1).is_err());
    }

    #[test]
    fn a_step_refuses_a_repeated_slot_and_the_draft_rounds_are_chunked() {
        assert_eq!(repeated_slots(&[0, 1, 2]), std::collections::BTreeSet::new());
        assert_eq!(repeated_slots(&[0, 1, 0]), [0].into_iter().collect());
        assert_eq!(repeated_slots(&[2, 2, 2, 1]), [2].into_iter().collect());
        assert_eq!(repeated_slots(&[0, 1, 0, 1]), [0, 1].into_iter().collect());
        assert_eq!(repeated_slots(&[]), std::collections::BTreeSet::new());
        assert_eq!(crate::draft::MAX_DRAFT_SEQS, 16);
        // LFM3's DFlash2 block is 16 rows, so a drafted round carries at most 128 / 16 = 8 sequences: a step with more
        // ready streams must be drafted in rounds of that size instead of erroring out of `propose_batch`
        assert_eq!(128 / super::super::dflash2::GEOM.block_size, 8);
        let src = include_str!("backend.rs");
        assert!(src.contains("appears twice in one step"), "step and step_tree latch a repeated slot");
        assert!(src.contains("appears twice in one batch"), "native_drafts latches a repeated slot");
        assert!(src.contains("idxs.chunks(max_seqs)"), "native_drafts chunks its requests by Draft::max_seqs");
        assert!(src.contains("d.max_seqs().max(1)"));
    }

    #[test]
    fn prefill_segments_emit_logits_only_on_the_final_piece_and_pick_path_by_prompt_len() {
        use crate::forward::PrefillPath;
        assert_eq!(PrefillPath::for_prompt(64), PrefillPath::Gemv);
        assert_eq!(PrefillPath::for_prompt(128), PrefillPath::Gemv);
        assert_eq!(PrefillPath::for_prompt(129), PrefillPath::Tiled, "the whole prompt, never the piece");
        let src = include_str!("backend.rs");
        assert!(src.contains("let emit = want_logits && last_chunk;"));
        assert!(src.contains("forward_prefill_piece_on_path"));
        assert!(src.contains("let path = PrefillPath::for_prompt(prompt.len());"));
        assert!(src.contains("let path = PrefillPath::for_prompt(start as usize + tokens.len());"));
    }

    #[test]
    fn the_prefix_snapshot_sizes_are_the_bf16_layout() {
        let c = real();
        // 6 full-attention layers x 2 (K,V) x 16 pages (4096 tokens) x 262,144 bytes/page
        assert_eq!(full_kv_snapshot_bytes(&c, 4096), 6 * 2 * 16 * 262_144);
        // 5 sliding layers x 2 x 2 pages x 262,144
        assert_eq!(swa_snapshot_bytes(&c), 5 * 2 * 2 * 262_144);
        // 13 conv layers x 6 rows x 2048 x 2
        assert_eq!(conv_snapshot_bytes(&c), 13 * 6 * 2048 * 2);
        assert_eq!(conv_snapshot_bytes(&c), 319_488);
        // no drafter: full + swa + conv
        let no_draft = prefix_snapshot_bytes(&c, 4096, 0);
        assert_eq!(no_draft, 50_331_648 + 5_242_880 + 319_488);
        assert_eq!(no_draft, 55_894_016);
        // a 256-page (65536-token) overlap-free cap adds pages to the full-attention part only
        assert_eq!(prefix_snapshot_bytes(&c, 8192, 0) - no_draft, 6 * 2 * 16 * 262_144);
        // the VL trunk has the same geometry
        assert_eq!(prefix_snapshot_bytes(&real_vl(), 4096, 0), no_draft);
        // a drafter ring adds its whole slot ring per snapshot
        let ring = 340_787_200u64;
        assert_eq!(prefix_snapshot_bytes(&c, 4096, ring), no_draft + ring);
    }

    #[test]
    fn the_namespace_binds_layout_and_cap_and_is_stable() {
        let c = real();
        let a = namespace_of(&c, 4096, 0);
        assert_eq!(a, namespace_of(&c, 4096, 0));
        assert_ne!(a, namespace_of(&c, 8192, 0));
        assert_ne!(a, namespace_of(&c, 4096, 1));
        // the VL text trunk has the same geometry: same namespace at the same cap, different at its own 128,000 cap
        assert_eq!(a, namespace_of(&real_vl(), 4096, 0));
        assert_ne!(a, namespace_of(&real_vl(), 128_000, 0));
        // switching between exact FP16 and opt-in E4M3 FP8 prefill separates prefix-cache namespaces
        assert_ne!(namespace_of_with_fp8(&c, 4096, 0, false), namespace_of_with_fp8(&c, 4096, 0, true));
    }
}
