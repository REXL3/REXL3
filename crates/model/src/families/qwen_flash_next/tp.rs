//! The lockstep runtime of the two-node Qwen3.8-Flash-Next engine: [`crate::lockstep`] instantiated for this family (the porting checklist
//! of `docs/CLUSTER_FAMILY_PORTING.md` 3, worked for this family in its section 4). The protocol, the leader, the follower loop, the boot
//! and the failure model are the neutral module's; what is here is this family's:
//!
//! * [`FnCall`]: the commands beyond the core calls. A prompt chunk travels as [`FnCall::Prefill`] with its prefill path (chosen from the
//!   prompt's TOTAL length, which a follower cannot see in a chunk); the device-gather window as [`FnCall::WindowDv`]; the prefix cache's
//!   slice with its cuts, restore, release and the arena's creation as [`FnCall::CachedSlice`], [`FnCall::Restore`], [`FnCall::Release`]
//!   and [`FnCall::EnableSnapshots`].
//! * [`FnFacts`]: the boot facts the ranks must agree on: every environment switch that shapes the call stream or the arithmetic
//!   ([`super::model::arithmetic_switches`]), the effective graphs setting of a rank, the speculative mode and the prefix cache request.
//! * [`FnRt`]: the adapter a follower runs (it owns the follower's snapshot arena, which rank 0's backend owns on its side), and the
//!   leader's implementation of [`FlashNextRuntime`] over it, so the backend is the same code on one node and on rank 0 of a group.
//!
//! **Determinism.** Every number a call produces is a function of the weights and of the call's arguments: the batch, the path, the
//! candidate count, the keep counts, the slice's prompt span and cuts. Host state that is not in the stream is carried: the PLE stage's
//! token history after a restore is rebuilt from the slice's own prompt span (`prefix::slice_with_cuts` does it from the tokens the call
//! carries). The snapshot arena and the KV page tables are allocated by the same calls in the same order on every rank, so a snapshot's
//! handle (its arena slot and pages) is the same on every rank; the slice's digest includes it, so ranks that ever disagree lose the group by
//! name instead of restoring different state.
//!
//! **The DFlash2 draft runs on rank 0 only.** Its taps are copies of the residual streams, which every rank holds bit for bit (only the
//! routed experts are split, and their exchange makes every rank's MoE output one node's); its head is the target's whole `lm_head`, which
//! every rank holds. So rank 0 drafts from its own state, nothing of the draft crosses the wire, and the drafts enter the verify window
//! (a core call) like any others. A follower has no draft (its `set_dflash_from` and the draft's bookkeeping are no-ops there).
//!
//! **Not built for a group:** the MTP head (its prompt chunks run the fused CoopMK experts, which have no pairs stage): a group boots with
//! `--draft`, and [`FlashNextModel::enable_tp`] refuses a model with the head.

use super::backend::FlashNextRuntime;
use super::model::{DflashAsk, PLE_RING};
use super::prefix::{SliceRequest, SliceResult, SnapshotArena};
use crate::error::ModelError;
use crate::forward::{Candidates, PrefillPath};
use crate::lockstep::{self, CallReply, Dec, Enc, WireError};
use crate::rows::RowBatch;
use gb_engine::prefix::PrefixHandle;
use gb_sched::prefix::CacheBudget;

pub use crate::lockstep::{FollowerExit, TpTimeouts};

/// A message of the protocol at this family's call type.
pub type Msg = lockstep::Msg<FnCall>;
/// The boot gate at this family's facts.
pub type BootGate = lockstep::BootGate<FnCall>;
/// A connection between two ranks of a group.
pub type Link = lockstep::Link<FnCall>;
/// The collective's bootstrap over the links of a group.
pub type Rendezvous<'a> = lockstep::Rendezvous<'a, FnCall>;
/// The leader's runtime: rank 0's model with every state-changing call forwarded.
pub type TpLeader<R> = lockstep::TpLeader<FnRt<R>>;

/// The kinds of this family's commands (32..=127, outside [`lockstep::CORE_KINDS`]).
pub const K_PREFILL: u8 = 32;
pub const K_WINDOW_DV: u8 = 33;
pub const K_CACHED_SLICE: u8 = 34;
pub const K_RESTORE: u8 = 35;
pub const K_RELEASE: u8 = 36;
pub const K_ENABLE_SNAPSHOTS: u8 = 37;

/// The commands of the Flash-Next family beyond the core calls.
#[derive(Clone, Debug, PartialEq)]
pub enum FnCall {
    /// [`FlashNextRuntime::prefill_chunk`] on the path of the prompt's total (`tiled`: [`PrefillPath::Tiled`], else GEMV).
    Prefill { batch: RowBatch, tiled: bool, want: Option<u32> },
    /// [`FlashNextRuntime::window_candidates_dv`].
    WindowDv { batch: RowBatch, count: u32 },
    /// [`FlashNextRuntime::cached_slice`]: one slice of a prompt of `prompt_len` tokens from `done`, with the tokens it reads (`span` from
    /// position `span_at`: the PLE history before `done` and the slice itself), its `cuts` and its `chunk`.
    CachedSlice {
        slot: u32,
        prompt_len: u64,
        span_at: u64,
        span: Vec<u32>,
        done: u64,
        candidates: u32,
        cuts: Vec<u64>,
        chunk: u64,
    },
    /// [`FlashNextRuntime::restore_snapshot`] of the handle `(snap, pages)` at `len` into `slot`.
    Restore { slot: u32, snap: u32, pages: Vec<u32>, len: u64 },
    /// [`FlashNextRuntime::release_snapshot`] of the handle `(snap, pages)`.
    Release { snap: u32, pages: Vec<u32> },
    /// [`FlashNextRuntime::new_arena`] at rank 0's budget (answered with the arena's bytes, compared like any call).
    EnableSnapshots { snapshot_slots: u64, page_blocks: u64, snapshot_bytes: u64, page_bytes: u64 },
}

/// What the Flash-Next ranks must agree on beyond the shared geometry: refused by name at the Hello, before any weight is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnFacts {
    /// The arithmetic switches, by name, as the model reads them ([`super::model::arithmetic_switches`]).
    pub switches: Vec<(String, bool)>,
    /// Whether this rank captures its windows into graphs (the switches and its communicator, [`super::model::rank_graphs`]).
    pub graphs: bool,
    /// `--spec` as the rank was started with.
    pub spec: String,
    /// `--prefix-cache` / `--prefix-cache-mib` as the rank was asked.
    pub cache_request: String,
    /// The collective policy (`REXL3_TP_COLLECTIVE`, `tp_comm::collective_fingerprint`): a ring on one rank and a one-shot on the other
    /// would each wait for a collective the other never issues.
    pub collective: String,
}

impl FnFacts {
    /// This process's facts: `graphs` is the rank's effective setting (its communicator decides part of it).
    pub fn of(o: &crate::serve::ServeOptions, graphs: bool) -> FnFacts {
        FnFacts {
            switches: super::model::arithmetic_switches().into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            graphs,
            spec: format!("{}", o.spec),
            cache_request: format!("{:?}", o.prefix_cache),
            collective: crate::families::nemotron_h_omni::tp_comm::collective_fingerprint(),
        }
    }
}

fn enc_handle(e: &mut Enc, snap: u32, pages: &[u32]) {
    e.u32(snap);
    e.u32s(pages);
}

impl lockstep::FamilyCall for FnCall {
    type Facts = FnFacts;

    fn kind(&self) -> u8 {
        match self {
            FnCall::Prefill { .. } => K_PREFILL,
            FnCall::WindowDv { .. } => K_WINDOW_DV,
            FnCall::CachedSlice { .. } => K_CACHED_SLICE,
            FnCall::Restore { .. } => K_RESTORE,
            FnCall::Release { .. } => K_RELEASE,
            FnCall::EnableSnapshots { .. } => K_ENABLE_SNAPSHOTS,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            FnCall::Prefill { .. } => "prefill",
            FnCall::WindowDv { .. } => "window_dv",
            FnCall::CachedSlice { .. } => "cached_slice",
            FnCall::Restore { .. } => "restore_snapshot",
            FnCall::Release { .. } => "release_snapshot",
            FnCall::EnableSnapshots { .. } => "enable_snapshots",
        }
    }

    fn counts_as_prefill(&self) -> bool {
        matches!(self, FnCall::Prefill { .. } | FnCall::CachedSlice { .. })
    }

    fn encode(&self, e: &mut Enc) {
        match self {
            FnCall::Prefill { batch, tiled, want } => {
                lockstep::enc_batch(e, batch);
                e.bool(*tiled);
                e.opt_u32(*want);
            }
            FnCall::WindowDv { batch, count } => {
                lockstep::enc_batch(e, batch);
                e.u32(*count);
            }
            FnCall::CachedSlice { slot, prompt_len, span_at, span, done, candidates, cuts, chunk } => {
                e.u32(*slot);
                e.u64(*prompt_len);
                e.u64(*span_at);
                e.u32s(span);
                e.u64(*done);
                e.u32(*candidates);
                e.u64(cuts.len() as u64);
                for c in cuts {
                    e.u64(*c);
                }
                e.u64(*chunk);
            }
            FnCall::Restore { slot, snap, pages, len } => {
                e.u32(*slot);
                enc_handle(e, *snap, pages);
                e.u64(*len);
            }
            FnCall::Release { snap, pages } => enc_handle(e, *snap, pages),
            FnCall::EnableSnapshots { snapshot_slots, page_blocks, snapshot_bytes, page_bytes } => {
                e.u64(*snapshot_slots);
                e.u64(*page_blocks);
                e.u64(*snapshot_bytes);
                e.u64(*page_bytes);
            }
        }
    }

    fn decode(kind: u8, d: &mut Dec<'_>) -> Result<Option<Self>, WireError> {
        Ok(Some(match kind {
            K_PREFILL => {
                let batch = lockstep::dec_batch(d)?;
                let tiled = d.bool("tiled")?;
                let want = if d.bool("want present")? { Some(d.u32("want")?) } else { None };
                FnCall::Prefill { batch, tiled, want }
            }
            K_WINDOW_DV => FnCall::WindowDv { batch: lockstep::dec_batch(d)?, count: d.u32("count")? },
            K_CACHED_SLICE => {
                let slot = d.u32("slot")?;
                let prompt_len = d.u64("prompt_len")?;
                let span_at = d.u64("span_at")?;
                let span = d.u32s("span")?;
                let done = d.u64("done")?;
                let candidates = d.u32("candidates")?;
                let n = d.u64("cuts")?;
                if n > 1 << 20 {
                    return Err(WireError::Invalid(format!("{n} cuts")));
                }
                let cuts = (0..n).map(|_| d.u64("cut")).collect::<Result<Vec<_>, _>>()?;
                let chunk = d.u64("chunk")?;
                FnCall::CachedSlice { slot, prompt_len, span_at, span, done, candidates, cuts, chunk }
            }
            K_RESTORE => {
                let slot = d.u32("slot")?;
                let snap = d.u32("snap")?;
                let pages = d.u32s("pages")?;
                FnCall::Restore { slot, snap, pages, len: d.u64("len")? }
            }
            K_RELEASE => FnCall::Release { snap: d.u32("snap")?, pages: d.u32s("pages")? },
            K_ENABLE_SNAPSHOTS => FnCall::EnableSnapshots {
                snapshot_slots: d.u64("snapshot_slots")?,
                page_blocks: d.u64("page_blocks")?,
                snapshot_bytes: d.u64("snapshot_bytes")?,
                page_bytes: d.u64("page_bytes")?,
            },
            _ => return Ok(None),
        }))
    }

    fn encode_facts(f: &FnFacts, e: &mut Enc) {
        e.u64(f.switches.len() as u64);
        for (k, v) in &f.switches {
            e.str(k);
            e.bool(*v);
        }
        e.bool(f.graphs);
        e.str(&f.spec);
        e.str(&f.cache_request);
        e.str(&f.collective);
    }

    fn decode_facts(d: &mut Dec<'_>) -> Result<FnFacts, WireError> {
        let n = d.u64("switches")?;
        if n > 256 {
            return Err(WireError::Invalid(format!("{n} switches")));
        }
        let switches = (0..n).map(|_| Ok((d.str("switch")?, d.bool("switch value")?))).collect::<Result<Vec<_>, WireError>>()?;
        Ok(FnFacts {
            switches,
            graphs: d.bool("graphs")?,
            spec: d.str("spec")?,
            cache_request: d.str("cache_request")?,
            collective: d.str("collective")?,
        })
    }

    fn check_facts(leader: &FnFacts, follower: &FnFacts, who: u32) -> Vec<String> {
        let mut why = Vec::new();
        if leader.switches != follower.switches {
            for (k, v) in &leader.switches {
                let theirs = follower.switches.iter().find(|(f, _)| f == k).map(|(_, x)| *x);
                if theirs != Some(*v) {
                    why.push(format!("{k}: rank 0 has {v}, rank {who} has {theirs:?}"));
                }
            }
            if why.is_empty() {
                why.push(format!("switches: rank 0 has {:?}, rank {who} has {:?}", leader.switches, follower.switches));
            }
        }
        let mut eq = |name: &str, a: String, b: String| {
            if a != b {
                why.push(format!("{name}: rank 0 has {a}, rank {who} has {b}"));
            }
        };
        eq("window graphs", leader.graphs.to_string(), follower.graphs.to_string());
        eq("--spec", leader.spec.clone(), follower.spec.clone());
        eq("--prefix-cache", leader.cache_request.clone(), follower.cache_request.clone());
        eq("collective (REXL3_TP_COLLECTIVE)", leader.collective.clone(), follower.collective.clone());
        why
    }
}

// ------------------------------------------------------------------------------------------------------------------- digests

fn fold(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn opt_candidates_digest(c: &Option<Candidates>) -> u64 {
    c.as_ref().map_or(0, lockstep::candidates_digest)
}

/// A slice's answer: where it ended, its candidates, and every snapshot it took (length, arena slot, pages).
pub fn slice_digest(r: &SliceResult) -> u64 {
    let mut h = fold(0xcbf2_9ce4_8422_2325, &(r.end as u64).to_le_bytes());
    h = fold(h, &opt_candidates_digest(&r.row).to_le_bytes());
    for c in &r.captured {
        h = fold(h, &(c.len as u64).to_le_bytes());
        h = fold(h, &c.handle.snap.to_le_bytes());
        for p in &c.handle.pages {
            h = fold(h, &p.to_le_bytes());
        }
    }
    fold(h, &(r.captured.len() as u64 + 1).to_le_bytes())
}

/// The span of the prompt a slice from `done` to `end` reads: the PLE history before `done` (rebuilt after a restore) and the slice.
pub fn slice_span(done: usize, end: usize) -> std::ops::Range<usize> {
    done.saturating_sub(PLE_RING)..end
}

/// The prompt a follower runs a slice on: `prompt_len` tokens, those of `span` at `span_at`, zero elsewhere (no slice reads them).
fn sparse_prompt(prompt_len: usize, span_at: usize, span: &[u32]) -> Result<Vec<u32>, ModelError> {
    if span_at.checked_add(span.len()).is_none_or(|e| e > prompt_len) {
        return Err(ModelError::Request(format!(
            "a slice span of {} tokens at {span_at} past a prompt of {prompt_len}",
            span.len()
        )));
    }
    let mut p = vec![0u32; prompt_len];
    p[span_at..span_at + span.len()].copy_from_slice(span);
    Ok(p)
}

fn handle_of(snap: u32, pages: Vec<u32>) -> PrefixHandle {
    PrefixHandle { snap, pages }
}

// ------------------------------------------------------------------------------------------------------------------- the adapter

/// A rank's runtime under the protocol: the model, and on a follower the snapshot arena rank 0's backend owns on its side.
pub struct FnRt<R: FlashNextRuntime> {
    inner: R,
    arena: Option<SnapshotArena>,
    /// A follower whose load registered a background warm of the n-gram table, until its first call starts the read.
    warm_due: bool,
}

impl<R: FlashNextRuntime> FnRt<R> {
    pub fn new(inner: R) -> FnRt<R> {
        FnRt { inner, arena: None, warm_due: false }
    }
    /// A follower that starts the registered background warm (`ngram::start_deferred_warm`) after its first call, when `due`.
    pub fn with_deferred_warm(mut self, due: bool) -> FnRt<R> {
        self.warm_due = due;
        self
    }
    pub fn model(&self) -> &R {
        &self.inner
    }
    pub fn model_mut(&mut self) -> &mut R {
        &mut self.inner
    }
    fn arena(&mut self) -> Result<&mut SnapshotArena, ModelError> {
        self.arena.as_mut().ok_or_else(|| ModelError::Request("this rank has no snapshot arena".into()))
    }
}

impl<R: FlashNextRuntime> lockstep::LockstepRuntime for FnRt<R> {
    type Call = FnCall;

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn has_mtp(&self) -> bool {
        self.inner.has_mtp()
    }
    fn snapshots_supported() -> bool {
        true
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.inner.begin_slot(slot)
    }
    fn end_slot(&mut self, slot: usize) {
        self.inner.end_slot(slot)
    }
    /// A Flash-Next prompt chunk travels as [`FnCall::Prefill`] (its path is the prompt's); the core entry is never sent by this family.
    fn prefill_chunk(&mut self, _: &RowBatch, _: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Err(ModelError::Request("a Flash-Next prompt chunk travels as its family call (with its prefill path)".into()))
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.inner.window_candidates(b, count)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        self.inner.flush()
    }

    fn apply_call(&mut self, _seq: u64, call: FnCall) -> Result<CallReply, ModelError> {
        let reply = match call {
            FnCall::Prefill { batch, tiled, want } => {
                let path = if tiled { PrefillPath::Tiled } else { PrefillPath::Gemv };
                let c = self.inner.prefill_chunk(&batch, path, want.map(|w| w as usize))?;
                Ok(CallReply::digest(opt_candidates_digest(&c)))
            }
            FnCall::WindowDv { batch, count } => {
                let c = self.inner.window_candidates_dv(&batch, count as usize)?;
                Ok(CallReply::digest(opt_candidates_digest(&c)))
            }
            FnCall::CachedSlice { slot, prompt_len, span_at, span, done, candidates, cuts, chunk } => {
                let prompt = sparse_prompt(prompt_len as usize, span_at as usize, &span)?;
                let cuts: Vec<usize> = cuts.into_iter().map(|c| c as usize).collect();
                let req = SliceRequest {
                    slot: slot as usize,
                    prompt: &prompt,
                    done: done as usize,
                    candidates: candidates as usize,
                    cuts: &cuts,
                    chunk: chunk as usize,
                };
                let FnRt { inner, arena, .. } = self;
                let arena = arena.as_mut().ok_or_else(|| ModelError::Request("this rank has no snapshot arena".into()))?;
                let r = inner.cached_slice(arena, req)?;
                Ok(CallReply::digest(slice_digest(&r)))
            }
            FnCall::Restore { slot, snap, pages, len } => {
                let handle = handle_of(snap, pages);
                let FnRt { inner, arena, .. } = self;
                let arena = arena.as_ref().ok_or_else(|| ModelError::Request("this rank has no snapshot arena".into()))?;
                inner.restore_snapshot(arena, slot as usize, &handle, len as usize)?;
                Ok(CallReply::NONE)
            }
            FnCall::Release { snap, pages } => {
                let handle = handle_of(snap, pages);
                let FnRt { inner, arena, .. } = self;
                let arena = arena.as_mut().ok_or_else(|| ModelError::Request("this rank has no snapshot arena".into()))?;
                inner.release_snapshot(arena, handle)?;
                Ok(CallReply::NONE)
            }
            FnCall::EnableSnapshots { snapshot_slots, page_blocks, snapshot_bytes, page_bytes } => {
                let budget = CacheBudget {
                    snapshot_slots: snapshot_slots as usize,
                    page_blocks: page_blocks as usize,
                    snapshot_bytes,
                    page_bytes,
                };
                // the call's bytes are the trunk's: a follower's own draft window (none) is added by its arena
                let draft = if self.inner.has_dflash() { crate::draft::Draft::window_snapshot_bytes() } else { 0 };
                let a = self.inner.new_arena(CacheBudget { snapshot_bytes: budget.snapshot_bytes + draft, ..budget })?;
                let bytes = a.trunk_bytes();
                self.arena = Some(a);
                let _ = self.arena()?;
                Ok(CallReply::digest(bytes))
            }
        };
        // a follower's boot allocations end with its first call (the snapshot arena, when the group has one): the background warm of
        // the n-gram table that its load registered starts here, once
        if std::mem::take(&mut self.warm_due) {
            super::ngram::start_deferred_warm();
        }
        reply
    }
}

// ------------------------------------------------------------------------------------------------------------------- the leader

impl<R: FlashNextRuntime> FlashNextRuntime for TpLeader<R> {
    fn vocab_size(&self) -> usize {
        self.inner().model().vocab_size()
    }
    fn has_mtp(&self) -> bool {
        self.inner().model().has_mtp()
    }
    fn graph_stats(&self) -> Option<super::graph_cache::GraphStats> {
        // Every rank sees the same keys in the same order, so rank 0 represents the group.
        self.inner().model().graph_stats()
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        lockstep::TpLeader::begin_slot(self, slot)
    }
    fn end_slot(&mut self, slot: usize) {
        lockstep::TpLeader::end_slot(self, slot)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.guard()?;
        let call = FnCall::Prefill { batch: b.clone(), tiled: path == PrefillPath::Tiled, want: want.map(|w| w as u32) };
        self.forward_call(call, |m, _| m.inner.prefill_chunk(b, path, want), opt_candidates_digest)
    }
    /// The MTP head is not built for a group (`FlashNextModel::enable_tp` refuses a model with it): never reached.
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        Err(ModelError::NotBuilt("the MTP head is not built for a tensor-parallel group: boot it with --draft".into()))
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        lockstep::TpLeader::window_candidates(self, b, count)
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        self.guard()?;
        let call = FnCall::WindowDv { batch: b.clone(), count: count as u32 };
        self.forward_call(call, |m, _| m.inner.window_candidates_dv(b, count), opt_candidates_digest)
    }
    fn dflash_draft_depth(&self) -> usize {
        self.inner().model().dflash_draft_depth()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        lockstep::TpLeader::commit(self, slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        lockstep::TpLeader::flush(self)
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], _: usize) -> Result<Vec<u32>, ModelError> {
        Err(ModelError::NotBuilt("the MTP head is not built for a tensor-parallel group: boot it with --draft".into()))
    }
    fn cached_slice(&mut self, arena: &mut SnapshotArena, req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        self.guard()?;
        // the follower reads the tokens the slice reads: the PLE history and the slice up to its end (its own slice_end of the same cuts)
        let end = super::prefix::slice_end(req.done, req.prompt.len(), req.chunk.max(1), req.cuts).min(req.prompt.len());
        let span = slice_span(req.done, end);
        let call = FnCall::CachedSlice {
            slot: req.slot as u32,
            prompt_len: req.prompt.len() as u64,
            span_at: span.start as u64,
            span: req.prompt[span.clone()].to_vec(),
            done: req.done as u64,
            candidates: req.candidates as u32,
            cuts: req.cuts.iter().map(|&c| c as u64).collect(),
            chunk: req.chunk as u64,
        };
        self.forward_call(call, |m, _| m.inner.cached_slice(arena, req), slice_digest)
    }
    fn restore_snapshot(
        &mut self,
        arena: &SnapshotArena,
        slot: usize,
        handle: &PrefixHandle,
        len: usize,
    ) -> Result<(), ModelError> {
        self.guard()?;
        let call = FnCall::Restore { slot: slot as u32, snap: handle.snap, pages: handle.pages.clone(), len: len as u64 };
        self.forward_call(call, |m, _| m.inner.restore_snapshot(arena, slot, handle, len), |_| 0)
    }
    fn release_snapshot(&mut self, arena: &mut SnapshotArena, handle: PrefixHandle) -> Result<(), ModelError> {
        self.guard()?;
        let call = FnCall::Release { snap: handle.snap, pages: handle.pages.clone() };
        self.forward_call(call, |m, _| m.inner.release_snapshot(arena, handle), |_| 0)
    }
    /// Every rank's arena at rank 0's budget. A snapshot of rank 0 also keeps its DFlash2 draft's window (the bytes of `budget` count it);
    /// a follower has no draft, so the call carries the trunk's snapshot bytes and each rank's arena adds what its own draft keeps. The
    /// answers compared are the trunk arenas' bytes.
    fn new_arena(&mut self, budget: CacheBudget) -> Result<SnapshotArena, ModelError> {
        self.guard()?;
        let draft = if self.inner().model().has_dflash() { crate::draft::Draft::window_snapshot_bytes() } else { 0 };
        let trunk = budget.snapshot_bytes.checked_sub(draft).ok_or_else(|| {
            ModelError::Config(format!("a snapshot budget of {} bytes cannot keep the draft's window", budget.snapshot_bytes))
        })?;
        let call = FnCall::EnableSnapshots {
            snapshot_slots: budget.snapshot_slots as u64,
            page_blocks: budget.page_blocks as u64,
            snapshot_bytes: trunk,
            page_bytes: budget.page_bytes,
        };
        let a = self.forward_call(call, |m, _| m.inner.new_arena(budget), |a| a.trunk_bytes())?;
        self.settle(self.last_seq())?;
        Ok(a)
    }
    // every rank computes the whole head, so rank 0 reads its own rows and no call crosses the wire (a follower's slots are never watched)
    fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.inner_mut().model_mut().window_row(row)
    }
    fn host_rows(&self) -> Option<&crate::full_row::HostRows> {
        self.inner().model().host_rows()
    }
    fn host_rows_mut(&mut self) -> Option<&mut crate::full_row::HostRows> {
        self.inner_mut().model_mut().host_rows_mut()
    }
    // the draft is rank 0's alone (module doc): its calls never cross the wire
    fn has_dflash(&self) -> bool {
        self.inner().model().has_dflash()
    }
    fn set_dflash_from(&mut self, slot: usize, from: usize) {
        self.inner_mut().model_mut().set_dflash_from(slot, from)
    }
    fn dflash_ready(&self, slot: usize, tokens: usize) -> bool {
        self.inner().model().dflash_ready(slot, tokens)
    }
    fn dflash_draft(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        self.guard()?;
        self.inner_mut().model_mut().dflash_draft(asks)
    }
}

/// Starts the leader over the followers' links (the boot handshake done).
pub fn lead<R: FlashNextRuntime>(inner: R, links: Vec<Link>, timeouts: TpTimeouts) -> TpLeader<R> {
    lockstep::TpLeader::lead_group(FnRt::new(inner), links, timeouts)
}

/// The follower's loop: applies the leader's commands, in order, to `rt` and acknowledges each.
pub fn run_follower<R: FlashNextRuntime>(rt: R, link: Link, cfg: lockstep::FollowerConfig) -> Result<FollowerExit, ModelError> {
    lockstep::run_follower(FnRt::new(rt), link, cfg)
}

/// A model reached through the protocol is still a Flash-Next model on rank 0 (the boot and the tests read it).
pub fn leader_model<R: FlashNextRuntime>(l: &TpLeader<R>) -> &R {
    l.inner().model()
}

#[cfg(test)]
#[path = "tp_tests.rs"]
mod tests;
